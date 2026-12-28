import argparse
import dataclasses
import math
import os
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist

from . import ckpt
from . import parallel as par
from .config import get_config
from .data import OnePass, TokenShards, batch_rng
from .guard import SpikeGuard, log_incident
from .model import MoETransformer, count_parameters, init_local, moe_layers, set_activation_checkpointing, set_expert_impl
from .muon import Combined, Muon, muon_params


def lr_at(step, total, peak, warmup, decay_fraction):
    if step < warmup:
        return peak * (step + 1) / warmup
    start = int(total * (1 - decay_fraction))
    if step < start:
        return peak
    return peak * max(0.0, 1 - (step - start) / max(1, total - start))


def build_optimizer(model, lr, weight_decay, fused=False, separate=(), exclude=()):
    sep, skip = set(map(id, separate)), set(map(id, exclude))
    decay, plain, other = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad or id(p) in skip:
            continue
        if id(p) in sep:
            other.append(p)
        elif p.dim() < 2 or "embed_tokens" in n:
            plain.append(p)
        else:
            decay.append(p)
    groups = [{"params": g, "weight_decay": wd} for g, wd in ((decay, weight_decay), (plain, 0.0), (other, weight_decay)) if g]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)


def make_optimizer(model, kind, lr, weight_decay, d=None, fused=False):
    d = d or par.Dist()
    if kind == "adamw":
        return build_optimizer(model, lr, weight_decay, fused, separate=par.expert_params(model) if d.ep > 1 else ())
    if kind != "muon":
        raise ValueError(f"unknown optimizer {kind}")
    hidden = muon_params(model)
    return Combined(Muon(hidden, lr=lr, weight_decay=weight_decay), build_optimizer(model, lr, weight_decay, fused, exclude=hidden))


def build_model(cfg, d, seed=1234, init="cpu", ac="none", ac_every=2, bf16_params=False):
    torch.manual_seed(seed)
    with torch.device("meta") if init == "meta" else nullcontext():
        model = MoETransformer(cfg)
    total, active = count_parameters(model)
    set_activation_checkpointing(model, ac, ac_every)
    if d.ep > 1:
        par.shard_experts(model, d)
    if init == "meta":
        if d.mode == "fsdp":
            par.apply_fsdp(model, d, bf16_params)
        model.to_empty(device=d.device)
        init_local(model, seed, d.rank, d.ep_rank)
    else:
        model.to(d.device)
        if d.mode == "fsdp":
            par.apply_fsdp(model, d, bf16_params)
    return model, total, active


def unwrap(model):
    raw = getattr(model, "_orig_mod", model)
    return getattr(raw, "module", raw)


def train_step(model, opt, batches, amp, scaler, grad_clip, lr, d=None, ddp=False):
    d = d or par.Dist()
    for g in opt.param_groups:
        g["lr"] = lr
    n, tot = len(batches), None
    for i, (x, y) in enumerate(batches):
        with model.no_sync() if ddp and i < n - 1 else nullcontext():
            with amp:
                loss, parts = model(x, y)
            scaled = loss / n
            (scaler.scale(scaled) if scaler else scaled).backward()
        cur = torch.stack([loss.detach(), parts["ce"], parts["aux"], parts["z"], parts["mtp"]])
        tot = cur if tot is None else tot + cur
    if scaler:
        scaler.unscale_(opt)
    raw = unwrap(model)
    par.finish_expert_grads(raw, d)
    gnorm = par.clip_grads(raw, grad_clip, d)
    if scaler:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()
    opt.zero_grad(set_to_none=True)
    par.update_router_bias(raw, d)
    return tot / n, gnorm


def pick_precision(name, dev):
    if name != "auto":
        return name
    if dev.type == "cuda":
        return "bf16" if torch.cuda.get_device_capability(dev)[0] >= 8 else "fp16"
    return "fp32"


def expert_stats(model, d):
    layers = moe_layers(model)
    if not layers:
        return 0.0, 0.0, 0, True
    counts = torch.stack([m.count_accum for m in layers])
    if d.world > 1:
        dist.all_reduce(counts)
    for m in layers:
        m.count_accum.zero_()
    mean = counts.mean(1).clamp(min=1e-9)
    mx = (counts.max(1).values / mean).max().item()
    mn = (counts.min(1).values / mean).min().item()
    dead = int((counts == 0).sum().item())
    return mx, mn, dead, mx <= 2.0 and mn >= 0.25


@torch.no_grad()
def evaluate(model, val, n_batches, batch_size, seq_len, d, amp, seed):
    model.eval()
    tot = torch.zeros((), device=d.device)
    for i in range(n_batches):
        x, y = val.sample(batch_rng(seed + 7919, 0, i, d.rank), batch_size, seq_len)
        with amp:
            _, parts = model(x.to(d.device), y.to(d.device))
        tot += parts["ce"]
    if d.world > 1:
        dist.all_reduce(tot)
        tot /= d.world
    model.train()
    return (tot / n_batches).item()


def should_stop(out_dir, max_hours, t_start, d):
    stop = os.path.exists(os.path.join(out_dir, "STOP")) or (max_hours > 0 and time.time() - t_start > max_hours * 3600)
    if d.world > 1:
        f = torch.tensor([float(stop)], device=d.device)
        dist.all_reduce(f, op=dist.ReduceOp.MAX)
        stop = bool(f.item())
    return stop


def same_config(saved, cfg):
    if saved != dataclasses.asdict(cfg):
        raise SystemExit("the checkpoint in --out_dir was made with a different model config; use a new --out_dir")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="micro_0p1b")
    ap.add_argument("--ablation", default=None)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--micro_batch", type=int, default=8)
    ap.add_argument("--global_batch_tokens", type=int, default=262144)
    ap.add_argument("--train_tokens", type=float, default=1e9)
    ap.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup_steps", type=int, default=200)
    ap.add_argument("--decay_fraction", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--mtp_late_weight", type=float, default=0.1)
    ap.add_argument("--mtp_late_frac", type=float, default=0.7)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_batches", type=int, default=20)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--keep_checkpoints", type=int, default=3)
    ap.add_argument("--max_hours", type=float, default=0)
    ap.add_argument("--spike_factor", type=float, default=1.5)
    ap.add_argument("--spike_patience", type=int, default=200)
    ap.add_argument("--max_rollbacks", type=int, default=3)
    ap.add_argument("--rollback_lr_scale", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--parallel", default="ddp", choices=["ddp", "fsdp"])
    ap.add_argument("--ep", type=int, default=1)
    ap.add_argument("--init", default="cpu", choices=["cpu", "meta"])
    ap.add_argument("--expert_impl", default="auto", choices=["auto", "loop", "grouped"])
    ap.add_argument("--ac", default="none", choices=["none", "selective", "full"])
    ap.add_argument("--ac_every", type=int, default=2)
    ap.add_argument("--fsdp_bf16_params", action="store_true")
    ap.add_argument("--sampler", default="onepass", choices=["onepass", "random"])
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    d = par.setup(args.parallel, args.ep, args.device)
    dev = d.device
    precision = pick_precision(args.precision, dev)
    if d.mode == "fsdp" and precision == "fp16":
        raise SystemExit("fsdp mode has no fp16 loss scaling; use --precision bf16 (A100/L4/H100) or fp32 (T4)")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    amp = torch.autocast(dev.type, dtype=amp_dtype) if amp_dtype else nullcontext()
    scaler = torch.amp.GradScaler("cuda") if precision == "fp16" else None

    cfg = get_config(args.preset, args.ablation)
    model, total, active = build_model(cfg, d, args.seed, args.init, args.ac, args.ac_every, args.fsdp_bf16_params)
    raw = model
    impl = set_expert_impl(raw, args.expert_impl, dev, amp_dtype or torch.float32)
    opt = make_optimizer(raw, args.optimizer, args.lr, args.weight_decay, d, fused=dev.type == "cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    gstate = {"data_offset": 0, "lr_scale": 1.0, "rollbacks": 0}

    def note(msg):
        if d.main:
            print(msg, flush=True)

    def incident(**kw):
        if d.main:
            log_incident(args.out_dir, **kw)

    def restore():
        if d.mode == "fsdp":
            if not os.path.exists(os.path.join(args.out_dir, "latest_dcp")):
                return None
            info = ckpt.load_dcp(ckpt.resolve(args.out_dir), raw, opt, d)
        else:
            latest = os.path.join(args.out_dir, "latest.pt")
            if not os.path.exists(latest):
                return None
            info = ckpt.load_pt(latest, raw, opt, scaler)
        same_config(info["config"], cfg)
        return info

    def save(step):
        extra = {"guard": dict(gstate)}
        if d.mode == "fsdp":
            ckpt.save_dcp(args.out_dir, step, raw, opt, cfg, vars(args), d, args.keep_checkpoints, extra)
            return
        if d.main:
            ckpt.save_pt(args.out_dir, step, raw, opt, scaler, cfg, vars(args), args.keep_checkpoints, extra)
        if d.world > 1:
            dist.barrier()

    start = 0
    info = restore()
    if info:
        start = info["step"] + 1
        gstate.update(info.get("extra", {}).get("guard", {}))

    ddp = d.mode == "ddp" and d.world > 1
    if ddp:
        from torch.nn.parallel import DistributedDataParallel
        model = DistributedDataParallel(model, device_ids=[d.local] if dev.type == "cuda" else None, broadcast_buffers=False)
    if args.compile and d.mode != "fsdp":
        model = torch.compile(model)

    train_data, val_data = TokenShards(args.data_dir, "train"), TokenShards(args.data_dir, "val")
    per_micro = args.micro_batch * args.seq_len * d.world
    if args.global_batch_tokens % per_micro:
        raise SystemExit(f"--global_batch_tokens must be a multiple of micro_batch*seq_len*gpus = {per_micro}")
    accum = args.global_batch_tokens // per_micro
    steps = max(1, int(args.train_tokens // args.global_batch_tokens))
    sampler = OnePass(train_data, args.seq_len, args.seed) if args.sampler == "onepass" else None

    note(f"preset={cfg.name} total={total / 1e6:.1f}M active={active / 1e6:.1f}M device={dev.type} amp={precision} "
         f"gpus={d.world} parallel={d.mode} ep={d.ep} optimizer={args.optimizer} experts={impl} ac={args.ac} "
         f"init={args.init} grad_accum={accum} steps={steps}")
    if sampler:
        note(f"sampler=onepass windows={sampler.n:,} epochs={steps * args.global_batch_tokens / (sampler.n * args.seq_len):.2f}")
    if start:
        note(f"resumed from step {start - 1} (data_offset {gstate['data_offset']}, lr_scale {gstate['lr_scale']})")

    def batches_for(k):
        out = []
        for m in range(accum):
            if sampler:
                x, y = sampler.batch(((k * accum + m) * d.world + d.rank) * args.micro_batch, args.micro_batch)
            else:
                x, y = train_data.sample(batch_rng(args.seed, k, m, d.rank), args.micro_batch, args.seq_len)
            out.append((x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)))
        return out

    guard = SpikeGuard(args.spike_factor, args.spike_patience)
    collapse_since = None
    t_start = t_log = time.time()
    seen = 0
    step = start
    model.train()
    while step < steps:
        lr = lr_at(step, steps, args.lr, args.warmup_steps, args.decay_fraction) * gstate["lr_scale"]
        if raw.mtp is not None:
            raw.mtp_weight = cfg.mtp_loss_weight if step < args.mtp_late_frac * steps else args.mtp_late_weight
        stats, gnorm = train_step(model, opt, batches_for(step + gstate["data_offset"]), amp, scaler, args.grad_clip, lr, d, ddp)
        if d.world > 1:
            dist.all_reduce(stats)
            stats = stats / d.world
        loss, ce, aux, z, mtp = stats.tolist()
        gn = gnorm.item()
        seen += args.global_batch_tokens
        bad_grad = scaler is None and not math.isfinite(gn)
        if guard.update(ce, hard=bad_grad) == "rollback":
            reason = "non-finite gradient" if bad_grad else f"loss spike for {args.spike_patience} steps"
            if gstate["rollbacks"] >= args.max_rollbacks:
                note(f"step {step}: {reason}; rollback limit {args.max_rollbacks} reached, stopping")
                incident(step=step, trigger=reason, action="stop", outcome="rollback limit reached")
                break
            info = restore()
            if info is None:
                note(f"step {step}: {reason}; no checkpoint to roll back to, stopping")
                incident(step=step, trigger=reason, action="stop", outcome="no checkpoint")
                break
            back = info["step"]
            gstate["rollbacks"] += 1
            gstate["data_offset"] += step - back
            gstate["lr_scale"] *= args.rollback_lr_scale
            note(f"step {step}: {reason}; rolled back to step {back}, skipping {step - back} steps of data, lr x{gstate['lr_scale']:.3g}")
            incident(step=step, trigger=reason, action="rollback", to_step=back, data_offset=gstate["data_offset"],
                     lr_scale=gstate["lr_scale"])
            guard = SpikeGuard(args.spike_factor, args.spike_patience)
            step = back + 1
            t_log, seen = time.time(), 0
            continue
        last = step == steps - 1
        if step % args.log_every == 0 or last:
            mx, mn, dead, ok = expert_stats(raw, d)
            rate = seen / max(time.time() - t_log, 1e-9)
            mem = f" | mem {torch.cuda.max_memory_allocated(dev) / 1e9:.1f}GB" if dev.type == "cuda" else ""
            mtp_txt = f" mtp {mtp:.3f}" if cfg.mtp_depth else ""
            note(f"step {step}/{steps} | loss {loss:.4f} ce {ce:.4f} aux {aux:.3f} z {z:.3f}{mtp_txt} | lr {lr:.2e} | gnorm {gn:.2f} "
                 f"| max/mean {mx:.2f} min/mean {mn:.2f} dead {dead} [{'ok' if ok else 'WATCH'}] | {rate:,.0f} tok/s{mem}")
            if mx > 3.0 or mn < 0.1:
                collapse_since = step if collapse_since is None else collapse_since
                if step - collapse_since >= 1000:
                    note(f"step {step}: routing unhealthy for {step - collapse_since} steps; consider a larger aux coefficient")
                    incident(step=step, trigger="routing collapse", action="alert", max_mean=mx, min_mean=mn)
                    collapse_since = step
            else:
                collapse_since = None
            t_log, seen = time.time(), 0
        if (step + 1) % args.eval_every == 0 or last:
            val = evaluate(model, val_data, args.eval_batches, args.micro_batch, args.seq_len, d, amp, args.seed)
            note(f"step {step} | val ce {val:.4f}")
            t_log = time.time()
        stop = should_stop(args.out_dir, args.max_hours, t_start, d)
        if (step + 1) % args.save_every == 0 or last or stop:
            save(step)
            t_log = time.time()
        if stop:
            note(f"stopping at step {step} (STOP file or --max_hours)")
            break
        step += 1
    if d.world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
