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
from .model import MoETransformer, count_parameters, moe_layers, set_activation_checkpointing, set_expert_impl


def lr_at(step, total, peak, warmup, decay_fraction):
    if step < warmup:
        return peak * (step + 1) / warmup
    start = int(total * (1 - decay_fraction))
    if step < start:
        return peak
    return peak * max(0.0, 1 - (step - start) / max(1, total - start))


def build_optimizer(model, lr, weight_decay, fused=False, separate=()):
    sep = set(map(id, separate))
    decay, plain, other = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in sep:
            other.append(p)
        elif p.dim() < 2 or "embed_tokens" in n:
            plain.append(p)
        else:
            decay.append(p)
    groups = [{"params": g, "weight_decay": wd} for g, wd in ((decay, weight_decay), (plain, 0.0), (other, weight_decay)) if g]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)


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
        cur = torch.stack([loss.detach(), parts["ce"], parts["aux"], parts["z"]])
        tot = cur if tot is None else tot + cur
    if scaler:
        scaler.unscale_(opt)
    raw = getattr(model, "module", model)
    raw = getattr(raw, "_orig_mod", raw)
    par.finish_expert_grads(raw, d)
    gnorm = par.clip_grads(raw, grad_clip, d)
    if scaler:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()
    opt.zero_grad(set_to_none=True)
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
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--micro_batch", type=int, default=8)
    ap.add_argument("--global_batch_tokens", type=int, default=262144)
    ap.add_argument("--train_tokens", type=float, default=1e9)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup_steps", type=int, default=200)
    ap.add_argument("--decay_fraction", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_batches", type=int, default=20)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--keep_checkpoints", type=int, default=3)
    ap.add_argument("--max_hours", type=float, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--parallel", default="ddp", choices=["ddp", "fsdp"])
    ap.add_argument("--ep", type=int, default=1)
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

    cfg = get_config(args.preset)
    torch.manual_seed(args.seed)
    model = MoETransformer(cfg)
    total, active = count_parameters(model)
    set_activation_checkpointing(model, args.ac, args.ac_every)
    if d.ep > 1:
        par.shard_experts(model, d)
    model.to(dev)
    impl = set_expert_impl(model, args.expert_impl, dev, amp_dtype or torch.float32)
    raw = model
    if d.mode == "fsdp":
        par.apply_fsdp(model, d, args.fsdp_bf16_params)
    opt = build_optimizer(raw, args.lr, args.weight_decay, fused=dev.type == "cuda",
                          separate=par.expert_params(raw) if d.ep > 1 else ())

    os.makedirs(args.out_dir, exist_ok=True)
    start = 0
    if d.mode == "fsdp":
        ptr = os.path.join(args.out_dir, "latest_dcp")
        if os.path.exists(ptr):
            extra = ckpt.load_dcp(ckpt.resolve(args.out_dir), raw, opt, d)
            same_config(extra["config"], cfg)
            start = extra["step"] + 1
    else:
        latest = os.path.join(args.out_dir, "latest.pt")
        if os.path.exists(latest):
            ck = ckpt.load_pt(latest, raw, opt, scaler)
            same_config(ck["config"], cfg)
            start = ck["step"] + 1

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

    if d.main:
        print(f"preset={cfg.name} total={total / 1e6:.1f}M active={active / 1e6:.1f}M device={dev.type} amp={precision} "
              f"gpus={d.world} parallel={d.mode} ep={d.ep} experts={impl} ac={args.ac} grad_accum={accum} steps={steps}", flush=True)
        if sampler:
            print(f"sampler=onepass windows={sampler.n:,} epochs={steps * args.global_batch_tokens / (sampler.n * args.seq_len):.2f}", flush=True)
        if start:
            print(f"resumed from step {start - 1}", flush=True)

    def save(step):
        if d.mode == "fsdp":
            ckpt.save_dcp(args.out_dir, step, raw, opt, cfg, vars(args), d, args.keep_checkpoints)
        elif d.main:
            ckpt.save_pt(args.out_dir, step, raw, opt, scaler, cfg, vars(args), args.keep_checkpoints)

    t_start = t_log = time.time()
    seen = 0
    model.train()
    for step in range(start, steps):
        batches = []
        for m in range(accum):
            if sampler:
                x, y = sampler.batch(((step * accum + m) * d.world + d.rank) * args.micro_batch, args.micro_batch)
            else:
                x, y = train_data.sample(batch_rng(args.seed, step, m, d.rank), args.micro_batch, args.seq_len)
            batches.append((x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)))
        lr = lr_at(step, steps, args.lr, args.warmup_steps, args.decay_fraction)
        stats, gnorm = train_step(model, opt, batches, amp, scaler, args.grad_clip, lr, d, ddp)
        seen += args.global_batch_tokens
        gn = gnorm.item()
        if scaler is None and not math.isfinite(gn):
            if d.main:
                print(f"step {step}: non-finite gradient norm, stopping (resume from the last checkpoint with a lower --lr)", flush=True)
            break
        last = step == steps - 1
        if step % args.log_every == 0 or last:
            if d.world > 1:
                dist.all_reduce(stats)
                stats = stats / d.world
            loss, ce, aux, z = stats.tolist()
            mx, mn, dead, ok = expert_stats(raw, d)
            rate = seen / max(time.time() - t_log, 1e-9)
            mem = f" | mem {torch.cuda.max_memory_allocated(dev) / 1e9:.1f}GB" if dev.type == "cuda" else ""
            if d.main:
                print(f"step {step}/{steps} | loss {loss:.4f} ce {ce:.4f} aux {aux:.3f} z {z:.3f} | lr {lr:.2e} | gnorm {gn:.2f} "
                      f"| max/mean {mx:.2f} min/mean {mn:.2f} dead {dead} [{'ok' if ok else 'WATCH'}] | {rate:,.0f} tok/s{mem}", flush=True)
            t_log, seen = time.time(), 0
        if (step + 1) % args.eval_every == 0 or last:
            val = evaluate(model, val_data, args.eval_batches, args.micro_batch, args.seq_len, d, amp, args.seed)
            if d.main:
                print(f"step {step} | val ce {val:.4f}", flush=True)
            t_log = time.time()
        stop = should_stop(args.out_dir, args.max_hours, t_start, d)
        if (step + 1) % args.save_every == 0 or last or stop:
            save(step)
            t_log = time.time()
        if stop:
            if d.main:
                print(f"stopping at step {step} (STOP file or --max_hours)", flush=True)
            break
    if d.world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
