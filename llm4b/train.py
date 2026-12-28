"""Pretraining loop: the same code for every preset.

  One GPU / Mac / CPU:  python -m llm4b.train --preset micro_0p1b --data_dir data --out_dir runs/micro
  Two GPUs (Kaggle):    torchrun --nproc_per_node=2 -m llm4b.train --preset micro_0p1b ...

Re-running the same command resumes from out_dir/latest.pt. Create the file out_dir/STOP to save and exit.
"""
import argparse
import math
import os
import shutil
import time
from contextlib import nullcontext
from dataclasses import asdict

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import get_config
from .data import TokenShards, batch_rng
from .model import MoETransformer, count_parameters


def amp_dtype_for_cuda():
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16      # T4 (sm75) has no bf16


def lr_at(step, max_steps, peak, warmup, decay_fraction):
    """Warmup-stable-decay: linear warmup, flat, then linear decay to 0 over the last fraction."""
    if step < warmup:
        return peak * (step + 1) / warmup
    decay_start = int(max_steps * (1.0 - decay_fraction))
    if step < decay_start:
        return peak
    return peak * max(0.0, (max_steps - step) / max(1, max_steps - decay_start))


def build_optimizer(model, lr, weight_decay, device_type):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.dim() < 2 or "embed_tokens" in name else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    extra = {"fused": True} if device_type == "cuda" else {}
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, **extra)


def train_step(model, opt, batches, autocast_ctx, scaler, grad_clip, lr, ddp=False):
    """One optimizer step over a list of (x, y) micro-batches."""
    for g in opt.param_groups:
        g["lr"] = lr
    opt.zero_grad(set_to_none=True)
    n = len(batches)
    logs = {"loss": 0.0, "ce": 0.0, "aux": 0.0, "z": 0.0}
    for i, (x, y) in enumerate(batches):
        sync = nullcontext() if (not ddp or i == n - 1) else model.no_sync()
        with sync:
            with autocast_ctx:
                loss, parts = model(x, y)
            loss = loss / n
            (scaler.scale(loss) if scaler is not None else loss).backward()
        logs["loss"] += loss.item()
        for k in ("ce", "aux", "z"):
            logs[k] += parts[k].item() / n
    if scaler is not None:
        scaler.unscale_(opt)
    logs["grad_norm"] = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item()
    if scaler is not None:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()
    return logs


def expert_stats(model, ddp):
    """Routing health for gate G1: worst max/mean load, worst min/mean load, experts with 0 tokens."""
    worst_max, worst_min, dead = 0.0, float("inf"), 0
    for layer in model.layers:
        if not layer.is_moe:
            continue
        c = layer.mlp.count_accum.float()
        if ddp:
            dist.all_reduce(c)
        mean = c.mean().clamp(min=1.0)
        worst_max = max(worst_max, (c.max() / mean).item())
        worst_min = min(worst_min, (c.min() / mean).item())
        dead += int((c == 0).sum().item())
        layer.mlp.count_accum.zero_()
    return worst_max, worst_min, dead


@torch.no_grad()
def evaluate(model, data, args, device, autocast_ctx):
    model.eval()
    losses = []
    for i in range(args.eval_batches):
        x, y = data.sample(batch_rng(args.seed + 1, 0, i, 0), args.micro_batch, args.seq_len)
        with autocast_ctx:
            _, parts = model(x.to(device), y.to(device))
        losses.append(parts["ce"].item())
    model.train()
    return float(np.mean(losses))


def save_checkpoint(args, step, model, opt, scaler):
    state = {"step": step, "model": model.state_dict(), "optimizer": opt.state_dict(),
             "scaler": scaler.state_dict() if scaler is not None else None,
             "config": asdict(model.cfg), "args": vars(args)}
    latest = os.path.join(args.out_dir, "latest.pt")
    torch.save(state, latest + ".tmp")
    os.replace(latest + ".tmp", latest)            # atomic: a crash never leaves a half-written file
    shutil.copyfile(latest, os.path.join(args.out_dir, f"step_{step:07d}.pt"))
    numbered = sorted(f for f in os.listdir(args.out_dir) if f.startswith("step_") and f.endswith(".pt"))
    for f in numbered[:-args.keep_checkpoints]:
        os.remove(os.path.join(args.out_dir, f))


def should_stop(args, t_start, device, ddp):
    flag = os.path.exists(os.path.join(args.out_dir, "STOP"))
    if args.max_hours > 0 and (time.time() - t_start) / 3600 > args.max_hours:
        flag = True
    if ddp:
        t = torch.tensor([1.0 if flag else 0.0], device=device)
        dist.all_reduce(t)
        flag = t.item() > 0
    return flag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="micro_0p1b")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="runs/micro")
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
    ap.add_argument("--max_hours", type=float, default=0.0, help="save and exit after N hours (0 = off)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group(backend="nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device, device_type = f"cuda:{local_rank}", "cuda"
    else:
        rank, world = 0, 1
        if args.device == "auto":
            device_type = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
        else:
            device_type = args.device
        device = device_type
    master = rank == 0
    amp_dtype = amp_dtype_for_cuda() if device_type == "cuda" else torch.float32
    autocast_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if device_type == "cuda" else nullcontext()
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(args.seed)
    cfg = get_config(args.preset)
    if args.seq_len > cfg.max_seq_len:
        raise SystemExit(f"--seq_len must be <= {cfg.max_seq_len}")
    model = MoETransformer(cfg).to(device)
    total, active = count_parameters(model)
    opt = build_optimizer(model, args.lr, args.weight_decay, device_type)

    os.makedirs(args.out_dir, exist_ok=True)
    start_step = 0
    latest = os.path.join(args.out_dir, "latest.pt")
    if os.path.exists(latest):
        ck = torch.load(latest, map_location=device, weights_only=False)
        if ck["config"] != asdict(cfg):
            raise SystemExit("latest.pt was made with a different model config; use a new --out_dir")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_step = ck["step"] + 1
        if master:
            print(f"resumed from step {ck['step']}")

    train_model = torch.compile(model) if args.compile else model
    if ddp:
        train_model = DDP(train_model, device_ids=[local_rank], broadcast_buffers=False)

    train_data = TokenShards(args.data_dir, "train")
    val_data = TokenShards(args.data_dir, "val")
    per_micro = args.micro_batch * args.seq_len
    if args.global_batch_tokens % (per_micro * world):
        raise SystemExit("--global_batch_tokens must be divisible by micro_batch * seq_len * num_gpus")
    grad_accum = args.global_batch_tokens // (per_micro * world)
    max_steps = math.ceil(args.train_tokens / args.global_batch_tokens)
    if master:
        print(f"preset={cfg.name} total={total / 1e6:.1f}M active={active / 1e6:.1f}M device={device_type} "
              f"amp={str(amp_dtype).replace('torch.', '')} gpus={world} grad_accum={grad_accum} "
              f"steps={max_steps} tokens_on_disk={train_data.total / 1e9:.2f}B", flush=True)

    t_start = t_log = time.time()
    tokens_since_log = 0
    for step in range(start_step, max_steps):
        lr = lr_at(step, max_steps, args.lr, args.warmup_steps, args.decay_fraction)
        batches = []
        for m in range(grad_accum):
            x, y = train_data.sample(batch_rng(args.seed, step, m, rank), args.micro_batch, args.seq_len)
            batches.append((x.to(device, non_blocking=True), y.to(device, non_blocking=True)))
        logs = train_step(train_model, opt, batches, autocast_ctx, scaler, args.grad_clip, lr, ddp)
        tokens_since_log += args.global_batch_tokens
        if not math.isfinite(logs["loss"]):
            raise SystemExit(f"non-finite loss at step {step}; latest.pt still holds the last good state")
        last = step == max_steps - 1
        if step % args.log_every == 0 or last:
            mx, mn, dead = expert_stats(model, ddp)
            if master:
                tps = tokens_since_log / max(time.time() - t_log, 1e-9)
                tflops = 6 * active * tps / world / 1e12
                g1 = "ok" if (mx <= 2.0 and mn >= 0.25) else "WATCH"
                print(f"step {step:6d}/{max_steps} loss {logs['loss']:.4f} ce {logs['ce']:.4f} "
                      f"aux {logs['aux']:.3f} z {logs['z']:.2f} gnorm {logs['grad_norm']:.2f} lr {lr:.2e} "
                      f"| experts max/mean {mx:.2f} min/mean {mn:.2f} dead {dead} [{g1}] "
                      f"| {tps:,.0f} tok/s ~{tflops:.1f} TFLOP/s/GPU", flush=True)
            t_log, tokens_since_log = time.time(), 0
        if master and ((step > 0 and step % args.eval_every == 0) or last):
            print(f"step {step:6d} val_ce {evaluate(model, val_data, args, device, autocast_ctx):.4f}", flush=True)
        stop = should_stop(args, t_start, device, ddp)
        if (step > 0 and step % args.save_every == 0) or last or stop:
            if master:
                save_checkpoint(args, step, model, opt, scaler)
                print(f"saved checkpoint at step {step}", flush=True)
            if ddp:
                dist.barrier()
        if stop:
            if master:
                print("stop requested; exiting cleanly")
            break
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
