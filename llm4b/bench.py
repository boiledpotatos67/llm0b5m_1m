import argparse
import time
from contextlib import nullcontext

import torch

from .config import get_config
from .model import MoETransformer, grouped_supported, moe_layers, set_expert_impl


def timed(fn, dev, iters):
    for _ in range(2):
        fn()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return (time.perf_counter() - t) / iters


def main():
    ap = argparse.ArgumentParser(description="measure expert kernels and full train steps on this machine")
    ap.add_argument("--preset", default="micro_0p1b")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--micro_batch", type=int, default=8)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    dtype = (torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16) if dev.type == "cuda" else torch.float32
    amp = torch.autocast(dev.type, dtype=dtype) if dev.type == "cuda" else nullcontext()
    impls = ["loop"] + (["grouped"] if grouped_supported(dev, dtype) else [])
    name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    print(f"device {name} | dtype {str(dtype).replace('torch.', '')} | expert paths {', '.join(impls)}")
    torch.manual_seed(0)
    cfg = get_config(a.preset)
    model = MoETransformer(cfg).to(dev)
    x = torch.randint(0, cfg.vocab_size, (a.micro_batch, a.seq_len), device=dev)
    tokens = a.micro_batch * a.seq_len
    for impl in impls:
        set_expert_impl(model, impl)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        def step():
            with amp:
                loss, _ = model(x, x)
            loss.backward()
            model.zero_grad(set_to_none=True)

        t = timed(step, dev, a.iters)
        mem = f" | mem {torch.cuda.max_memory_allocated(dev) / 1e9:.1f}GB" if dev.type == "cuda" else ""
        print(f"train step [{impl}]: {tokens / t:,.0f} tok/s fwd+bwd | {t * 1000:.1f} ms{mem}")
    layers = moe_layers(model)
    if not layers:
        return
    moe = layers[0]
    h = torch.randn(tokens, cfg.d_model, device=dev, requires_grad=True)
    for impl in impls:
        moe.impl = impl

        def run():
            with amp:
                out, _, _, _ = moe(h)
            out.float().sum().backward()

        t = timed(run, dev, a.iters)
        print(f"one moe layer [{impl}]: {t * 1000:.2f} ms fwd+bwd for {tokens:,} tokens ({tokens / t:,.0f} tok/s)")


if __name__ == "__main__":
    main()
