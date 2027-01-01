import argparse
import json

import torch

from .rollout import autocast


def moe_blocks(model):
    return [(i, layer.mlp) for i, layer in enumerate(model.layers) if layer.is_moe]


def verdict(r):
    if r["max_over_mean"] <= 2.0 and r["min_over_mean"] >= 0.25:
        return "ok"
    return "unhealthy" if r["max_over_mean"] > 3.0 or r["min_over_mean"] < 0.1 else "watch"


@torch.no_grad()
def layer_stats(model, x, batch=8, amp=None):
    # per-layer expert load on token ids x [n, seq]; train mode only so the router counts are tracked
    was = model.training
    model.train()
    blocks = moe_blocks(model)
    for _, m in blocks:
        m.count_accum.zero_()
    for i in range(0, x.size(0), batch):
        with autocast(x.device, amp):
            model(x[i:i + batch], x[i:i + batch])
    out = []
    for idx, m in blocks:
        c = m.count_accum.float()
        mu = c.mean().clamp(min=1e-9)
        r = {"layer": idx, "max_over_mean": (c.max() / mu).item(), "min_over_mean": (c.min() / mu).item(),
             "dead": int((c == 0).sum())}
        r["verdict"] = verdict(r)
        out.append(r)
        m.count_accum.zero_()
    model.train(was)
    return out


def main():
    ap = argparse.ArgumentParser(description="per-layer MoE routing health of a checkpoint (runs in its own process)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", required=True, help="a prepared token folder, e.g. /tmp/data_mix/web; its val shards are read")
    ap.add_argument("--tokens", type=int, default=65536)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    from .data import TokenShards, batch_rng
    from .post_io import load_policy
    from .rollout import make_amp, pick_device
    dev = pick_device(a.device)
    model, _ = load_policy(a.ckpt, dev)
    amp, _ = make_amp(dev)
    x, _ = TokenShards(a.data_dir, "val").sample(batch_rng(0, 0, 0, 0), max(1, a.tokens // a.seq_len), a.seq_len)
    rows = layer_stats(model, x.to(dev), amp=amp)
    if a.json:
        print(json.dumps(rows))
        return
    for r in rows:
        print(f"layer {r['layer']}: max/mean {r['max_over_mean']:.2f} min/mean {r['min_over_mean']:.2f} "
              f"dead {r['dead']} [{r['verdict']}]")


if __name__ == "__main__":
    main()
