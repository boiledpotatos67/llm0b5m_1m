import argparse
import json
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist

from . import ckpt
from . import parallel as par
from .config import get_config
from .model import MoETransformer
from .train import build_optimizer, train_step

rows, seq_len, lr = 2, 32, 1e-3


def make_batch(step, cfg, world):
    data = torch.randint(0, cfg.vocab_size, (rows * world, seq_len + 1), generator=torch.Generator().manual_seed(1000 + step))
    return data[:, :-1], data[:, 1:]


def mine(t, d):
    return t[d.rank * rows:(d.rank + 1) * rows].to(d.device)


def build(cfg, d, seed=0):
    torch.manual_seed(seed)
    model = MoETransformer(cfg)
    if d.ep > 1:
        par.shard_experts(model, d)
    model.to(d.device)
    if d.mode == "fsdp":
        par.apply_fsdp(model, d)
    opt = build_optimizer(model, lr, 0.1, separate=par.expert_params(model) if d.ep > 1 else ())
    return model, opt


def run(model, opt, cfg, d, steps):
    for s in steps:
        x, y = make_batch(s, cfg, d.world)
        train_step(model, opt, [(mine(x, d), mine(y, d))], nullcontext(), None, 1.0, lr, d)


def reference(cfg, d, steps):
    torch.manual_seed(0)
    ref = MoETransformer(cfg).to(d.device)
    opt = build_optimizer(ref, lr, 0.1)
    for s in steps:
        x, y = make_batch(s, cfg, d.world)
        train_step(ref, opt, [(x.to(d.device), y.to(d.device))], nullcontext(), None, 1.0, lr)
    return {k: v.detach().cpu() for k, v in ref.state_dict().items()}


def max_diff(a, b):
    return max((a[k].float() - b[k].float()).abs().max().item() for k in b)


def case_ep(cfg, d):
    torch.manual_seed(0)
    full = MoETransformer(cfg).to(d.device)
    model, _ = build(cfg, d)
    x, y = make_batch(0, cfg, d.world)
    full(x.to(d.device), y.to(d.device))[0].backward()
    model(mine(x, d), mine(y, d))[0].backward()
    experts = set(par.expert_names(model))
    for n, p in model.named_parameters():
        if n not in experts:
            dist.all_reduce(p.grad)
            p.grad.div_(d.world)
    par.finish_expert_grads(model, d)
    ref = dict(full.named_parameters())
    diff = 0.0
    for n, p in model.named_parameters():
        g = p.grad
        if n in experts:
            parts = [torch.empty_like(g) for _ in range(d.ep)]
            dist.all_gather(parts, g.contiguous(), group=d.ep_group)
            g = torch.cat(parts)
        diff = max(diff, (g - ref[n].grad).abs().max().item())
    return {"max_diff": diff, "ok": diff < 1e-5}


def case_train(cfg, d):
    ref = reference(cfg, d, range(3))
    model, opt = build(cfg, d)
    run(model, opt, cfg, d, range(3))
    diff = max_diff(par.full_state(model, d), ref)
    return {"max_diff": diff, "ok": diff < 1e-4}


def case_dcp(cfg, d, out):
    model, opt = build(cfg, d)
    run(model, opt, cfg, d, range(2))
    ckpt.save_dcp(out, 1, model, opt, cfg, {}, d)
    s2 = par.full_state(model, d)
    run(model, opt, cfg, d, range(2, 4))
    s4 = par.full_state(model, d)
    model2, opt2 = build(cfg, d, seed=1)
    extra = ckpt.load_dcp(os.path.join(out, "dcp_0000001"), model2, opt2, d)
    run(model2, opt2, cfg, d, range(2, 4))
    diff = max_diff(par.full_state(model2, d), s4)
    if d.main:
        torch.save(s2, os.path.join(out, "s2.pt"))
    return {"max_diff": diff, "ok": diff < 1e-5 and extra["step"] == 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=["ep", "fsdp", "fsdp_ep", "dcp"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    d = par.setup("none" if a.case == "ep" else "fsdp", 1 if a.case == "fsdp" else world, a.device)
    os.makedirs(a.out, exist_ok=True)
    # aux loss is a batch-level statistic, so it is switched off to make sharded and single runs comparable
    cfg = get_config("tiny_test", aux_loss_coef=0.0)
    if a.case == "ep":
        res = case_ep(cfg, d)
    elif a.case == "dcp":
        res = case_dcp(cfg, d, a.out)
    else:
        res = case_train(cfg, d)
    res.update(case=a.case, world=d.world, device=str(d.device))
    if d.main:
        with open(os.path.join(a.out, f"{a.case}.json"), "w") as f:
            json.dump(res, f)
        print(json.dumps(res))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
