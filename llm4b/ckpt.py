import dataclasses
import glob
import os
import shutil

import torch
import torch.distributed as dist

from . import parallel as par
from .config import ModelConfig
from .model import MoETransformer


def _opts(opt):
    return getattr(opt, "optimizers", opt)


def save_pt(out_dir, step, model, opt, scaler, cfg, args, keep=3, extra=None):
    state = {"model": model.state_dict(), "optimizer": opt.state_dict(),
             "scaler": scaler.state_dict() if scaler else None,
             "step": step, "config": dataclasses.asdict(cfg), "args": args, "extra": extra or {}}
    path = os.path.join(out_dir, f"step_{step:07d}.pt")
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    latest = os.path.join(out_dir, "latest.pt")
    shutil.copyfile(path, latest + ".tmp")
    os.replace(latest + ".tmp", latest)
    for old in sorted(glob.glob(os.path.join(out_dir, "step_*.pt")))[:-keep]:
        os.remove(old)


def load_pt(path, model, opt=None, scaler=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    if opt is not None:
        opt.load_state_dict(ck["optimizer"])
    if scaler is not None and ck.get("scaler"):
        scaler.load_state_dict(ck["scaler"])
    return ck


def _expert_dtensor(t, d):
    try:
        from torch.distributed.tensor import DTensor, Replicate, Shard
    except ImportError:
        from torch.distributed._tensor import DTensor, Replicate, Shard
    return DTensor.from_local(t, d.ep_mesh, [Replicate(), Shard(0)], run_check=False)


def _sharded_state(model, opt, d):
    from torch.distributed.checkpoint.state_dict import get_state_dict
    msd, osd = get_state_dict(model, _opts(opt))
    wrapped = []
    # expert-parallel tensors are plain local slices; describe them as shards so dcp saves every rank's part
    if d.ep > 1:
        for k in par.expert_names(model):
            msd[k] = _expert_dtensor(msd[k], d)
            wrapped.append((msd, k))
            if k not in osd["state"]:
                continue
            # copy so the live optimizer state keeps plain tensors
            st = osd["state"][k] = dict(osd["state"][k])
            for s in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
                if s in st:
                    st[s] = _expert_dtensor(st[s], d)
                    wrapped.append((st, s))
    return msd, osd, wrapped


def save_dcp(out_dir, step, model, opt, cfg, args, d, keep=3, extra=None):
    import torch.distributed.checkpoint as dcp
    path = os.path.join(out_dir, f"dcp_{step:07d}")
    msd, osd, _ = _sharded_state(model, opt, d)
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=path)
    if d.main:
        torch.save({"step": step, "config": dataclasses.asdict(cfg), "args": args, "world": d.world, "ep": d.ep,
                    "extra": extra or {}}, os.path.join(path, "extra.pt"))
        tmp = os.path.join(out_dir, "latest_dcp.tmp")
        with open(tmp, "w") as f:
            f.write(os.path.basename(path))
        os.replace(tmp, os.path.join(out_dir, "latest_dcp"))
        for old in sorted(glob.glob(os.path.join(out_dir, "dcp_*")))[:-keep]:
            shutil.rmtree(old, ignore_errors=True)
    dist.barrier()


def load_dcp(path, model, opt, d):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import set_state_dict
    msd, osd, wrapped = _sharded_state(model, opt, d)
    dcp.load({"model": msd, "optim": osd}, checkpoint_id=path)
    for holder, key in wrapped:
        holder[key] = holder[key].to_local()
    set_state_dict(model, _opts(opt), model_state_dict=msd, optim_state_dict=osd)
    return torch.load(os.path.join(path, "extra.pt"), map_location="cpu", weights_only=False)


def resolve(path):
    if os.path.isdir(path):
        ptr = os.path.join(path, "latest_dcp")
        if os.path.exists(ptr):
            with open(ptr) as f:
                return os.path.join(path, f.read().strip())
        if os.path.exists(os.path.join(path, "latest.pt")):
            return os.path.join(path, "latest.pt")
    return path


def read_config(path):
    path = resolve(path)
    if os.path.isdir(path):
        return torch.load(os.path.join(path, "extra.pt"), map_location="cpu", weights_only=False)["config"]
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)["config"]


def load_model(path, device="cpu"):
    path = resolve(path)
    if os.path.isdir(path):
        import torch.distributed.checkpoint as dcp
        extra = torch.load(os.path.join(path, "extra.pt"), map_location="cpu", weights_only=False)
        model = MoETransformer(ModelConfig(**extra["config"]))
        sd = {"model": model.state_dict()}
        dcp.load(sd, checkpoint_id=path)
        model.load_state_dict(sd["model"])
    else:
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        model = MoETransformer(ModelConfig(**ck["config"]))
        model.load_state_dict(ck["model"])
    return model.to(device).eval()


def load_weights(model, full, d=None):
    # copy full (unsharded) weights into a model of any layout: single, ddp, fsdp shards or ep slices
    d = d or par.Dist()
    missing = [n for n, _ in model.named_parameters() if n not in full]
    if missing:
        raise SystemExit(f"--init_from checkpoint is missing {len(missing)} weights, e.g. {missing[:3]}")
    experts = set(par.expert_names(model)) if d.ep > 1 else set()
    with torch.no_grad():
        for k, t in list(model.named_parameters()) + list(model.named_buffers()):
            if k not in full:
                continue
            src = full[k]
            if k in experts:
                el = src.shape[0] // d.ep
                src = src[d.ep_rank * el:(d.ep_rank + 1) * el]
            if hasattr(t, "to_local"):
                parts = src.chunk(t.device_mesh.size(), dim=0)
                r = t.device_mesh.get_local_rank()
                src = parts[r] if r < len(parts) else src[:0]
                t = t.to_local()
            t.copy_(src.to(t.dtype))
