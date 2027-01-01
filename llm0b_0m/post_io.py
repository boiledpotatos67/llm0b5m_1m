import dataclasses
import json
import os
import shutil
import time

import torch

from .ckpt import load_model, resolve


def save_model(out_dir, model, cfg, name="latest.pt", step=0, extra=None, opt=None, scaler=None):
    # same layout as ckpt.save_pt; optimizer state is kept only while a run can still be resumed
    os.makedirs(out_dir, exist_ok=True)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    blob = {"model": sd, "optimizer": opt.state_dict() if opt is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None, "step": step,
            "config": dataclasses.asdict(cfg), "args": {}, "extra": extra or {}}
    path = os.path.join(out_dir, name)
    torch.save(blob, path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


def load_policy(path, device="cpu"):
    model = load_model(path, device)
    return model, model.cfg


def read_extra(path):
    p = resolve(path)
    if os.path.isdir(p):
        return {}
    return torch.load(p, map_location="cpu", weights_only=False, mmap=True).get("extra", {}) or {}


def copy_ckpt(src, dst):
    shutil.copyfile(src, dst + ".tmp")
    os.replace(dst + ".tmp", dst)


def log_incident(out_dir, kind, **info):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "incidents.jsonl"), "a") as f:
        f.write(json.dumps({"kind": kind, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **info}) + "\n")
    print(f"incident: {kind} {info}", flush=True)
