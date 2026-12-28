import argparse
import json
import os
import shutil
import time

import torch

from . import ckpt


def pin(run_dir, step=None, label="pin"):
    # doc 17: gate checkpoints and release candidates are copied out of reach of --keep_checkpoints
    run_dir = os.path.abspath(run_dir)
    if step is None:
        src = ckpt.resolve(run_dir)
        if src == run_dir:
            raise SystemExit(f"no checkpoint in {run_dir}")
        if os.path.isdir(src):
            step = int(os.path.basename(src).split("_")[-1])
        else:
            step = int(torch.load(src, map_location="cpu", weights_only=False, mmap=True)["step"])
            exact = os.path.join(run_dir, f"step_{step:07d}.pt")
            src = exact if os.path.exists(exact) else src
    else:
        cands = [os.path.join(run_dir, f"step_{step:07d}.pt"), os.path.join(run_dir, f"dcp_{step:07d}")]
        src = next((c for c in cands if os.path.exists(c)), None)
        if src is None:
            raise SystemExit(f"no checkpoint for step {step} in {run_dir}")
    kind = "dcp" if os.path.isdir(src) else "step"
    out = os.path.join(run_dir, "pinned")
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, f"{label}_{kind}_{step:07d}" + ("" if kind == "dcp" else ".pt"))
    if kind == "dcp":
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copyfile(src, dst)
    with open(os.path.join(out, "pins.jsonl"), "a") as f:
        f.write(json.dumps({"label": label, "step": step, "source": src, "pinned": dst,
                            "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    return dst


def main():
    ap = argparse.ArgumentParser(description="keep a checkpoint forever (gate checkpoints, release candidates)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=None, help="default: the latest checkpoint")
    ap.add_argument("--label", default="pin", help="e.g. G1, G5_1T, rc1")
    a = ap.parse_args()
    print(f"pinned {pin(a.run, a.step, a.label)}")


if __name__ == "__main__":
    main()
