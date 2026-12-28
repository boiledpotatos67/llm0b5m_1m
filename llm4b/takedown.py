import argparse
import glob
import json
import os
import re
import time

from .mix import load_spec


def runs_using(data_dir, runs_root):
    data_dir = os.path.abspath(data_dir)
    root, source = os.path.dirname(data_dir), os.path.basename(data_dir)
    hits = []
    for log in sorted(glob.glob(os.path.join(runs_root, "*", "train_log.txt"))):
        with open(log, errors="ignore") as f:
            text = f.read()
        used = any(os.path.abspath(p) == data_dir for p in re.findall(r"\bdata=(\S+)", text) if p != "-")
        for m in set(re.findall(r"\bmix=(\S+)", text)):
            try:
                spec = load_spec(m)
            except Exception:
                continue
            if os.path.abspath(spec.get("data_root", "")) == root and any(
                    float(s["weights"].get(source, 0)) > 0 for s in spec.get("stages", [])):
                used = True
        if used:
            hits.append(os.path.dirname(log))
    return hits


def takedown(data_dir, runs_root, reason, dry_run=False):
    # doc 14: remove a source and record which runs and checkpoints were trained on it
    data_dir = os.path.abspath(data_dir)
    affected = runs_using(data_dir, runs_root) if runs_root else []
    checkpoints = {r: sorted(os.path.basename(p) for p in glob.glob(os.path.join(r, "step_*.pt")) +
                             glob.glob(os.path.join(r, "dcp_*")) + glob.glob(os.path.join(r, "latest.pt")))
                   for r in affected}
    shards = sorted(glob.glob(os.path.join(data_dir, "*.bin")))
    record = {"data_dir": data_dir, "reason": reason, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
              "shards": len(shards), "affected_runs": affected, "checkpoints": checkpoints, "dry_run": dry_run}
    if dry_run:
        return record
    for f in shards:
        os.remove(f)
    parent = os.path.dirname(data_dir)
    manifest = os.path.join(parent, "manifest.json")
    if os.path.exists(manifest):
        with open(manifest) as f:
            m = json.load(f)
        src = os.path.basename(data_dir)
        if src in m:
            m[src]["removed"] = {"reason": reason, "date": record["date"]}
            with open(manifest, "w") as f:
                json.dump(m, f, indent=2)
    with open(os.path.join(parent, "takedowns.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")
    return record


def main():
    ap = argparse.ArgumentParser(description="remove a data source and list the runs trained on it")
    ap.add_argument("--data_dir", required=True, help="the token folder to remove, e.g. /content/data_mix/code")
    ap.add_argument("--runs", default=None, help="folder holding run folders, to find affected checkpoints")
    ap.add_argument("--reason", required=True)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    rec = takedown(a.data_dir, a.runs, a.reason, a.dry_run)
    print(json.dumps(rec, indent=2))
    if rec["affected_runs"]:
        print("these runs saw the data: roll them back to a checkpoint from before the source was added, or retrain without it")


if __name__ == "__main__":
    main()
