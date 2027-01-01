import argparse
import json
import random

from .loop_detector import LoopDetector
from .verifiers import verify


def evaluate(tok, m, tasks, think, max_new_tokens=1900, temperature=0.0, batch_size=64, detector=None):
    # accuracy, loops and truncation on a hugging face export, generated in batches
    from .hf_gen import generate
    det, rows = detector or LoopDetector(), []
    outs = generate(tok, m, [t["prompt"] for t in tasks], 1, think, max_new_tokens, temperature, 1.0, 0, batch_size)
    for t, ((text, n, stopped),) in zip(tasks, outs):
        rows.append({"correct": verify(t, text)["correct"], "loop": det.check(text)["loop"], "tokens": n, "stopped": stopped})
    k = max(len(rows), 1)
    return {"n": len(rows), "acc": sum(r["correct"] for r in rows) / k, "loop_rate": sum(r["loop"] for r in rows) / k,
            "truncated": sum(not r["stopped"] for r in rows) / k, "tokens": sum(r["tokens"] for r in rows) / k}


def report(res):
    return "\n".join(f"{m:8s} acc {r['acc']:.3f}  loop {r['loop_rate']:.3f}  truncated {r['truncated']:.3f}  "
                     f"tokens {r['tokens']:.0f}  n {r['n']}" for m, r in res.items())


def load_eval_tasks(spec, limit=0, seed=0):
    if spec == "gsm8k":
        from .rl_data import gsm8k_tasks
        return gsm8k_tasks("test", limit or 200)
    tasks = [json.loads(l) for l in open(spec) if l.strip()]
    return random.Random(seed).sample(tasks, limit) if limit and len(tasks) > limit else tasks


def main():
    ap = argparse.ArgumentParser(description="thinking on vs off on a hugging face export: accuracy, loops, truncation")
    ap.add_argument("--ckpt", required=True, help="a hugging face export folder (export_hf output)")
    ap.add_argument("--tasks", default="gsm8k", help="gsm8k or a tasks jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=1900)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--mode", default="both", choices=["both", "think", "nothink"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from .hf_gen import load_hf
    from .rollout import pick_device
    tok, m = load_hf(a.ckpt, pick_device(a.device))
    tasks = load_eval_tasks(a.tasks, a.limit)
    modes = ("think", "nothink") if a.mode == "both" else (a.mode,)
    res = {md: evaluate(tok, m, tasks, md == "think", a.max_new_tokens, a.temperature, a.batch_size) for md in modes}
    print(report(res))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"ckpt": a.ckpt, "tasks": a.tasks, **res}, f, indent=2)


if __name__ == "__main__":
    main()
