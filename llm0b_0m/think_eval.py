import argparse
import json
import random
from collections import defaultdict

from .loop_detector import LoopDetector
from .rollout import chat_ids, decode, sample, stop_ids_of
from .verifiers import verify


def summarize(rows):
    n = max(len(rows), 1)
    by = defaultdict(list)
    for r in rows:
        if r["steps"] is not None:
            by[r["steps"]].append(r["correct"])
    return {"n": len(rows), "acc": sum(r["correct"] for r in rows) / n, "loop_rate": sum(r["loop"] for r in rows) / n,
            "truncated": sum(not r["stopped"] for r in rows) / n, "tokens": sum(r["tokens"] for r in rows) / n,
            "by_steps": {str(k): sum(v) / len(v) for k, v in sorted(by.items())}}


def evaluate(model, tok, tasks, think, max_new_tokens=512, device="cpu", amp=None, temperature=0.0, detector=None):
    det, rows = detector or LoopDetector(), []
    for t in tasks:
        p = chat_ids(tok, [{"role": "user", "content": t["prompt"]}], think=think)
        out, done = sample(model, p, 1, max_new_tokens, temperature, 1.0, stop_ids_of(tok), device, amp)
        text = decode(tok, out[0])
        rows.append({"steps": t.get("steps"), "correct": verify(t, text)["correct"], "loop": det.check(text)["loop"],
                     "tokens": len(out[0]), "stopped": done[0]})
    return summarize(rows)


def evaluate_hf(tok, m, tasks, think, max_new_tokens=512, temperature=0.0, batch_size=64, detector=None):
    # same metrics as evaluate, generated in batches from a hugging face export
    from .hf_gen import generate
    det, rows = detector or LoopDetector(), []
    outs = generate(tok, m, [t["prompt"] for t in tasks], 1, think, max_new_tokens, temperature, 1.0, 0, batch_size)
    for t, ((text, n, stopped),) in zip(tasks, outs):
        rows.append({"steps": t.get("steps"), "correct": verify(t, text)["correct"], "loop": det.check(text)["loop"],
                     "tokens": n, "stopped": stopped})
    return summarize(rows)


def compare(model, tok, tasks, modes=("think", "nothink"), **kw):
    return {m: evaluate(model, tok, tasks, m == "think", **kw) for m in modes}


def report(res):
    lines = [f"{m:8s} acc {r['acc']:.3f}  loop {r['loop_rate']:.3f}  truncated {r['truncated']:.3f}  "
             f"tokens {r['tokens']:.0f}  n {r['n']}" for m, r in res.items()]
    keys = sorted({k for r in res.values() for k in r["by_steps"]}, key=int)
    if keys:
        lines.append("steps " + "".join(f"{m:>10s}" for m in res) + ("     delta" if len(res) == 2 else ""))
        for k in keys:
            vals = [res[m]["by_steps"].get(k) for m in res]
            row = f"{k:>5s} " + "".join(f"{v:10.3f}" if v is not None else "         -" for v in vals)
            if len(res) == 2 and None not in vals:
                row += f"{vals[0] - vals[1]:+10.3f}"
            lines.append(row)
    return "\n".join(lines)


def load_eval_tasks(spec, limit=0, seed=0):
    if spec == "gsm8k":
        from .rl_data import gsm8k_tasks
        return gsm8k_tasks("test", limit or 200)
    tasks = [json.loads(l) for l in open(spec) if l.strip()]
    return random.Random(seed).sample(tasks, limit) if limit and len(tasks) > limit else tasks


def main():
    ap = argparse.ArgumentParser(description="thinking on vs off: accuracy overall and by number of steps")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", default="gsm8k", help="gsm8k or a tasks jsonl (e.g. data/tiny_thinker/eval.jsonl)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--mode", default="both", choices=["both", "think", "nothink"])
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--hf", action="store_true", help="--ckpt is a hugging face export; generate in batches")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from .rollout import pick_device
    dev = pick_device(a.device)
    modes = ("think", "nothink") if a.mode == "both" else (a.mode,)
    tasks = load_eval_tasks(a.tasks, a.limit)
    if a.hf:
        from .hf_gen import load_hf
        tok, m = load_hf(a.ckpt, dev)
        res = {md: evaluate_hf(tok, m, tasks, md == "think", a.max_new_tokens, a.temperature, a.batch_size) for md in modes}
    else:
        from .post_io import load_policy, read_extra
        from .rollout import load_tokenizer, make_amp
        model, _ = load_policy(a.ckpt, dev)
        tok = load_tokenizer(a.tokenizer or read_extra(a.ckpt).get("tokenizer", "Qwen/Qwen3-0.6B-Base"))
        amp, _ = make_amp(dev)
        res = compare(model, tok, tasks, modes, max_new_tokens=a.max_new_tokens, device=dev, amp=amp,
                      temperature=a.temperature)
    print(report(res))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"ckpt": a.ckpt, "tasks": a.tasks, **res}, f, indent=2)


if __name__ == "__main__":
    main()
