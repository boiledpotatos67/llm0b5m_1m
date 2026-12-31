import argparse
import json
import os
import random
import re
import time
from collections import Counter

from .loop_detector import LoopDetector
from .rl_data import gsm8k_tasks, jsonl_tasks, math_suffix
from .sft import split_think
from .verifiers import verify


def gsm8k_rows(rows):
    # human step-by-step solutions as thinking traces; calculator annotations removed
    for r in rows:
        steps, ans = r["answer"].split("####")
        ans = ans.strip().replace(",", "")
        yield {"prompt": r["question"] + math_suffix, "thinking": re.sub(r"<<[^>]*>>", "", steps).strip(),
               "answer": f"The answer is \\boxed{{{ans}}}.", "gold": ans}


def nothink_rows(rows):
    # the same problems with thinking off: the plain question and the teacher's final answer section
    for r in rows:
        yield {"prompt": r["prompt"].replace(math_suffix, "").strip(), "answer": r["answer"],
               "source": "teacher_nothink"}


def unused_tasks(tasks, traces):
    # tasks with no teacher trace, so rl practises problems the model was not taught
    seen = {r["prompt"] for r in traces}
    return [t for t in tasks if t["prompt"] not in seen]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            n += 1
    return n


def mix(paths, out, seed=0):
    lines = [l for p in paths for l in open(p) if l.strip()]
    random.Random(seed).shuffle(lines)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        f.writelines(l if l.endswith("\n") else l + "\n" for l in lines)
    return len(lines)


def judge(t, outs, keep, max_think_words, det, stats, rows):
    # rejection sampling for one task: finished, correct, loop-free and within budget, up to keep traces
    kept = 0
    for o in outs:
        if kept >= keep:
            break
        text, stopped = (o, True) if isinstance(o, str) else o
        thinking, answer = split_think(text)
        if not stopped:
            stats["truncated"] += 1
        elif not thinking or not answer:
            stats["no_think_or_answer"] += 1
        elif det.check(text)["loop"]:
            stats["loop"] += 1
        elif max_think_words and len(thinking.split()) > max_think_words:
            stats["too_long"] += 1
        elif not verify(t, text)["correct"]:
            stats["wrong"] += 1
        else:
            stats["kept"] += 1
            kept += 1
            rows.append({"prompt": t["prompt"], "thinking": thinking, "answer": answer, "source": "teacher"})


def teacher_traces(tasks, generate, n=4, keep=1, max_think_words=None, detector=None, batch=1, log=None, stop=None):
    # off-policy distillation data; batch > 1 means generate takes a list of prompts; stop is checked between batches
    det, stats, rows = detector or LoopDetector(), Counter(), []
    if batch <= 1:
        for t in tasks:
            judge(t, generate(t["prompt"], n), keep, max_think_words, det, stats, rows)
            stats["tasks"] += 1
        return rows, stats
    for s in range(0, len(tasks), batch):
        if stop and stop():
            break
        chunk = tasks[s:s + batch]
        for t, outs in zip(chunk, generate([t["prompt"] for t in chunk], n)):
            judge(t, outs, keep, max_think_words, det, stats, rows)
        stats["tasks"] += len(chunk)
        if log:
            log(stats["tasks"], len(tasks), stats)
    return rows, stats


def hf_generator(name, device, max_new_tokens=1024, temperature=0.6, top_p=0.95, top_k=20, batch_size=64):
    # batched teacher sampling with thinking on; returns (text, finished) pairs
    from .hf_gen import generate, load_hf
    tok, m = load_hf(name, device)

    def gen(prompts, n):
        outs = generate(tok, m, prompts, n, True, max_new_tokens, temperature, top_p, top_k, batch_size)
        return [[(text, stopped) for text, _, stopped in o] for o in outs]
    return gen


def main():
    ap = argparse.ArgumentParser(description="reasoning trace data: gsm8k traces, teacher traces, mixing")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gsm8k")
    g.add_argument("--out", required=True)
    g.add_argument("--split", default="train")
    t = sub.add_parser("teacher")
    t.add_argument("--teacher", default="Qwen/Qwen3-1.7B")
    t.add_argument("--tasks", default="gsm8k", help="gsm8k or a tasks jsonl")
    t.add_argument("--limit", type=int, default=300)
    t.add_argument("--n", type=int, default=4)
    t.add_argument("--keep", type=int, default=1)
    t.add_argument("--max_new_tokens", type=int, default=1024)
    t.add_argument("--max_think_words", type=int, default=600, help="0 turns the word limit off")
    t.add_argument("--temperature", type=float, default=0.6)
    t.add_argument("--top_p", type=float, default=0.95)
    t.add_argument("--top_k", type=int, default=20)
    t.add_argument("--batch_prompts", type=int, default=16)
    t.add_argument("--shard", type=int, default=0)
    t.add_argument("--num_shards", type=int, default=1)
    t.add_argument("--max_hours", type=float, default=0.0, help="stop starting new batches after this long")
    t.add_argument("--device", default="auto")
    t.add_argument("--out", required=True)
    nt = sub.add_parser("nothink")
    nt.add_argument("--inputs", nargs="+", required=True)
    nt.add_argument("--out", required=True)
    un = sub.add_parser("unused")
    un.add_argument("--traces", nargs="+", required=True)
    un.add_argument("--limit", type=int, default=8000)
    un.add_argument("--out", required=True)
    m = sub.add_parser("mix")
    m.add_argument("--inputs", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "gsm8k":
        from datasets import load_dataset
        print("wrote", write_jsonl(a.out, gsm8k_rows(load_dataset("openai/gsm8k", "main", split=a.split))), "rows to", a.out)
    elif a.cmd == "nothink":
        rows = [json.loads(l) for p in a.inputs for l in open(p) if l.strip()]
        print("wrote", write_jsonl(a.out, nothink_rows(rows)), "rows to", a.out)
    elif a.cmd == "unused":
        traces = [json.loads(l) for p in a.traces for l in open(p) if l.strip()]
        print("wrote", write_jsonl(a.out, unused_tasks(gsm8k_tasks("train", a.limit), traces)), "rl tasks to", a.out)
    elif a.cmd == "mix":
        print("wrote", mix(a.inputs, a.out, a.seed), "rows to", a.out)
    else:
        from .rollout import pick_device
        tasks = gsm8k_tasks("train", a.limit) if a.tasks == "gsm8k" else jsonl_tasks(a.tasks)[:a.limit]
        tasks = list(tasks)[a.shard::a.num_shards]
        gen = hf_generator(a.teacher, pick_device(a.device), a.max_new_tokens, a.temperature, a.top_p, a.top_k,
                           a.batch_prompts * a.n)
        t0 = time.time()
        log = lambda done, total, st: print(f"{done}/{total} tasks  kept {st['kept']}  {time.time() - t0:.0f}s", flush=True)
        stop = (lambda: time.time() - t0 > a.max_hours * 3600) if a.max_hours else None
        rows, stats = teacher_traces(tasks, gen, a.n, a.keep, a.max_think_words, batch=a.batch_prompts, log=log,
                                     stop=stop)
        write_jsonl(a.out, rows)
        print("teacher traces:", dict(stats), "->", a.out)


if __name__ == "__main__":
    main()
