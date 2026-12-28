import json
import random
from collections import defaultdict

from . import secure_tasks

topics = ["rainy days", "learning to code", "a mountain trip", "coffee", "the ocean", "public libraries",
          "electric cars", "gardening", "chess", "the night sky", "bicycles", "old maps"]
keywords = ["bright", "quiet", "simple", "river", "future", "careful", "garden", "signal"]
math_suffix = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def instruction_tasks(n, seed=0):
    rng, out = random.Random(seed), []
    for i in range(n):
        k, kw = rng.choice([30, 50, 80]), rng.choice(keywords)
        cons = [{"type": "max_words", "value": k}, {"type": "include", "value": [kw]}]
        text = [f"Use at most {k} words.", f'Include the word "{kw}".']
        extra = rng.choice(["no_commas", "lowercase", "bullets", "end_with"])
        if extra == "bullets":
            b = rng.choice([2, 3])
            cons.append({"type": "bullets", "value": b})
            text.append(f'Format the answer as exactly {b} bullet points that start with "- ".')
        elif extra == "end_with":
            cons.append({"type": "end_with", "value": "Is there anything else?"})
            text.append('End your response with the exact phrase "Is there anything else?"')
        else:
            cons.append({"type": extra})
            text.append("Do not use any commas." if extra == "no_commas" else "Write everything in lowercase letters.")
        out.append({"id": f"inst_{seed}_{i}", "kind": "instructions", "constraints": cons,
                    "prompt": f"Write a short note about {rng.choice(topics)}. " + " ".join(text)})
    return out


def gsm8k_tasks(split="train", limit=1000):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split)
    return [{"id": f"gsm8k_{split}_{i}", "kind": "math", "prompt": r["question"] + math_suffix,
             "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
            for i, r in zip(range(limit), ds)]


def mbpp_tasks(split="train", limit=1000):
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/mbpp", "full", split=split)
    out = []
    for i, r in zip(range(limit), ds):
        tests = list(r["test_list"]) + list(r.get("challenge_test_list") or [])
        out.append({"id": f"mbpp_{split}_{r['task_id']}", "kind": "code", "setup": r.get("test_setup_code") or "",
                    "tests": tests, "reference": r["code"],
                    "prompt": f"{r['text']}\nYour code should pass this test:\n{tests[0]}\n\n"
                              "Return the function in one ```python code block."})
    return out


def jsonl_tasks(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def load_domain(kind, src, limit, seed=0):
    if str(src).endswith(".jsonl"):
        return jsonl_tasks(src)[:limit]
    if kind == "math" and src == "gsm8k":
        return gsm8k_tasks("train", limit)
    if kind == "code" and src == "mbpp":
        return mbpp_tasks("train", limit)
    if kind == "secure_code" and src == "builtin":
        return secure_tasks.tasks()[:limit]
    if kind == "instructions" and src == "builtin":
        return instruction_tasks(limit, seed)
    raise SystemExit(f"unknown task source {src} for {kind}")


def load_tasks(sources, limit=500, dev_fraction=0.1, seed=0):
    # sources: {kind: source}; returns (train, dev) with a held-out dev slice per domain
    rng, train, dev = random.Random(seed), [], []
    for kind, src in sources.items():
        if src in (None, False, "none", "off"):
            continue
        ts = load_domain(kind, src, limit, seed)
        rng.shuffle(ts)
        k = max(1, int(len(ts) * dev_fraction)) if len(ts) > 1 else 0
        dev += ts[:k]
        train += ts[k:]
    return train, dev


class TaskSampler:
    def __init__(self, tasks, weights=None, seed=0):
        self.by = defaultdict(list)
        for t in tasks:
            self.by[t["kind"]].append(t)
        self.kinds = sorted(self.by)
        self.w = [float((weights or {}).get(k, 1.0)) for k in self.kinds]
        self.rng = random.Random(seed)

    def __call__(self):
        k = self.rng.choices(self.kinds, self.w)[0]
        return self.rng.choice(self.by[k])
