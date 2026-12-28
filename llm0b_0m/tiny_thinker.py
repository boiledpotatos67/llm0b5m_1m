import argparse
import json
import os
import random

from .rl_data import math_suffix

names = ["Ali", "Sara", "Tom", "Mia", "Ravi", "Lena", "Omar", "Zoe", "Ken", "Ana", "Ivan", "Priya",
         "Leo", "Nina", "Sam", "Asha", "Ben", "Kira", "Dev", "Ella"]
items = ["apples", "books", "coins", "marbles", "stickers", "pencils", "cards", "shells"]


def parse_range(s):
    a, _, b = str(s).partition("-")
    return int(a), int(b or a)


def pick_op(rng, v):
    ops = ["add"] + (["sub"] if v > 2 else []) + (["mul"] if v * 2 <= 999 else []) + (["half"] if v % 2 == 0 and v >= 4 else [])
    op = rng.choice(ops)
    if op == "add":
        k = rng.randint(1, 20)
        return op, k, v + k
    if op == "sub":
        k = rng.randint(1, v - 1)
        return op, k, v - k
    if op == "mul":
        k = rng.randint(2, min(4, 999 // v))
        return op, k, v * k
    return op, 2, v // 2


def fact_text(op, k, cur, prev, item):
    if op == "add":
        return f"{cur} has {k} more {item} than {prev}."
    if op == "sub":
        return f"{cur} has {k} fewer {item} than {prev}."
    if op == "mul":
        times = "twice" if k == 2 else f"{k} times"
        return f"{cur} has {times} as many {item} as {prev}."
    return f"{cur} has half as many {item} as {prev}."


def line_text(op, k, v, res, cur, item):
    sym = {"add": "+", "sub": "-", "mul": "*", "half": "/"}[op]
    return f"{cur} has {v} {sym} {k} = {res} {item}."


def make_problem(rng, steps, distractors=0, shuffle=True):
    # a chain of `steps` dependent quantities plus irrelevant facts; the solution follows the dependency order
    item = rng.choice(items)
    people = rng.sample(names, steps + 1 + distractors)
    chain, extra = people[:steps + 1], people[steps + 1:]
    v = rng.randint(2, 20)
    facts = [f"{chain[0]} has {v} {item}."]
    lines = [f"{chain[0]} has {v} {item} (given)."]
    for prev, cur in zip(chain, chain[1:]):
        op, k, res = pick_op(rng, v)
        facts.append(fact_text(op, k, cur, prev, item))
        lines.append(line_text(op, k, v, res, cur, item))
        v = res
    for d in extra:
        if rng.random() < 0.5:
            facts.append(f"{d} has {rng.randint(2, 30)} {item}.")
        else:
            facts.append(f"{d} has {rng.randint(1, 20)} more {item} than {rng.choice(chain)}.")
    if shuffle:
        rng.shuffle(facts)
    last = chain[-1]
    return {"prompt": " ".join(facts) + f" How many {item} does {last} have?" + math_suffix,
            "thinking": "\n".join(lines) + f"\nSo {last} has {v} {item}.",
            "answer": str(v), "final": f"{last} has {v} {item}. The answer is \\boxed{{{v}}}.", "steps": steps}


def problems(n, steps, distractors, seed, shuffle=True, prefix="tiny"):
    rng = random.Random(seed)
    for i in range(n):
        p = make_problem(rng, rng.randint(*steps), rng.randint(*distractors), shuffle)
        p["id"] = f"{prefix}_{seed}_{i}"
        yield p


def write_jsonl(path, rows):
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            n += 1
    return n


def task_of(p):
    return {"id": p["id"], "kind": "math", "prompt": p["prompt"], "answer": p["answer"], "steps": p["steps"]}


def write_data(out, n_think=100000, n_nothink=40000, n_rl=5000, train_steps=(1, 4), n_eval=50, eval_steps=(1, 8),
               distractors=(0, 2), seed=0):
    # sft (think + nothink), rl tasks and an eval set whose prompts never appear in training
    os.makedirs(out, exist_ok=True)
    seen = set()

    def think_rows():
        for p in problems(n_think, train_steps, distractors, seed):
            seen.add(p["prompt"])
            yield {"prompt": p["prompt"], "thinking": p["thinking"], "answer": p["final"], "steps": p["steps"]}

    def nothink_rows():
        for p in problems(n_nothink, train_steps, distractors, seed + 1):
            seen.add(p["prompt"])
            yield {"prompt": p["prompt"], "answer": p["final"], "steps": p["steps"]}

    counts = {"sft_think": write_jsonl(os.path.join(out, "sft_think.jsonl"), think_rows()),
              "sft_nothink": write_jsonl(os.path.join(out, "sft_nothink.jsonl"), nothink_rows())}
    rl = [task_of(p) for p in problems(n_rl, train_steps, distractors, seed + 2) if p["prompt"] not in seen]
    seen.update(t["prompt"] for t in rl)
    counts["rl_tasks"] = write_jsonl(os.path.join(out, "rl_tasks.jsonl"), rl)
    evals = []
    for s in range(eval_steps[0], eval_steps[1] + 1):
        fresh = [task_of(p) for p in problems(n_eval * 2, (s, s), distractors, seed + 100 + s, prefix=f"eval{s}")
                 if p["prompt"] not in seen]
        evals += fresh[:n_eval]
    counts["eval"] = write_jsonl(os.path.join(out, "eval.jsonl"), evals)
    manifest = {"train_steps": list(train_steps), "eval_steps": list(eval_steps), "distractors": list(distractors),
                "seed": seed, "counts": counts}
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return counts


def main():
    ap = argparse.ArgumentParser(description="tiny thinker: synthetic multi-step arithmetic with exact solutions")
    ap.add_argument("--out", default="data/tiny_thinker")
    ap.add_argument("--n_think", type=int, default=100000)
    ap.add_argument("--n_nothink", type=int, default=40000)
    ap.add_argument("--n_rl", type=int, default=5000)
    ap.add_argument("--train_steps", default="1-4")
    ap.add_argument("--n_eval", type=int, default=50)
    ap.add_argument("--eval_steps", default="1-8")
    ap.add_argument("--distractors", default="0-2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", type=int, default=0, help="print N example problems and exit")
    a = ap.parse_args()
    if a.show:
        for p in problems(a.show, parse_range(a.train_steps), parse_range(a.distractors), a.seed):
            print(p["prompt"], "\n--- thinking ---\n" + p["thinking"], "\n--- answer ---\n" + p["final"], "\n")
        return
    counts = write_data(a.out, a.n_think, a.n_nothink, a.n_rl, parse_range(a.train_steps), a.n_eval,
                        parse_range(a.eval_steps), parse_range(a.distractors), a.seed)
    print("wrote", a.out, counts)


if __name__ == "__main__":
    main()
