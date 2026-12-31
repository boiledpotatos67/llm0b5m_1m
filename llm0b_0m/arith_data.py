import argparse, json, os, random, re

# standard math instruction, used in the reasoning data and in the eval prompt
math_prompt = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
words = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}
kinds = {"+": "add", "-": "sub", "*": "mul", "/": "div"}


def pick(rng, op):
    if op == "+":
        a, b = rng.randint(0, 100), rng.randint(0, 100)
        return a, b, a + b
    if op == "-":
        a = rng.randint(0, 100)
        b = rng.randint(0, a)
        return a, b, a - b
    if op == "*":
        a, b = rng.randint(2, 12), rng.randint(2, 15)
        return a, b, a * b
    b, q = rng.randint(2, 12), rng.randint(1, 12)
    return b * q, b, q


def one_op(rng):
    op = rng.choice("+-*/")
    a, b, v = pick(rng, op)
    shown = {"*": rng.choice(["*", "x", "×"]), "/": rng.choice(["/", "÷"])}.get(op, op)
    q = rng.choice([f"What is {a} {shown} {b}?", f"what's {a}{shown}{b}", f"Calculate {a} {shown} {b}.",
                    f"How much is {a} {words[op]} {b}?", f"{a} {words[op]} {b} equals?", f"Compute {a} {shown} {b}"])
    return q, [f"{a} {op} {b} = {v}."], v, kinds[op]


def two_op(rng):
    a, b, c = rng.randint(1, 50), rng.randint(2, 9), rng.randint(2, 9)
    if rng.random() < 0.5:
        v = a + b * c
        return f"What is {a} + {b} * {c}?", [f"Multiplication comes first: {b} * {c} = {b * c}.", f"Then {a} + {b * c} = {v}."], v, "two"
    v = (a + b) * c
    return f"What is ({a} + {b}) * {c}?", [f"Brackets come first: {a} + {b} = {a + b}.", f"Then {a + b} * {c} = {v}."], v, "two"


def word(rng):
    obj = rng.choice(["apples", "pencils", "books", "cookies", "marbles", "stickers"])
    k = rng.randrange(4)
    if k == 0:
        a, b = rng.randint(1, 50), rng.randint(1, 50)
        return f"I have {a} {obj} and buy {b} more. How many {obj} do I have now?", [f"{a} + {b} = {a + b}."], a + b, "word"
    if k == 1:
        a = rng.randint(5, 60)
        b = rng.randint(1, a)
        return f"A box has {a} {obj}. I take out {b}. How many {obj} are left in the box?", [f"{a} - {b} = {a - b}."], a - b, "word"
    if k == 2:
        a, b = rng.randint(2, 12), rng.randint(2, 12)
        return f"There are {a} bags with {b} {obj} in each bag. How many {obj} are there in total?", [f"{a} * {b} = {a * b}."], a * b, "word"
    b, v = rng.randint(2, 10), rng.randint(2, 10)
    return f"{b * v} {obj} are shared equally among {b} friends. How many {obj} does each friend get?", [f"{b * v} / {b} = {v}."], v, "word"


def make(rng):
    r = rng.random()
    return one_op(rng) if r < 0.6 else two_op(rng) if r < 0.75 else word(rng)


def generate(n_think, n_nothink, n_eval, seed=0):
    rng, seen, think, nothink = random.Random(seed), set(), [], []
    while len(think) < n_think or len(nothink) < n_nothink:
        q, steps, v, kind = make(rng)
        seen.add(q)
        if len(think) < n_think:
            think.append({"prompt": q + math_prompt, "thinking": "\n".join(steps), "answer": f"The answer is \\boxed{{{v}}}.", "kind": kind})
        else:
            nothink.append({"prompt": q, "answer": f"{' '.join(steps)} The answer is {v}.", "kind": kind})
    erng, ev = random.Random(seed + 1), []
    while len(ev) < n_eval:
        q, steps, v, kind = make(erng)
        if q not in seen:
            seen.add(q)
            ev.append({"question": q, "value": v, "kind": kind})
    return think, nothink, ev


def answer_of(text):
    tail = text.split("</think>")[-1]
    m = re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", tail) or re.findall(r"-?\d+", tail)
    return int(m[-1]) if m else None


def evaluate(a):
    from llm0b_0m.chat_hf import load, reply
    tok, model, stops = load(a.model, a.tokenizer)
    rows = [json.loads(l) for l in open(a.tasks) if l.strip()][: a.limit or None]
    res = {}
    for mode in ("think", "chat"):
        hit, by = 0, {}
        for i, r in enumerate(rows):
            think = mode == "think"
            out = reply(tok, model, stops, [{"role": "user", "content": r["question"] + (math_prompt if think else "")}], think, temperature=0, max_new_tokens=160)
            ok = answer_of(out) == r["value"]
            hit += ok
            k = by.setdefault(r["kind"], [0, 0])
            k[0] += ok
            k[1] += 1
            if i < 3:
                print(f"[{mode}] {r['question']} -> {out[-160:]!r}")
        res[mode] = {"acc": round(hit / len(rows), 3), "by_kind": {k: round(x / n, 3) for k, (x, n) in sorted(by.items())}}
        print(f"{mode:6} acc {res[mode]['acc']:.3f}  {res[mode]['by_kind']}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description="simple arithmetic: sft data and eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--out", required=True)
    g.add_argument("--n_think", type=int, default=12000)
    g.add_argument("--n_nothink", type=int, default=8000)
    g.add_argument("--n_eval", type=int, default=120)
    g.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--tasks", required=True)
    e.add_argument("--tokenizer", default=None)
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--out", default="")
    a = ap.parse_args()
    if a.cmd == "eval":
        evaluate(a)
        return
    think, nothink, ev = generate(a.n_think, a.n_nothink, a.n_eval, a.seed)
    os.makedirs(a.out, exist_ok=True)
    for name, rows in (("sft_think", think), ("sft_nothink", nothink), ("eval", ev)):
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"wrote {a.out} think={len(think)} nothink={len(nothink)} eval={len(ev)}")


if __name__ == "__main__":
    main()
