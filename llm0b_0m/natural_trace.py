import argparse, json, random, re

given_re = re.compile(r"^(\w+) has (\d+) (\w+) \(given\)\.$")
step_re = re.compile(r"^(\w+) has (\d+) ([-+*/]) (\d+) = (\d+) (\w+)\.$")
final_re = re.compile(r"^So (\w+) has (\d+) (\w+)\.$")
eq_re = re.compile(r"(\d+) ([-+*/]) (\d+) = (\d+)")
opword = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}


def calc(a, op, b):
    return {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else None}[op]


def relation(op, b, obj, ref):
    if op in "*/":
        rel = {("*", 2): "twice as many", ("*", 3): "three times as many", ("/", 2): "half as many"}.get((op, b))
        rel = rel or (f"{b} times as many" if op == "*" else f"1/{b} as many")
        return f"{rel} {obj} as {ref}" if ref else f"{rel} {obj}"
    rel = f"{b} more {obj}" if op == "+" else f"{b} fewer {obj}"
    return f"{rel} than {ref}" if ref else rel


def check_line(rng, a, op, b, v):
    if calc(a, op, b) != v:
        return None
    return rng.choice([f"Let me double-check the last step: {a} {opword[op]} {b} is {v}. Yes, that's right.",
                       f"Quick check: {a} {opword[op]} {b} = {v}. Correct."])


def chain(lines, rng):
    # tiny-thinker style: given facts, named steps, final "So X has N obj."
    fin = final_re.match(lines[-1])
    if not fin or not all(given_re.match(l) or step_re.match(l) for l in lines[:-1]):
        return None
    target, obj = fin.group(1), fin.group(3)
    out = [rng.choice([f"Okay, I need to find how many {obj} {target} has.",
                       f"Let me work out {target}'s {obj} step by step.",
                       f"Alright, the question is about {target}. I'll go through the facts in order."])]
    vals, last = [], None
    for l in lines[:-1]:
        g = given_re.match(l)
        if g:
            name, n = g.group(1), int(g.group(2))
            vals.append((name, n))
            out.append(rng.choice([f"We know {name} has {n} {obj}.", f"{name} has {n} {obj}, that's given.",
                                   f"The problem says {name} has {n} {obj}."]))
            continue
        s = step_re.match(l)
        name, a, op, b, v = s.group(1), int(s.group(2)), s.group(3), int(s.group(4)), int(s.group(5))
        refs = [n for n, x in vals if x == a]
        rel = relation(op, b, obj, refs[-1] if len(refs) == 1 else None)
        out.append(rng.choice([f"{name} has {rel}, so {name} has {a} {op} {b} = {v}.",
                               f"Next, {name}: {rel}, which is {a} {op} {b} = {v}.",
                               f"Then {name} has {rel}. That's {a} {op} {b} = {v} {obj}."]))
        vals.append((name, v))
        last = (a, op, b, v)
    if last:
        c = check_line(rng, *last)
        if c:
            out.append(c)
    out.append(f"So {target} has {fin.group(2)} {obj}.")
    return "\n".join(out)


def plain(lines, rng):
    # arithmetic style: equations only, add an opener and a check of the last equation
    eqs = [eq_re.search(l) for l in lines]
    if not eqs[-1]:
        return None
    a, op, b, v = int(eqs[-1].group(1)), eqs[-1].group(2), int(eqs[-1].group(3)), int(eqs[-1].group(4))
    c = check_line(rng, a, op, b, v)
    if not c:
        return None
    head = rng.choice(["Okay, let me calculate this.", "Let me work this out.", "Alright, step by step."])
    return "\n".join([head] + lines + [c])


def naturalize(thinking, rng):
    lines = [l.strip() for l in thinking.strip().split("\n") if l.strip()]
    if not lines:
        return thinking
    return chain(lines, rng) or plain(lines, rng) or thinking


def main():
    ap = argparse.ArgumentParser(description="rewrite step-list thinking into conversational thinking with a check")
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng, rows, changed = random.Random(a.seed), [], 0
    for l in open(a.inp):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("thinking"):
            new = naturalize(r["thinking"], rng)
            changed += new != r["thinking"]
            r["thinking"] = new
        rows.append(r)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"wrote {a.out} rows={len(rows)} rewritten={changed}")


if __name__ == "__main__":
    main()
