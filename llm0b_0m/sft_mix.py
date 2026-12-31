import argparse
import json
import os
import random

from .sft import load_examples, to_messages


def take(rows, count=None, epochs=1, rng=None):
    # count rows (whole passes repeat when count exceeds the source) or a number of full passes
    want = count if count is not None else round(epochs * len(rows))
    full, rest = divmod(want, len(rows))
    return rows * full + (rng or random).sample(rows, rest)


def build(spec, sources=None, seed=0):
    # spec: {category: [{spec, count or epochs, think}]}; returns shuffled rows and a summary of the mixture
    rng, rows, table = random.Random(seed), [], []
    for category, items in spec.items():
        for it in items:
            path = (sources or {}).get(it["spec"], it["spec"])
            if not path.endswith(".jsonl") and "/" not in path:
                raise SystemExit(f"source {it['spec']} needs a path (pass --{it['spec']})")
            think, count = bool(it.get("think", False)), it.get("count")
            got = [ms for ms in (to_messages(r) for r in load_examples(path, count or 10**9, seed)) if ms]
            if not got:
                raise SystemExit(f"source {it['spec']} ({path}) gave no rows")
            picked = take(got, count, it.get("epochs", 1), rng)
            rows += [{"messages": ms, "think": think, "source": f"{category}:{it['spec']}"} for ms in picked]
            table.append({"category": category, "source": it["spec"], "available": len(got), "rows": len(picked),
                          "think": think})
    rng.shuffle(rows)
    total, cats = max(len(rows), 1), {}
    for t in table:
        cats[t["category"]] = cats.get(t["category"], 0) + t["rows"]
    summary = {"rows": len(rows), "sources": table,
               "categories": {c: {"rows": n, "fraction": round(n / total, 4)} for c, n in cats.items()}}
    return rows, summary


def main():
    ap = argparse.ArgumentParser(description="build an sft mixture jsonl from a yaml spec")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--think_traces", default=None)
    ap.add_argument("--nothink_traces", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import yaml
    spec = yaml.safe_load(open(a.spec))
    sources = {k: v for k, v in (("think_traces", a.think_traces), ("nothink_traces", a.nothink_traces)) if v}
    rows, summary = build(spec, sources, a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    with open(a.out + ".summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    for t in summary["sources"]:
        print(f"{t['category']:13s} {t['source']:48s} available {t['available']:>7}  rows {t['rows']:>7}"
              f"{'  think' if t['think'] else ''}")
    for c, v in summary["categories"].items():
        print(f"{c}: {v['rows']} rows ({v['fraction']:.1%})")
    print("total rows:", summary["rows"], "->", a.out)


if __name__ == "__main__":
    main()
