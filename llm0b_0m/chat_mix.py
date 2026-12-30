import argparse, json, os, random


def fit(messages, max_chars):
    # longest user-first prefix ending in an assistant turn that fits max_chars
    m = [x for x in messages if x["role"] in ("user", "assistant")]
    if not m or m[0]["role"] != "user":
        return None
    best, total = None, 0
    for i, x in enumerate(m):
        total += len(x["content"])
        if total > max_chars:
            break
        if x["role"] == "assistant":
            best = m[:i + 1]
    return best


def smoltalk(config, limit, max_chars, seed):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceTB/smoltalk", config, split="train", streaming=True).shuffle(seed=seed, buffer_size=10000)
    out = []
    for r in ds:
        m = fit([{"role": x["role"], "content": x["content"]} for x in r["messages"]], max_chars)
        if m:
            out.append({"messages": m, "source": config})
            if limit and len(out) >= limit:
                break
    return out


def main():
    ap = argparse.ArgumentParser(description="no-think mix: smoltalk conversations + direct short answers")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_magpie", type=int, default=45000)
    ap.add_argument("--everyday_repeat", type=int, default=3)
    ap.add_argument("--tiny_nothink", default="data/tiny_thinker/sft_nothink.jsonl")
    ap.add_argument("--n_tiny", type=int, default=20000)
    ap.add_argument("--max_chars", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = smoltalk("everyday-conversations", None, a.max_chars, a.seed) * a.everyday_repeat
    rows += smoltalk("smol-magpie-ultra", a.n_magpie, a.max_chars, a.seed)
    if a.n_tiny and os.path.exists(a.tiny_nothink):
        with open(a.tiny_nothink) as f:
            tiny = [json.loads(l) for l in f if l.strip()]
        rng.shuffle(tiny)
        rows += tiny[:a.n_tiny]
    rng.shuffle(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    counts = {}
    for r in rows:
        k = r.get("source", "tiny_nothink")
        counts[k] = counts.get(k, 0) + 1
    print(f"wrote {a.out} rows={len(rows)} {counts}")


if __name__ == "__main__":
    main()
