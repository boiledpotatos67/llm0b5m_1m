import argparse
import json
import re
from collections import defaultdict

think_open, think_close = "<think>", "</think>"


def thinking_part(text):
    if think_close in text:
        text = text.split(think_close, 1)[0]
    return text.split(think_open, 1)[1] if think_open in text else text


def answer_part(text):
    return text.split(think_close, 1)[1] if think_close in text else ""


def scrub(text):
    # drop code fences, display math and table rows: repetition there is normal
    text = re.sub(r"```.*?(```|$)", " ", text, flags=re.S)
    text = re.sub(r"\$\$.*?\$\$|\\\[.*?\\\]", " ", text, flags=re.S)
    return "\n".join(l for l in text.split("\n") if not l.lstrip().startswith("|"))


def repeated_span(tokens, span=50, repeats=3):
    # most non-overlapping repeats of any span-token window: (count, first start)
    if len(tokens) < span * 2:
        return 0, None
    pos = defaultdict(list)
    for i in range(len(tokens) - span + 1):
        pos[hash(tuple(tokens[i:i + span]))].append(i)
    best, where = 0, None
    for starts in pos.values():
        if len(starts) <= best:
            continue
        c, last = 0, -span
        for s in starts:
            if s >= last + span:
                c, last = c + 1, s
        if c > best:
            best, where = c, starts[0]
    return best, where


class LoopDetector:
    def __init__(self, span=50, repeats=3, mode="monitor", scope="think_only", tokenize=None, embed=None,
                 similarity=0.95, semantic_repeats=3):
        assert mode in ("off", "monitor", "penalize")
        self.span, self.repeats, self.mode, self.scope = span, repeats, mode, scope
        self.tokenize, self.embed = tokenize, embed
        self.similarity, self.semantic_repeats = similarity, semantic_repeats

    @classmethod
    def from_config(cls, cfg, **kw):
        c = dict(cfg.get("loop_detector", {}) if cfg else {})
        args = dict(span=c.get("span_tokens", 50), repeats=c.get("min_repeats", 3), mode=c.get("mode", "monitor"),
                    scope=c.get("scope", "think_only"))
        args.update(kw)
        return cls(**args)

    @property
    def penalize(self):
        return self.mode == "penalize"

    def tokens(self, text):
        return self.tokenize(text) if self.tokenize else text.split()

    def semantic(self, body):
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if len(p.split()) >= 8]
        if len(paras) < self.semantic_repeats:
            return 0
        import torch
        e = torch.nn.functional.normalize(torch.as_tensor(self.embed(paras), dtype=torch.float32), dim=-1)
        return int(((e @ e.t()) >= self.similarity).sum(1).max().item())

    def check(self, text):
        if self.mode == "off":
            return {"loop": False, "repeats": 0, "reason": "off"}
        body = scrub(thinking_part(text) if self.scope == "think_only" else text)
        count, _ = repeated_span(self.tokens(body), self.span, self.repeats)
        if count >= self.repeats:
            return {"loop": True, "repeats": count, "reason": "exact"}
        if self.embed is not None:
            sem = self.semantic(body)
            if sem >= self.semantic_repeats:
                return {"loop": True, "repeats": sem, "reason": "semantic"}
        return {"loop": False, "repeats": count, "reason": ""}


def calibrate(labeled, spans=(20, 30, 50, 80), repeats=(2, 3, 4), min_precision=0.95, tokenize=None):
    # labeled: [{"text", "loop": bool}]; best = highest recall with precision >= min_precision
    rows = []
    for s in spans:
        for r in repeats:
            d = LoopDetector(span=s, repeats=r, tokenize=tokenize)
            tp = fp = fn = 0
            for x in labeled:
                p = d.check(x["text"])["loop"]
                tp += p and x["loop"]
                fp += p and not x["loop"]
                fn += (not p) and x["loop"]
            prec = tp / (tp + fp) if tp + fp else 1.0
            rec = tp / (tp + fn) if tp + fn else 1.0
            rows.append({"span": s, "repeats": r, "precision": prec, "recall": rec})
    ok = [r for r in rows if r["precision"] >= min_precision]
    best = max(ok, key=lambda r: (r["recall"], r["span"])) if ok else None
    return best, rows


def reasoning_metrics(texts, stopped=None, detector=None):
    detector = detector or LoopDetector()
    n = max(len(texts), 1)
    loops = sum(detector.check(t)["loop"] for t in texts)
    trunc = sum((think_open in t and think_close not in t) or (stopped is not None and not stopped[i]) for i, t in enumerate(texts))
    think = sum(len(thinking_part(t).split()) for t in texts if think_open in t)
    ans = sum(len(answer_part(t).split()) if think_close in t else len(t.split()) for t in texts)
    return {"loop_rate": loops / n, "truncated_rate": trunc / n, "think_words": think / n, "answer_words": ans / n}


def main():
    ap = argparse.ArgumentParser(description="loop detector: sample for labelling, calibrate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--prompts", default="gsm8k", help="gsm8k or a jsonl with a prompt field")
    s.add_argument("--limit", type=int, default=50)
    s.add_argument("--n", type=int, default=4)
    s.add_argument("--max_new_tokens", type=int, default=2048)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--tokenizer", default=None)
    s.add_argument("--device", default="auto")
    c = sub.add_parser("calibrate")
    c.add_argument("--labels", required=True, help="jsonl rows with text and loop true/false")
    c.add_argument("--min_precision", type=float, default=0.95)
    a = ap.parse_args()
    if a.cmd == "calibrate":
        rows = [json.loads(l) for l in open(a.labels) if l.strip()]
        rows = [r for r in rows if r.get("loop") is not None]
        best, grid = calibrate(rows, min_precision=a.min_precision)
        for g in grid:
            print(g)
        print("best:", best)
        return
    from .post_io import load_policy, read_extra
    from .rollout import chat_ids, decode, load_tokenizer, make_amp, pick_device, sample, stop_ids_of
    dev = pick_device(a.device)
    model, _ = load_policy(a.ckpt, dev)
    tok = load_tokenizer(a.tokenizer or read_extra(a.ckpt).get("tokenizer", "Qwen/Qwen3-0.6B-Base"))
    amp, _ = make_amp(dev)
    if a.prompts == "gsm8k":
        from .rl_data import gsm8k_tasks
        prompts = [t["prompt"] for t in gsm8k_tasks("test", a.limit)]
    else:
        prompts = [json.loads(l)["prompt"] for l in open(a.prompts) if l.strip()][:a.limit]
    det = LoopDetector()
    with open(a.out, "w") as f:
        for p in prompts:
            out, done = sample(model, chat_ids(tok, [{"role": "user", "content": p}]), a.n, a.max_new_tokens,
                               a.temperature, 0.95, stop_ids_of(tok), dev, amp)
            for ids, d in zip(out, done):
                text = decode(tok, ids)
                r = det.check(text)
                f.write(json.dumps({"prompt": p, "text": text, "stopped": d, "detector": r["loop"],
                                    "repeats": r["repeats"], "loop": None}) + "\n")
    print(f"wrote {a.out}; set loop to true/false by hand, then run calibrate")


if __name__ == "__main__":
    main()
