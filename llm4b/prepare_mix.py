import argparse
import glob
import json
import os
import sys
import time

import numpy as np

from .chat_format import render
from .fim import fim_join, fim_split
from .mix import load_spec, num


class Writer:
    def __init__(self, out_dir, split, shard_tokens):
        self.out_dir, self.split, self.shard_tokens = out_dir, split, num(shard_tokens)
        self.buf, self.n, self.idx, self.total = [], 0, 0, 0

    def add(self, ids):
        self.buf.append(np.asarray(ids, dtype=np.uint32))
        self.n += len(ids)
        self.total += len(ids)
        if self.n >= self.shard_tokens:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        np.concatenate(self.buf).tofile(os.path.join(self.out_dir, f"{self.split}_{self.idx:04d}.bin"))
        self.idx += 1
        self.buf, self.n = [], 0


def doc_iter(entry, seed):
    from datasets import load_dataset
    kw = {"split": entry.get("split", "train"), "streaming": True}
    for key in ("data_dir", "data_files"):
        if entry.get(key):
            kw[key] = entry[key]
    ds = load_dataset(entry["dataset"], entry.get("config"), **kw)
    if entry.get("shuffle_buffer"):
        ds = ds.shuffle(seed=seed, buffer_size=num(entry["shuffle_buffer"]))
    field, where = entry.get("field", "text"), entry.get("where") or {}
    for row in ds:
        if any(row.get(k) not in (v if isinstance(v, list) else [v]) for k, v in where.items()):
            continue
        value = row.get(field)
        if value and entry.get("format") == "chat":
            value = render(value, add_generation_prompt=False, keep_thinking=True)
        if value:
            yield value


def special_ids(tok):
    t = tok.convert_tokens_to_ids
    return {"eos": tok.eos_token_id, "prefix": t("<|fim_prefix|>"), "suffix": t("<|fim_suffix|>"),
            "middle": t("<|fim_middle|>")}


def encode_docs(tok, texts, ids, fim_rate=0.0, rng=None):
    jobs, plan = [], []
    for t in texts:
        fim = bool(fim_rate) and len(t) >= 3 and rng.random() < fim_rate
        plan.append((fim, len(jobs)))
        jobs.extend(fim_split(t, rng) if fim else [t])
    enc = tok(jobs, add_special_tokens=False)["input_ids"]
    return [fim_join(enc[j], enc[j + 1], enc[j + 2], ids) if fim else list(enc[j]) + [ids["eos"]] for fim, j in plan]


def prepare_source(name, entries, tok, root, val_tokens, shard_tokens, seed, docs_fn=doc_iter, batch_docs=256):
    out = os.path.join(root, name)
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, "*.bin")):
        os.remove(f)
    ids, rng = special_ids(tok), np.random.default_rng(seed)
    val, train = Writer(out, "val", shard_tokens), Writer(out, "train", shard_tokens)
    need_val, stats = num(val_tokens), []
    for ei, entry in enumerate(entries):
        budget, fim_rate = num(entry["tokens"]), float(entry.get("fim_rate", 0))
        min_len = num(entry.get("min_doc_tokens", 0))
        got = docs = batches = 0
        t0, buf = time.time(), []

        def take(batch):
            nonlocal got, docs, need_val
            for doc in encode_docs(tok, batch, ids, fim_rate, rng):
                if len(doc) < min_len:
                    continue
                if need_val > 0:
                    val.add(doc)
                    need_val -= len(doc)
                else:
                    train.add(doc)
                    got += len(doc)
                docs += 1

        for text in docs_fn(entry, seed + ei):
            buf.append(text)
            if len(buf) < batch_docs:
                continue
            take(buf)
            buf, batches = [], batches + 1
            if batches % 20 == 0:
                rate = got / max(time.time() - t0, 1e-9) / 1e6
                print(f"{name}: {got / 1e6:.1f}M / {budget / 1e6:.1f}M tokens, {docs:,} docs, {rate:.2f}M tok/s", flush=True)
            if got >= budget:
                break
        if buf and got < budget:
            take(buf)
        if got < budget:
            print(f"warning: {entry['dataset']} ran out at {got:,} of {budget:,} tokens", flush=True)
        stats.append({"dataset": entry["dataset"], "config": entry.get("config"), "data_dir": entry.get("data_dir"),
                      "field": entry.get("field", "text"), "format": entry.get("format", "text"), "fim_rate": fim_rate,
                      "min_doc_tokens": min_len, "budget": budget, "train_tokens": got, "docs": docs,
                      "license": entry.get("license", "unrecorded")})
    val.flush()
    train.flush()
    meta = {"source": name, "entries": stats, "val_tokens": val.total, "train_tokens": train.total,
            "tokenizer": getattr(tok, "name_or_path", "unknown"), "eos_id": ids["eos"]}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main():
    ap = argparse.ArgumentParser(description="download, tokenize and shard every source in a data config")
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", default=None, help="comma list of sources to rebuild")
    ap.add_argument("--data_root", default=None)
    a = ap.parse_args()
    spec = load_spec(a.config)
    root = a.data_root or spec["data_root"]
    os.makedirs(root, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec.get("tokenizer", "Qwen/Qwen3-0.6B-Base"))
    every = sorted(spec["sources"])
    names = a.only.split(",") if a.only else every
    path = os.path.join(root, "manifest.json")
    manifest = json.load(open(path)) if os.path.exists(path) else {}
    for n in names:
        print(f"== {n}", flush=True)
        manifest[n] = prepare_source(n, spec["sources"][n], tok, root, spec.get("val_tokens", 1e6),
                                     spec.get("shard_tokens", 1e8), seed=1234 + every.index(n))
        with open(path, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"{n}: train {manifest[n]['train_tokens']:,} val {manifest[n]['val_tokens']:,} tokens", flush=True)
    print(f"manifest written to {path}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
