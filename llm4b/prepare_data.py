"""Stream a Hugging Face dataset, tokenize with the Qwen3 tokenizer, write uint32 shards.

  python -m llm4b.prepare_data --out_dir data --train_tokens 1e9

Writes data/val_000.bin, data/train_000.bin, data/train_001.bin, ... and data/meta.json.
"""
import argparse
import itertools
import json
import os
import time

import numpy as np


class ShardWriter:
    def __init__(self, out_dir, split, shard_tokens):
        self.out_dir, self.split, self.shard_tokens = out_dir, split, shard_tokens
        self.parts, self.n, self.index, self.total = [], 0, 0, 0

    def add(self, ids):
        self.parts.append(np.asarray(ids, dtype=np.uint32))
        self.n += len(ids)
        if self.n >= self.shard_tokens:
            self.flush()

    def flush(self):
        if not self.n:
            return
        arr = np.concatenate(self.parts)
        arr.tofile(os.path.join(self.out_dir, f"{self.split}_{self.index:03d}.bin"))
        self.total += len(arr)
        self.index += 1
        self.parts, self.n = [], 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--name", default="sample-10BT")
    ap.add_argument("--split", default="train")
    ap.add_argument("--text_field", default="text")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--train_tokens", type=float, default=1e9)
    ap.add_argument("--val_tokens", type=float, default=5e6)
    ap.add_argument("--shard_tokens", type=float, default=1e8)
    ap.add_argument("--batch_docs", type=int, default=1000)
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    tok.model_max_length = int(1e12)                  # we handle long documents ourselves
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    if not isinstance(eos, int) or eos < 0:
        raise SystemExit("tokenizer has no <|endoftext|> token")

    os.makedirs(args.out_dir, exist_ok=True)
    docs = iter(load_dataset(args.dataset, name=args.name, split=args.split, streaming=True))
    val = ShardWriter(args.out_dir, "val", float("inf"))
    train = ShardWriter(args.out_dir, "train", int(args.shard_tokens))
    val_target, train_target = int(args.val_tokens), int(args.train_tokens)
    n_val = n_train = n_docs = 0
    t0 = time.time()
    while n_train < train_target:
        texts = [d[args.text_field] for d in itertools.islice(docs, args.batch_docs)]
        if not texts:
            print("\ndataset exhausted before reaching --train_tokens")
            break
        for ids in tok(texts, add_special_tokens=False)["input_ids"]:
            ids.append(eos)                           # document separator
            if n_val < val_target:
                val.add(ids)
                n_val += len(ids)
            else:
                train.add(ids)
                n_train += len(ids)
        n_docs += len(texts)
        rate = (n_val + n_train) / max(time.time() - t0, 1e-9)
        print(f"\rdocs {n_docs:,}  val {n_val / 1e6:.1f}M  train {n_train / 1e9:.3f}B tokens "
              f"({rate / 1e6:.2f}M tok/s)", end="", flush=True)
    val.flush()
    train.flush()
    print()
    meta = {"dataset": args.dataset, "name": args.name, "tokenizer": args.tokenizer,
            "tokenizer_len": len(tok), "eos_id": eos, "dtype": "uint32",
            "val_tokens": val.total, "train_tokens": train.total, "train_shards": train.index}
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
