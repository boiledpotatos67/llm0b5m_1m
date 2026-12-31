"""Stream a Hugging Face dataset, tokenize with the Qwen3 tokenizer, write uint32 shards.
python -m llm0b_0m.prepare_data --out_dir data --train_tokens 1e9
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


def hub_path(url):
    # splits hf://datasets/<org>/<name>[@<revision>]/<file> into its parts; None for local paths
    import re
    from urllib.parse import unquote
    m = re.match(r"hf://datasets/([^/@]+/[^/@]+)(?:@([^/]+))?/(.+)", url)
    return tuple(unquote(g) if g else g for g in m.groups()) if m else None


def source_files(dataset, name, split):
    # parquet files behind a hub dataset config, in published order
    from datasets import load_dataset_builder
    return [str(f) for f in load_dataset_builder(dataset, name).config.data_files[split]]


def fetch(url, cache_dir=None):
    # downloads one hub file into the local hf cache (resumable, reused on reruns)
    parts = hub_path(url)
    if parts is None:
        return url
    from huggingface_hub import hf_hub_download
    repo, rev, path = parts
    return hf_hub_download(repo_id=repo, filename=path, repo_type="dataset", revision=rev, cache_dir=cache_dir)


def documents(files, field, cache_dir=None):
    # yields texts in order; pyarrow reads local files natively so its threads never call into python
    import pyarrow.parquet as pq
    for u in files:
        with pq.ParquetFile(fetch(u, cache_dir)) as f:
            for b in f.iter_batches(batch_size=1024, columns=[field]):
                yield from b.column(0).to_pylist()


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
    ap.add_argument("--cache_dir", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    tok.model_max_length = int(1e12) 
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    if not isinstance(eos, int) or eos < 0:
        raise SystemExit("tokenizer has no <|endoftext|> token")

    os.makedirs(args.out_dir, exist_ok=True)
    docs = documents(source_files(args.dataset, args.name, args.split), args.text_field, args.cache_dir)
    val = ShardWriter(args.out_dir, "val", float("inf"))
    train = ShardWriter(args.out_dir, "train", int(args.shard_tokens))
    val_target, train_target = int(args.val_tokens), int(args.train_tokens)
    n_val = n_train = n_docs = 0
    t0 = time.time()
    while n_train < train_target:
        texts = list(itertools.islice(docs, args.batch_docs))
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
    # close the reader so the open parquet file is released
    docs.close()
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
