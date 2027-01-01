import argparse
import glob
import json
import os
import time

import numpy as np

from .chat_format import render
from .clean import Cleaner, merge_clean, steps as clean_steps
from .dedup import MinHashDedup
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


def chat_text(messages):
    # the exact text sft trains on: earlier turns as history, the last reply after the generation prompt
    if not messages:
        return None
    msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
    last = msgs[-1]
    if last["role"] != "assistant":
        return render(msgs, add_generation_prompt=False)
    c = last["content"]
    if "</think>" in c:
        thinking, answer = c.split("</think>", 1)
        thinking, answer = thinking.split("<think>", 1)[-1].strip(), answer.strip()
    else:
        thinking, answer = None, c.strip()
    if not answer:
        return None
    body = f"<think>\n{thinking}\n</think>\n\n{answer}" if thinking else answer
    return render(msgs[:-1], think=bool(thinking)) + body + "<|im_end|>\n"


def plain_text(msgs):
    # what was said, without template markup: the quality filters judge this
    return "\n\n".join(m["content"] for m in msgs)


def entry_columns(entry):
    cols = [entry.get("field", "text"), entry.get("prompt_field"), entry.get("answer_field")]
    return [c for c in dict.fromkeys(cols + list((entry.get("where") or {}).keys())) if c]


def parquet_rows(path, cols):
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as f:
        use = [c for c in cols if c in set(f.schema_arrow.names)]
        for b in f.iter_batches(batch_size=1024, columns=use):
            yield from b.to_pylist()


def rows_of(entry, seed):
    # rows from local files, chosen hub parquet files read natively, or a whole hub split loaded (never streamed)
    cols = entry_columns(entry)
    if entry.get("path"):
        files = sorted(glob.glob(entry["path"]))
        if not files:
            raise FileNotFoundError(f"no files match {entry['path']}")
        for f in files:
            if f.endswith(".jsonl"):
                with open(f) as fh:
                    yield from (json.loads(l) for l in fh if l.strip())
            else:
                yield from parquet_rows(f, cols)
        return
    if entry.get("files"):
        from .prepare_data import fetch
        for name in entry["files"]:
            yield from parquet_rows(fetch(f"hf://datasets/{entry['dataset']}/{name}"), cols)
        return
    from datasets import load_dataset
    kw = {"split": entry.get("split", "train")}
    for key in ("data_dir", "data_files"):
        if entry.get(key):
            kw[key] = entry[key]
    ds = load_dataset(entry["dataset"], entry.get("config"), **kw)
    ds = ds.select_columns([c for c in cols if c in ds.column_names])
    if entry.get("shuffle"):
        ds = ds.shuffle(seed=seed)
    yield from ds


def doc_iter(entry, seed, messages=False):
    # text rows, or for chat and qa sources the conversation (rendered unless messages=True)
    field, where, fmt = entry.get("field", "text"), entry.get("where") or {}, entry.get("format")
    for row in rows_of(entry, seed):
        if any(row.get(k) not in (v if isinstance(v, list) else [v]) for k, v in where.items()):
            continue
        if fmt == "qa":
            value = [{"role": "user", "content": row.get(entry["prompt_field"])},
                     {"role": "assistant", "content": row.get(entry["answer_field"])}]
        elif fmt == "chat":
            value = [{"role": m.get("role"), "content": m.get("content")} for m in row.get(field) or []]
        else:
            value = row.get(field)
        if fmt in ("qa", "chat"):
            if not value or not all(m["role"] and m["content"] for m in value):
                continue
            if not messages:
                value = chat_text(value)
        if value:
            yield value


def step_cleaner(cfg, step):
    # a cleaner that runs only this one step of cfg
    only = {k: False for k in clean_steps}
    only.update({k: v for k, v in cfg.items() if k not in only})
    only[step] = cfg[step]
    return Cleaner(only, dedup=None, decontam=None, lid=None, scorer=None)


def clean_chats(chats, judge, scrub, said=None):
    # the conversation is judged as a whole, repetition only on what the assistant said, pii replaced inside messages
    out = []
    for msgs in chats:
        if judge is not None and not judge.process([plain_text(msgs)]):
            continue
        if said is not None and not said.process([plain_text([m for m in msgs if m["role"] == "assistant"])]):
            continue
        if scrub is not None:
            new = scrub.process([m["content"] for m in msgs])
            if len(new) != len(msgs):
                raise RuntimeError("pii scrubbing dropped a message instead of replacing text")
            msgs = [{"role": m["role"], "content": c} for m, c in zip(msgs, new)]
        text = chat_text(msgs)
        if text:
            out.append(text)
    return out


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
    if not jobs:
        return []
    enc = tok(jobs, add_special_tokens=False)["input_ids"]
    return [fim_join(enc[j], enc[j + 1], enc[j + 2], ids) if fim else list(enc[j]) + [ids["eos"]] for fim, j in plan]


class Shared:
    # models and indexes loaded once and reused by every source
    def __init__(self, root):
        self.root, self._lid, self._scorers, self._decontam = root, None, {}, {}

    def lid(self, cfg):
        if self._lid is None:
            from .quality import LanguageID
            self._lid = LanguageID(cfg.get("repo", "facebook/fasttext-language-identification"), cfg.get("file", "model.bin"))
        return self._lid

    def scorer(self, cfg):
        if cfg["model"] not in self._scorers:
            from .quality import ScoreClassifier
            self._scorers[cfg["model"]] = ScoreClassifier(cfg["model"])
        return self._scorers[cfg["model"]]

    def decontam(self, cfg):
        path = (cfg or {}).get("sets", "configs/decontam.yaml") if isinstance(cfg, dict) else "configs/decontam.yaml"
        if path not in self._decontam:
            from .decontam import Decontaminator
            self._decontam[path] = Decontaminator.cached(path, self.root)
        return self._decontam[path]


def make_cleaner(cfg, dedup, shared):
    if not any(cfg.get(k) for k in clean_steps):
        return None
    return Cleaner(cfg, dedup=dedup if cfg.get("minhash") else None,
                   decontam=shared.decontam(cfg["decontam"]) if cfg.get("decontam") else None,
                   lid=shared.lid(cfg["lang"]) if cfg.get("lang") else None,
                   scorer=shared.scorer(cfg["quality"]) if cfg.get("quality") else None)


def revision_of(dataset):
    try:
        from huggingface_hub import HfApi
        return HfApi().dataset_info(dataset).sha
    except Exception:
        return None


def prepare_source(name, entries, tok, root, val_tokens, shard_tokens, seed, docs_fn=None, batch_docs=256,
                   clean_defaults=None, shared=None, make=None):
    out = os.path.join(root, name)
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, "*.bin")):
        os.remove(f)
    live = docs_fn is None
    docs_fn = docs_fn or (lambda e, s: doc_iter(e, s, messages=True))
    shared = shared or Shared(root)
    make = make or (lambda cfg, dedup: make_cleaner(cfg, dedup, shared))
    ids, rng = special_ids(tok), np.random.default_rng(seed)
    val, train = Writer(out, "val", shard_tokens), Writer(out, "train", shard_tokens)
    need_val, stats, dedup = num(val_tokens), [], None
    for ei, entry in enumerate(entries):
        src = entry.get("dataset") or entry.get("path")
        ccfg = merge_clean(clean_defaults, entry.get("clean"))
        if ccfg.get("minhash") and dedup is None:
            mh = ccfg["minhash"]
            dedup = MinHashDedup(**(mh if isinstance(mh, dict) else {}))
        chat = entry.get("format") in ("chat", "qa")
        cleaner = make({**ccfg, "pii": False, "repetition": False} if chat else ccfg, dedup)
        scrub = step_cleaner(ccfg, "pii") if chat and ccfg.get("pii") else None
        said = step_cleaner(ccfg, "repetition") if chat and ccfg.get("repetition") else None
        budget, fim_rate = num(entry["tokens"]), float(entry.get("fim_rate", 0))
        min_len = num(entry.get("min_doc_tokens", 0))
        got = docs = batches = 0
        t0, buf = time.time(), []

        def take(batch):
            nonlocal got, docs, need_val
            if batch and isinstance(batch[0], list):
                batch = clean_chats(batch, cleaner, scrub, said)
            elif cleaner is not None:
                batch = cleaner.process(batch)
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

        for item in docs_fn(entry, seed + ei):
            buf.append(item)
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
            print(f"warning: {src} ran out at {got:,} of {budget:,} tokens", flush=True)
        hub = bool(entry.get("dataset"))
        rep = cleaner.report() if cleaner else None
        if scrub is not None:
            rep = dict(rep or {}, pii=scrub.report().get("pii", {}))
        if said is not None:
            rep = dict(rep or {}, assistant_repetition=said.report().get("stats", {}))
        stats.append({"dataset": src, "url": f"https://huggingface.co/datasets/{src}" if hub else src,
                      "revision": revision_of(src) if hub and live else None,
                      "downloaded": time.strftime("%Y-%m-%d"), "config": entry.get("config"),
                      "data_dir": entry.get("data_dir"), "files": entry.get("files"), "field": entry.get("field", "text"),
                      "format": entry.get("format", "text"), "fim_rate": fim_rate, "min_doc_tokens": min_len,
                      "budget": budget, "train_tokens": got, "docs": docs,
                      "license": entry.get("license", "unrecorded"),
                      "opt_out": entry.get("opt_out", "follow the dataset's opt-out process"),
                      "filters": ccfg, "clean": rep})
    val.flush()
    train.flush()
    meta = {"source": name, "entries": stats, "val_tokens": val.total, "train_tokens": train.total,
            "tokenizer": getattr(tok, "name_or_path", "unknown"), "eos_id": ids["eos"]}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def report(root):
    with open(os.path.join(root, "manifest.json")) as f:
        manifest = json.load(f)
    for src, meta in manifest.items():
        for e in meta["entries"]:
            c = (e.get("clean") or {}).get("stats", {})
            removed = sorted(((k, v) for k, v in c.items() if k not in ("seen", "kept")), key=lambda kv: -kv[1])
            print(f"{src} | {e['dataset']}: kept {c.get('kept', e['docs']):,} of {c.get('seen', e['docs']):,} docs, "
                  f"{e['train_tokens']:,} train tokens, license {e['license']}")
            if removed:
                print("    removed: " + ", ".join(f"{k}={v:,}" for k, v in removed))
            pii = (e.get("clean") or {}).get("pii", {})
            if pii:
                print("    pii replaced: " + ", ".join(f"{k}={v:,}" for k, v in pii.items()))
            said = (e.get("clean") or {}).get("assistant_repetition")
            if said:
                print(f"    assistant repetition: removed {said.get('seen', 0) - said.get('kept', 0):,} of {said.get('seen', 0):,}")
    log = os.path.join(root, "decontam_log.json")
    if os.path.exists(log):
        with open(log) as f:
            d = json.load(f)
        sets = {k: v for k, v in d.items() if isinstance(v, dict)}
        print(f"decontamination: {d.get('method', '')}, {d.get('grams', 0):,} n-grams from {len(sets)} sets")
        for k, v in sets.items():
            print(f"    {k}: " + (f"error {v['error']}" if "error" in v else f"{v['items']:,} items, {v['too_short']:,} too short"))


def main():
    ap = argparse.ArgumentParser(description="download, clean, tokenize and shard every source in a data config")
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", default=None, help="comma list of sources to rebuild")
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--report", action="store_true", help="print what each filter removed, then exit")
    a = ap.parse_args()
    spec = load_spec(a.config)
    root = a.data_root or spec["data_root"]
    if a.report:
        report(root)
        return
    os.makedirs(root, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec.get("tokenizer", "Qwen/Qwen3-0.6B-Base"))
    every = sorted(spec["sources"])
    names = a.only.split(",") if a.only else every
    path = os.path.join(root, "manifest.json")
    manifest = json.load(open(path)) if os.path.exists(path) else {}
    shared = Shared(root)
    for n in names:
        print(f"== {n}", flush=True)
        manifest[n] = prepare_source(n, spec["sources"][n], tok, root, spec.get("val_tokens", 1e6),
                                     spec.get("shard_tokens", 1e8), seed=1234 + every.index(n),
                                     clean_defaults=spec.get("clean"), shared=shared)
        with open(path, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"{n}: train {manifest[n]['train_tokens']:,} val {manifest[n]['val_tokens']:,} tokens", flush=True)
    print(f"manifest written to {path}", flush=True)


if __name__ == "__main__":
    main()
