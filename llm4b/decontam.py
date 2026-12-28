import glob
import hashlib
import json
import os
import re
import time

import numpy as np

from .mix import load_spec

word_re = re.compile(r"[a-z0-9]+")


def words_of(text):
    return word_re.findall(text.lower())


def gram_hashes(words, n):
    m = len(words) - n + 1
    if m <= 0:
        return np.zeros(0, dtype=np.uint64)
    return np.fromiter((int.from_bytes(hashlib.blake2b(" ".join(words[i:i + n]).encode(), digest_size=8).digest(), "little")
                        for i in range(m)), dtype=np.uint64, count=m)


def load_items(s):
    fields = s.get("fields", ["text"])
    if s.get("path"):
        files = sorted(glob.glob(s["path"]))
        if not files:
            raise FileNotFoundError(f"no files match {s['path']}")
        for f in files:
            with open(f) as fh:
                for line in fh:
                    if line.strip():
                        row = json.loads(line)
                        yield " ".join(str(row[k]) for k in fields if row.get(k))
        return
    from datasets import load_dataset
    for row in load_dataset(s["dataset"], s.get("config"), split=s.get("split", "test")):
        yield " ".join(str(row[k]) for k in fields if row.get(k))


class Decontaminator:
    # drops any document sharing an n-gram (default 13 words) with an eval item
    def __init__(self, hashes, n=13, log=None):
        self.hashes = np.unique(np.asarray(hashes, dtype=np.uint64))
        self.n, self.log = n, log or {}

    @classmethod
    def build(cls, sets, n=13, loader=load_items):
        parts, log = [], {}
        for s in sets:
            name = s.get("name") or s.get("dataset") or s.get("path")
            try:
                items = list(loader(s))
            except Exception as e:
                log[name] = {"error": str(e)[:300]}
                print(f"warning: decontamination set {name} skipped: {e}", flush=True)
                continue
            short = 0
            for text in items:
                w = words_of(text)
                if len(w) < n:
                    short += 1
                    continue
                parts.append(gram_hashes(w, n))
            log[name] = {"items": len(items), "too_short": short}
        return cls(np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint64), n, log)

    @classmethod
    def cached(cls, sets_path, root):
        spec = load_spec(sets_path)
        n = int(spec.get("ngram", 13))
        key = hashlib.sha1(json.dumps([spec["sets"], n], sort_keys=True).encode()).hexdigest()[:12]
        idx, log_path = os.path.join(root, f"decontam_{key}.npy"), os.path.join(root, "decontam_log.json")
        if os.path.exists(idx) and os.path.exists(log_path):
            with open(log_path) as f:
                log = json.load(f)
            if log.get("key") == key:
                return cls(np.load(idx), n, log)
        d = cls.build(spec["sets"], n)
        np.save(idx, d.hashes)
        d.log.update(key=key, ngram=n, grams=int(len(d.hashes)), sets_file=sets_path,
                     built=time.strftime("%Y-%m-%d %H:%M:%S"), method=f"{n}-gram word overlap, document dropped")
        with open(log_path, "w") as f:
            json.dump(d.log, f, indent=2)
        return d

    def contaminated(self, text):
        if not len(self.hashes):
            return False
        h = gram_hashes(words_of(text), self.n)
        if not len(h):
            return False
        i = np.minimum(np.searchsorted(self.hashes, h), len(self.hashes) - 1)
        return bool((self.hashes[i] == h).any())
