import hashlib

import numpy as np

prime = np.uint64((1 << 61) - 1)
low32 = np.uint64(0xFFFFFFFF)


def _h32(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "ignore"), digest_size=4).digest(), "little")


class MinHashDedup:
    # exact hash check, then minhash lsh over word 5-grams (fineweb setting: 14 bands x 8 rows)
    def __init__(self, num_perm=112, bands=14, ngram=5, seed=1):
        if num_perm % bands:
            raise ValueError("num_perm must be a multiple of bands")
        self.bands, self.rows, self.ngram = bands, num_perm // bands, ngram
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, (1 << 61) - 1, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, (1 << 61) - 1, size=num_perm, dtype=np.uint64)
        self.tables = [set() for _ in range(bands)]
        self.exact = set()

    def signature(self, text):
        words, k = text.lower().split(), self.ngram
        grams = {" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}
        hv = np.fromiter((_h32(g) for g in grams), dtype=np.uint64, count=len(grams))
        with np.errstate(over="ignore"):
            return (((self.a[:, None] * hv[None, :] + self.b[:, None]) % prime) & low32).min(axis=1)

    def is_duplicate(self, text):
        key = hashlib.blake2b(text.encode("utf-8", "ignore"), digest_size=16).digest()
        if key in self.exact:
            return "exact_dup"
        self.exact.add(key)
        sig = self.signature(text)
        keys = [sig[i * self.rows:(i + 1) * self.rows].tobytes() for i in range(self.bands)]
        if any(k in t for k, t in zip(keys, self.tables)):
            return "near_dup"
        for k, t in zip(keys, self.tables):
            t.add(k)
        return None
