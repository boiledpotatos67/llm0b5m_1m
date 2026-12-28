import glob
import os

import numpy as np
import torch

from .data import OnePass, TokenShards


def num(x):
    return int(float(x))


def load_spec(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def quotas(weights, names, total):
    # largest-remainder rounding so every step holds exactly `total` samples
    w = np.array([float(weights.get(n, 0.0)) for n in names], dtype=np.float64)
    if w.sum() <= 0:
        raise ValueError("stage weights sum to zero")
    exact = w / w.sum() * total
    base = np.floor(exact).astype(np.int64)
    order = np.argsort(-(exact - base), kind="stable")
    base[order[:total - int(base.sum())]] += 1
    return base


class Mixture:
    # deterministic per step: which source fills each batch slot, and which window of that source
    def __init__(self, spec, seq_len, seed, total_steps, per_step, stage=None, data_root=None):
        root = data_root or spec["data_root"]
        self.names = sorted(spec["sources"])
        stages = spec["stages"]
        if stage:
            stages = [dict(s, until=1.0) for s in stages if s["name"] == stage]
            if not stages:
                raise SystemExit(f"stage {stage} is not in the mix config")
        used = {n for s in stages for n, w in s["weights"].items() if float(w) > 0}
        if used - set(self.names):
            raise SystemExit(f"stage weights name unknown sources: {sorted(used - set(self.names))}")
        self.train, self.val = {}, {}
        for i, n in enumerate(self.names):
            if n not in used:
                continue
            path = os.path.join(root, n)
            self.train[n] = OnePass(TokenShards(path, "train"), seq_len, seed + 101 * (i + 1))
            if glob.glob(os.path.join(path, "val_*.bin")):
                self.val[n] = TokenShards(path, "val")
        self.seed, self.total, self.per_step = seed, total_steps, per_step
        self.segments, start = [], 0
        for j, s in enumerate(stages):
            end = total_steps if j == len(stages) - 1 else max(start, int(round(float(s["until"]) * total_steps)))
            self.segments.append((start, end, quotas(s["weights"], self.names, per_step), s["name"]))
            start = end
        self._cache = (None, None)

    def segment(self, k):
        for s, e, q, name in self.segments[:-1]:
            if k < e:
                return s, q, name
        s, _, q, name = self.segments[-1]
        return s, q, name

    def stage(self, k):
        return self.segment(k)[2]

    def cum(self, k):
        c = np.zeros(len(self.names), dtype=np.int64)
        last = len(self.segments) - 1
        for j, (s, e, q, _) in enumerate(self.segments):
            if k <= s:
                break
            c += q * ((k if j == last else min(k, e)) - s)
        return c

    def plan(self, k):
        if self._cache[0] == k:
            return self._cache[1]
        _, q, name = self.segment(k)
        assign = np.repeat(np.arange(len(self.names)), q)
        np.random.default_rng([self.seed, 7, k]).shuffle(assign)
        offset, seen = np.zeros(len(assign), dtype=np.int64), np.zeros(len(self.names), dtype=np.int64)
        for i, s in enumerate(assign):
            offset[i] = seen[s]
            seen[s] += 1
        plan = (assign, self.cum(k)[assign] + offset, name)
        self._cache = (k, plan)
        return plan

    def sample(self, k, positions):
        assign, idx, _ = self.plan(k)
        rows = torch.stack([self.train[self.names[assign[p]]].get(int(idx[p])) for p in positions])
        return rows[:, :-1].contiguous(), rows[:, 1:].contiguous()

    def summary(self):
        end = self.cum(self.total)
        return [f"  {n}: {end[i]:,} windows planned = {end[i] / self.train[n].n:.2f} epochs of {self.train[n].n:,}"
                for i, n in enumerate(self.names) if n in self.train]
