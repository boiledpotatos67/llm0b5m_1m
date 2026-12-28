import glob
import os

import numpy as np
import torch


class TokenShards:
    def __init__(self, data_dir, split):
        files = sorted(glob.glob(os.path.join(data_dir, f"{split}_*.bin")))
        if not files:
            raise FileNotFoundError(f"no {split}_*.bin files in {data_dir}")
        self.shards = [np.memmap(f, dtype=np.uint32, mode="r") for f in files]
        self.sizes = np.array([len(s) for s in self.shards], dtype=np.int64)
        self.total = int(self.sizes.sum())

    def window(self, shard, start, seq_len):
        return torch.from_numpy(self.shards[shard][start:start + seq_len + 1].astype(np.int64))

    def sample(self, rng, batch_size, seq_len):
        room = np.maximum(self.sizes - seq_len - 1, 0)
        shard = rng.choice(len(self.shards), size=batch_size, p=room / room.sum())
        start = (rng.random(batch_size) * (room[shard] + 1)).astype(np.int64)
        rows = torch.stack([self.window(int(s), int(i), seq_len) for s, i in zip(shard, start)])
        return rows[:, :-1].contiguous(), rows[:, 1:].contiguous()


def batch_rng(seed, step, micro, rank):
    return np.random.default_rng([seed, step, micro, rank])


class OnePass:
    # every seq_len window is visited once per epoch, in a seeded order derived from the sample index
    def __init__(self, shards, seq_len, seed):
        self.shards, self.seq_len, self.seed = shards, seq_len, seed
        per = (shards.sizes - 1) // seq_len
        self.starts = np.concatenate([[0], np.cumsum(per)])
        self.n = int(self.starts[-1])
        if self.n == 0:
            raise ValueError("not enough tokens for one window")
        self._epoch, self._perm = None, None

    def get(self, g):
        epoch, pos = divmod(int(g), self.n)
        if epoch != self._epoch:
            self._epoch, self._perm = epoch, np.random.default_rng([self.seed, epoch]).permutation(self.n)
        w = int(self._perm[pos])
        s = int(np.searchsorted(self.starts, w, side="right") - 1)
        return self.shards.window(s, (w - int(self.starts[s])) * self.seq_len, self.seq_len)

    def batch(self, first, batch_size):
        rows = torch.stack([self.get(first + i) for i in range(batch_size)])
        return rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
