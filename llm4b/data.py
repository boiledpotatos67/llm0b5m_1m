"""Token shards on disk (uint32, written by prepare_data.py) and deterministic batch sampling."""
import glob
import os

import numpy as np
import torch


class TokenShards:
    def __init__(self, data_dir: str, split: str):
        pattern = os.path.join(data_dir, f"{split}_*.bin")
        self.files = sorted(glob.glob(pattern))
        if not self.files:
            raise FileNotFoundError(f"no token shards match {pattern}; run llm4b.prepare_data first")
        self.arrays = [np.memmap(f, dtype=np.uint32, mode="r") for f in self.files]
        self.lengths = np.array([len(a) for a in self.arrays], dtype=np.int64)
        self.total = int(self.lengths.sum())

    def sample(self, rng: np.random.Generator, batch_size: int, seq_len: int):
        """Random windows of seq_len+1 tokens; shards chosen in proportion to their size."""
        shard_ids = rng.choice(len(self.arrays), size=batch_size, p=self.lengths / self.total)
        out = np.empty((batch_size, seq_len + 1), dtype=np.int64)
        for i, s in enumerate(shard_ids):
            arr = self.arrays[s]
            if len(arr) <= seq_len + 1:
                raise ValueError(f"{self.files[s]} is shorter than seq_len+1")
            start = int(rng.integers(0, len(arr) - seq_len - 1))
            out[i] = arr[start:start + seq_len + 1]
        t = torch.from_numpy(out)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()


def batch_rng(seed: int, step: int, micro: int, rank: int) -> np.random.Generator:
    """The batch for a given (step, micro-batch, GPU) is always identical, so resuming is exact."""
    return np.random.default_rng([seed, step, micro, rank])
