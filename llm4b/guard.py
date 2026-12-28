import json
import math
import os
import time


class SpikeGuard:
    # doc 17: loss above factor x moving average for patience steps, or a broken gradient, means roll back
    def __init__(self, factor=1.5, patience=200, warmup=100, beta=0.99):
        self.factor, self.patience, self.warmup, self.beta = factor, patience, warmup, beta
        self.ema, self.n, self.bad = None, 0, 0

    def update(self, loss, hard=False):
        if hard:
            return "rollback"
        if math.isfinite(loss) and (self.ema is None or self.n < self.warmup):
            self.n += 1
            self.ema = loss if self.ema is None else self.beta * self.ema + (1 - self.beta) * loss
            return "ok"
        if not math.isfinite(loss) or loss > self.factor * self.ema:
            self.bad += 1
            return "rollback" if self.bad >= self.patience else "spike"
        self.bad = 0
        self.ema = self.beta * self.ema + (1 - self.beta) * loss
        return "ok"


def log_incident(out_dir, **kw):
    kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(out_dir, "incidents.jsonl"), "a") as f:
        f.write(json.dumps(kw) + "\n")
