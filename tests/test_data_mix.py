import os
import subprocess
import sys

import numpy as np
import torch
import yaml

from llm0b_0m.chat_format import render
from llm0b_0m.fim import fim_join, fim_split
from llm0b_0m.mix import Mixture, quotas
from llm0b_0m.prepare_mix import encode_docs, prepare_source
from llm0b_0m.train import lr_at

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write_source(path, values, val_values):
    os.makedirs(path, exist_ok=True)
    np.asarray(values, dtype=np.uint32).tofile(os.path.join(path, "train_0000.bin"))
    np.asarray(val_values, dtype=np.uint32).tofile(os.path.join(path, "val_0000.bin"))


def three_sources(tmp):
    for i, n in enumerate("abc"):
        write_source(os.path.join(tmp, n), np.arange(4000) + i * 100000, np.arange(500) + i * 100000)
    return {"data_root": str(tmp), "sources": {"a": [], "b": [], "c": []},
            "stages": [{"name": "s1", "until": 0.5, "weights": {"a": 0.75, "b": 0.25}},
                       {"name": "s2", "until": 1.0, "weights": {"a": 0.25, "b": 0.25, "c": 0.5}}]}


def test_quotas_are_exact_and_proportional():
    assert list(quotas({"a": 0.65, "b": 0.2, "c": 0.08, "d": 0.07}, list("abcd"), 100)) == [65, 20, 8, 7]
    q = quotas({"a": 1, "b": 1, "c": 1}, list("abc"), 8)
    assert q.sum() == 8 and q.max() - q.min() <= 1


def test_mixture_follows_stages_and_visits_each_window_once(tmp_path):
    spec = three_sources(tmp_path)
    m = Mixture(spec, seq_len=16, seed=0, total_steps=10, per_step=8)
    again = Mixture(spec, seq_len=16, seed=0, total_steps=10, per_step=8)
    seen = {"a": [], "b": [], "c": []}
    for k in range(10):
        x, y = m.sample(k, list(range(8)))
        assert torch.equal(x, again.sample(k, list(range(8)))[0])
        src = ["abc"[int(v) // 100000] for v in x[:, 0]]
        counts = {n: src.count(n) for n in "abc"}
        assert counts == ({"a": 6, "b": 2, "c": 0} if k < 5 else {"a": 2, "b": 2, "c": 4})
        assert m.stage(k) == ("s1" if k < 5 else "s2")
        assert torch.equal(y[:, :-1], x[:, 1:])
        for s, row in zip(src, x):
            seen[s].append(int(row[0]))
    for firsts in seen.values():
        assert len(firsts) == len(set(firsts))


def test_ranks_and_microbatches_split_one_global_batch(tmp_path):
    m = Mixture(three_sources(tmp_path), 16, 0, 10, 8)
    world, accum, micro = 2, 2, 2
    rows = [m.sample(3, [(mi * world + rank) * micro + b for b in range(micro)])[0]
            for rank in range(world) for mi in range(accum)]
    full = m.sample(3, list(range(8)))[0]
    assert sorted(map(tuple, torch.cat(rows).tolist())) == sorted(map(tuple, full.tolist()))


def test_forced_stage_uses_only_that_mix(tmp_path):
    m = Mixture(three_sources(tmp_path), 16, 0, 4, 8, stage="s2")
    assert all(m.stage(k) == "s2" for k in range(4))


def test_fim_split_and_join():
    text = "def add(a, b):\n    return a + b\n"
    pre, suf, mid = fim_split(text, np.random.default_rng(0))
    assert pre + mid + suf == text
    ids = {"prefix": -1, "suffix": -2, "middle": -3, "eos": -4}
    enc = lambda s: [ord(c) for c in s]
    out = fim_join(enc(pre), enc(suf), enc(mid), ids)
    i, j = out.index(-2), out.index(-3)
    assert out[0] == -1 and out[-1] == -4
    assert "".join(map(chr, out[1:i])) == pre
    assert "".join(map(chr, out[i + 1:j])) == suf
    assert "".join(map(chr, out[j + 1:-1])) == mid


class FakeTok:
    eos_token_id = 0
    name_or_path = "fake"
    special = {"<|fim_prefix|>": 1, "<|fim_suffix|>": 2, "<|fim_middle|>": 3}

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[10 + ord(c) % 50 for c in t] for t in texts]}

    def convert_tokens_to_ids(self, t):
        return self.special[t]


def test_encode_docs_applies_fim_at_the_requested_rate():
    ids = {"eos": 0, "prefix": 1, "suffix": 2, "middle": 3}
    rng = np.random.default_rng(0)
    plain = encode_docs(FakeTok(), ["hello world"] * 50, ids, 0.0, rng)
    assert all(d[-1] == 0 and 1 not in d for d in plain)
    fim = encode_docs(FakeTok(), ["hello world"] * 400, ids, 0.5, rng)
    assert 0.4 < sum(d[0] == 1 for d in fim) / len(fim) < 0.6


def test_prepare_source_writes_val_then_train(tmp_path):
    docs = [f"doc number {i} with some text" for i in range(300)]
    meta = prepare_source("web", [{"dataset": "fake", "tokens": 3000}], FakeTok(), str(tmp_path), 500, 1000, 0,
                          docs_fn=lambda e, s: iter(docs))
    files = sorted(os.listdir(tmp_path / "web"))
    assert any(f.startswith("val_") for f in files) and any(f.startswith("train_") for f in files)
    assert meta["val_tokens"] >= 500 and meta["train_tokens"] >= 3000
    data = np.concatenate([np.fromfile(tmp_path / "web" / f, dtype=np.uint32) for f in files if f.startswith("train_")])
    assert data[-1] == 0


def test_render_keeps_thinking_for_training_text():
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>\nr\n</think>\n\na"}]
    assert "<think>\nr\n</think>" in render(msgs, add_generation_prompt=False, keep_thinking=True)
    assert "<think>\nr" not in render(msgs, add_generation_prompt=False)


def test_schedules():
    assert lr_at(0, 100, 1.0, 10, 0.1, "decay") == 1.0
    assert lr_at(99, 100, 1.0, 10, 0.1, "decay") < 0.02
    assert lr_at(50, 100, 1.0, 10, 0.1, "constant") == 1.0
    assert lr_at(95, 100, 1.0, 10, 0.1, "wsd") < 1.0


def run_train(args):
    cmd = [sys.executable, "-m", "llm0b_0m.train", "--preset", "tiny_test", "--device", "cpu", "--seq_len", "32",
           "--micro_batch", "2", "--global_batch_tokens", "128", "--log_every", "1", "--eval_every", "3",
           "--eval_batches", "2", "--save_every", "3", "--warmup_steps", "2"] + [str(a) for a in args]
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
    return r.stdout


def test_train_cli_resume_decay_branch_and_weights_init(tmp_path):
    data = tmp_path / "single"
    write_source(data, np.arange(6000) % 1000, np.arange(1000) % 1000)
    main = tmp_path / "main"
    out = run_train(["--data_dir", data, "--out_dir", main, "--train_tokens", 768])
    assert "step 5/6" in out and (main / "latest.pt").exists() and (main / "train_log.txt").exists()
    out = run_train(["--data_dir", data, "--out_dir", main, "--train_tokens", 1152])
    assert "resumed from step 5" in out and "step 8/9" in out
    out = run_train(["--data_dir", data, "--out_dir", tmp_path / "decay", "--train_tokens", 384,
                     "--init_from", main, "--init_mode", "full", "--schedule", "decay"])
    assert "initialized from" in out and "(full)" in out
    out = run_train(["--data_dir", data, "--out_dir", tmp_path / "w", "--train_tokens", 384,
                     "--init_from", main, "--init_mode", "weights", "--max_seq_len", 512])
    assert "(weights)" in out


def test_train_cli_with_mixture(tmp_path):
    mix_root = tmp_path / "mix"
    for i, n in enumerate("abc"):
        write_source(mix_root / n, np.arange(4000) % 300 + i * 300, np.arange(800) % 300 + i * 300)
    spec = {"data_root": str(mix_root), "sources": {"a": [], "b": [], "c": []},
            "stages": [{"name": "s1", "until": 0.5, "weights": {"a": 0.5, "b": 0.5}},
                       {"name": "s2", "until": 1.0, "weights": {"a": 0.25, "b": 0.25, "c": 0.5}}]}
    cfg = tmp_path / "mix.yaml"
    cfg.write_text(yaml.safe_dump(spec))
    out = run_train(["--mix", cfg, "--out_dir", tmp_path / "run", "--train_tokens", 768])
    assert "stage=s1" in out and "stage=s2" in out and "c=" in out
