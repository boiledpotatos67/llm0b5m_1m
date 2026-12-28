import copy
import dataclasses
import math
import os
import re
from contextlib import nullcontext

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from llm0b_0m import ckpt
from llm0b_0m.config import get_config
from llm0b_0m.data import OnePass, TokenShards, batch_rng
from llm0b_0m.model import (MoETransformer, count_parameters, gmm_reference, grouped_experts, grouped_supported,
                         loop_experts, set_activation_checkpointing)
from llm0b_0m.train import build_optimizer, train_step

size_fields = {"name", "d_model", "n_layers", "dense_ffn_hidden", "n_heads", "n_kv_heads", "expert_hidden", "max_seq_len"}


def tiny(**kw):
    return get_config("tiny_test", **kw)


def batch(seed, rows=4, t=32, vocab=1024):
    data = torch.randint(0, vocab, (rows, t + 1), generator=torch.Generator().manual_seed(seed))
    return data[:, :-1], data[:, 1:]


def signature(cfg):
    with torch.device("meta"):
        m = MoETransformer(cfg)
    names = sorted({re.sub(r"layers\.\d+\.", "layers.N.", n) for n, _ in m.named_parameters()})
    kinds = [type(l.mlp).__name__ for l in m.layers]
    fixed = {k: v for k, v in dataclasses.asdict(cfg).items() if k not in size_fields}
    return names, kinds[0], sorted(set(kinds[1:])), fixed


def test_presets_share_one_structure():
    sigs = [signature(get_config(n)) for n in ("micro_0p1b", "mini_0p5b", "4b_a08b")]
    assert sigs[0] == sigs[1] == sigs[2]
    assert sigs[0][1] == "DenseMLP" and sigs[0][2] == ["MoE"]


@pytest.mark.parametrize("name,total,active", [("micro_0p1b", 109.2e6, 67.9e6), ("mini_0p5b", 556.0e6, 192.7e6),
                                               ("4b_a08b", 4.036e9, 0.865e9)])
def test_parameter_counts(name, total, active):
    with torch.device("meta"):
        m = MoETransformer(get_config(name))
    t, a = count_parameters(m)
    assert abs(t - total) / total < 0.01 and abs(a - active) / active < 0.01


def test_causal():
    torch.manual_seed(0)
    m = MoETransformer(tiny()).eval()
    x, _ = batch(1, rows=2)
    x2 = x.clone()
    x2[:, 10] = (x2[:, 10] + 1) % 1024
    with torch.no_grad():
        a, _ = m(x, all_logits=True)
        b, _ = m(x2, all_logits=True)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-5)
    assert not torch.allclose(a[:, 10:], b[:, 10:], atol=1e-5)


def test_router_picks_distinct_experts():
    torch.manual_seed(0)
    moe = MoETransformer(tiny()).layers[1].mlp
    w, idx, _, _ = moe.route(torch.randn(64, 96))
    assert idx.shape == (64, 8)
    assert all(len(set(r.tolist())) == 8 for r in idx)
    assert torch.allclose(w.sum(-1), torch.ones(64), atol=1e-5)


def naive_moe(moe, x):
    w, idx, _, _ = moe.route(x)
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(moe.top_k):
            e = idx[t, j]
            h = F.silu(moe.gate_proj[e] @ x[t]) * (moe.up_proj[e] @ x[t])
            out[t] += w[t, j] * (moe.down_proj[e] @ h)
    return out


@pytest.mark.parametrize("impl", ["loop", "grouped_ref"])
def test_moe_matches_naive_reference(impl):
    torch.manual_seed(0)
    moe = MoETransformer(tiny()).layers[1].mlp
    moe.impl = impl
    x = torch.randn(40, 96)
    with torch.no_grad():
        out, _, _, counts = moe(x)
        ref = naive_moe(moe, x)
    assert torch.allclose(out, ref, atol=1e-5)
    assert int(counts.sum()) == 40 * 8


def test_grouped_padding_matches_loop_with_empty_experts():
    torch.manual_seed(0)
    e, d, h = 8, 24, 16
    wg, wu, wd = torch.randn(e, h, d), torch.randn(e, h, d), torch.randn(e, d, h)
    counts = torch.tensor([0, 5, 17, 0, 1, 33, 16, 0])
    xs = torch.randn(int(counts.sum()), d, requires_grad=True)
    a = loop_experts(xs, counts, wg, wu, wd)
    b = grouped_experts(xs, counts, wg, wu, wd, mm=gmm_reference)
    assert torch.allclose(a, b, atol=1e-4)
    ga, = torch.autograd.grad(a.sum(), xs)
    gb, = torch.autograd.grad(b.sum(), xs)
    assert torch.allclose(ga, gb, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_grouped_kernel_matches_loop_on_gpu():
    dev = torch.device("cuda")
    if not grouped_supported(dev, torch.bfloat16):
        pytest.skip("grouped GEMM kernel not supported on this GPU/PyTorch")
    torch.manual_seed(0)
    e, d, h = 8, 64, 32
    wg, wu = torch.randn(e, h, d, device=dev) * 0.1, torch.randn(e, h, d, device=dev) * 0.1
    wd = torch.randn(e, d, h, device=dev) * 0.1
    counts = torch.tensor([0, 5, 17, 0, 1, 33, 16, 0], device=dev)
    xs = torch.randn(int(counts.sum()), d, device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = loop_experts(xs, counts, wg, wu, wd).float()
        b = grouped_experts(xs, counts, wg, wu, wd).float()
    assert torch.allclose(a, b, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("impl", ["loop", "grouped_ref"])
def test_every_expert_gets_gradient(impl):
    torch.manual_seed(0)
    moe = MoETransformer(tiny()).layers[1].mlp
    moe.impl = impl
    out, aux, z, _ = moe(torch.randn(512, 96))
    (out.sum() + aux + z).backward()
    for p in (moe.gate_proj, moe.up_proj, moe.down_proj):
        assert (p.grad.flatten(1).abs().sum(1) > 0).all()
    assert moe.gate.weight.grad.abs().sum() > 0


def test_uniform_router_gives_reference_losses():
    torch.manual_seed(0)
    moe = MoETransformer(tiny()).layers[1].mlp
    with torch.no_grad():
        moe.gate.weight.zero_()
        _, aux, z, _ = moe(torch.randn(256, 96))
    assert abs(aux.item() - 1.0) < 1e-5
    assert abs(z.item() - math.log(64) ** 2) < 1e-4


def test_model_memorizes_one_batch():
    torch.manual_seed(0)
    m = MoETransformer(tiny())
    opt = build_optimizer(m, 2e-3, 0.0)
    x, y = batch(0)
    first = None
    for _ in range(150):
        stats, _ = train_step(m, opt, [(x, y)], nullcontext(), None, 1.0, 2e-3)
        first = stats[1].item() if first is None else first
    assert first - stats[1].item() > 2.0


@pytest.mark.parametrize("mode", ["full", "selective"])
def test_activation_checkpointing_changes_nothing(mode):
    torch.manual_seed(0)
    a = MoETransformer(tiny())
    b = copy.deepcopy(a)
    set_activation_checkpointing(b, mode)
    x, y = batch(3)
    la, _ = a(x, y)
    lb, _ = b(x, y)
    la.backward()
    lb.backward()
    assert torch.allclose(la, lb, atol=1e-6)
    for (n, p), q in zip(a.named_parameters(), b.parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-5), n
    for x_, y_ in zip(a.layers, b.layers):
        if x_.is_moe:
            assert torch.equal(x_.mlp.count_accum, y_.mlp.count_accum)


def write_shards(tmp, per=5000, shards=2):
    for i in range(shards):
        np.arange(i * per, (i + 1) * per, dtype=np.uint32).tofile(os.path.join(tmp, f"train_{i:03d}.bin"))


def test_random_batches_are_deterministic_and_shifted(tmp_path):
    write_shards(str(tmp_path))
    ds = TokenShards(str(tmp_path), "train")
    x1, y1 = ds.sample(batch_rng(1, 5, 0, 0), 4, 16)
    x2, y2 = ds.sample(batch_rng(1, 5, 0, 0), 4, 16)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert torch.equal(x1[:, 1:], y1[:, :-1])
    assert torch.equal(y1 - x1, torch.ones_like(x1))


def test_onepass_visits_every_window_once(tmp_path):
    write_shards(str(tmp_path))
    ds = TokenShards(str(tmp_path), "train")
    s = OnePass(ds, 16, seed=3)
    firsts = sorted(int(s.get(g)[0]) for g in range(s.n))
    expected = sorted(i * 5000 + k * 16 for i in range(2) for k in range((5000 - 1) // 16))
    assert firsts == expected
    x, y = s.batch(7, 4)
    assert torch.equal(y - x, torch.ones_like(x))


def test_qwen3_tokenizer_special_tokens():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    except Exception as e:
        pytest.skip(f"tokenizer not available: {e}")
    assert len(tok) == 151669 and tok.eos_token_id == 151643
    for s in ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
              "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"]:
        assert len(tok.encode(s, add_special_tokens=False)) == 1, s
    text = "def f(x):\n    return x  # tab\there\n"
    assert tok.decode(tok.encode(text, add_special_tokens=False)) == text


def _steps(m, opt, steps):
    for s in steps:
        x, y = batch(s)
        train_step(m, opt, [(x, y)], nullcontext(), None, 1.0, 1e-3)


def _fresh(cfg):
    m = MoETransformer(cfg)
    return m, build_optimizer(m, 1e-3, 0.1)


def test_checkpoint_roundtrip_is_exact(tmp_path):
    cfg = tiny()
    torch.manual_seed(0)
    m, o = _fresh(cfg)
    _steps(m, o, range(3))
    ckpt.save_pt(str(tmp_path), 2, m, o, None, cfg, {}, keep=2)
    torch.manual_seed(1)
    m2, o2 = _fresh(cfg)
    ck = ckpt.load_pt(str(tmp_path / "latest.pt"), m2, o2)
    assert ck["step"] == 2
    for k, v in m.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), k
    for p, q in zip(m.parameters(), m2.parameters()):
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(o.state[p][key], o2.state[q][key])


def test_resumed_training_matches_uninterrupted(tmp_path):
    cfg = tiny()
    torch.manual_seed(0)
    m, o = _fresh(cfg)
    _steps(m, o, range(3))
    ckpt.save_pt(str(tmp_path), 2, m, o, None, cfg, {}, keep=2)
    _steps(m, o, range(3, 6))
    m2, o2 = _fresh(cfg)
    ckpt.load_pt(str(tmp_path / "latest.pt"), m2, o2)
    _steps(m2, o2, range(3, 6))
    m3, o3 = _fresh(cfg)
    ckpt.load_pt(str(tmp_path / "latest.pt"), m3)
    _steps(m3, o3, range(3, 6))

    def diff(a, b):
        return max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))

    assert diff(m, m2) < 1e-5
    assert diff(m, m3) > 1e-4
