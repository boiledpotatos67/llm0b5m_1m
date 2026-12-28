import io
import math
from contextlib import nullcontext

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from llm4b.config import get_config
from llm4b.data import TokenShards, batch_rng
from llm4b.model import MoETransformer, count_parameters
from llm4b.train import build_optimizer, train_step


def tiny(**kw):
    torch.manual_seed(0)
    return MoETransformer(get_config("tiny_test", **kw))


def layer_signature(layer):
    return (layer.is_moe,
            tuple(sorted(n for n, _ in layer.named_parameters())),
            tuple(type(m).__name__ for m in layer.modules()))


def test_micro_mini_and_4b_have_identical_structure():
    sigs = {}
    for name in ("micro_0p1b", "mini_0p5b", "4b_a08b"):
        cfg = get_config(name)
        with torch.device("meta"):
            m = MoETransformer(cfg)
        layers = [layer_signature(l) for l in m.layers]
        top = tuple(sorted(n for n, _ in m.named_parameters() if not n.startswith("layers.")))
        sigs[name] = (layers[0], set(layers[1:]), top, cfg)
    ref = sigs["4b_a08b"]
    for name, sig in sigs.items():
        assert sig[0] == ref[0] and not sig[0][0], f"{name}: layer 0 must be the same dense layer"
        assert len(sig[1]) == 1 and sig[1] == ref[1], f"{name}: MoE layers differ"
        assert sig[2] == ref[2], f"{name}: top-level modules differ"
        a, b = sig[3], ref[3]
        for f in ("vocab_size", "head_dim", "n_experts", "top_k", "qk_norm", "rope_theta",
                  "norm_topk_prob", "tie_embeddings", "rms_norm_eps", "aux_loss_coef",
                  "router_z_loss_coef", "dense_layers"):
            assert getattr(a, f) == getattr(b, f), f"{name}: {f} differs"
        assert a.n_heads // a.n_kv_heads == b.n_heads // b.n_kv_heads
        assert a.dense_ffn_hidden // a.expert_hidden == b.dense_ffn_hidden // b.expert_hidden == a.top_k


@pytest.mark.parametrize("name,total,active", [
    ("micro_0p1b", 109.2e6, 67.9e6),
    ("mini_0p5b", 556.0e6, 192.7e6),
    ("4b_a08b", 4.036e9, 0.865e9),
])
def test_parameter_counts_match_the_work_document(name, total, active):
    with torch.device("meta"):
        m = MoETransformer(get_config(name))
    t, a = count_parameters(m)
    assert abs(t - total) / total < 0.01, f"total {t:,}"
    assert abs(a - active) / active < 0.01, f"active {a:,}"


def test_attention_is_causal():
    m = tiny().eval()
    x = torch.randint(0, 1024, (2, 32))
    x2 = x.clone()
    x2[:, 20] = (x2[:, 20] + 1) % 1024
    a, _ = m(x, all_logits=True)
    b, _ = m(x2, all_logits=True)
    assert torch.allclose(a[:, :20], b[:, :20], atol=1e-5)
    assert not torch.allclose(a[:, 20:], b[:, 20:])


def test_router_picks_8_distinct_experts_with_weights_summing_to_1():
    moe = tiny().layers[1].mlp
    _, _, w, idx = moe.route(torch.randn(50, 96))
    assert idx.shape == (50, 8)
    assert all(len(set(row.tolist())) == 8 for row in idx)
    assert torch.allclose(w.sum(-1), torch.ones(50), atol=1e-6)


@torch.no_grad()
def test_moe_matches_naive_reference():
    moe = tiny().layers[1].mlp
    x = torch.randn(1, 40, 96)
    out, _, _ = moe(x)
    _, _, w, idx = moe.route(x.reshape(-1, 96))
    ref = torch.zeros(40, 96)
    for t in range(40):
        for j in range(8):
            e = idx[t, j]
            h = F.silu(moe.gate_proj[e] @ x[0, t]) * (moe.up_proj[e] @ x[0, t])
            ref[t] += w[t, j] * (moe.down_proj[e] @ h)
    assert torch.allclose(out[0], ref, atol=1e-5)


def test_every_expert_receives_gradient():
    m = tiny()
    x, y = torch.randint(0, 1024, (4, 128)), torch.randint(0, 1024, (4, 128))
    loss, _ = m(x, y)
    loss.backward()
    for layer in m.layers:
        if layer.is_moe:
            per_expert = layer.mlp.gate_proj.grad.abs().sum(dim=(1, 2))
            assert (per_expert > 0).all(), "some experts received no tokens"


def test_balancing_loss_is_1_and_z_loss_known_for_uniform_router():
    moe = tiny().layers[1].mlp
    with torch.no_grad():
        moe.gate.weight.zero_()
    _, aux, z = moe(torch.randn(1, 64, 96))
    assert abs(aux.item() - 1.0) < 1e-6
    assert abs(z.item() - math.log(64) ** 2) < 1e-4


def test_model_can_memorize_one_batch():
    m = tiny()
    opt = build_optimizer(m, 3e-3, 0.0, "cpu")
    x = torch.randint(0, 1024, (2, 64))
    y = torch.roll(x, -1, dims=1)
    first = None
    for i in range(150):
        logs = train_step(m, opt, [(x, y)], nullcontext(), None, 1.0, 3e-3)
        if i == 0:
            first = logs["ce"]
    assert logs["ce"] < first - 2.0, f"loss only went from {first:.3f} to {logs['ce']:.3f}"


def _run(steps, model, opt, data):
    return [train_step(model, opt, [data[s]], nullcontext(), None, 1.0, 1e-3)["loss"] for s in steps]


def _max_param_diff(a, b):
    return max((pa - pb).abs().max().item() for pa, pb in zip(a.parameters(), b.parameters()))


def test_checkpoint_roundtrip_is_exact():
    """Saving and loading must restore model and optimizer state bit-for-bit."""
    torch.manual_seed(1)
    data = [(torch.randint(0, 1024, (2, 32)), torch.randint(0, 1024, (2, 32))) for _ in range(3)]
    m = tiny()
    opt = build_optimizer(m, 1e-3, 0.1, "cpu")
    _run(range(3), m, opt, data)
    buf = io.BytesIO()
    torch.save({"model": m.state_dict(), "opt": opt.state_dict()}, buf)
    buf.seek(0)
    ck = torch.load(buf, weights_only=False)
    m2 = tiny()
    opt2 = build_optimizer(m2, 1e-3, 0.1, "cpu")
    m2.load_state_dict(ck["model"])
    opt2.load_state_dict(ck["opt"])
    for (name, a), b in zip(m.state_dict().items(), m2.state_dict().values()):
        assert torch.equal(a, b), name
    sa, sb = opt.state_dict()["state"], opt2.state_dict()["state"]
    assert sa.keys() == sb.keys()
    for i in sa:
        for k in sa[i]:
            assert torch.equal(torch.as_tensor(sa[i][k]), torch.as_tensor(sb[i][k])), (i, k)


def test_resumed_training_matches_uninterrupted_training():
    """CPU float math is not bit-reproducible between runs, so compare with a tight tolerance,
    and check that a broken resume (fresh optimizer) lands clearly outside it."""
    torch.manual_seed(1)
    data = [(torch.randint(0, 1024, (2, 32)), torch.randint(0, 1024, (2, 32))) for _ in range(6)]
    m = tiny()
    opt = build_optimizer(m, 1e-3, 0.1, "cpu")
    _run(range(3), m, opt, data)
    buf = io.BytesIO()
    torch.save({"model": m.state_dict(), "opt": opt.state_dict()}, buf)
    _run(range(3, 6), m, opt, data)                    # the uninterrupted run

    def resumed(load_optimizer):
        buf.seek(0)
        ck = torch.load(buf, weights_only=False)
        r = tiny()
        o = build_optimizer(r, 1e-3, 0.1, "cpu")
        r.load_state_dict(ck["model"])
        if load_optimizer:
            o.load_state_dict(ck["opt"])
        _run(range(3, 6), r, o, data)
        return r

    assert _max_param_diff(m, resumed(True)) < 1e-5     # correct resume: same path
    assert _max_param_diff(m, resumed(False)) > 1e-4    # control: broken resume is caught


def test_batches_are_deterministic_and_shifted(tmp_path):
    np.arange(10_000, dtype=np.uint32).tofile(tmp_path / "train_000.bin")
    data = TokenShards(str(tmp_path), "train")
    a = data.sample(batch_rng(1, 5, 0, 0), 4, 32)
    b = data.sample(batch_rng(1, 5, 0, 0), 4, 32)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert torch.equal(a[0][:, 1:], a[1][:, :-1])


def test_qwen3_tokenizer_has_the_tokens_we_need():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    except Exception as e:
        pytest.skip(f"could not download tokenizer: {e}")
    vocab = tok.get_vocab()
    for t in ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
              "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"]:
        assert t in vocab, f"missing special token {t}"
    assert len(tok) <= 151936
    s = "def f(x):\n    return x  # ünïcode 💡"
    assert tok.decode(tok(s, add_special_tokens=False)["input_ids"]) == s
