import math
from contextlib import nullcontext

import pytest
import torch

from llm0b_0m import parallel as par
from llm0b_0m.config import get_config
from llm0b_0m.guard import SpikeGuard
from llm0b_0m.model import MoETransformer, count_parameters, init_local
from llm0b_0m.muon import zeropower
from llm0b_0m.train import make_optimizer, train_step


def batch(seed, rows=4, t=32):
    data = torch.randint(0, 1024, (rows, t + 1), generator=torch.Generator().manual_seed(seed))
    return data[:, :-1], data[:, 1:]


def fit(cfg, optimizer="adamw", steps=60, lr=2e-3):
    torch.manual_seed(0)
    m = MoETransformer(cfg)
    opt = make_optimizer(m, optimizer, lr, 0.0)
    x, y = batch(0)
    first = last = None
    for _ in range(steps):
        stats, _ = train_step(m, opt, [(x, y)], nullcontext(), None, 1.0, lr)
        last = stats[1].item()
        first = last if first is None else first
    return m, first, last


@pytest.mark.parametrize("ablation", ["a2_mtp", "a3_sigmoid_bias", "a4_shared_expert", "a5_local_global", "a6_fine_experts"])
def test_each_ablation_trains(ablation):
    _, first, last = fit(get_config("tiny_test", ablation, sliding_window=8))
    assert math.isfinite(last) and first - last > 1.0


def test_muon_trains():
    _, first, last = fit(get_config("tiny_test"), optimizer="muon", steps=100)
    assert first - last > 1.0


def test_newton_schulz_orthogonalizes():
    torch.manual_seed(0)
    for g in (torch.randn(64, 32), torch.randn(4, 16, 48)):
        s = torch.linalg.svdvals(zeropower(g))
        assert s.min() > 0.5 and s.max() < 1.5


def test_20b_parameter_count():
    with torch.device("meta"):
        m = MoETransformer(get_config("20b_a4b"))
    t, a = count_parameters(m)
    assert abs(t - 19.68e9) / 19.68e9 < 0.01 and abs(a - 4.10e9) / 4.10e9 < 0.01


def test_mtp_is_excluded_from_parameter_count():
    with torch.device("meta"):
        base = MoETransformer(get_config("micro_0p1b"))
        mtp = MoETransformer(get_config("micro_0p1b", "a2_mtp"))
    assert count_parameters(base) == count_parameters(mtp)


def test_shared_expert_keeps_total_and_adds_active():
    with torch.device("meta"):
        m = MoETransformer(get_config("4b_a08b", "a4_shared_expert"))
    t, a = count_parameters(m)
    assert abs(t - 4.036e9) / 4.036e9 < 0.01
    assert 0.90e9 < a < 0.95e9


def test_local_attention_ignores_far_tokens():
    cfg = get_config("tiny_test", attn_pattern=["local"], sliding_window=4)
    torch.manual_seed(0)
    m = MoETransformer(cfg).eval()
    x, _ = batch(1, rows=2, t=24)
    x2 = x.clone()
    x2[:, 0] = (x2[:, 0] + 1) % 1024
    with torch.no_grad():
        a, _ = m(x, all_logits=True)
        b, _ = m(x2, all_logits=True)
    reach = cfg.n_layers * (cfg.sliding_window - 1)
    assert torch.allclose(a[:, reach + 1:], b[:, reach + 1:], atol=1e-5)
    assert not torch.allclose(a[:, :2], b[:, :2], atol=1e-5)


def test_local_attention_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    m = MoETransformer(get_config("tiny_test", "a5_local_global", sliding_window=4)).eval()
    x, _ = batch(2, rows=1, t=20)
    with torch.no_grad():
        full, _ = m(x, all_logits=True)
        cache = [{} for _ in m.layers]
        m(x[:, :6], cache=cache)
        for t in range(6, 20):
            step, _ = m(x[:, t:t + 1], cache=cache)
            assert torch.allclose(step[:, 0], full[:, t], atol=1e-4)


def test_sigmoid_router_bias_moves_toward_balance():
    torch.manual_seed(0)
    m = MoETransformer(get_config("tiny_test", "a3_sigmoid_bias"))
    moe = m.layers[1].mlp
    moe.step_counts.copy_(torch.arange(64).float())
    par.update_router_bias(m, par.Dist())
    assert moe.expert_bias[0] > 0 and moe.expert_bias[63] < 0
    assert moe.step_counts.sum() == 0


def test_mtp_adds_a_loss_and_is_dropped_from_export(tmp_path):
    pytest.importorskip("transformers")
    from llm0b_0m.export_hf import check_parity, export
    torch.manual_seed(0)
    m = MoETransformer(get_config("tiny_test", "a2_mtp"))
    x, y = batch(3)
    _, parts = m(x, y)
    assert parts["mtp"] > 0
    m.eval()
    export(m, str(tmp_path), dtype="float32")
    assert check_parity(m, str(tmp_path), dtype="float32")["ok"]


@pytest.mark.parametrize("ablation", ["a3_sigmoid_bias", "a4_shared_expert", "a5_local_global"])
def test_export_refuses_what_qwen3_cannot_load(tmp_path, ablation):
    from llm0b_0m.export_hf import export
    m = MoETransformer(get_config("tiny_test", ablation))
    with pytest.raises(ValueError):
        export(m, str(tmp_path), dtype="float32")


def test_meta_init_gives_sane_weights():
    cfg = get_config("tiny_test")
    with torch.device("meta"):
        m = MoETransformer(cfg)
    m.to_empty(device="cpu")
    init_local(m, seed=1)
    for n, p in m.named_parameters():
        assert torch.isfinite(p).all(), n
        if p.dim() == 1:
            assert torch.all(p == 1), n
    assert abs(m.embed_tokens.weight.std().item() - 0.02) < 0.002
    assert torch.all(m.layers[1].mlp.count_accum == 0)
    x, y = batch(0)
    loss, _ = m(x, y)
    assert abs(loss.item() - math.log(1024)) < 0.5


def test_spike_guard():
    g = SpikeGuard(factor=1.5, patience=3, warmup=5)
    for _ in range(10):
        assert g.update(2.0) == "ok"
    assert g.update(5.0) == "spike"
    assert g.update(5.0) == "spike"
    assert g.update(5.0) == "rollback"
    g2 = SpikeGuard(patience=3, warmup=0)
    assert g2.update(2.0) == "ok"
    assert g2.update(2.1) == "ok"
    assert g2.update(float("nan")) == "spike"
    assert g2.update(1.0, hard=True) == "rollback"
