import os

import pytest
import torch

from llm0b_0m.config import get_config
from llm0b_0m.model import MoETransformer


def model():
    torch.manual_seed(0)
    return MoETransformer(get_config("tiny_test")).eval()


def tokens(rows, t):
    return torch.randint(0, 1024, (rows, t), generator=torch.Generator().manual_seed(0))


def test_kv_cache_matches_full_forward():
    m, x = model(), tokens(2, 24)
    with torch.no_grad():
        full, _ = m(x, all_logits=True)
        cache = [{} for _ in m.layers]
        first, _ = m(x[:, :8], all_logits=True, cache=cache)
        assert torch.allclose(first, full[:, :8], atol=1e-4)
        for t in range(8, 24):
            step, _ = m(x[:, t:t + 1], cache=cache)
            assert torch.allclose(step[:, 0], full[:, t], atol=1e-4)


def test_chunked_prefill_matches_full_forward():
    m, x = model(), tokens(2, 24)
    with torch.no_grad():
        full, _ = m(x, all_logits=True)
        cache = [{} for _ in m.layers]
        outs = [m(x[:, i:i + 5], all_logits=True, cache=cache)[0] for i in range(0, 24, 5)]
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-4)


def test_generate_with_and_without_cache_agree():
    m, x = model(), tokens(1, 10)
    assert torch.equal(m.generate(x, 20, temperature=0), m.generate(x, 20, temperature=0, use_cache=False))


@pytest.mark.parametrize("dtype,shard_gb", [("float32", 2.0), ("bfloat16", 0.001)])
def test_export_matches_transformers(tmp_path, dtype, shard_gb):
    pytest.importorskip("transformers")
    from llm0b_0m.export_hf import check_parity, export
    m = model()
    export(m, str(tmp_path), dtype=dtype, max_shard_gb=shard_gb)
    if shard_gb < 1:
        assert os.path.exists(tmp_path / "model.safetensors.index.json")
    r = check_parity(m, str(tmp_path), dtype=dtype)
    assert r["ok"], r
