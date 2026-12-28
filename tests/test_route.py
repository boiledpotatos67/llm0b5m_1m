import torch

from llm0b_0m.config import get_config
from llm0b_0m.model import MoETransformer
from llm0b_0m.route_check import layer_stats, verdict


def test_layer_stats_one_row_per_moe_layer():
    torch.manual_seed(0)
    model = MoETransformer(get_config("tiny_test")).eval()
    rows = layer_stats(model, torch.randint(0, 1024, (4, 32)), batch=2)
    assert [r["layer"] for r in rows] == [1, 2]
    assert all(r["max_over_mean"] >= 1.0 >= r["min_over_mean"] >= 0.0 and r["verdict"] in ("ok", "watch", "unhealthy") for r in rows)
    assert not model.training


def test_verdict_thresholds():
    assert verdict({"max_over_mean": 1.8, "min_over_mean": 0.3}) == "ok"
    assert verdict({"max_over_mean": 2.9, "min_over_mean": 0.3}) == "watch"
    assert verdict({"max_over_mean": 3.2, "min_over_mean": 0.3}) == "unhealthy"
    assert verdict({"max_over_mean": 1.5, "min_over_mean": 0.05}) == "unhealthy"
