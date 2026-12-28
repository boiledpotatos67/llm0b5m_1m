import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from llm0b_0m import run_config, switches
from llm0b_0m.ckpt import save_pt
from llm0b_0m.config import get_config
from llm0b_0m.model import MoETransformer, count_parameters
from llm0b_0m.pin import pin
from llm0b_0m.train import build_optimizer, parse_args

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base_cfg = {
    "run": {"seed": 7, "output_dir": "/tmp/x"},
    "model": {"preset": "tiny_test", "attention": {"rope_theta": "1.0e6"}, "moe": {"balancing": {"aux_loss_coef": 0.02}}},
    "ablations": {"muon": True, "mtp": True, "shared_expert": False},
    "optim": {"name": "adamw", "lr": 1.0e-3, "seq_len": 32},
    "parallel": {"fsdp": False, "activation_checkpointing": "selective"},
    "pretrain": {"total_tokens": "2.0e6", "data_dir": "/data/x"},
    "post_training": {"rl": {"enabled": True}, "self_rl": {"enabled": False}},
}


def write_cfg(tmp, data=base_cfg):
    p = tmp / "run.yaml"
    p.write_text(yaml.safe_dump(data))
    return str(p)


def test_run_config_maps_every_section(tmp_path):
    _, defaults, model, rest, unknown, keys = run_config.load(write_cfg(tmp_path), ["--lr", "5e-4"])
    assert defaults["seed"] == 7 and defaults["out_dir"] == "/tmp/x" and defaults["preset"] == "tiny_test"
    assert defaults["optimizer"] == "muon" and defaults["ablation"] == "a2_mtp"
    assert defaults["parallel"] == "ddp" and defaults["ac"] == "selective" and defaults["data_dir"] == "/data/x"
    assert model == {"rope_theta": "1.0e6", "aux_loss_coef": 0.02}
    assert rest == ["--lr", "5e-4"] and unknown == [] and keys == []


def test_flags_beat_config_and_dotted_overrides_apply(tmp_path):
    p = write_cfg(tmp_path)
    args, model, _ = parse_args(["--config", p, "--lr", "5e-4", "--optim.seq_len=64", "--model_set", "router_z_loss_coef=0.002"])
    assert args.lr == 5e-4 and args.seq_len == 64 and args.train_tokens == 2e6
    assert model == {"rope_theta": 1e6, "aux_loss_coef": 0.02, "router_z_loss_coef": 0.002}
    args, _, _ = parse_args(["--config", p])
    assert args.lr == 1e-3 and args.seq_len == 32


def test_dotted_overrides_need_a_config():
    with pytest.raises(SystemExit):
        parse_args(["--out_dir", "x", "--data_dir", "y", "--optim.lr=1e-4"])


def test_switch_precedence(tmp_path, monkeypatch):
    cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
    assert switches.Switches(cfg, str(tmp_path)).state("rl") == (True, "config")
    assert switches.Switches(cfg, str(tmp_path)).state("self_rl") == (False, "config")
    run_config.set_path(cfg, "post_training.self_rl.enabled", True)
    assert switches.Switches(cfg, str(tmp_path), ["post_training.self_rl.enabled"]).state("self_rl") == (True, "flag")
    monkeypatch.setenv("LLM4B_DISABLE_SELF_RL", "1")
    assert switches.Switches(cfg, str(tmp_path)).state("self_rl")[0] is False
    monkeypatch.delenv("LLM4B_DISABLE_SELF_RL")
    (tmp_path / "STOP_RL").write_text("")
    assert switches.Switches(cfg, str(tmp_path)).state("rl") == (False, "STOP_RL file")


@pytest.mark.parametrize("dense,moe", [("micro_dense", "micro_0p1b"), ("mini_dense", "mini_0p5b"), ("4b_dense", "4b_a08b")])
def test_dense_controls_match_moe_active_compute(dense, moe):
    with torch.device("meta"):
        dt, da = count_parameters(MoETransformer(get_config(dense)))
        _, ma = count_parameters(MoETransformer(get_config(moe)))
    assert dt == da and abs(da - ma) / ma < 0.01


def test_dense_control_exports_to_qwen3(tmp_path):
    pytest.importorskip("transformers")
    from llm0b_0m.export_hf import check_parity, export
    torch.manual_seed(0)
    m = MoETransformer(get_config("tiny_test", dense_layers=[0, 1, 2])).eval()
    export(m, str(tmp_path), dtype="float32")
    assert check_parity(m, str(tmp_path), dtype="float32")["ok"]


def test_local_attention_cache_is_bounded_and_correct():
    torch.manual_seed(0)
    m = MoETransformer(get_config("tiny_test", attn_pattern=["local", "global"], sliding_window=4)).eval()
    x = torch.randint(0, 1024, (1, 20), generator=torch.Generator().manual_seed(0))
    cache = [{} for _ in m.layers]
    with torch.no_grad():
        full, _ = m(x, all_logits=True)
        m(x[:, :6], cache=cache)
        for t in range(6, 20):
            step, _ = m(x[:, t:t + 1], cache=cache)
            assert torch.allclose(step[:, 0], full[:, t], atol=1e-4)
    for layer, c in zip(m.layers, cache):
        assert c["pos"] == 20
        assert c["k"].shape[2] == (3 if layer.self_attn.window else 20)


def test_global_balance_equals_micro_on_one_process():
    torch.manual_seed(0)
    a = MoETransformer(get_config("tiny_test"))
    b = MoETransformer(get_config("tiny_test", "a7_global_balance"))
    b.load_state_dict(a.state_dict())
    x = torch.randint(0, 1024, (2, 32), generator=torch.Generator().manual_seed(1))
    assert torch.allclose(a(x, x)[0], b(x, x)[0])


def test_pinned_checkpoint_survives_pruning(tmp_path):
    cfg = get_config("tiny_test")
    m = MoETransformer(cfg)
    o = build_optimizer(m, 1e-3, 0.1)
    save_pt(str(tmp_path), 1, m, o, None, cfg, {}, keep=1)
    dst = pin(str(tmp_path), 1, "G1")
    save_pt(str(tmp_path), 2, m, o, None, cfg, {}, keep=1)
    assert not (tmp_path / "step_0000001.pt").exists() and os.path.exists(dst)
    assert os.path.basename(dst) == "G1_step_0000001.pt"
    assert os.path.basename(pin(str(tmp_path), None, "latest")) == "latest_step_0000002.pt"


def test_bench_runs_on_cpu():
    r = subprocess.run([sys.executable, "-m", "llm0b_0m.bench", "--preset", "tiny_test", "--seq_len", "32",
                        "--micro_batch", "2", "--iters", "1", "--device", "cpu"],
                       cwd=root, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "tok/s" in r.stdout


def test_train_from_yaml_config(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (np.arange(6000, dtype=np.uint32) % 1000).tofile(data / "train_0000.bin")
    (np.arange(1000, dtype=np.uint32) % 1000).tofile(data / "val_0000.bin")
    spec = {"run": {"seed": 3, "output_dir": str(tmp_path / "run")}, "model": {"preset": "tiny_test"},
            "optim": {"lr": 1.0e-3, "seq_len": 32, "micro_batch": 2, "global_batch_tokens": 128, "warmup_steps": 2},
            "parallel": {"fsdp": False}, "pretrain": {"total_tokens": 768, "data_dir": str(data)},
            "logging": {"log_every": 1, "eval_every": 3, "eval_batches": 2, "save_every": 3, "pin_steps": "2"},
            "post_training": {"rl": {"enabled": True}}}
    p = tmp_path / "run.yaml"
    p.write_text(yaml.safe_dump(spec))
    r = subprocess.run([sys.executable, "-m", "llm0b_0m.train", "--config", str(p), "--device", "cpu"],
                       cwd=root, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
    assert "step 5/6" in r.stdout
    assert (tmp_path / "run" / "config_resolved.yaml").exists()
    assert (tmp_path / "run" / "pinned" / "auto_step_0000002.pt").exists()
