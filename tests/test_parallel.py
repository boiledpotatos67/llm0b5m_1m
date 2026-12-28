import json
import os
import signal
import socket
import subprocess
import sys

import torch

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_case(case, out, nproc=2, timeout=300):
    device = "cuda" if torch.cuda.device_count() >= nproc else "cpu"
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=1", f"--nproc_per_node={nproc}",
           "--master_addr=127.0.0.1", f"--master_port={free_port()}",
           "-m", "llm4b.dist_check", "--case", case, "--out", str(out), "--device", device]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if device == "cpu":
        env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    p = subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, start_new_session=True)
    try:
        log, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        log, _ = p.communicate()
        raise AssertionError(f"{case} timed out after {timeout}s:\n{log[-4000:]}")
    assert p.returncode == 0, log[-4000:]
    with open(os.path.join(out, f"{case}.json")) as f:
        return json.load(f)


def test_expert_parallel_matches_single_process(tmp_path):
    r = run_case("ep", tmp_path)
    assert r["ok"], r


def test_fsdp_matches_single_process(tmp_path):
    r = run_case("fsdp", tmp_path)
    assert r["ok"], r


def test_fsdp_with_expert_parallel_matches_single_process(tmp_path):
    r = run_case("fsdp_ep", tmp_path)
    assert r["ok"], r


def test_sharded_checkpoint_resume_and_offline_load(tmp_path):
    r = run_case("dcp", tmp_path)
    assert r["ok"], r
    from llm4b.ckpt import load_model
    got = load_model(str(tmp_path / "dcp_0000001")).state_dict()
    for k, v in torch.load(tmp_path / "s2.pt").items():
        assert torch.equal(got[k], v), k
