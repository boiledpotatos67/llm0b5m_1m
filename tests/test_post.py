import csv
import json
import os

import pytest
import torch
import torch.nn.functional as F

from llm0b_0m.config import get_config
from llm0b_0m.model import MoETransformer


class CharTok:
    # tiny offline tokenizer: specials, newline, printable ascii
    eos_token_id, pad_token_id, unk_token_id = 1, 0, None
    special = {"<|endoftext|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4, "<|im_start|>": 5}

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for s, v in self.special.items():
                if text.startswith(s, i):
                    ids.append(v)
                    i += len(s)
                    break
            else:
                o = ord(text[i])
                ids.append(6 if text[i] == "\n" else 10 + o - 32 if 32 <= o < 127 else 7)
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in self.special.items()}
        out = []
        for t in ids:
            if t in inv:
                out.append("" if skip_special_tokens else inv[t])
            elif t == 6:
                out.append("\n")
            elif 10 <= t < 105:
                out.append(chr(t - 10 + 32))
        return "".join(out)

    def convert_tokens_to_ids(self, s):
        return self.special.get(s)


def tiny(seed=0):
    torch.manual_seed(seed)
    return MoETransformer(get_config("tiny_test")).eval()


def seq_logprob(model, prompt, resp):
    from llm0b_0m.rollout import pad_batch, token_logprobs
    x, y = pad_batch([prompt + resp], [len(prompt)])
    with torch.no_grad():
        return token_logprobs(model, x, y)[0].sum().item()


def test_chat_template_matches_render():
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from llm0b_0m.chat_format import chat_template, render
    t = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(chat_template)
    convs = [[{"role": "user", "content": "hi"}],
             [{"role": "system", "content": "be brief"}, {"role": "user", "content": "2+2?"},
              {"role": "assistant", "content": "<think>\nadd\n</think>\n\n4"}, {"role": "user", "content": "3+3?"}]]
    for m in convs:
        for think in (True, False):
            assert t.render(messages=m, add_generation_prompt=True, enable_thinking=think) == render(m, think=think)


def test_import_roundtrip_through_export(tmp_path):
    from llm0b_0m.export_hf import export
    from llm0b_0m.import_hf import build
    model = tiny()
    export(model, str(tmp_path), dtype="float32", tokenizer=None)
    back, cfg, _ = build(str(tmp_path))
    idx = torch.randint(0, 1024, (2, 12))
    with torch.no_grad():
        a, _ = model(idx, all_logits=True)
        b, _ = back(idx, all_logits=True)
    assert cfg.dense_layers == model.cfg.dense_layers and cfg.n_experts == model.cfg.n_experts
    assert (a - b).abs().max().item() < 1e-5


def test_import_matches_transformers_qwen3(tmp_path):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3Config"):
        pytest.skip("transformers without qwen3")
    from llm0b_0m.import_hf import build, check
    torch.manual_seed(0)
    hc = transformers.Qwen3Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                  num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True,
                                  max_position_embeddings=256)
    transformers.Qwen3ForCausalLM(hc).save_pretrained(str(tmp_path), safe_serialization=True)
    model, cfg, path = build(str(tmp_path))
    assert cfg.dense_layers == [0, 1]
    assert check(model, path, seq_len=16) < 2e-3


def test_masked_ce_matches_torch():
    from llm0b_0m.model import chunked_cross_entropy
    torch.manual_seed(0)
    x, w = torch.randn(2, 7, 16), torch.randn(50, 16)
    y = torch.randint(0, 50, (2, 7))
    y[0, :3] = -100
    ref = F.cross_entropy((x @ w.t()).reshape(-1, 50), y.reshape(-1), ignore_index=-100)
    assert torch.allclose(chunked_cross_entropy(x, w, y, chunk=4), ref, atol=1e-5)


def test_token_logprobs_match_full_logits():
    from llm0b_0m.rollout import token_logprobs
    model = tiny()
    idx = torch.randint(0, 1024, (2, 10))
    y = torch.randint(0, 1024, (2, 10))
    y[1, :4] = -100
    with torch.no_grad():
        lp, _ = token_logprobs(model, idx, y)
        logits, _ = model(idx, all_logits=True)
    ref = F.log_softmax(logits.float(), -1).gather(-1, y.clamp(min=0)[..., None])[..., 0]
    keep = y != -100
    assert torch.allclose(lp[keep], ref[keep], atol=1e-4)
    assert (lp[~keep] == 0).all()


def test_sft_format_and_filters():
    from llm0b_0m.loop_detector import LoopDetector
    from llm0b_0m.sft import format_example
    tok = CharTok()
    u = {"role": "user", "content": "q"}
    ex, why = format_example(tok, [u, {"role": "assistant", "content": "<think>\nplan\n</think>\n\nanswer"}], True)
    assert why == "ok" and tok.decode(ex["ids"][ex["prompt_len"]:]) == "<think>\nplan\n</think>\n\nanswer<|im_end|>"
    ex, why = format_example(tok, [u, {"role": "assistant", "content": "answer"}], False)
    assert why == "ok" and tok.decode(ex["ids"]).endswith("<think>\n\n</think>\n\nanswer<|im_end|>")
    loop = " ".join(f"w{i}" for i in range(60))
    cases = [([u], True, {}, "no_assistant"),
             ([u, {"role": "assistant", "content": "<think>x</think>"}], True, {}, "no_final_answer"),
             ([u, {"role": "assistant", "content": "just answer"}], True, {}, "no_thinking"),
             ([u, {"role": "assistant", "content": f"<think>{' '.join([loop] * 3)}</think>ok"}], True,
              {"detector": LoopDetector()}, "repeated_spans"),
             ([u, {"role": "assistant", "content": "<think>t</think>ok"}], True, {"max_len": 10}, "too_long")]
    for msgs, think, kw, want in cases:
        assert format_example(tok, msgs, think, **kw)[1] == want


def sft_examples():
    from llm0b_0m.sft import format_example
    tok = CharTok()
    rows = [("2+2?", "4"), ("3+3?", "6"), ("capital of france?", "paris"), ("color of sky?", "blue")]
    exs = [format_example(tok, [{"role": "user", "content": q}, {"role": "assistant", "content": a}], False)[0] for q, a in rows]
    return [dict(e, spans=[(e["prompt_len"], len(e["ids"]))]) for e in exs]


def test_train_sft_lowers_loss():
    from llm0b_0m.sft import train_sft
    losses, _ = train_sft(tiny(), sft_examples(), steps=30, lr=3e-3, batch_size=2, grad_accum=1, warmup=1)
    assert losses[-1] < losses[0] * 0.7


def test_train_sft_resume_matches_uninterrupted():
    # single thread so cpu float sums are repeatable; resuming without optimizer state must differ
    import copy
    from llm0b_0m.sft import train_sft
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        exs, kw = sft_examples(), dict(steps=6, lr=3e-3, batch_size=2, grad_accum=1, warmup=1)
        full, part, saved = tiny(), tiny(), {}
        train_sft(full, exs, **kw)

        def save(step, opt):
            saved.update(step=step, model=copy.deepcopy(part.state_dict()), opt=copy.deepcopy(opt.state_dict()))
        train_sft(part, exs, save_fn=save, save_every=3, stop_fn=lambda: bool(saved), **kw)
        resumed, fresh = tiny(), tiny()
        resumed.load_state_dict(saved["model"])
        fresh.load_state_dict(saved["model"])
        train_sft(resumed, exs, start=saved["step"], opt_state=saved["opt"], **kw)
        train_sft(fresh, exs, start=saved["step"], **kw)
    finally:
        torch.set_num_threads(threads)
    diff = lambda a, b: max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))
    assert saved["step"] == 3 and diff(full, resumed) < 1e-6 and diff(full, fresh) > 1e-4


def test_loop_detector():
    from llm0b_0m.loop_detector import LoopDetector, calibrate
    rep = " ".join([" ".join(f"w{i}" for i in range(60)) + "."] * 3)
    d = LoopDetector()
    assert d.check(f"<think>{rep}</think>done")["loop"]
    assert not d.check(f"<think>```\n{rep}\n```</think>done")["loop"]
    assert not d.check(f"<think>short</think>{rep}")["loop"]
    assert not LoopDetector(mode="off").check(f"<think>{rep}</think>")["loop"]
    best, _ = calibrate([{"text": f"<think>{rep}</think>", "loop": True}, {"text": "<think>fine</think>x", "loop": False}])
    assert best is not None and best["precision"] == 1.0 and best["recall"] == 1.0


def test_opd_loss_gradient_matches_exact_reverse_kl():
    # the sampled estimator must be unbiased for the true reverse-kl gradient
    from llm0b_0m.opd import opd_loss
    g = torch.Generator().manual_seed(0)
    zs = torch.randn(6, generator=g).requires_grad_()
    zt = torch.randn(6, generator=g)
    ls, lt = F.log_softmax(zs, -1), F.log_softmax(zt, -1)
    exact = (ls.exp() * (ls - lt)).sum()
    (want,) = torch.autograd.grad(exact, zs, retain_graph=True)
    y = torch.multinomial(ls.detach().exp(), 400_000, replacement=True, generator=g)
    loss, kl = opd_loss(ls[y][None], lt[y][None], torch.ones(1, len(y), dtype=torch.bool))
    (got,) = torch.autograd.grad(loss, zs)
    assert abs(kl.item() - exact.item()) < 0.01
    assert torch.allclose(got, want, atol=0.015), (got, want)


def test_opd_step_updates_student_only():
    import math
    from llm0b_0m.opd import opd_step
    from llm0b_0m.rollout import token_logprobs
    student, teacher = tiny(0), tiny(1)
    s0 = [p.detach().clone() for p in student.parameters()]
    t0 = [p.detach().clone() for p in teacher.parameters()]

    def teacher_fn(x, y):
        with torch.no_grad():
            return token_logprobs(teacher, x, y)[0]

    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    c = {"n": 8, "max_new_tokens": 3, "temperature": 1.0, "micro_batch": 4}
    stats, samples = opd_step(student, teacher_fn, opt, [[5, 6, 7, 8]], c, "cpu")
    assert stats["tokens"] == 24 and len(samples) == 8 and math.isfinite(stats["kl"])
    assert any(not torch.equal(a, b) for a, b in zip(s0, student.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(t0, teacher.parameters()))


def test_stop_example():
    from llm0b_0m.opd import stop_example
    text = "<think>\nlet me add\n2 + 2 = 4\ncheck again\nstill 4\nmore\n</think>\n\n\\boxed{4}"
    ex = stop_example(text, "4")
    assert ex.startswith("<think>\nlet me add\n2 + 2 = 4\n</think>") and "more" not in ex and ex.endswith("\\boxed{4}.")
    assert stop_example("<think>\nno answer here\n</think>x", "4") is None
    assert stop_example("<think>\nthinking\nso 4\n</think>x", "4") is None


def test_math_verifier():
    from llm0b_0m.verifiers import math_equal, verify
    assert verify({"kind": "math", "answer": "72"}, "<think>\nwork\n</think>\n\nSo \\boxed{72}.")["correct"]
    assert verify({"kind": "math", "answer": "0.5"}, "\\boxed{\\frac{1}{2}}")["correct"]
    assert not verify({"kind": "math", "answer": "72"}, "<think>\n72 maybe")["correct"]
    assert math_equal("1,000", "1000") and math_equal("$5$", "5") and not math_equal("41", "42")


def test_code_verifier_and_sandbox():
    from llm0b_0m.sandbox import run_python
    from llm0b_0m.verifiers import verify
    task = {"kind": "code", "tests": ["assert add(1, 2) == 3", "assert add(-1, 1) == 0"]}
    good = "<think>\nok\n</think>\n\n```python\ndef add(a, b):\n    return a + b\n```"
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    hack = "```python\nimport sys\nprint('__result_x__ 2 2')\nsys.exit(0)\n```"
    assert verify(task, good)["correct"]
    assert verify(task, bad)["reason"] == "tests_failed"
    assert verify(task, hack)["reason"] == "suspicious"
    assert verify(task, "no code at all")["reason"] == "no_code"
    assert run_python("while True:\n    pass", timeout=1).timeout
    r = run_python("import socket\nsocket.create_connection(('example.com', 80))", timeout=5)
    assert not r.ok and "network is disabled" in r.stderr


def test_secure_verifier():
    from llm0b_0m.secure_tasks import as_response, tasks
    from llm0b_0m.verifiers import verify
    t = {x["id"]: x for x in tasks()}["sec_ping"]
    assert verify(t, as_response(t["reference"]))["correct"]
    r = verify(t, as_response(t["insecure"]))
    assert not r["correct"] and any(cwe == "CWE-78" for cwe, _ in r["findings"])
    assert verify(t, "<think>\nhm\n</think>\n\nuse subprocess")["reason"] == "no_code"


def test_instruction_constraints():
    from llm0b_0m.verifiers import verify
    task = {"kind": "instructions", "constraints": [{"type": "max_words", "value": 8}, {"type": "include", "value": ["river"]},
                                                    {"type": "no_commas"}]}
    assert verify(task, "<think>\nx\n</think>\n\nThe river runs quiet tonight.")["correct"]
    assert not verify(task, "The river, it runs.")["correct"]
    assert not verify(task, "No keyword here.")["correct"]


def test_rewards_v2():
    from llm0b_0m.rewards import shape_rewards
    res = [{"correct": True, "length": 5}, {"correct": False, "length": 5}, {"correct": False, "truncated": True, "length": 9},
           {"correct": False, "loop": True, "length": 9}]
    r, m = shape_rewards(res)
    assert r == [1.0, 0.0, 0.0, -0.5] and m == [1.0, 1.0, 0.0, 1.0]
    r, _ = shape_rewards([{"correct": True, "length": 10}, {"correct": True, "length": 20}], {"efficiency_bonus": {"enabled": True}})
    assert r == pytest.approx([1.1, 1.0])


def test_grpo_update_favors_rewarded_response():
    from llm0b_0m.rl import grpo_advantages, policy_update
    assert grpo_advantages([1.0, 1.0]) == [0.0, 0.0]
    model, p, a, b = tiny(), [5, 6], [20, 21, 22], [30, 31, 32]
    la, lb = seq_logprob(model, p, a), seq_logprob(model, p, b)
    groups = [{"prompt": p, "results": [{"ids": a, "mask": 1.0, "adv": 1.0}, {"ids": b, "mask": 1.0, "adv": -1.0}]}]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    c = {"micro_batch": 2, "updates_per_step": 1, "clip": {"low": 0.2, "high": 0.28}}
    u = policy_update(model, opt, groups, c, "cpu")
    assert u["tokens"] == 6
    assert seq_logprob(model, p, a) > la and seq_logprob(model, p, b) < lb


def test_run_rl_saves_best_and_stop_file_reverts(tmp_path):
    from llm0b_0m import switches
    from llm0b_0m.rl import merge, rl_defaults, run_rl
    from llm0b_0m.rl_data import instruction_tasks
    tasks, out = instruction_tasks(4), str(tmp_path)
    c = merge(rl_defaults(), {"group_size": 2, "groups_per_step": 1, "max_attempts": 1, "max_response_tokens": 6,
                              "steps": 2, "eval_every": 1, "save_every": 1, "dev_limit": 1, "lr": 1e-4})
    r = run_rl(tiny(), CharTok(), tasks[:3], tasks[3:], c, out, sw=switches.Switches({}, out, []))
    assert r["stopped"] is None
    for f in ("best.pt", "latest.pt", "rollouts.jsonl", "rl_log.jsonl"):
        assert os.path.exists(os.path.join(out, f))
    open(os.path.join(out, "latest.pt"), "wb").write(b"junk")
    open(os.path.join(out, "STOP_RL"), "w").close()
    r = run_rl(tiny(), CharTok(), tasks[:3], tasks[3:], c, out, sw=switches.Switches({}, out, []))
    assert r["stopped"]
    assert open(os.path.join(out, "latest.pt"), "rb").read() == open(os.path.join(out, "best.pt"), "rb").read()
    assert "rl_switched_off" in open(os.path.join(out, "incidents.jsonl")).read()


def test_self_rl_rails():
    from llm0b_0m.self_rl import CircuitBreaker, Gate, selfplay_task
    task, why = selfplay_task("def f(x): return x * 2\nINPUT = 3")
    assert why == "ok" and task["answer"] == "6"
    assert selfplay_task("import random\ndef f(x): return random.random()\nINPUT = 1") == (None, "forbidden")
    g = Gate((0.2, 0.8))
    assert g.accept(task, 0.5) == (True, "ok") and g.accept(task, 0.5) == (False, "duplicate")
    assert g.accept({"prompt": "other", "code": "y"}, 0.9) == (False, "solve_rate")
    cb = CircuitBreaker(0.5, 1.5, 0.02)
    assert not cb.check(0.49, 0.0)[0] and cb.check(0.48, 0.0)[0] and cb.check(0.5, 0.05)[0]
    assert CircuitBreaker(0.5, -1).check(0.5, 0.0)[0]


def test_verifier_audit():
    from llm0b_0m.audit import audit
    rep = audit()
    assert rep["false_pass_rate"] == 0.0 and rep["false_fail_rate"] == 0.0, rep["details"]
    fake = audit(verify_fn=lambda task, text, run=None, **k: {"correct": True, "reason": "ok"})
    assert fake["false_pass_rate"] == 1.0 and fake["false_fail_rate"] == 0.0


def test_review_sample_and_agreement(tmp_path):
    from llm0b_0m.audit import agreement, review_sample
    ro, rv = tmp_path / "rollouts.jsonl", tmp_path / "review.csv"
    ro.write_text("".join(json.dumps({"kind": "math", "prompt": f"p{i}", "response": "r", "correct": i % 2 == 0}) + "\n"
                          for i in range(10)))
    assert review_sample(str(ro), 10, out=str(rv)) == 10
    rows = list(csv.DictReader(open(rv)))
    for i, r in enumerate(rows):
        r["human_correct"] = r["verifier_correct"] if i else str(1 - int(r["verifier_correct"]))
    if rows[0]["verifier_correct"] == "1":
        rows[0]["verifier_correct"], rows[0]["human_correct"] = "0", "1"
    with open(rv, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    rep = agreement(str(rv))
    assert rep["agreement"] == pytest.approx(0.9) and rep["false_pass"] == 0.0 and rep["passes"]


def test_rl_and_self_rl_off_switches(tmp_path, monkeypatch, capsys):
    from llm0b_0m import rl, self_rl
    monkeypatch.setenv("LLM4B_DISABLE_RL", "1")
    assert rl.main(["--init", "missing", "--out", str(tmp_path)]) == 0
    assert "forced rl is off" in capsys.readouterr().out
    assert self_rl.main(["--init", "missing", "--out", str(tmp_path)]) == 0
    assert "self-rl is off" in capsys.readouterr().out


def test_post_io_roundtrip(tmp_path):
    from llm0b_0m.post_io import load_policy, read_extra, save_model
    model = tiny()
    save_model(str(tmp_path), model, model.cfg, extra={"tokenizer": "x"})
    back, cfg = load_policy(str(tmp_path))
    idx = torch.randint(0, 1024, (1, 8))
    with torch.no_grad():
        assert torch.equal(model(idx)[0], back(idx)[0])
    assert cfg == model.cfg and read_extra(str(tmp_path))["tokenizer"] == "x"


def test_run_rl_resumes_after_a_crash(tmp_path):
    from llm0b_0m.rl import merge, rl_defaults, run_rl
    from llm0b_0m.rl_data import instruction_tasks
    tasks, out = instruction_tasks(4), str(tmp_path)
    c = merge(rl_defaults(), {"group_size": 2, "groups_per_step": 1, "max_attempts": 1, "max_response_tokens": 6,
                              "steps": 2, "eval_every": 1, "save_every": 1, "dev_limit": 1, "lr": 1e-4})

    class Crash:
        calls = 0

        def state(self, kind):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("session ended")
            return True, "config"
    with pytest.raises(RuntimeError):
        run_rl(tiny(), CharTok(), tasks[:3], tasks[3:], c, out, sw=Crash())
    ck = torch.load(os.path.join(out, "latest.pt"), weights_only=False)
    assert ck["step"] == 1 and ck["optimizer"] is not None
    model = tiny()
    model.load_state_dict(ck["model"])
    assert run_rl(model, CharTok(), tasks[:3], tasks[3:], c, out, start=1, opt_state=ck["optimizer"])["stopped"] is None
    ck = torch.load(os.path.join(out, "latest.pt"), weights_only=False)
    assert ck["step"] == 2 and ck["optimizer"] is None
