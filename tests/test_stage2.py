# Tests for stage 2 pieces: source mixing, nothink rows, chat metrics, speed planning and run picking.
import json

from llm0b_0m.chat_eval import items, summarize_chat
from llm0b_0m.pipeline import check_gates, pick, plan_steps, sec_per_step
from llm0b_0m.rl_data import math_suffix
from llm0b_0m.sft import load_sources
from llm0b_0m.trace_data import nothink_rows


def test_load_sources_joins_and_shuffles(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("".join(json.dumps({"prompt": f"a{i}", "answer": "x"}) + "\n" for i in range(50)))
    b.write_text("".join(json.dumps({"prompt": f"b{i}", "answer": "y"}) + "\n" for i in range(50)))
    rows = load_sources([str(a), str(b)], 30, seed=1)
    names = [r["prompt"] for r in rows]
    assert len(rows) == 60
    assert sorted(names) == sorted([f"a{i}" for i in range(30)] + [f"b{i}" for i in range(30)])
    assert names[:30] != [f"a{i}" for i in range(30)]
    assert names == [r["prompt"] for r in load_sources([str(a), str(b)], 30, seed=1)]


def test_nothink_rows_drop_the_instruction():
    r = {"prompt": "Tom has 3 apples." + math_suffix, "thinking": "3", "answer": "The answer is \\boxed{3}."}
    assert list(nothink_rows([r])) == [{"prompt": "Tom has 3 apples.", "answer": "The answer is \\boxed{3}.",
                                        "source": "teacher_nothink"}]


def test_chat_items_and_metrics():
    its = items()
    assert any(it["math"] for it in its)
    assert any(ms["role"] == "system" for it in its for ms in it["messages"])
    rows = [{"math": False, "reply": "Hello! How can I help?", "stopped": True},
            {"math": False, "reply": "The answer is \\boxed{2}.", "stopped": True},
            {"math": True, "reply": "\\boxed{42}", "stopped": False}]
    s = summarize_chat(rows, think=False)
    assert s["boxed_in_chat"] == 0.5 and abs(s["stopped"] - 2 / 3) < 1e-9 and s["think_leak"] == 0.0
    assert check_gates(s) == ["boxed_in_chat", "stopped"]


def test_speed_and_pick(tmp_path):
    log = tmp_path / "sft_log.jsonl"
    log.write_text("".join(json.dumps({"step": s, "sec": 100 + 2.0 * s}) + "\n" for s in (0, 10, 20, 30, 39)))
    assert abs(sec_per_step(str(log)) - 2.0) < 1e-9
    assert plan_steps([str(log)], 1.0)["steps"] == 1800
    good = {"stopped": 1.0, "loop": 0.0, "boxed_in_chat": 0.0, "think_leak": 0.0, "empty": 0.0, "words": 20}
    for name, acc, chat in (("r0", 0.1, good), ("r1", 0.2, good), ("r2", 0.5, dict(good, loop=0.5))):
        d = tmp_path / name
        d.mkdir()
        (d / "gsm8k.json").write_text(json.dumps({"think": {"acc": acc, "loop_rate": 0.0}, "nothink": {"acc": 0.0}}))
        (d / "chat_summary.json").write_text(json.dumps({"nothink": chat}))
    best, table = pick([str(tmp_path / n) for n in ("r0", "r1", "r2")])
    assert best.endswith("r1") and table[2]["fails"] == ["loop"]
