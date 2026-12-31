# Tests for multi-turn sft targets and the sft mixture builder.
import json

import pytest
from transformers import AutoTokenizer

from llm0b_0m.rollout import pad_batch
from llm0b_0m.sft import format_conversation, format_example, pad_spans
from llm0b_0m.sft_mix import build

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")


def test_every_assistant_turn_is_trained():
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello! How can I help?"},
            {"role": "user", "content": "Tell me a joke."},
            {"role": "assistant", "content": "Why did the chicken cross the road?"}]
    ex, why = format_conversation(tok, msgs, think=False)
    assert why == "ok"
    texts = [tok.decode(ex["ids"][a:b].tolist()) for a, b in ex["spans"]]
    assert texts == ["Hello! How can I help?<|im_end|>", "Why did the chicken cross the road?<|im_end|>"]


def test_single_turn_matches_format_example():
    msgs = [{"role": "user", "content": "What is 2 + 3?"},
            {"role": "assistant", "content": "<think>\n2 + 3 = 5\n</think>\n\nThe answer is \\boxed{5}."}]
    a, _ = format_example(tok, msgs, think=True)
    b, _ = format_conversation(tok, msgs, think=True)
    assert b["ids"].tolist() == a["ids"] and b["spans"] == [(a["prompt_len"], len(a["ids"]))]
    xa, ya = pad_batch([a["ids"]], [a["prompt_len"]])
    xb, yb = pad_spans([b])
    assert (xa == xb).all() and (ya == yb).all()


def test_mix_counts_epochs_and_errors(tmp_path):
    t = tmp_path / "think.jsonl"
    t.write_text("".join(json.dumps({"prompt": f"q{i}", "thinking": "t", "answer": "a"}) + "\n" for i in range(10)))
    c = tmp_path / "chat.jsonl"
    c.write_text("".join(json.dumps({"messages": [{"role": "user", "content": f"u{i}"},
                                                  {"role": "assistant", "content": "ok"}]}) + "\n" for i in range(5)))
    spec = {"conversation": [{"spec": "chat", "count": 12}],
            "tasks": [{"spec": "think_traces", "epochs": 2, "think": True}]}
    rows, summary = build(spec, {"chat": str(c), "think_traces": str(t)}, seed=0)
    assert len(rows) == 32 and sum(r["think"] for r in rows) == 20
    assert summary["categories"]["conversation"]["rows"] == 12
    assert all(r["messages"][-1]["role"] == "assistant" for r in rows)
    assert "<think>" in next(r for r in rows if r["think"])["messages"][-1]["content"]
    e = tmp_path / "empty.jsonl"
    e.write_text("")
    with pytest.raises(SystemExit):
        build({"tasks": [{"spec": "empty"}]}, {"empty": str(e)})
    with pytest.raises(SystemExit):
        build({"tasks": [{"spec": "think_traces"}]}, {})
