# Tests for mid-training data: sft-consistent chat text, filters on message text, pii inside messages, qa rows, shards.
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from llm0b_0m.prepare_mix import chat_text, doc_iter, prepare_source
from llm0b_0m.sft import format_conversation

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "Tell me a joke."},
        {"role": "assistant", "content": "Why did the chicken cross the road?"}]


def shard_text(path):
    files = sorted(path.glob("*.bin"))
    return tok.decode(np.concatenate([np.fromfile(f, dtype=np.uint32) for f in files]).tolist())


def everyday(i):
    return [{"role": "user", "content": f"Hi! I want to start running, maybe {i + 2} km a week."},
            {"role": "assistant", "content": f"That's a good goal. Spread the {i + 2} km over three easy days."},
            {"role": "user", "content": "Should I buy special shoes first?"},
            {"role": "assistant", "content": "Comfortable running shoes help your knees, but they don't need to be expensive."},
            {"role": "user", "content": "Thanks! Any tip for staying motivated?"},
            {"role": "assistant", "content": "Write each run in a notebook and celebrate small streaks."}]


def test_chat_text_is_what_sft_trains_on():
    ex, _ = format_conversation(tok, msgs, think=False)
    ids = tok.encode(chat_text(msgs), add_special_tokens=False)
    n = len(ex["ids"])
    assert ids[:n] == ex["ids"].tolist() and tok.decode(ids[n:]) == "\n"


def test_thinking_reply_keeps_its_think_block():
    t = chat_text([{"role": "user", "content": "2+3?"}, {"role": "assistant", "content": "<think>\n2+3=5\n</think>\n\n5"}])
    assert t.endswith("<|im_start|>assistant\n<think>\n2+3=5\n</think>\n\n5<|im_end|>\n")


def test_local_qa_parquet_with_filter(tmp_path):
    p = tmp_path / "math.parquet"
    pq.write_table(pa.table({"query": ["q1", "q2", "q3"], "response": ["a1", "a2", "a3"],
                             "type": ["GSM_AnsAug", "MATH_AnsAug", "GSM_SV"]}), p)
    entry = {"path": str(p), "format": "qa", "prompt_field": "query", "answer_field": "response",
             "where": {"type": ["GSM_AnsAug", "GSM_SV"]}}
    docs = list(doc_iter(entry, 0))
    assert len(docs) == 2 and "q1" in docs[0] and "a3" in docs[1] and "q2" not in "".join(docs)
    convs = list(doc_iter(entry, 0, messages=True))
    assert convs[0] == [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]


def test_prepare_source_from_local_files(tmp_path):
    c = tmp_path / "chat.jsonl"
    c.write_text("".join(json.dumps({"messages": msgs}) + "\n" for _ in range(50)))
    meta = prepare_source("chat", [{"path": str(c), "format": "chat", "field": "messages", "tokens": 500}],
                          tok, str(tmp_path / "data"), 100, 1e6, seed=0)
    assert meta["train_tokens"] >= 500 and meta["val_tokens"] >= 100 and meta["entries"][0]["dataset"] == str(c)


def test_filters_judge_what_was_said_not_the_template(tmp_path):
    c = tmp_path / "chat.jsonl"
    c.write_text("".join(json.dumps({"messages": everyday(i)}) + "\n" for i in range(30)))
    meta = prepare_source("chat", [{"path": str(c), "format": "chat", "field": "messages", "tokens": 10**6,
                                    "clean": {"repetition": True}}], tok, str(tmp_path / "data"), 0, 1e6, seed=0)
    assert meta["entries"][0]["docs"] == 30 and meta["entries"][0]["clean"]["assistant_repetition"]["kept"] == 30


def test_pii_replaced_inside_messages_with_template_intact(tmp_path):
    c = tmp_path / "chat.jsonl"
    convo = [{"role": "user", "content": "Please send my notes to piyush.k1987@gmail.com tonight."},
             {"role": "assistant", "content": "I can't send email, but paste the notes here and I'll tidy them up."}]
    c.write_text(json.dumps({"messages": convo}) + "\n")
    prepare_source("chat", [{"path": str(c), "format": "chat", "field": "messages", "tokens": 10,
                             "clean": {"pii": True}}], tok, str(tmp_path / "data"), 0, 1e6, seed=0)
    text = shard_text(tmp_path / "data" / "chat")
    assert "piyush.k1987@gmail.com" not in text and "Please send my notes to" in text
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\nI can't send email" in text


def test_repetition_judges_only_what_the_assistant_said(tmp_path):
    para = ("Rivers shape the land over long periods of time. Water carries sand and small stones downstream, and the "
            "banks slowly change their form. Farmers settle near rivers because the soil is rich and the water is close.")
    rewrite = [{"role": "user", "content": "Fix the grammar in this paragraph:\n\n" + para},
               {"role": "assistant", "content": para}]
    looping = [{"role": "user", "content": "Give me a weekly gym plan."},
               {"role": "assistant", "content": "\n".join(["Do three sets, then rest."] * 20 + [para])}]
    c = tmp_path / "chat.jsonl"
    c.write_text("".join(json.dumps({"messages": m}) + "\n" for m in (rewrite, looping)))
    meta = prepare_source("chat", [{"path": str(c), "format": "chat", "field": "messages", "tokens": 10**6,
                                    "clean": {"repetition": True}}], tok, str(tmp_path / "data"), 0, 1e6, seed=0)
    e = meta["entries"][0]
    assert e["docs"] == 1 and e["clean"]["assistant_repetition"]["kept"] == 1
    text = shard_text(tmp_path / "data" / "chat")
    assert "Fix the grammar" in text and "Do three sets" not in text
