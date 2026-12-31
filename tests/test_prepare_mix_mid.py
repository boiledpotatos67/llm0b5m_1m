# Tests for mid-training data: sft-consistent chat text, qa rows with filters, local files, shard writing.
import json

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from llm0b_0m.prepare_mix import chat_text, doc_iter, prepare_source
from llm0b_0m.sft import format_conversation

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "Tell me a joke."},
        {"role": "assistant", "content": "Why did the chicken cross the road?"}]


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


def test_prepare_source_from_local_files(tmp_path):
    c = tmp_path / "chat.jsonl"
    c.write_text("".join(json.dumps({"messages": msgs}) + "\n" for _ in range(50)))
    meta = prepare_source("chat", [{"path": str(c), "format": "chat", "field": "messages", "tokens": 500}],
                          tok, str(tmp_path / "data"), 100, 1e6, seed=0)
    assert meta["train_tokens"] >= 500 and meta["val_tokens"] >= 100 and meta["entries"][0]["dataset"] == str(c)
