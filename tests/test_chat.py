import torch

from llm0b_0m.chat import stream
from llm0b_0m.chat_format import render, strip_thinking
from llm0b_0m.config import get_config
from llm0b_0m.model import MoETransformer


def test_render_think_and_nothink():
    msgs = [{"role": "user", "content": "hi"}]
    assert render(msgs) == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    assert render(msgs, think=False).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_history_drops_old_thinking():
    msgs = [{"role": "user", "content": "q1"},
            {"role": "assistant", "content": "<think>\nhmm\n</think>\n\nA1"},
            {"role": "user", "content": "q2"}]
    text = render(msgs)
    assert "hmm" not in text and "A1" in text
    assert strip_thinking("no tags") == "no tags"


def test_stream_forces_close_at_budget():
    torch.manual_seed(0)
    m = MoETransformer(get_config("tiny_test")).eval()
    open_id, close_id = 1000, 1001
    out = list(stream(m, torch.tensor([[1, 2, 3]]), max_new_tokens=12, temperature=1.0, think_open=open_id,
                      think_close=close_id, close_seq=[7, close_id, 8], budget=4, thinking=True))
    first = out.index(close_id)
    assert first - out[:first].count(open_id) <= 5
