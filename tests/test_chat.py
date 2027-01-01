from llm0b_0m.chat_format import render, strip_thinking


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
