im_start, im_end = "<|im_start|>", "<|im_end|>"
think_open, think_close = "<think>", "</think>"


def strip_thinking(text):
    return text.split(think_close, 1)[1].lstrip("\n") if think_close in text else text


def render(messages, think=True, add_generation_prompt=True, keep_thinking=False):
    # qwen3 chat format; chat history drops old thinking, training text keeps it
    parts = []
    for m in messages:
        content = m["content"]
        if m["role"] == "assistant" and not keep_thinking:
            content = strip_thinking(content)
        parts.append(f"{im_start}{m['role']}\n{content}{im_end}\n")
    if add_generation_prompt:
        parts.append(f"{im_start}assistant\n")
        if not think:
            parts.append(f"{think_open}\n\n{think_close}\n\n")
    return "".join(parts)
