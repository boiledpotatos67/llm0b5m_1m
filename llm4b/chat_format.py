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


# jinja version of render() so exported tokenizers format chats exactly like training
chat_template = r"""{%- for m in messages -%}
{%- set c = m['content'] -%}
{%- if m['role'] == 'assistant' and '</think>' in c -%}{%- set c = c.split('</think>', 1)[1].lstrip('\n') -%}{%- endif -%}
{{- '<|im_start|>' + m['role'] + '\n' + c + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- if enable_thinking is defined and not enable_thinking -%}{{- '<think>\n\n</think>\n\n' -}}{%- endif -%}
{%- endif -%}"""


def write_template(out_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(out_dir)
    tok.chat_template = chat_template
    tok.save_pretrained(out_dir)
