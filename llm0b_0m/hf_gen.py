# batched generation with hugging face models: many prompts per generate call, left padded
import torch

from .chat_format import render
from .verifiers import clean


def pick_dtype(device):
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    return torch.float32


def load_hf(name, device, dtype=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype or pick_dtype(device)).to(device).eval()
    attn = getattr(m.config, "_attn_implementation", "?")
    print(f"loaded {name}: dtype {next(m.parameters()).dtype}, attention {attn}, device {device}", flush=True)
    return tok, m


def stop_ids(tok):
    ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    return sorted(i for i in ids if isinstance(i, int) and i >= 0 and i not in (tok.unk_token_id,))


@torch.no_grad()
def generate(tok, m, prompts, n=1, think=True, max_new_tokens=512, temperature=0.0, top_p=1.0, top_k=0, batch_size=64):
    # per prompt, n (text, tokens incl. stop, stopped) tuples; a prompt is a user string or a message list
    stops = stop_ids(tok)
    stop_set = set(stops)
    msgs = [p if isinstance(p, list) else [{"role": "user", "content": p}] for p in prompts]
    texts = [render(ms, think=think) for ms in msgs]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    per, out = max(1, batch_size // n), [None] * len(texts)
    limit = getattr(m.config, "max_position_embeddings", None)
    sampling = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k) if temperature > 0 else dict(do_sample=False)
    for s in range(0, len(order), per):
        idx = order[s:s + per]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
        plen = enc["input_ids"].shape[1]
        new = min(max_new_tokens, limit - plen) if limit else max_new_tokens
        g = m.generate(**enc, max_new_tokens=max(1, new), num_return_sequences=n, pad_token_id=tok.pad_token_id,
                       eos_token_id=stops, **sampling)
        for j, i in enumerate(idx):
            res = []
            for seq in g[j * n:(j + 1) * n, plen:].tolist():
                k = next((q + 1 for q, x in enumerate(seq) if x in stop_set), None)
                body = seq[:k] if k else seq
                res.append((clean(tok.decode(body, skip_special_tokens=False)), len(body), k is not None))
            out[i] = res
    return out
