import contextlib
import json
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import model as model_mod
from .chat_format import render


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_amp(device, precision="auto"):
    # (autocast dtype or None, grad scaler or None); t4 gets fp16 + scaler
    if device.type != "cuda" or precision == "fp32":
        return None, None
    if precision == "bf16" or (precision == "auto" and torch.cuda.get_device_capability(device)[0] >= 8):
        return torch.bfloat16, None
    return torch.float16, torch.amp.GradScaler("cuda")


def autocast(device, dtype):
    return contextlib.nullcontext() if dtype is None else torch.autocast(device.type, dtype=dtype)


class Logger:
    def __init__(self, out_dir, name):
        os.makedirs(out_dir, exist_ok=True)
        self.path, self.t0 = os.path.join(out_dir, name), time.time()

    def __call__(self, **row):
        row["sec"] = round(time.time() - self.t0, 1)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)


def load_tokenizer(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def token_id(tok, s):
    i = tok.convert_tokens_to_ids(s)
    return None if i is None or i == getattr(tok, "unk_token_id", -1) else i


def chat_ids(tok, messages, think=True):
    return tok.encode(render(messages, think=think), add_special_tokens=False)


def stop_ids_of(tok):
    ids = {tok.eos_token_id, token_id(tok, "<|im_end|>")}
    return sorted(i for i in ids if i is not None)


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False)


@torch.no_grad()
def sample(model, prompt_ids, n, max_new_tokens, temperature=1.0, top_p=1.0, stop_ids=(), device="cpu",
           amp=None, use_cache=True):
    # n samples of one prompt; returns (response ids incl. stop token, stopped flags)
    was = model.training
    model.eval()
    max_new_tokens = max(0, min(max_new_tokens, model.cfg.max_seq_len - len(prompt_ids)))
    seq = torch.tensor([list(prompt_ids)] * n, device=device)
    inp, stops = seq, set(stop_ids)
    cache = [{} for _ in model.layers] if use_cache else None
    out, done = [[] for _ in range(n)], [False] * n
    for _ in range(max_new_tokens):
        with autocast(torch.device(device), amp):
            logits, _ = model(inp if use_cache else seq, cache=cache)
        nxt = model_mod.sample_next(logits[:, -1].float(), temperature, top_p)
        for i, t in enumerate(nxt[:, 0].tolist()):
            if not done[i]:
                out[i].append(t)
                done[i] = t in stops
        if all(done):
            break
        seq, inp = torch.cat([seq, nxt], 1), nxt
    model.train(was)
    return out, done


def _lp_chunk(h, w, y):
    logits = F.linear(h, w).float()
    return logits.gather(-1, y.clamp(min=0)[:, None])[:, 0] - torch.logsumexp(logits, -1)


def chunked_logprobs(x, w, targets, chunk=1024):
    h, y = x.reshape(-1, x.size(-1)), targets.reshape(-1)
    parts = [checkpoint(_lp_chunk, h[i:i + chunk], w, y[i:i + chunk], use_reentrant=False) for i in range(0, h.size(0), chunk)]
    return torch.cat(parts).masked_fill(y == -100, 0.0).view(targets.shape)


def token_logprobs(model, idx, targets, chunk=1024):
    # per-token log p(target) plus the model's aux/z regulariser, without full logits
    box, orig = [], model_mod.chunked_cross_entropy

    def grab(x, w, y, *a, **k):
        if not box:
            box.append(chunked_logprobs(x, w, y, chunk))
        return x.new_zeros((), dtype=torch.float32)

    model_mod.chunked_cross_entropy = grab
    try:
        reg, _ = model(idx, targets)
    finally:
        model_mod.chunked_cross_entropy = orig
    if not box:
        raise RuntimeError("model.forward did not call chunked_cross_entropy")
    return box[0], reg


@torch.no_grad()
def hf_logprobs(hf, idx, targets, chunk=1024):
    h = hf.get_decoder()(input_ids=idx).last_hidden_state
    return chunked_logprobs(h, hf.get_output_embeddings().weight, targets, chunk)


def pad_batch(seqs, prompt_lens, pad_id=0, device="cpu"):
    # inputs and next-token targets; prompt and padding targets are -100
    t = max(len(s) for s in seqs) - 1
    x = torch.full((len(seqs), t), pad_id, dtype=torch.long)
    y = torch.full((len(seqs), t), -100, dtype=torch.long)
    for i, (s, p) in enumerate(zip(seqs, prompt_lens)):
        s = torch.tensor(s, dtype=torch.long)
        x[i, :len(s) - 1] = s[:-1]
        y[i, p - 1:len(s) - 1] = s[p:]
    return x.to(device), y.to(device)


@torch.no_grad()
def sample_batch(model, prompts, n, max_new_tokens, temperature=1.0, top_p=1.0, stop_ids=(), device="cpu", amp=None):
    # n samples for every prompt in one left-padded batch; returns per prompt (outputs, stopped flags)
    was = model.training
    model.eval()
    rows = [list(p) for p in prompts for _ in range(n)]
    width = max(len(x) for x in rows)
    max_new_tokens = max(0, min(max_new_tokens, model.cfg.max_seq_len - width))
    pad = torch.tensor([width - len(x) for x in rows], device=device)
    inp = torch.tensor([[0] * (width - len(x)) + x for x in rows], device=device)
    cache = [{"pad": pad} if bool(pad.any()) else {} for _ in model.layers]
    stops, out, done = set(stop_ids), [[] for _ in rows], [False] * len(rows)
    for _ in range(max_new_tokens):
        with autocast(torch.device(device), amp):
            logits, _ = model(inp, cache=cache)
        nxt = model_mod.sample_next(logits[:, -1].float(), temperature, top_p)
        for i, tok in enumerate(nxt[:, 0].tolist()):
            if not done[i]:
                out[i].append(tok)
                done[i] = tok in stops
        if all(done):
            break
        inp = nxt
    model.train(was)
    return [out[i * n:(i + 1) * n] for i in range(len(prompts))], [done[i * n:(i + 1) * n] for i in range(len(prompts))]
