import argparse
import gc
import json
import math
import os
import random
import time
from collections import Counter

import numpy as np
import torch

from .chat_format import render
from .loop_detector import LoopDetector
from .model import set_activation_checkpointing
from .post_io import load_policy, read_extra, save_model
from .rollout import Logger, autocast, load_tokenizer, make_amp, pick_device


def load_examples(spec, limit, seed=0):
    # local .jsonl (first rows) or hub "repo:config[:split]" (fully shuffled, so any prefix is a fair sample)
    if spec.endswith(".jsonl"):
        return [json.loads(l) for l in open(spec) if l.strip()][:limit]
    from datasets import load_dataset
    repo, _, rest = spec.partition(":")
    config, _, split = rest.partition(":")
    ds = load_dataset(repo, config or None, split=split or "train").shuffle(seed=seed)
    return ds.select(range(min(limit, len(ds)))).to_list()


def to_messages(row):
    if "messages" in row:
        return [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
    if "conversations" in row:
        roles = {"human": "user", "gpt": "assistant", "system": "system", "user": "user", "assistant": "assistant"}
        return [{"role": roles.get(m["from"], m["from"]), "content": m["value"]} for m in row["conversations"]]
    if "prompt" in row:
        resp = row.get("response") or row.get("completion") or row.get("answer") or ""
        if row.get("thinking"):
            resp = f"<think>\n{row['thinking']}\n</think>\n\n{resp}"
        return [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": resp}]
    return []


def split_think(text):
    if "</think>" in text:
        a, b = text.split("</think>", 1)
        return a.split("<think>", 1)[-1].strip(), b.strip()
    return None, text.strip()


def check_reply(messages, think, detector=None):
    # (thinking, answer, None) or (None, None, filter reason) for the final assistant turn
    if not messages or messages[-1]["role"] != "assistant":
        return None, None, "no_assistant"
    thinking, answer = split_think(messages[-1]["content"])
    if not answer:
        return None, None, "no_final_answer"
    if think and not thinking:
        return None, None, "no_thinking"
    if think and detector is not None and detector.check(f"<think>{thinking}</think>")["loop"]:
        return None, None, "repeated_spans"
    return thinking, answer, None


def format_example(tok, messages, think, max_len=4096, detector=None):
    # (example, "ok") or (None, filter reason); only the final assistant turn is trained (dpo pairs)
    thinking, answer, why = check_reply(messages, think, detector)
    if why:
        return None, why
    prompt = tok.encode(render(messages[:-1], think=think), add_special_tokens=False)
    body = f"<think>\n{thinking}\n</think>\n\n{answer}" if think else answer
    ids = prompt + tok.encode(body + "<|im_end|>", add_special_tokens=False)
    if len(ids) > max_len:
        return None, "too_long"
    return {"ids": ids, "prompt_len": len(prompt)}, "ok"


def format_conversation(tok, messages, think, max_len=4096, detector=None):
    # every assistant turn is trained; the text is tokenized once, exactly as it is at inference
    thinking, answer, why = check_reply(messages, think, detector)
    if why:
        return None, why
    prompt = render(messages[:-1], think=think)
    body = f"<think>\n{thinking}\n</think>\n\n{answer}" if think else answer
    text = prompt + body + "<|im_end|>"
    ranges = []
    for i, m in enumerate(messages[:-1]):
        if m["role"] == "assistant":
            start = len(render(messages[:i], add_generation_prompt=False)) + len(f"<|im_start|>{m['role']}\n")
            ranges.append((start, len(render(messages[:i + 1], add_generation_prompt=False)) - 1))
    ranges.append((len(prompt), len(text)))
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if len(ids) > max_len:
        return None, "too_long"
    keep = [any(a <= o[0] < b for a, b in ranges) for o in offs]
    spans, j = [], 1
    while j < len(ids):
        if keep[j]:
            k = j
            while k < len(ids) and keep[k]:
                k += 1
            spans.append((j, k))
            j = k
        else:
            j += 1
    if not spans:
        return None, "no_trained_tokens"
    return {"ids": np.asarray(ids, dtype=np.int32), "prompt_len": spans[-1][0], "spans": spans}, "ok"


def build_mix_examples(tok, rows, max_len=4096, detector=None):
    # one example per mix row, thinking on or off as the row says; every assistant turn is trained
    stats, out = Counter(), []
    for r in rows:
        think = bool(r.get("think"))
        ex, why = format_conversation(tok, to_messages(r), think, max_len, detector)
        stats[f"{'think' if think else 'nothink'}_{why}"] += 1
        if ex:
            out.append(ex)
    return out, stats


def pad_spans(examples, pad_id=0, device="cpu"):
    # inputs and next-token targets; only tokens inside each example's trained spans get targets
    t = max(len(e["ids"]) for e in examples) - 1
    x = torch.full((len(examples), t), pad_id, dtype=torch.long)
    y = torch.full((len(examples), t), -100, dtype=torch.long)
    for i, e in enumerate(examples):
        s = torch.as_tensor(np.asarray(e["ids"]), dtype=torch.long)
        x[i, :len(s) - 1] = s[:-1]
        for a, b in e["spans"]:
            y[i, a - 1:b - 1] = s[a:b]
    return x.to(device), y.to(device)


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, p)))


def train_sft(model, examples, steps, lr=2e-4, batch_size=2, grad_accum=8, device="cpu", amp=None, scaler=None,
              warmup=None, log=None, seed=0, pad_id=0, save_fn=None, save_every=0, stop_fn=None, start=0,
              opt_state=None):
    # the loss is averaged over every trained token in the step, so how the batch is split changes nothing
    device = torch.device(device)
    rng = random.Random(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=device.type == "cuda")
    if opt_state:
        opt.load_state_dict(opt_state)
    warmup = max(1, int(0.05 * steps)) if warmup is None else warmup
    need = batch_size * grad_accum
    order, cursor, losses = list(range(len(examples))), len(examples), []

    def next_batch():
        nonlocal cursor
        if cursor + need > len(order):
            rng.shuffle(order)
            cursor = 0
        cursor += need
        return order[cursor - need:cursor]

    for _ in range(start):
        next_batch()
    model.train()
    for step in range(start, steps):
        if stop_fn and stop_fn():
            print("stop requested (stop file or --max_hours), ending sft")
            break
        for g in opt.param_groups:
            g["lr"] = lr * lr_factor(step, steps, warmup)
        picked = sorted((examples[i] for i in next_batch()), key=lambda e: len(e["ids"]))
        ntok = sum(b - a for e in picked for a, b in e["spans"])
        total = 0.0
        for m in range(0, len(picked), batch_size):
            x, y = pad_spans(picked[m:m + batch_size], pad_id, device)
            share = (y != -100).sum().item() / ntok
            with autocast(device, amp):
                loss, parts = model(x, y)
            (scaler.scale(loss * share) if scaler else loss * share).backward()
            total += parts["ce"].item() * share
        if scaler:
            scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(total)
        if log and (step % 10 == 0 or step == steps - 1):
            log(step=step, loss=total, gnorm=gn, lr=opt.param_groups[0]["lr"])
        if save_fn and save_every and (step + 1) % save_every == 0:
            save_fn(step + 1, opt)
    return losses, opt


def main():
    ap = argparse.ArgumentParser(description="sft on an sft_mix mixture; every assistant turn is trained")
    ap.add_argument("--init", required=True, help="checkpoint dir or file to start from")
    ap.add_argument("--out", required=True, help="if it holds an unfinished run with the same settings, training resumes")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--mix", required=True, help="mixture jsonl from sft_mix")
    ap.add_argument("--n", type=int, default=0, help="rows of --mix to use; 0 uses every row")
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=0, help="0 is one pass over the examples")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--ac", default="full", choices=["none", "selective", "full"])
    ap.add_argument("--precision", default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--max_hours", type=float, default=0.0, help="stop and save after this many training hours")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = pick_device(a.device)
    latest = os.path.join(a.out, "latest.pt")
    prev = torch.load(latest, map_location="cpu", weights_only=False, mmap=True) if os.path.exists(latest) else None
    if prev is not None and prev.get("optimizer") is None:
        raise SystemExit(f"{a.out} already holds a finished run; use a new --out")
    tok_name = a.tokenizer or read_extra(a.init).get("tokenizer", "Qwen/Qwen3-0.6B-Base")
    tok = load_tokenizer(tok_name)
    model, cfg = load_policy(latest if prev is not None else a.init, dev)
    examples, stats = build_mix_examples(tok, load_examples(a.mix, a.n or 10**9), min(a.max_len, cfg.max_seq_len),
                                         LoopDetector(span=50, repeats=3))
    gc.collect()
    print("filters:", dict(stats))
    print(f"examples={len(examples)} think={stats['think_ok']} nothink={stats['nothink_ok']}")
    if not examples:
        raise SystemExit("no examples survived the filters")
    steps = a.steps or math.ceil(len(examples) / (a.batch_size * a.grad_accum))
    key = {"mix": os.path.abspath(a.mix), "examples": len(examples), "steps": steps, "lr": a.lr,
           "batch_size": a.batch_size, "grad_accum": a.grad_accum, "seed": a.seed}
    if prev is not None and prev["extra"].get("resume") != key:
        raise SystemExit(f"{a.out} holds a run with other settings; use a new --out")
    set_activation_checkpointing(model, a.ac)
    amp, scaler = make_amp(dev, a.precision)
    if prev is not None and scaler and prev.get("scaler"):
        scaler.load_state_dict(prev["scaler"])
    start = prev["step"] if prev is not None else 0
    if start:
        print(f"resuming from step {start} of {steps}")
    extra = {"tokenizer": tok_name, "stage": "sft", "parent": a.init, "resume": key}
    save = lambda s, opt=None: save_model(a.out, model, cfg, step=s, extra=extra, opt=opt, scaler=scaler if opt else None)
    t0 = time.time()
    files = lambda: any(os.path.exists(os.path.join(a.out, f)) for f in ("STOP", "STOP_SFT"))
    stop = lambda: files() or (a.max_hours > 0 and time.time() - t0 > a.max_hours * 3600)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    losses, opt = train_sft(model, examples, steps, a.lr, a.batch_size, a.grad_accum, dev, amp, scaler,
                            log=Logger(a.out, "sft_log.jsonl"), seed=a.seed, pad_id=pad, save_fn=save,
                            save_every=a.save_every, stop_fn=stop, start=start,
                            opt_state=prev["optimizer"] if prev is not None else None)
    done = start + len(losses)
    print("saved", save(done, opt if done < steps else None))


if __name__ == "__main__":
    main()
