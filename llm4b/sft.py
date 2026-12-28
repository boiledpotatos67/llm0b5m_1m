import argparse
import json
import math
import os
import random
from collections import Counter

import torch

from .chat_format import render
from .loop_detector import LoopDetector
from .model import set_activation_checkpointing
from .post_io import load_policy, read_extra, save_model
from .rollout import Logger, autocast, load_tokenizer, make_amp, pad_batch, pick_device


def load_examples(spec, limit, seed=0):
    # local .jsonl or hub "repo:config[:split]"
    if spec.endswith(".jsonl"):
        return [json.loads(l) for l in open(spec) if l.strip()][:limit]
    from datasets import load_dataset
    repo, _, rest = spec.partition(":")
    config, _, split = rest.partition(":")
    ds = load_dataset(repo, config or None, split=split or "train", streaming=True).shuffle(seed=seed, buffer_size=10000)
    out = []
    for r in ds:
        out.append(r)
        if len(out) >= limit:
            break
    return out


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


def format_example(tok, messages, think, max_len=4096, think_budget=None, detector=None):
    # (example, "ok") or (None, filter reason)
    if not messages or messages[-1]["role"] != "assistant":
        return None, "no_assistant"
    thinking, answer = split_think(messages[-1]["content"])
    if not answer:
        return None, "no_final_answer"
    if think and not thinking:
        return None, "no_thinking"
    if think and detector is not None and detector.check(f"<think>{thinking}</think>")["loop"]:
        return None, "repeated_spans"
    if think and think_budget and len(tok.encode(thinking, add_special_tokens=False)) > think_budget:
        return None, "over_budget"
    prompt = tok.encode(render(messages[:-1], think=think), add_special_tokens=False)
    body = f"<think>\n{thinking}\n</think>\n\n{answer}" if think else answer
    ids = prompt + tok.encode(body + "<|im_end|>", add_special_tokens=False)
    if len(ids) > max_len:
        return None, "too_long"
    return {"ids": ids, "prompt_len": len(prompt)}, "ok"


def build_examples(tok, think_rows, nothink_rows, n, think_ratio=0.6, max_len=4096, think_budget=None,
                   detector=None, seed=0):
    rng, stats, out = random.Random(seed), Counter(), []
    want = {True: round(n * think_ratio), False: n - round(n * think_ratio)}
    for think, rows in ((True, think_rows), (False, nothink_rows)):
        got = 0
        for r in rows:
            if got >= want[think]:
                break
            ex, why = format_example(tok, to_messages(r), think, max_len, think_budget, detector)
            stats[f"{'think' if think else 'nothink'}_{why}"] += 1
            if ex:
                out.append(ex)
                got += 1
    rng.shuffle(out)
    return out, stats


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, p)))


def train_sft(model, examples, steps, lr=1e-5, batch_size=1, grad_accum=8, device="cpu", amp=None, scaler=None,
              warmup=None, log=None, seed=0, pad_id=0, save_fn=None, save_every=0, stop_fn=None):
    device = torch.device(device)
    rng = random.Random(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=device.type == "cuda")
    warmup = max(1, int(0.05 * steps)) if warmup is None else warmup
    order, cursor, losses = list(range(len(examples))), len(examples), []
    model.train()
    for step in range(steps):
        if stop_fn and stop_fn():
            print("stop file found, ending sft")
            break
        for g in opt.param_groups:
            g["lr"] = lr * lr_factor(step, steps, warmup)
        need = batch_size * grad_accum
        if cursor + need > len(order):
            rng.shuffle(order)
            cursor = 0
        picked = sorted((examples[i] for i in order[cursor:cursor + need]), key=lambda e: len(e["ids"]))
        cursor += need
        total = 0.0
        for m in range(grad_accum):
            chunk = picked[m * batch_size:(m + 1) * batch_size]
            if not chunk:
                continue
            x, y = pad_batch([e["ids"] for e in chunk], [e["prompt_len"] for e in chunk], pad_id, device)
            with autocast(device, amp):
                loss, parts = model(x, y)
            loss = loss / grad_accum
            (scaler.scale(loss) if scaler else loss).backward()
            total += parts["ce"].item() / grad_accum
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
            save_fn(step + 1)
    return losses


def main():
    ap = argparse.ArgumentParser(description="sft with think / nothink mix and data filters")
    ap.add_argument("--init", required=True, help="checkpoint dir or file (import_hf output or pretrain)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--think_data", default="open-r1/Mixture-of-Thoughts:all")
    ap.add_argument("--nothink_data", default="HuggingFaceTB/smoltalk:all")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--think_ratio", type=float, default=0.6)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--think_budget", type=int, default=3072)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--ac", default="full", choices=["none", "selective", "full"])
    ap.add_argument("--precision", default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = pick_device(a.device)
    tok_name = a.tokenizer or read_extra(a.init).get("tokenizer", "Qwen/Qwen3-0.6B-Base")
    tok = load_tokenizer(tok_name)
    det = LoopDetector(span=50, repeats=3)
    think_rows = load_examples(a.think_data, a.n * 3, a.seed) if a.think_ratio > 0 else []
    nothink_rows = load_examples(a.nothink_data, a.n * 2, a.seed) if a.think_ratio < 1 else []
    examples, stats = build_examples(tok, think_rows, nothink_rows, a.n, a.think_ratio, a.max_len, a.think_budget, det, a.seed)
    print("filters:", dict(stats))
    print(f"examples={len(examples)} think_ratio={a.think_ratio}")
    if not examples:
        raise SystemExit("no examples survived the filters")
    model, cfg = load_policy(a.init, dev)
    set_activation_checkpointing(model, a.ac)
    amp, scaler = make_amp(dev, a.precision)
    extra = {"tokenizer": tok_name, "stage": "sft", "parent": a.init}
    save = lambda s: save_model(a.out, model, cfg, step=s, extra=extra)
    stop = lambda: any(os.path.exists(os.path.join(a.out, f)) for f in ("STOP", "STOP_SFT"))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    train_sft(model, examples, a.steps, a.lr, a.batch_size, a.grad_accum, dev, amp, scaler, log=Logger(a.out, "sft_log.jsonl"),
              seed=a.seed, pad_id=pad, save_fn=save, save_every=a.save_every, stop_fn=stop)
    print("saved", save(a.steps))


if __name__ == "__main__":
    main()
