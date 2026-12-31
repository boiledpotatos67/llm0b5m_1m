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
from .rollout import Logger, autocast, load_tokenizer, make_amp, pad_batch, pick_device


def load_examples(spec, limit, seed=0):
    # local .jsonl (first rows) or hub "repo:config[:split]" (fully shuffled, so any prefix is a fair sample)
    if spec.endswith(".jsonl"):
        return [json.loads(l) for l in open(spec) if l.strip()][:limit]
    from datasets import load_dataset
    repo, _, rest = spec.partition(":")
    config, _, split = rest.partition(":")
    ds = load_dataset(repo, config or None, split=split or "train").shuffle(seed=seed)
    return ds.select(range(min(limit, len(ds)))).to_list()


def load_sources(specs, limit, seed=0):
    # several sources joined and shuffled together; each contributes up to limit rows
    rows = [r for s in specs for r in load_examples(s, limit, seed)]
    random.Random(seed).shuffle(rows)
    return rows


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


def check_reply(tok, messages, think, think_budget=None, detector=None):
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
    if think and think_budget and len(tok.encode(thinking, add_special_tokens=False)) > think_budget:
        return None, None, "over_budget"
    return thinking, answer, None


def format_example(tok, messages, think, max_len=4096, think_budget=None, detector=None):
    # (example, "ok") or (None, filter reason); only the final assistant turn is trained
    thinking, answer, why = check_reply(tok, messages, think, think_budget, detector)
    if why:
        return None, why
    prompt = tok.encode(render(messages[:-1], think=think), add_special_tokens=False)
    body = f"<think>\n{thinking}\n</think>\n\n{answer}" if think else answer
    ids = prompt + tok.encode(body + "<|im_end|>", add_special_tokens=False)
    if len(ids) > max_len:
        return None, "too_long"
    return {"ids": ids, "prompt_len": len(prompt)}, "ok"


def format_conversation(tok, messages, think, max_len=4096, think_budget=None, detector=None):
    # every assistant turn is trained; the text is tokenized once, exactly as it is at inference
    thinking, answer, why = check_reply(tok, messages, think, think_budget, detector)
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


def build_mix_examples(tok, rows, max_len=4096, think_budget=None, detector=None):
    # one example per mix row, thinking on or off as the row says; every assistant turn is trained
    stats, out = Counter(), []
    for r in rows:
        think = bool(r.get("think"))
        ex, why = format_conversation(tok, to_messages(r), think, max_len, think_budget, detector)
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
            print("stop requested (stop file or --max_hours), ending sft")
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
            if "spans" in chunk[0]:
                x, y = pad_spans(chunk, pad_id, device)
            else:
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
    ap.add_argument("--mix", default=None, help="mixture jsonl from sft_mix; replaces the think/nothink options")
    ap.add_argument("--think_data", nargs="+", default=[], help="jsonl files or hub specs with thinking traces")
    ap.add_argument("--nothink_data", nargs="+", default=["HuggingFaceTB/smol-smoltalk"])
    ap.add_argument("--n", type=int, default=4000, help="examples to use; 0 uses every row of --mix")
    ap.add_argument("--think_ratio", type=float, default=0.6)
    ap.add_argument("--think_epochs", type=int, default=1, help="passes over think examples per pass over the rest")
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
    ap.add_argument("--max_hours", type=float, default=0.0, help="stop and save after this many training hours")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = pick_device(a.device)
    tok_name = a.tokenizer or read_extra(a.init).get("tokenizer", "Qwen/Qwen3-0.6B-Base")
    tok = load_tokenizer(tok_name)
    det = LoopDetector(span=50, repeats=3)
    if a.mix:
        rows = load_examples(a.mix, a.n or 10**9)
        examples, stats = build_mix_examples(tok, rows, a.max_len, a.think_budget, det)
        del rows
        gc.collect()
        print("filters:", dict(stats))
        print(f"examples={len(examples)} think={stats['think_ok']} nothink={stats['nothink_ok']}")
    else:
        n_think = round(a.n * a.think_ratio)
        if n_think and not a.think_data:
            raise SystemExit("--think_data is required when --think_ratio > 0")
        think_rows = load_sources(a.think_data, n_think * 3, a.seed) if n_think else []
        nothink_rows = load_sources(a.nothink_data, (a.n - n_think) * 2, a.seed) if a.n > n_think else []
        think_ex, s1 = build_examples(tok, think_rows, [], n_think, 1.0, a.max_len, a.think_budget, det, a.seed)
        rest_ex, s2 = build_examples(tok, [], nothink_rows, a.n - n_think, 0.0, a.max_len, a.think_budget, det, a.seed)
        k = max(1, a.think_epochs)
        examples = think_ex * k + rest_ex
        random.Random(a.seed).shuffle(examples)
        print("filters:", dict(s1 + s2))
        print(f"examples={len(examples)} think={len(think_ex)}x{k} nothink={len(rest_ex)}")
    if not examples:
        raise SystemExit("no examples survived the filters")
    model, cfg = load_policy(a.init, dev)
    set_activation_checkpointing(model, a.ac)
    amp, scaler = make_amp(dev, a.precision)
    extra = {"tokenizer": tok_name, "stage": "sft", "parent": a.init}
    save = lambda s: save_model(a.out, model, cfg, step=s, extra=extra)
    start = time.time()
    files = lambda: any(os.path.exists(os.path.join(a.out, f)) for f in ("STOP", "STOP_SFT"))
    stop = lambda: files() or (a.max_hours > 0 and time.time() - start > a.max_hours * 3600)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    losses = train_sft(model, examples, a.steps, a.lr, a.batch_size, a.grad_accum, dev, amp, scaler,
                       log=Logger(a.out, "sft_log.jsonl"), seed=a.seed, pad_id=pad, save_fn=save,
                       save_every=a.save_every, stop_fn=stop)
    print("saved", save(len(losses)))


if __name__ == "__main__":
    main()
