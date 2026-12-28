import argparse
import os
import random
import re

import torch

from .model import set_activation_checkpointing
from .post_io import load_policy, read_extra, save_model
from .rl_data import load_tasks
from .rollout import (Logger, autocast, chat_ids, decode, hf_logprobs, load_tokenizer, make_amp, pad_batch,
                      pick_device, sample, stop_ids_of, token_logprobs)
from .verifiers import verify_math


def opd_loss(lp_s, lp_t, mask):
    # sampled reverse kl: per-token reward -(log ps - log pt) on the student's own tokens
    m = mask.float()
    n = m.sum().clamp(min=1)
    loss = ((lp_s - lp_t).detach() * lp_s * m).sum() / n
    kl = ((lp_s - lp_t).detach() * m).sum() / n
    return loss, kl


def stop_example(text, gold, min_extra_lines=2):
    # stop supervision: cut thinking right after the gold answer first appears when the model keeps going
    if "<think>" not in text or "</think>" not in text:
        return None
    lines = text.split("<think>", 1)[1].split("</think>", 1)[0].strip("\n").split("\n")
    pat = re.compile(r"(?<![\d.])" + re.escape(str(gold)) + r"(?![\d.])")
    hit = next((i for i, l in enumerate(lines) if pat.search(l)), None)
    if hit is None or len(lines) - hit - 1 < min_extra_lines:
        return None
    kept = "\n".join(lines[:hit + 1])
    return f"<think>\n{kept}\n</think>\n\nThe answer is \\boxed{{{gold}}}."


def teacher_dtype(device):
    if device.type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def hf_teacher(name, device):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=teacher_dtype(device)).to(device).eval()
    return lambda x, y: hf_logprobs(m, x, y)


def ckpt_teacher(path, device, amp=None):
    m, _ = load_policy(path, device)

    def fn(x, y):
        with torch.no_grad(), autocast(device, amp):
            return token_logprobs(m, x, y)[0]
    return fn


def opd_step(student, teacher_fn, opt, prompts, c, device, amp=None, scaler=None, stop_ids=(), pad_id=0, sft=None):
    device, samples = torch.device(device), []
    for pi, p in enumerate(prompts):
        outs, _ = sample(student, p, c["n"], c["max_new_tokens"], c["temperature"], 1.0, stop_ids, device, amp)
        samples += [(pi, o) for o in outs if o]
    if not samples:
        return None, samples
    student.train()
    seqs = [prompts[pi] + o for pi, o in samples]
    plens = [len(prompts[pi]) for pi, _ in samples]
    ntok = sum(len(o) for _, o in samples)
    kl_sum, mb = 0.0, c["micro_batch"]
    for i in range(0, len(seqs), mb):
        x, y = pad_batch(seqs[i:i + mb], plens[i:i + mb], pad_id, device)
        mask = y != -100
        lp_t = teacher_fn(x, y).float()
        with autocast(device, amp):
            lp_s, reg = token_logprobs(student, x, y)
        loss, kl = opd_loss(lp_s.float(), lp_t, mask)
        share = mask.sum().item() / ntok
        loss = (loss + reg) * share
        (scaler.scale(loss) if scaler else loss).backward()
        kl_sum += kl.item() * share
    if sft:
        x, y = pad_batch([e["ids"] for e in sft], [e["prompt_len"] for e in sft], pad_id, device)
        with autocast(device, amp):
            loss, _ = student(x, y)
        loss = loss * c.get("stop_weight", 0.5)
        (scaler.scale(loss) if scaler else loss).backward()
    params = [p for p in student.parameters() if p.requires_grad]
    if scaler:
        scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    if scaler:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()
    opt.zero_grad(set_to_none=True)
    return {"kl": kl_sum, "tokens": ntok, "stop_examples": len(sft or [])}, samples


def run_opd(student, tok, teacher_fn, tasks, c, out_dir, device, amp=None, scaler=None, extra=None, seed=0):
    device, rng = torch.device(device), random.Random(seed)
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=c["lr"], betas=(0.9, 0.95),
                            weight_decay=0.0, fused=device.type == "cuda")
    log, stops, buffer = Logger(out_dir, "opd_log.jsonl"), stop_ids_of(tok), []
    pad = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else tok.eos_token_id
    end = tok.encode("<|im_end|>", add_special_tokens=False)
    for step in range(c["steps"]):
        if any(os.path.exists(os.path.join(out_dir, f)) for f in ("STOP", "STOP_OPD")):
            print("stop file found, ending opd")
            break
        picked = [rng.choice(tasks) for _ in range(c["prompts_per_step"])]
        prompts = [chat_ids(tok, [{"role": "user", "content": t["prompt"]}], think=True) for t in picked]
        sft = buffer[:c["stop_batch"]] if c["stop_supervision"] else None
        buffer = buffer[len(sft or []):]
        stats, samples = opd_step(student, teacher_fn, opt, prompts, c, device, amp, scaler, stops, pad, sft)
        if stats is None:
            continue
        for pi, ids in samples:
            t = picked[pi]
            if c["stop_supervision"] and t["kind"] == "math":
                text = decode(tok, ids)
                if verify_math(t, text)["correct"]:
                    ex = stop_example(text, t["answer"])
                    if ex:
                        buffer.append({"ids": prompts[pi] + tok.encode(ex, add_special_tokens=False) + end,
                                       "prompt_len": len(prompts[pi])})
        log(step=step, **stats, buffer=len(buffer))
        if (step + 1) % c["save_every"] == 0 or step == c["steps"] - 1:
            save_model(out_dir, student, student.cfg, "latest.pt", step + 1, dict(extra or {}, stage="opd"))


def main():
    ap = argparse.ArgumentParser(description="on-policy distillation (reverse kl) with stop supervision")
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen3-0.6B", help="hf id or one of our checkpoints")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--math", default="gsm8k")
    ap.add_argument("--instructions", default="builtin")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--prompts_per_step", type=int, default=2)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--micro_batch", type=int, default=2)
    ap.add_argument("--stop_supervision", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--stop_batch", type=int, default=2)
    ap.add_argument("--save_every", type=int, default=25)
    ap.add_argument("--ac", default="full", choices=["none", "selective", "full"])
    ap.add_argument("--precision", default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = pick_device(a.device)
    tok_name = a.tokenizer or read_extra(a.init).get("tokenizer", "Qwen/Qwen3-0.6B-Base")
    tok = load_tokenizer(tok_name)
    sources = {k: v for k, v in (("math", a.math), ("instructions", a.instructions)) if v and v != "none"}
    tasks, _ = load_tasks(sources, 2000, seed=a.seed)
    student, _ = load_policy(a.init, dev)
    set_activation_checkpointing(student, a.ac)
    amp, scaler = make_amp(dev, a.precision)
    teacher = ckpt_teacher(a.teacher, dev, amp) if os.path.exists(a.teacher) else hf_teacher(a.teacher, dev)
    c = {k: getattr(a, k) for k in ("steps", "prompts_per_step", "n", "max_new_tokens", "temperature", "lr",
                                    "micro_batch", "stop_supervision", "stop_batch", "save_every")}
    run_opd(student, tok, teacher, tasks, c, a.out, dev, amp, scaler, {"tokenizer": tok_name, "parent": a.init,
                                                                       "teacher": a.teacher}, a.seed)
    print("opd finished; checkpoint in", a.out)


if __name__ == "__main__":
    main()
