import argparse
import copy
import json
import os
import sys
import time

import torch

from . import switches
from .loop_detector import LoopDetector, thinking_part
from .model import set_activation_checkpointing
from .post_io import copy_ckpt, load_policy, log_incident, read_extra, save_model
from .rewards import reward_version, shape_rewards
from .rl_data import TaskSampler, load_tasks
from .rollout import (Logger, autocast, chat_ids, decode, load_tokenizer, make_amp, pad_batch, pick_device, sample,
                      sample_batch, stop_ids_of, token_logprobs)
from .run_config import load_yaml, parse_value, set_path, split_overrides
from .verifiers import verify


def rl_defaults():
    return {"enabled": True, "algorithm": "dapo", "clip": {"low": 0.2, "high": 0.28}, "group_size": 8,
            "groups_per_step": 4, "rollout_tasks": 0, "dynamic_sampling": True, "max_attempts": 3,
            "token_level_loss": True, "max_response_tokens": 1024, "temperature": 1.0, "top_p": 1.0, "think": True,
            "lr": 1e-6, "updates_per_step": 2, "micro_batch": 2, "steps": 100, "max_hours": 0.0, "eval_every": 20,
            "save_every": 20, "dev_limit": 32, "eval_temperature": 0.0, "min_tests": 1, "timeout": 5.0,
            "max_executor_error": 0.01, "premature_alert": 0.3, "loop_mode": "penalize", "loop_span": 50,
            "loop_repeats": 3, "task_limit": 1000,
            "domains": {"math": {"weight": 0.35}, "code": {"weight": 0.35}, "secure_code": {"weight": 0.15},
                        "instructions": {"weight": 0.15}},
            "sources": {"math": "gsm8k", "code": "mbpp", "secure_code": "builtin", "instructions": "builtin"},
            "rewards": {}}


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def resume_key(c):
    # settings a resumed run must share with the run it continues; steps and hours may change
    return {k: v for k, v in c.items() if k not in ("steps", "max_hours")}


def grpo_advantages(rewards, mask=None, eps=1e-6):
    mask = mask or [1.0] * len(rewards)
    vals = [r for r, m in zip(rewards, mask) if m]
    if len(vals) < 2:
        return [0.0] * len(rewards)
    mu = sum(vals) / len(vals)
    sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5
    if sd < eps:
        return [0.0] * len(rewards)
    return [(r - mu) / (sd + eps) * m for r, m in zip(rewards, mask)]


def detector_of(c):
    return LoopDetector(span=c["loop_span"], repeats=c["loop_repeats"], mode=c["loop_mode"])


def add_group(results, c, detector):
    rewards, mask = shape_rewards(results, c["rewards"], penalize_loops=detector.mode != "off")
    for r, rw, m, a in zip(results, rewards, mask, grpo_advantages(rewards, mask)):
        r.update(reward=rw, mask=m, adv=a)
    return results


def score_group(task, prompt, outs, done, tok, c, detector, run=None):
    results = []
    for ids, d in zip(outs, done):
        text = decode(tok, ids)
        v = verify(task, text, run=run, min_tests=c["min_tests"], timeout=c["timeout"])
        results.append({"ids": ids, "text": text, "stopped": d, "truncated": not d, "correct": v["correct"],
                        "reason": v["reason"], "loop": detector.check(text)["loop"], "length": len(ids),
                        "executor_error": bool(v.get("executor_error"))})
    return {"task": task, "prompt": prompt, "results": add_group(results, c, detector)}


def collect_group(model, tok, task, c, device, amp, detector, run=None):
    prompt = chat_ids(tok, [{"role": "user", "content": task["prompt"]}], think=c["think"])
    outs, done = sample(model, prompt, c["group_size"], c["max_response_tokens"], c["temperature"], c["top_p"],
                        stop_ids_of(tok), device, amp)
    return score_group(task, prompt, outs, done, tok, c, detector, run)


def collect_groups(model, tok, tasks, c, device, amp, detector, run=None):
    # every task's group sampled together in one left-padded batch
    prompts = [chat_ids(tok, [{"role": "user", "content": t["prompt"]}], think=c["think"]) for t in tasks]
    outs, dones = sample_batch(model, prompts, c["group_size"], c["max_response_tokens"], c["temperature"],
                               c["top_p"], stop_ids_of(tok), device, amp)
    return [score_group(t, p, o, d, tok, c, detector, run) for t, p, o, d in zip(tasks, prompts, outs, dones)]


def policy_update(model, opt, groups, c, device, amp=None, scaler=None, pad_id=0):
    # dapo: clip-higher, token-level loss, no kl term; old log probs come from the sampling weights
    items = [(g["prompt"], r) for g in groups for r in g["results"] if r["mask"] and r["adv"] != 0 and r["ids"]]
    if not items:
        return {"loss": 0.0, "clip_frac": 0.0, "tokens": 0}
    device, mb = torch.device(device), c["micro_batch"]
    model.train()
    micros = []
    for i in range(0, len(items), mb):
        part = items[i:i + mb]
        x, y = pad_batch([p + r["ids"] for p, r in part], [len(p) for p, _ in part], pad_id, device)
        with torch.no_grad(), autocast(device, amp):
            old, _ = token_logprobs(model, x, y)
        micros.append({"x": x, "y": y, "old": old.float(), "adv": torch.tensor([r["adv"] for _, r in part], device=device)})
    n_up = max(1, min(c["updates_per_step"], len(micros)))
    lo, hi = 1 - c["clip"]["low"], 1 + c["clip"]["high"]
    params = [p for p in model.parameters() if p.requires_grad]
    tot_loss = tot_clip = tot_tok = 0.0
    for k in range(n_up):
        chunk = micros[k::n_up]
        ntok = sum((m["y"] != -100).sum().item() for m in chunk)
        for m in chunk:
            mask = (m["y"] != -100).float()
            with autocast(device, amp):
                lp, reg = token_logprobs(model, m["x"], m["y"])
            ratio = torch.exp(lp.float() - m["old"])
            a = m["adv"][:, None]
            surr = -torch.minimum(ratio * a, ratio.clamp(lo, hi) * a)
            share = mask.sum().item() / max(ntok, 1)
            loss = (surr * mask).sum() / max(ntok, 1) + reg * share
            (scaler.scale(loss) if scaler else loss).backward()
            tot_loss += loss.item()
            tot_clip += (((ratio < lo) | (ratio > hi)).float() * mask).sum().item()
            tot_tok += mask.sum().item()
        if scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
    return {"loss": tot_loss / n_up, "clip_frac": tot_clip / max(tot_tok, 1), "tokens": int(tot_tok)}


def summarize(groups):
    rs = [r for g in groups for r in g["results"]]
    n = max(len(rs), 1)
    think_len = lambda r: len(thinking_part(r["text"]).split())
    good = [think_len(r) for r in rs if r["correct"]]
    ref = sum(good) / len(good) if good else 0.0
    premature = sum((not r["correct"]) and "</think>" in r["text"] and ref > 0 and think_len(r) < 0.2 * ref for r in rs)
    return {"reward": sum(r["reward"] for r in rs) / n, "correct": sum(r["correct"] for r in rs) / n,
            "loop_rate": sum(r["loop"] for r in rs) / n, "truncated": sum(r["truncated"] for r in rs) / n,
            "length": sum(r["length"] for r in rs) / n, "premature": premature / n,
            "executor_errors": sum(r["executor_error"] for r in rs) / n}


def evaluate_dev(model, tok, dev, c, device, amp, detector, run=None):
    # held-out tasks, greedy by default, generated in one batch
    tasks = dev[:c["dev_limit"]]
    if not tasks:
        return {"dev_acc": 0.0, "dev_loop": 0.0}
    prompts = [chat_ids(tok, [{"role": "user", "content": t["prompt"]}], think=c["think"]) for t in tasks]
    outs, _ = sample_batch(model, prompts, 1, c["max_response_tokens"], c["eval_temperature"], 1.0, stop_ids_of(tok),
                           device, amp)
    ok = loops = 0
    for t, o in zip(tasks, outs):
        text = decode(tok, o[0])
        ok += verify(t, text, run=run, min_tests=c["min_tests"], timeout=c["timeout"])["correct"]
        loops += detector.check(text)["loop"]
    return {"dev_acc": ok / len(tasks), "dev_loop": loops / len(tasks)}


def write_rollouts(path, step, groups):
    with open(path, "a") as f:
        for g in groups:
            for r in g["results"]:
                f.write(json.dumps({"step": step, "task_id": g["task"].get("id"), "kind": g["task"]["kind"],
                                    "prompt": g["task"]["prompt"], "response": r["text"], "reward": r["reward"],
                                    "correct": r["correct"], "reason": r["reason"], "loop": r["loop"],
                                    "truncated": r["truncated"]}) + "\n")


def run_rl(model, tok, train, dev, c, out_dir, device="cpu", amp=None, scaler=None, sw=None, kind="rl", run=None,
           extra=None, seed=0, start=0, opt_state=None):
    device = torch.device(device)
    os.makedirs(out_dir, exist_ok=True)
    log, det = Logger(out_dir, f"{kind}_log.jsonl"), detector_of(c)
    sampler = TaskSampler(train, {k: v.get("weight", 1.0) for k, v in c["domains"].items()}, seed + start)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=c["lr"], betas=(0.9, 0.95),
                            weight_decay=0.0, fused=device.type == "cuda")
    if opt_state:
        opt.load_state_dict(opt_state)
    best_path, latest_path, score_path = (os.path.join(out_dir, f) for f in ("best.pt", "latest.pt", "best_score.json"))
    best = json.load(open(score_path))["dev_acc"] if os.path.exists(score_path) else -1.0
    extra = dict(extra or {}, stage=kind, reward_version=reward_version, rl=resume_key(c))
    pad = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else tok.eos_token_id
    t0, per_round = time.time(), max(c["groups_per_step"], c.get("rollout_tasks") or 0)
    for step in range(start, c["steps"]):
        if sw is not None:
            on, why = sw.state(kind)
            if not on:
                reverted = os.path.exists(best_path)
                if reverted:
                    copy_ckpt(best_path, latest_path)
                log_incident(out_dir, f"{kind}_switched_off", step=step, why=why, reverted_to_best=reverted)
                return {"stopped": why, "best": best}
        if c.get("max_hours") and time.time() - t0 > c["max_hours"] * 3600:
            save_model(out_dir, model, model.cfg, "latest.pt", step, extra, opt, scaler)
            print(f"{kind}: time limit reached after {step} steps; saved latest", flush=True)
            return {"stopped": "max_hours", "best": best}
        groups, tried = [], []
        for _ in range(c["max_attempts"]):
            need = c["groups_per_step"] - len(groups)
            if need <= 0:
                break
            batch = collect_groups(model, tok, [sampler() for _ in range(max(need, per_round))], c, device, amp, det, run)
            tried += batch
            useful = [g for g in batch if not c["dynamic_sampling"] or any(r["adv"] != 0 for r in g["results"])]
            groups += useful[:need]
        s = summarize(tried)
        write_rollouts(os.path.join(out_dir, "rollouts.jsonl"), step, tried)
        if s["executor_errors"] > c["max_executor_error"]:
            log_incident(out_dir, "executor_errors", step=step, rate=s["executor_errors"])
            return {"stopped": "executor_errors", "best": best}
        if s["premature"] > c["premature_alert"]:
            log_incident(out_dir, "premature_conclusion", step=step, rate=s["premature"])
        u = policy_update(model, opt, groups, c, device, amp, scaler, pad)
        log(step=step, useful=len(groups), tried=len(tried), **s, **u)
        if (step + 1) % c["eval_every"] == 0 or step == c["steps"] - 1:
            e = evaluate_dev(model, tok, dev, c, device, amp, det, run)
            log(step=step, **e)
            if e["dev_acc"] > best:
                best = e["dev_acc"]
                save_model(out_dir, model, model.cfg, "best.pt", step + 1, dict(extra, **e))
                with open(score_path + ".tmp", "w") as f:
                    json.dump({"dev_acc": best, "step": step + 1}, f)
                os.replace(score_path + ".tmp", score_path)
        if (step + 1) % c["save_every"] == 0 or step == c["steps"] - 1:
            last = step == c["steps"] - 1
            save_model(out_dir, model, model.cfg, "latest.pt", step + 1, extra, None if last else opt, None if last else scaler)
    return {"stopped": None, "best": best}


def parse_cfg(argv, desc):
    sets, rest = split_overrides(argv)
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default=None)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="auto")
    ap.add_argument("--ac", default="full", choices=["none", "selective", "full"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(rest)
    cfg = load_yaml(a.config) if a.config else {}
    for k, v in sets:
        set_path(cfg, k, parse_value(v))
    return a, cfg, [k for k, _ in sets]


def main(argv=None):
    a, cfg, keys = parse_cfg(sys.argv[1:] if argv is None else argv, "forced rl (dapo) with fixed verifiers")
    on, why = switches.enabled("rl", cfg, keys)
    if not on:
        print(f"forced rl is off ({why})")
        return 0
    c = merge(rl_defaults(), cfg.get("post_training", {}).get("rl", {}))
    dev = pick_device(a.device)
    tok_name = a.tokenizer or read_extra(a.init).get("tokenizer", "Qwen/Qwen3-0.6B-Base")
    tok = load_tokenizer(tok_name)
    train, dev_tasks = load_tasks(c["sources"], c["task_limit"], seed=a.seed)
    print(f"tasks train={len(train)} dev={len(dev_tasks)}")
    latest = os.path.join(a.out, "latest.pt")
    prev = torch.load(latest, map_location="cpu", weights_only=False, mmap=True) if os.path.exists(latest) else None
    if prev is not None and (prev.get("optimizer") is None or prev["extra"].get("rl") != resume_key(c)):
        raise SystemExit(f"{a.out} holds a finished run or one with other settings; use a new --out")
    model, _ = load_policy(latest if prev is not None else a.init, dev)
    set_activation_checkpointing(model, a.ac)
    amp, scaler = make_amp(dev, a.precision)
    if prev is not None and scaler and prev.get("scaler"):
        scaler.load_state_dict(prev["scaler"])
    if prev is not None:
        print(f"resuming from step {prev['step']}")
    sw = switches.Switches(cfg, a.out, keys)
    r = run_rl(model, tok, train, dev_tasks, c, a.out, dev, amp, scaler, sw, "rl",
               extra={"tokenizer": tok_name, "parent": a.init}, seed=a.seed,
               start=prev["step"] if prev is not None else 0, opt_state=prev["optimizer"] if prev is not None else None)
    print("rl finished:", r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
