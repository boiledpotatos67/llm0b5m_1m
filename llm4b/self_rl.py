import hashlib
import os
import random
import re
import sys
from collections import Counter

import torch

from . import switches
from .model import set_activation_checkpointing
from .post_io import copy_ckpt, load_policy, log_incident, read_extra, save_model
from .rl import collect_group, detector_of, evaluate_dev, merge, parse_cfg, policy_update, rl_defaults
from .rl_data import TaskSampler, load_tasks
from .rollout import Logger, chat_ids, decode, load_tokenizer, make_amp, pick_device, sample, stop_ids_of
from .sandbox import run_python
from .verifiers import extract_code

forbidden = r"^\s*(import|from)\s|__\w+__|\bopen\(|\binput\(|\beval\(|\bexec\(|\bglobals\(|\blocals\(|\bgetattr\(|\bsetattr\("
proposer = ("Write a short, deterministic Python function `f(x)` and a test input `INPUT`, in one ```python code block. "
            "Use only plain Python: no imports, no randomness, no input and no files. Make the output tricky enough that "
            "predicting it needs careful step-by-step reasoning.")


def self_defaults():
    return merge(rl_defaults(), {
        "enabled": False, "mode": "code_selfplay", "steps": 30, "proposals_per_step": 4, "propose_tokens": 512,
        "propose_temperature": 1.0, "anchor_real_fraction": 0.3, "min_anchor": 1, "max_response_tokens": 512,
        "gate": {"executor_validated": True, "solve_rate_band": [0.2, 0.8], "dedup": True, "decontaminate": True},
        "circuit_breaker": {"eval_every_steps": 10, "max_heldout_drop_pts": 1.5, "max_loop_rate": 0.02,
                            "action": "disable_and_revert"},
        "sources": {"math": "gsm8k", "secure_code": "builtin", "instructions": "builtin"}})


def selfplay_task(text, run=None, timeout=2.0, max_len=1200):
    # executor-validated task: run f(INPUT) twice in the sandbox, the printed repr is the answer
    code = extract_code(text) if "```" in text else text.strip()
    if not code:
        return None, "no_code"
    if len(code) > max_len:
        return None, "too_long"
    if re.search(forbidden, code, flags=re.M):
        return None, "forbidden"
    if not re.search(r"^def f\(", code, flags=re.M) or not re.search(r"^INPUT\s*=", code, flags=re.M):
        return None, "no_f_or_input"
    run, prog, outs = run or run_python, code + "\nprint(repr(f(INPUT)))", []
    for _ in range(2):
        r = run(prog, timeout=timeout)
        if r.error:
            return None, "executor_error"
        if not r.ok:
            return None, "timeout" if r.timeout else "crashed"
        outs.append(r.stdout.strip())
    if outs[0] != outs[1]:
        return None, "nondeterministic"
    if not outs[0] or len(outs[0]) > 200:
        return None, "bad_output"
    prompt = ("What does this Python program print?\n```python\n" + prog + "\n```\n"
              "Put the exact printed output in \\boxed{}.")
    return {"id": "self_" + hashlib.sha1(code.encode()).hexdigest()[:12], "kind": "selfplay", "prompt": prompt,
            "answer": outs[0], "code": code}, "ok"


class Gate:
    def __init__(self, band=(0.2, 0.8), contaminated=None):
        self.band, self.seen, self.contaminated = tuple(band), set(), contaminated

    def accept(self, task, solve_rate):
        key = re.sub(r"\s+", "", task.get("code", task["prompt"]))
        if key in self.seen:
            return False, "duplicate"
        if self.contaminated and self.contaminated(task["prompt"]):
            return False, "contaminated"
        if not self.band[0] <= solve_rate <= self.band[1]:
            return False, "solve_rate"
        self.seen.add(key)
        return True, "ok"


class CircuitBreaker:
    def __init__(self, baseline, max_drop=1.5, max_loop_rate=0.02):
        self.baseline, self.max_drop, self.max_loop_rate = baseline, max_drop, max_loop_rate

    def check(self, score, loop_rate):
        drop = (self.baseline - score) * 100
        if drop > self.max_drop:
            return True, f"held-out drop {drop:.2f} pts > {self.max_drop}"
        if loop_rate > self.max_loop_rate:
            return True, f"loop rate {loop_rate:.3f} > {self.max_loop_rate}"
        return False, ""


def majority(answers):
    c = Counter(a for a in answers if a is not None)
    return c.most_common(1)[0][0] if c else None


def propose(model, tok, n, c, device, amp):
    p = chat_ids(tok, [{"role": "user", "content": proposer}], think=False)
    outs, _ = sample(model, p, n, c["propose_tokens"], c["propose_temperature"], 1.0, stop_ids_of(tok), device, amp)
    return [decode(tok, o) for o in outs]


def run_self_rl(model, tok, anchors, dev, c, out_dir, device="cpu", amp=None, scaler=None, sw=None, run=None,
                extra=None, seed=0):
    device = torch.device(device)
    os.makedirs(out_dir, exist_ok=True)
    log, det, gate, stats = Logger(out_dir, "self_rl_log.jsonl"), detector_of(c), Gate(c["gate"]["solve_rate_band"]), Counter()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=c["lr"], betas=(0.9, 0.95),
                            weight_decay=0.0, fused=device.type == "cuda")
    extra = dict(extra or {}, stage="self_rl")
    start, latest = os.path.join(out_dir, "start.pt"), os.path.join(out_dir, "latest.pt")
    save_model(out_dir, model, model.cfg, "start.pt", 0, extra)
    base = evaluate_dev(model, tok, dev, c, device, amp, det, run)
    cb = c["circuit_breaker"]
    breaker = CircuitBreaker(base["dev_acc"], cb["max_heldout_drop_pts"], cb["max_loop_rate"])
    log(step=-1, baseline=base["dev_acc"], baseline_loop=base["dev_loop"])
    anchor = TaskSampler(anchors, None, seed) if anchors else None
    pad = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else tok.eos_token_id
    frac = c["anchor_real_fraction"]

    def disable(step, why, kind):
        copy_ckpt(start, latest)
        with open(os.path.join(out_dir, "STOP_SELF_RL"), "w") as f:
            f.write(why + "\n")
        log_incident(out_dir, kind, step=step, why=why, action="disable_and_revert")

    for step in range(c["steps"]):
        if sw is not None:
            on, why = sw.state("self_rl")
            if not on:
                copy_ckpt(start, latest)
                log_incident(out_dir, "self_rl_switched_off", step=step, why=why, reverted_to_start=True)
                return {"stopped": why}
        groups = []
        for text in propose(model, tok, c["proposals_per_step"], c, device, amp):
            task, why = selfplay_task(text, run)
            stats[why] += 1
            if task is None:
                continue
            g = collect_group(model, tok, task, c, device, amp, det, run)
            ok, why = gate.accept(task, sum(r["correct"] for r in g["results"]) / len(g["results"]))
            stats["gate_" + why] += 1
            if ok:
                groups.append(g)
        n_anchor = round(len(groups) * frac / max(1e-6, 1 - frac)) if groups else c["min_anchor"]
        for _ in range(n_anchor if anchor else 0):
            g = collect_group(model, tok, anchor(), c, device, amp, det, run)
            if any(r["adv"] != 0 for r in g["results"]):
                groups.append(g)
        u = policy_update(model, opt, groups, c, device, amp, scaler, pad)
        log(step=step, groups=len(groups), **u, **dict(stats))
        if (step + 1) % cb["eval_every_steps"] == 0 or step == c["steps"] - 1:
            e = evaluate_dev(model, tok, dev, c, device, amp, det, run)
            tripped, why = breaker.check(e["dev_acc"], e["dev_loop"])
            log(step=step, tripped=tripped, **e)
            if tripped:
                disable(step, why, "self_rl_circuit_breaker")
                return {"stopped": "circuit_breaker", "why": why}
            save_model(out_dir, model, model.cfg, "latest.pt", step + 1, extra)
    return {"stopped": None}


def main(argv=None):
    a, cfg, keys = parse_cfg(sys.argv[1:] if argv is None else argv, "self-rl: code self-play with gate and circuit breaker")
    on, why = switches.enabled("self_rl", cfg, keys)
    if not on:
        print(f"self-rl is off ({why}); enable with --post_training.self_rl.enabled=true")
        return 0
    c = merge(self_defaults(), cfg.get("post_training", {}).get("self_rl", {}))
    dev = pick_device(a.device)
    tok_name = a.tokenizer or read_extra(a.init).get("tokenizer", "Qwen/Qwen3-0.6B-Base")
    tok = load_tokenizer(tok_name)
    anchors, dev_tasks = load_tasks(c["sources"], c["task_limit"], seed=a.seed)
    model, _ = load_policy(a.init, dev)
    set_activation_checkpointing(model, a.ac)
    amp, scaler = make_amp(dev, a.precision)
    r = run_self_rl(model, tok, anchors, dev_tasks, c, a.out, dev, amp, scaler, switches.Switches(cfg, a.out, keys),
                    extra={"tokenizer": tok_name, "parent": a.init}, seed=a.seed)
    print("self-rl finished:", r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
