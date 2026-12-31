#!/usr/bin/env bash
# update_step32.sh: dpo with a frozen reference model, tests, and a dpo rehearsal script
set -euo pipefail
cd "$(dirname "$0")"

cat > llm0b_0m/dpo.py <<'EOF'
import argparse
import copy
import os
import random
import time

import torch
import torch.nn.functional as F

from .model import set_activation_checkpointing
from .post_io import load_policy, read_extra, save_model
from .rollout import Logger, autocast, load_tokenizer, make_amp, pad_batch, pick_device, token_logprobs
from .sft import format_example, load_examples, lr_factor, to_messages


def pair_example(tok, row, max_len=2048):
    # (chosen, rejected) examples that share one prompt, or None; replies are trained with thinking off
    chosen = to_messages({"messages": row["chosen"]})
    rejected = to_messages({"messages": row["rejected"]})
    if not chosen or not rejected or chosen[:-1] != rejected[:-1]:
        return None
    a, _ = format_example(tok, chosen, False, max_len)
    b, _ = format_example(tok, rejected, False, max_len)
    if a is None or b is None or a["ids"] == b["ids"]:
        return None
    return a, b


def build_pairs(tok, rows, max_len=2048):
    return [p for p in (pair_example(tok, r, max_len) for r in rows) if p]


def seq_logps(model, examples, pad_id, device, amp):
    # summed log prob of each example's reply tokens, plus the model's router regulariser
    x, y = pad_batch([e["ids"] for e in examples], [e["prompt_len"] for e in examples], pad_id, device)
    with autocast(device, amp):
        lp, reg = token_logprobs(model, x, y)
    return lp.float().sum(-1), reg


def dpo_loss(pc, pr, rc, rr, beta):
    # standard dpo: -log sigmoid(beta * (policy margin - reference margin)); also reward accuracy and margin
    z = beta * ((pc - rc) - (pr - rr))
    return -F.logsigmoid(z).mean(), (z > 0).float().mean(), (z / beta).mean()


@torch.no_grad()
def evaluate_pairs(model, ref, pairs, beta, pad_id, device, amp, batch_size=4):
    model.eval()
    acc_sum = margin_sum = 0.0
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        seqs, k = [a for a, _ in chunk] + [b for _, b in chunk], len(chunk)
        lp, _ = seq_logps(model, seqs, pad_id, device, amp)
        rl, _ = seq_logps(ref, seqs, pad_id, device, amp)
        _, acc, margin = dpo_loss(lp[:k], lp[k:], rl[:k], rl[k:], beta)
        acc_sum += acc.item() * k
        margin_sum += margin.item() * k
    model.train()
    n = max(len(pairs), 1)
    return {"dev_acc": acc_sum / n, "dev_margin": margin_sum / n}


def train_dpo(model, ref, pairs, steps, lr=1e-6, beta=0.1, batch_size=4, grad_accum=8, device="cpu", amp=None,
              scaler=None, pad_id=0, log=None, seed=0, save_fn=None, save_every=0, stop_fn=None, dev=None,
              eval_every=0):
    device, rng = torch.device(device), random.Random(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=device.type == "cuda")
    warmup = max(1, int(0.1 * steps))
    order, cursor, done = list(range(len(pairs))), len(pairs), 0
    model.train()
    for step in range(steps):
        if stop_fn and stop_fn():
            print("stop requested (stop file or --max_hours), ending dpo")
            break
        for g in opt.param_groups:
            g["lr"] = lr * lr_factor(step, steps, warmup)
        need = batch_size * grad_accum
        if cursor + need > len(order):
            rng.shuffle(order)
            cursor = 0
        picked = [pairs[i] for i in order[cursor:cursor + need]]
        cursor += need
        tot = {"loss": 0.0, "acc": 0.0, "margin": 0.0}
        for m in range(grad_accum):
            chunk = picked[m * batch_size:(m + 1) * batch_size]
            if not chunk:
                continue
            seqs, k = [a for a, _ in chunk] + [b for _, b in chunk], len(chunk)
            with torch.no_grad():
                rl, _ = seq_logps(ref, seqs, pad_id, device, amp)
            lp, reg = seq_logps(model, seqs, pad_id, device, amp)
            loss, acc, margin = dpo_loss(lp[:k], lp[k:], rl[:k], rl[k:], beta)
            total = (loss + reg) / grad_accum
            (scaler.scale(total) if scaler else total).backward()
            for key, v in (("loss", loss), ("acc", acc), ("margin", margin)):
                tot[key] += v.item() / grad_accum
        if scaler:
            scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        done = step + 1
        if log and (step % 10 == 0 or step == steps - 1):
            log(step=step, **tot, gnorm=gn, lr=opt.param_groups[0]["lr"])
        if log and dev and eval_every and done % eval_every == 0:
            log(step=step, **evaluate_pairs(model, ref, dev, beta, pad_id, device, amp))
        if save_fn and save_every and done % save_every == 0:
            save_fn(done)
    return done


def main():
    ap = argparse.ArgumentParser(description="dpo on preference pairs with a frozen reference model")
    ap.add_argument("--init", required=True, help="the sft checkpoint; it is also the frozen reference")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--data", default="HuggingFaceH4/ultrafeedback_binarized::train_prefs")
    ap.add_argument("--dev_data", default="HuggingFaceH4/ultrafeedback_binarized::test_prefs")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--dev_n", type=int, default=300)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--ac", default="full", choices=["none", "selective", "full"])
    ap.add_argument("--precision", default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--max_hours", type=float, default=0.0, help="stop and save after this many training hours")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = pick_device(a.device)
    tok_name = a.tokenizer or read_extra(a.init).get("tokenizer", "Qwen/Qwen3-0.6B-Base")
    tok = load_tokenizer(tok_name)
    pairs = build_pairs(tok, load_examples(a.data, a.n, a.seed), a.max_len)
    dev_pairs = build_pairs(tok, load_examples(a.dev_data, a.dev_n, a.seed), a.max_len) if a.dev_data else []
    print(f"pairs train={len(pairs)} dev={len(dev_pairs)}")
    if not pairs:
        raise SystemExit("no preference pairs survived the filters")
    model, cfg = load_policy(a.init, dev)
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    set_activation_checkpointing(model, a.ac)
    amp, scaler = make_amp(dev, a.precision)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    log = Logger(a.out, "dpo_log.jsonl")
    if dev_pairs:
        log(step=-1, **evaluate_pairs(model, ref, dev_pairs, a.beta, pad, dev, amp))
    extra = {"tokenizer": tok_name, "stage": "dpo", "parent": a.init, "beta": a.beta}
    save = lambda s: save_model(a.out, model, cfg, step=s, extra=extra)
    start = time.time()
    files = lambda: any(os.path.exists(os.path.join(a.out, f)) for f in ("STOP", "STOP_DPO"))
    stop = lambda: files() or (a.max_hours > 0 and time.time() - start > a.max_hours * 3600)
    done = train_dpo(model, ref, pairs, a.steps, a.lr, a.beta, a.batch_size, a.grad_accum, dev, amp, scaler, pad,
                     log, a.seed, save, a.save_every, stop, dev_pairs, a.eval_every)
    if dev_pairs:
        log(step=done, **evaluate_pairs(model, ref, dev_pairs, a.beta, pad, dev, amp))
    print("saved", save(done))


if __name__ == "__main__":
    main()
EOF

cat > tests/test_dpo.py <<'EOF'
# Tests for dpo: the loss, and building preference pairs that share one prompt.
import math

import torch
from transformers import AutoTokenizer

from llm0b_0m.dpo import build_pairs, dpo_loss, pair_example

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")


def row(user, good, bad):
    return {"chosen": [{"role": "user", "content": user}, {"role": "assistant", "content": good}],
            "rejected": [{"role": "user", "content": user}, {"role": "assistant", "content": bad}]}


def test_loss_at_reference_and_direction():
    z = torch.zeros(3)
    loss, acc, margin = dpo_loss(z, z, z, z, beta=0.1)
    assert abs(loss.item() - math.log(2)) < 1e-6 and acc.item() == 0 and margin.item() == 0
    up = torch.full((3,), 2.0)
    loss2, acc2, margin2 = dpo_loss(up, z, z, z, beta=0.1)
    assert loss2.item() < loss.item() and acc2.item() == 1 and abs(margin2.item() - 2.0) < 1e-6


def test_pairs_share_the_prompt_and_differ_in_the_reply():
    a, b = pair_example(tok, row("How do I boil an egg?", "Boil it for about 9 minutes.", "Eggs are nice."))
    p = a["prompt_len"]
    assert p == b["prompt_len"] and a["ids"][:p] == b["ids"][:p] and a["ids"] != b["ids"]


def test_bad_pairs_are_dropped():
    mismatched = row("Q1", "A", "B")
    mismatched["rejected"][0]["content"] = "Q2"
    same = row("Q", "same", "same")
    long = row("Q", "word " * 3000, "short")
    assert build_pairs(tok, [mismatched, same, long], max_len=512) == []
EOF

cat > scripts/rehearse_dpo.sh <<'EOS'
#!/usr/bin/env bash
# rehearse_dpo.sh: the dpo stage at tiny size on this machine, starting from the stage 2 rehearsal checkpoint
set -euo pipefail
cd "$(dirname "$0")/.."
r=/tmp/rehearse
[ -f "$r/run_0/latest.pt" ] || bash scripts/rehearse.sh
python - <<'PY'
import json
from datasets import load_dataset
d = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train")
ok = lambda m: len(m) >= 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant"
convs = [r["messages"] for r in d if ok(r["messages"])][:61]
rows = [{"chosen": convs[i][:2], "rejected": [convs[i][0], convs[i + 1][1]]} for i in range(60)]
with open("/tmp/rehearse/pairs.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows[:48])
with open("/tmp/rehearse/pairs_dev.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows[48:])
print("wrote 48 train and 12 dev rehearsal pairs")
PY
python -m llm0b_0m.dpo --init "$r/run_0/latest.pt" --data "$r/pairs.jsonl" --dev_data "$r/pairs_dev.jsonl" \
    --n 48 --dev_n 12 --max_len 1024 --steps 4 --batch_size 2 --grad_accum 2 --lr 1e-5 --beta 0.1 \
    --save_every 0 --eval_every 2 --max_hours 1 --device cpu --out "$r/dpo"
python -m llm0b_0m.pipeline speed --logs "$r/dpo/dpo_log.jsonl" --hours 2 --out "$r/dpo_plan.json"
python -m llm0b_0m.export_hf --ckpt "$r/dpo/latest.pt" --out "$r/dpo/export" --check --device cpu
python -m llm0b_0m.chat_eval --model "$r/dpo/export" --max_new_tokens 16 --device cpu --out "$r/dpo/chat"
echo "DPO REHEARSAL PASSED (mechanics only: 4 steps on made-up pairs)"
EOS
chmod +x scripts/rehearse_dpo.sh

python -m pytest -q
echo "next: bash scripts/rehearse_dpo.sh 2>&1 | tee /tmp/rehearse_dpo.log"
