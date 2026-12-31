# llm0b_0m runbook: Colab, then Kaggle

How to train and test the model on free GPUs, step by step.

- **Commands:** lines starting with `!` go in a Colab code cell. `%%bash` cells run as one shell script.
- **`$RUNS`:** the runs folder on Google Drive (`/content/drive/MyDrive/llm4b/runs`), so checkpoints survive disconnects.
- **"Our result":** a real measurement from our runs on 2026-12-28 (Tesla T4, torch 2.14.1+cu130).

## Progress

- [x] Mac: all tests pass (123 passed, 1 skipped)
- [x] Colab: GPU tests, smoke data, smoke training, resume, routing check, export, chat (steps 3–8)
- [x] 1B-token dataset built and copied to Drive (step 9)
- [ ] 1B pretraining run, started 2026-12-28 (step 10)
- [ ] Test the 1B base model (step 11)
- [ ] Post-training on Qwen3-0.6B-Base (step 13)
- [ ] Tiny thinker: can our 100M model reason? (step 14)
- [ ] Code-heavy mix and decay branch (step 15)
- [ ] Ablations, long context, configs (steps 16–18)
- [ ] Kaggle 2× T4 multi-GPU checks (Part 2)

---

# Part 1: Colab

## 1. One-time setup

1. Colab: **Runtime → Change runtime type → T4 GPU**.
2. Secrets (key icon on the left): add `HF_TOKEN` and switch on **Notebook access**. It's optional at first, but step 15 needs it.
3. Before step 15 only: open `https://huggingface.co/datasets/bigcode/the-stack-dedup` while logged in and accept the terms.
4. Google Drive holds `llm4b/runs` and `llm4b/data_1b`. The data is about 4 GB, and each checkpoint with optimizer state is about 1.3 GB. The free tier is 15 GB.

## 2. Start every session

A new session is a new machine: the code, packages and `/content` are gone, but Drive is kept. Run these three cells.

**Cell 1: Drive and environment**
```python
from google.colab import drive, userdata
import os
drive.mount("/content/drive")
try:
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception:
    print("no HF_TOKEN secret, public downloads still work")
os.environ["RUNS"] = RUNS = "/content/drive/MyDrive/llm4b/runs"
os.environ["PYTHONUNBUFFERED"] = "1"
```

**Cell 2: code and packages**
```bash
%%bash
set -e
[ -d /content/llm0b5m_1m ] || git clone https://github.com/boiledpotatos67/llm0b5m_1m /content/llm0b5m_1m
cd /content/llm0b5m_1m && git pull
pip install -q -r requirements.txt fasttext-predict
mkdir -p $RUNS
```

**Cell 3: folder, data, GPU check**
```python
import os
assert os.environ.get("RUNS"), "RUNS is not set: run Cell 1 first"
%cd /content/llm0b5m_1m
![ -d /content/data_1b ] || [ ! -d /content/drive/MyDrive/llm4b/data_1b ] || cp -r /content/drive/MyDrive/llm4b/data_1b /content/
!nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
```
**Expect:** `Tesla T4, 0 MiB, 15360 MiB`. If memory used isn't about 0 before training, restart the session (see the rules below).

After **Runtime → Restart session** (same machine, files kept), run only Cell 1 and `%cd /content/llm0b5m_1m`.

**Rules learned the hard way**
- **No GPU code in the notebook before training.** Loading a model, or `import torch` GPU checks, in a cell keeps that GPU memory, and training then fails with an OOM. Use the `python -m …` tools, or restart the session first.
- **Set `--max_hours` to your remaining runtime minus about 15 minutes.** Never change `--train_tokens`, `--micro_batch` or `--preset` between sessions of the same run.
- **No `git pull` while a training cell is running.**
- **Run one GPU job at a time.**

## 3. Run the tests on the GPU
```python
!python -m pytest -q
```
**Expect:** `123 passed, 1 skipped` (the skip is a GPU-kernel test that needs a newer GPU). Our result: 112 passed, 1 skipped in 3:34, before batches 9–10 were added.

## 4. Smoke data (10M tokens)
```python
!python -m llm0b_0m.prepare_data --out_dir /content/smoke_data --train_tokens 1e7
```
**Our result:** 15,000 docs, 10,278,163 train tokens, 5,001,786 val tokens, 1 shard, 0.27M tok/s. A trailing "Bad file descriptor … Retrying" line is harmless.

## 5. Smoke training (99 steps, about 45 min)
```python
!python -m llm0b_0m.train --preset micro_0p1b --data_dir /content/smoke_data --out_dir $RUNS/smoke --micro_batch 16 --train_tokens 2.6e7 --warmup_steps 20 --eval_every 50 --save_every 50 --log_every 5 --keep_checkpoints 2
```
**Our result:**

| | step 0 | step 49 | step 98 |
|---|---|---|---|
| loss | 12.05 | 6.93 | 6.22 |
| val ce | – | 6.91 | 6.25 |
| aux | 1.13 | 1.26 | 1.06 |
| dead experts | 0 | 21 (peak 52 at step 40) | 0 (from step 85) |

Speed was about 9,870 tok/s and memory 11.0 GB. Every line said `[WATCH]`, which is normal this early.

**How to read the log:**
- `max/mean` and `min/mean` show the worst MoE layer; `dead` adds up empty experts across all layers.
- `[ok]` needs max/mean ≤ 2.0 and min/mean ≥ 0.25.
- The real alarm needs max/mean > 3.0 or min/mean < 0.1 sustained for 1,000 steps. Even then it only writes an incident.

## 6. Resume test (to step 147)
```python
!python -m llm0b_0m.train --preset micro_0p1b --data_dir /content/smoke_data --out_dir $RUNS/smoke --micro_batch 16 --train_tokens 3.9e7 --warmup_steps 20 --eval_every 50 --save_every 50 --log_every 5 --keep_checkpoints 2
```
**Our result:**
- `resumed from step 98 (data_offset 0, lr_scale 1.0)`.
- val ce 6.28 at step 99, 5.87 at step 147.
- Routing at the end: max/mean 3.31, min/mean 0.25, dead 0.

The bigger token budget moved the learning-rate schedule, so lr jumped from 1e-4 back to 1e-3. That's fine for this test; in a real run, keep `--train_tokens` fixed.

## 7. Routing check per layer (after training stops)
```python
!python -m llm0b_0m.route_check --ckpt $RUNS/smoke
```
**Our result** (step 147; measured with the earlier notebook version of this check):

| layer | max/mean | min/mean | dead |
|---|---|---|---|
| 1 | 1.79 | 0.26 | 0 |
| 2 | 1.77 | 0.35 | 0 |
| 3 | 2.93 | 0.32 | 0 |
| 4 | 1.62 | 0.48 | 0 |
| 5 | 3.16 | 0.28 | 0 |

Layers 3 and 5 each have one expert carrying about 3× the average; no layer has a starved expert. That's healthy enough to continue.

## 8. Export to Hugging Face format and chat
```python
!python -m llm0b_0m.export_hf --ckpt $RUNS/smoke --out /content/exports/smoke --check
!python -m llm0b_0m.chat $RUNS/smoke "Once upon a time" --raw --max_new_tokens 40
```
**Our result:**
- Export check: `max_logit_diff 6.2e-06`, `top1_agreement 1.0`, `greedy_match true`, no missing or unexpected keys, `"ok": true`.
- Chat: English-like word salad, as expected after 148 steps.
- The `torch_dtype is deprecated` warning is harmless.

## 9. Build the 1B-token dataset (once, about 1 hour)
This step uses only the CPU. On free Colab you can run it in a CPU runtime: Cell 1, Cell 2, `%cd`, then this.
```python
!python -m llm0b_0m.prepare_data --out_dir /content/data_1b --train_tokens 1e9
!mkdir -p /content/drive/MyDrive/llm4b && cp -r /content/data_1b /content/drive/MyDrive/llm4b/
!du -sh /content/data_1b /content/drive/MyDrive/llm4b/data_1b
```
**Our result:**
- 979,000 docs, 1,000,122,452 train tokens, 11 shards, 0.30M tok/s, 3.8G on both disks.
- The val set (5,001,786 tokens) matches the smoke set, so val ce is comparable across runs.

## 10. The 1B pretraining run
The same command every session; it resumes automatically.
```python
!PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m llm0b_0m.train --preset micro_0p1b --data_dir /content/data_1b --out_dir /content/drive/MyDrive/llm4b/runs/main_1b --micro_batch 16 --train_tokens 1e9 --warmup_steps 200 --save_every 100 --keep_checkpoints 2 --max_hours 3.5
```
**Expect:**
- The header shows `steps=3814`, `windows=976,676`, `epochs=1.00`. On a resume it says `resumed from step N`.
- About 27 s per step, about 9,700 tok/s, 10–11 GB.
- A log line every 10 steps, an eval every 250 steps, a checkpoint every 100 steps (about 45 min).
- The whole run is about 28 h, roughly 8 sessions. Set `--max_hours` to fit each session.

**Our result:**
- The first launch failed with an OOM, because a notebook cell was holding 4 GB of GPU memory.
- After a session restart it started cleanly: step 0 loss 12.049, lr 5e-6, 9,680 tok/s, 10.0 GB.

**Queue this cell right after the training cell.** It runs when training stops and forces Drive to finish uploading:
```python
!ls -la /content/drive/MyDrive/llm4b/runs/main_1b
!tail -5 /content/drive/MyDrive/llm4b/runs/main_1b/train_log.txt
from google.colab import drive
drive.flush_and_unmount()
```
**Check on Drive:** within a minute of starting, `config_resolved.yaml` in `main_1b` shows the new time. After about 45 min, `step_0000099.pt` (1.22 GB) appears. If either doesn't happen, stop and check `--out_dir`.

**After each session:**
```python
!tail -5 $RUNS/main_1b/train_log.txt
!cat $RUNS/main_1b/incidents.jsonl
```
**What to watch:**
- `loss` and `val ce` falling steadily; `aux` near 1; `dead` at 0; no rollbacks or alerts in `incidents.jsonl`.
- **Around step 1,000:** run `!python -m llm0b_0m.route_check --ckpt $RUNS/main_1b`. Healthy means every layer has max/mean < 3 and min/mean > 0.1. If not, the first fix to try is `--model_set aux_loss_coef=0.02`; decide before continuing.

## 11. Test the finished base model
```python
!python -m llm0b_0m.export_hf --ckpt $RUNS/main_1b --out /content/exports/main_1b --check
!python -m llm0b_0m.chat $RUNS/main_1b "The history of the printing press" --raw --max_new_tokens 80
```
Few-shot arithmetic: shows whether it picked up any maths from web text.
```python
import subprocess
p = "Q: What is the value of x if x + 3 = 7?\nA: x = 4\nQ: What is the value of x if x + 2 = 9?\nA: x = 7\nQ: What is the value of x if x + 5 = 10?\nA: x ="
r = subprocess.run(["python", "-m", "llm0b_0m.chat", f"{RUNS}/main_1b", p, "--raw", "--max_new_tokens", "4", "--temperature", "0"], capture_output=True, text=True)
print(r.stdout)
```
**Expect:** a base model. It writes fairly fluent text, but doesn't follow instructions and has no `Thinking...`; that comes from step 14. In chat mode (without `--raw`) it produces nonsense, because the chat tokens weren't in its training data.

## 12. See real thinking in our chat UI (Qwen3-0.6B on our code)
Qwen's post-trained weights, running on our model code and chat. Takes about 10 minutes.
```python
!python -m llm0b_0m.import_hf --repo Qwen/Qwen3-0.6B --out $RUNS/qwen3_06b --check
!python -m llm0b_0m.chat $RUNS/qwen3_06b "A shop sells pens at 3 for 45 rupees. How much do 7 pens cost?"
!python -m llm0b_0m.chat $RUNS/qwen3_06b "Write a Python function that checks if a string is a palindrome." --no-think
```
**Expect:** `import parity max_diff=… ok`, then `Thinking...`, the reasoning, `...done thinking.` and the answer. `--repo Qwen/Qwen3-1.7B` also fits on a T4.

## 13. Post-training on Qwen3-0.6B-Base (needs the whole GPU)
Everything in our post-training stack, on an open base model big enough to show the effects. Outputs go to `$RUNS/post`.

**13.1 Import the base model**
```python
!python -m llm0b_0m.import_hf --repo Qwen/Qwen3-0.6B-Base --out $RUNS/post/base --check
!python -m llm0b_0m.chat $RUNS/post/base "The capital of France is" --raw --max_new_tokens 20
```
**Expect:** `import parity max_diff=… ok`, then a sensible completion.

**13.2 SFT (about 1 hour)**
```python
!python -m llm0b_0m.sft --init $RUNS/post/base --out $RUNS/post/sft --n 4000 --think_ratio 0.6 --steps 300 --max_len 4096 --think_budget 3072 --batch_size 1 --grad_accum 16 --lr 1e-5
```
**Watch:**
- The `filters:` line shows how many examples each filter dropped.
- `loss` should fall (roughly 1.5 → below 1.0, a prediction).
- `gnorm` should stay finite.

**If something goes wrong:**
- Out of memory: add `--max_len 2048 --think_budget 1536`.
- To stop early and still save: `!touch $RUNS/post/sft/STOP`.

**13.3 Chat with it**
```python
!python -m llm0b_0m.chat $RUNS/post/sft "A train travels 60 km in 45 minutes. What is its speed in km/h?"
!python -m llm0b_0m.chat $RUNS/post/sft "Say hi in five words." --no-think
```

**13.4 Loop detector: sample, label, calibrate**
```python
!python -m llm0b_0m.loop_detector sample --ckpt $RUNS/post/sft --out $RUNS/post/loop_samples.jsonl --limit 30 --n 4
```
Open the file from Drive and set `"loop": true` or `false` on every row. Then:
```python
!python -m llm0b_0m.loop_detector calibrate --labels $RUNS/post/loop_samples.jsonl --min_precision 0.95
```
Put the `best:` span and repeat count into `loop_detector.span_tokens` and `min_repeats` in `configs/post_colab.yaml`.

**13.5 On-policy distillation with stop supervision (about 40 min)**
```python
!python -m llm0b_0m.opd --init $RUNS/post/sft --out $RUNS/post/opd --teacher Qwen/Qwen3-0.6B --steps 100 --prompts_per_step 2 --n 4 --max_new_tokens 1024 --lr 1e-6
!tail -5 $RUNS/post/opd/opd_log.jsonl
```
**Watch:** `kl` should drift down over tens of steps. If it's flat after about 30 steps, use `--n 8` or `--lr 5e-7`.

**13.6 Verifier audit (must PASS before any RL)**
```python
!python -m llm0b_0m.audit verifiers
```
It checks that every secure-code reference passes, every vulnerable variant and empty answer fails, and the math checker gets its known cases right.

**13.7 Forced RL (DAPO), small settings for a T4**
```python
!python -m llm0b_0m.rl --config configs/post_colab.yaml --init $RUNS/post/opd --out $RUNS/post/rl --post_training.rl.steps=40 --post_training.rl.group_size=4 --post_training.rl.groups_per_step=2 --post_training.rl.max_response_tokens=768 --post_training.rl.eval_every=10 --post_training.rl.dev_limit=16
```
**Watch these columns:**
- `reward` and `correct` slowly rising.
- `useful`: groups with a learning signal; it shouldn't stay at 0.
- `loop_rate` and `truncated` not growing.
- `clip_frac` at a few percent.
- `dev_acc`: each new best writes `best.pt`.

**Off switches:**
```python
!LLM4B_DISABLE_RL=1 python -m llm0b_0m.rl --config configs/post_colab.yaml --init $RUNS/post/opd --out $RUNS/post/rl
!touch $RUNS/post/rl/STOP_RL
```
The first prints `forced rl is off (env LLM4B_DISABLE_RL)`. The second stops a live run, reverts `latest.pt` to `best.pt` and logs an incident.

**13.8 Human review of the verifier**
```python
!python -m llm0b_0m.audit review --rollouts $RUNS/post/rl/rollouts.jsonl --n 150 --out $RUNS/post/review.csv
```
Open `review.csv` from Drive and fill `human_correct` with 1 or 0. Then:
```python
!python -m llm0b_0m.audit agreement --file $RUNS/post/review.csv
```
**Gate:** agreement ≥ 0.90 and verifier false passes ≤ 2%.

**13.9 Self-RL (off by default) and the circuit-breaker test**
```python
!python -m llm0b_0m.self_rl --config configs/post_colab.yaml --init $RUNS/post/rl/best.pt --out $RUNS/post/self
!python -m llm0b_0m.self_rl --config configs/post_colab.yaml --init $RUNS/post/rl/best.pt --out $RUNS/post/self_cb --post_training.self_rl.enabled=true --post_training.self_rl.steps=2 --post_training.self_rl.circuit_breaker.eval_every_steps=1 --post_training.self_rl.circuit_breaker.max_heldout_drop_pts=-1
!cat $RUNS/post/self_cb/incidents.jsonl; ls $RUNS/post/self_cb
```
**Expect:**
- The first command prints `self-rl is off (config)`.
- The second trips the breaker on purpose: you'll see `self_rl_circuit_breaker` in incidents, a `STOP_SELF_RL` file, and `latest.pt` reverted to `start.pt`.
- A real run: `--post_training.self_rl.enabled=true --post_training.self_rl.steps=20 --post_training.self_rl.group_size=4`.

**13.10 Export with the chat template**
```python
!python -m llm0b_0m.export_hf --ckpt $RUNS/post/rl/best.pt --out /content/exports/qwen06b-rl --check
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("/content/exports/qwen06b-rl")
m = [{"role": "user", "content": "hi"}]
print(repr(t.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)))
```
**Expect:** the output ends with `<think>\n\n</think>\n\n`, the same format our chat uses.

## 14. Can our 100M model genuinely reason? (tiny thinker)
Synthetic chained word problems with exact solutions. The model trains on 1–4 steps and is tested on 1–8, so **steps 5–8 have never been seen**. It counts as genuine if thinking-on beats thinking-off and accuracy holds up at steps 5–8. Run this after the 1B run.

**14.1 Data (a few minutes)**
The data lives in the repo folder, so regenerate it each session. It's deterministic with seed 0, so you get identical files every time.
```python
!python -m llm0b_0m.tiny_thinker --show 2
!python -m llm0b_0m.tiny_thinker --out data/tiny_thinker
!python -m llm0b_0m.trace_data gsm8k --out data/gsm8k_think.jsonl
!python -m llm0b_0m.trace_data mix --inputs data/tiny_thinker/sft_think.jsonl data/gsm8k_think.jsonl --out data/think_mix.jsonl
```
**Expect:** about 100k think, 40k no-think, 5k RL tasks and 400 eval problems, then about 7,473 GSM8K traces.

**14.2 SFT our 1B model (about 1 hour)**
```python
!python -m llm0b_0m.sft --init $RUNS/main_1b --out $RUNS/thinker/sft --think_data data/think_mix.jsonl --nothink_data data/tiny_thinker/sft_nothink.jsonl --n 100000 --think_ratio 0.7 --max_len 768 --think_budget 512 --steps 3000 --lr 2e-4 --batch_size 8 --grad_accum 4 --ac none
```

**14.3 Measure: thinking on vs off, per step count**
```python
!python -m llm0b_0m.think_eval --ckpt $RUNS/thinker/sft --tasks data/tiny_thinker/eval.jsonl --out $RUNS/thinker/eval_sft.json
!python -m llm0b_0m.think_eval --ckpt $RUNS/thinker/sft --tasks gsm8k --limit 100
```

**14.4 Distill from Qwen3-1.7B**
```python
!python -m llm0b_0m.opd --init $RUNS/thinker/sft --out $RUNS/thinker/opd --teacher Qwen/Qwen3-1.7B --math data/tiny_thinker/rl_tasks.jsonl --instructions none --steps 200 --n 8 --max_new_tokens 384 --lr 1e-5 --ac none
```

**14.5 RL with the exact-answer verifier**
```python
!python -m llm0b_0m.rl --config configs/micro_thinker.yaml --init $RUNS/thinker/opd --out $RUNS/thinker/rl
```

**14.6 Final measurement**
```python
!python -m llm0b_0m.think_eval --ckpt $RUNS/thinker/rl/best.pt --tasks data/tiny_thinker/eval.jsonl --out $RUNS/thinker/eval_rl.json
```
Compare `eval_sft.json` with `eval_rl.json`, especially rows 5–8.

## 15. Add code: the multi-source mix and decay branches
This needs `HF_TOKEN` and the accepted the-stack-dedup terms (step 1).

**15.1 Build and clean the mix (75M tokens: web, Python with FIM, math, Wikipedia, reasoning)**
```python
!python -m llm0b_0m.prepare_mix --config configs/data_colab.yaml --report
!cat /content/data_mix/decontam_log.json
!cp -r /content/data_mix /content/drive/MyDrive/llm4b/
```
**Expect:** web keeps most documents, PII replacements are above zero, and decontamination removes only a handful.

**15.2 Check the FIM share in the code data**
```python
import glob, numpy as np
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
a = np.concatenate([np.fromfile(f, dtype=np.uint32) for f in glob.glob("/content/data_mix/code/train_*.bin")])
print(round(float((a == tok.convert_tokens_to_ids("<|fim_prefix|>")).sum()) / float((a == tok.eos_token_id).sum()), 2))
```
**Expect:** about 0.5.

**15.3 Rehearsal run on the mix**
```python
!python -m llm0b_0m.train --preset micro_0p1b --mix configs/data_colab.yaml --out_dir $RUNS/mix --micro_batch 16 --train_tokens 5e7 --warmup_steps 50 --eval_every 50 --save_every 50 --log_every 10
```

**15.4 Decay branches**
Each continues from a finished run with a short decaying learning rate. The log says `initialized from … (full)`, and the final `val ce` should be below the source run's.
```python
!python -m llm0b_0m.train --preset micro_0p1b --mix configs/data_colab.yaml --mix_stage decay --init_from $RUNS/mix --init_mode full --schedule decay --out_dir $RUNS/mix_decay --micro_batch 16 --train_tokens 1e7 --eval_every 19 --save_every 19 --log_every 5
!python -m llm0b_0m.train --preset micro_0p1b --data_dir /content/data_1b --init_from $RUNS/main_1b --init_mode full --schedule decay --out_dir $RUNS/main_1b_decay --micro_batch 16 --train_tokens 2e7 --eval_every 38 --save_every 38 --log_every 10
```
Adding code to the 1B model: a decay branch on the code-heavy mix. This one is new and untested. At 3e7 tokens it stays within every source's size (web, code, math, docs, reasoning):
```python
!python -m llm0b_0m.train --preset micro_0p1b --mix configs/data_colab.yaml --mix_stage decay --init_from $RUNS/main_1b --init_mode full --schedule decay --out_dir $RUNS/main_1b_code --micro_batch 16 --train_tokens 3e7 --eval_every 38 --save_every 38 --log_every 10
```

**15.5 Takedown dry run (data governance)**
```python
!python -m llm0b_0m.takedown --data_dir /content/data_mix/code --runs $RUNS --reason "rehearsal" --dry_run
```

## 16. Ablation rehearsal (about 1.4 h per run; resumable)
Each run is 5e7 tokens on the 1B data. Rerunning the same cell resumes any unfinished run.
```python
for ab in ["a2_mtp", "a3_sigmoid_bias", "a4_shared_expert", "a6_fine_experts"]:
    !python -m llm0b_0m.train --preset micro_0p1b --ablation {ab} --data_dir /content/data_1b --out_dir $RUNS/abl_{ab} --micro_batch 16 --train_tokens 5e7 --warmup_steps 50 --eval_every 95 --save_every 50 --keep_checkpoints 1 --log_every 50
!python -m llm0b_0m.train --preset micro_0p1b --data_dir /content/data_1b --out_dir $RUNS/abl_base --micro_batch 16 --train_tokens 5e7 --warmup_steps 50 --eval_every 95 --save_every 50 --keep_checkpoints 1 --log_every 50
!python -m llm0b_0m.train --preset micro_0p1b --optimizer muon --data_dir /content/data_1b --out_dir $RUNS/abl_muon --micro_batch 16 --train_tokens 5e7 --warmup_steps 50 --eval_every 95 --save_every 50 --keep_checkpoints 1 --log_every 50
!python -m llm0b_0m.train --preset micro_dense --data_dir /content/data_1b --out_dir $RUNS/dense_ctrl --micro_batch 16 --train_tokens 5e7 --warmup_steps 50 --eval_every 95 --save_every 50 --keep_checkpoints 1 --log_every 50
!grep -H "val ce" $RUNS/abl_*/train_log.txt $RUNS/dense_ctrl/train_log.txt
```
Lower `val ce` is better; compare every run against `abl_base`. A5 (local/global attention) and A7 (global-batch balancing) only matter at long context and with several GPUs, so they're tested in step 17 and Part 2.

## 17. Long context: 16k, then 32k (needs `$RUNS/mix_decay` from 15.4)
```python
!python -m llm0b_0m.prepare_mix --config configs/data_long.yaml
!python -m llm0b_0m.train --preset micro_0p1b --mix configs/data_long.yaml --init_from $RUNS/mix_decay --init_mode weights --max_seq_len 32768 --seq_len 16384 --micro_batch 1 --global_batch_tokens 262144 --ac full --schedule constant --lr 3e-4 --warmup_steps 10 --train_tokens 1e7 --out_dir $RUNS/long16k --eval_every 19 --eval_batches 2 --save_every 19 --log_every 2
!python -m llm0b_0m.train --preset micro_0p1b --mix configs/data_long.yaml --init_from $RUNS/long16k --init_mode weights --max_seq_len 32768 --seq_len 32768 --micro_batch 1 --global_batch_tokens 262144 --ac full --schedule constant --lr 3e-4 --warmup_steps 10 --train_tokens 1e7 --out_dir $RUNS/long32k --eval_every 19 --eval_batches 2 --save_every 19 --log_every 2
```

## 18. Config files, switches, pinning, benchmark
```python
!python -m llm0b_0m.train --config configs/micro_colab.yaml --model_set aux_loss_coef=0.02
!python -m llm0b_0m.switches --config configs/micro_colab.yaml
!LLM4B_DISABLE_RL=1 python -m llm0b_0m.switches --config configs/micro_colab.yaml
!python -m llm0b_0m.switches --config configs/micro_colab.yaml --post_training.self_rl.enabled=true
!python -m llm0b_0m.pin --run $RUNS/main_1b --label G1
!python -m llm0b_0m.bench --preset micro_0p1b --micro_batch 8 --seq_len 1024
```
- **Override precedence:** an explicit flag (`--lr 5e-4`) beats a dotted override (`--optim.lr=5e-4`), which beats the config file. The resolved config is written to `config_resolved.yaml` in the run folder.
- **Switch precedence:** env var > flag > config. The second command shows RL turned off by the env var; the third shows self-RL turned on by a flag.
- **Pinning:** `pin` keeps a checkpoint from being pruned. Training can also pin steps with `--pin_steps 999,1999`.

## 19. Troubleshooting

| Symptom | Fix |
|---|---|
| CUDA OOM right at the start, with "Process N has X GiB in use" | A notebook cell is holding GPU memory. **Runtime → Restart session**, rerun Cell 1, check `nvidia-smi` shows about 0 MiB, then start training. |
| OOM during SFT | `--max_len 2048 --think_budget 1536`, or keep `--ac full`. |
| `ModuleNotFoundError: llm4b` | The package is now `llm0b_0m`. Run Cell 2 (`git pull`) and use `python -m llm0b_0m.…`. |
| `val ce` jumps after a resume | A flag changed between sessions (usually `--train_tokens`). Use the identical command. |
| tok/s spikes (17,522 or 46,070) right after an eval or resume | A timing artifact; ignore it. |
| `[WATCH]` on every line early on | Normal. Check `route_check` at about step 1,000 and watch `incidents.jsonl`. |
| "Bad file descriptor … Retrying" after `prepare_data` | Harmless. |
| `torch_dtype is deprecated` or the DCP "single process" warning | Harmless. |
| 401/403 on `bigcode/the-stack-dedup` | Accept the terms on Hugging Face and add the `HF_TOKEN` secret. |
| Session disconnected | Run section 2, then the same command; it resumes from the last checkpoint (at most about 45 min lost). |
| Checkpoints missing on Drive after a session restart | `RUNS` wasn't set again, so `$RUNS/main_1b` became `/main_1b` on the machine's own disk, which is wiped when the runtime ends. Use the full Drive path in `--out_dir`. Cell 3 now stops if `RUNS` is empty. |
| Drive full | Delete finished runs you don't need, such as `$RUNS/smoke` or `$RUNS/abl_*`, and use `--keep_checkpoints 1`. |

## 20. What to send when something breaks
- The exact command.
- The last 30 lines of output.
- `!tail -5` of the run's log (`train_log.txt`, or `*_log.jsonl` for post-training).
- `incidents.jsonl` if it exists.

---

# Part 2: Kaggle (2× T4, real multi-GPU)

So far multi-GPU has only run as CPU processes on a Mac (`gloo`). On Kaggle it runs with NCCL on real GPUs.

## K1. One-time setup
1. Kaggle account: **Settings → Phone verification**. Without it there's no internet or GPU.
2. **Create → New Notebook**. In the right panel, set **Session options → Accelerator: GPU T4 x2** and **Internet: On**.
3. **Add-ons → Secrets**: add `HF_TOKEN` and tick it for this notebook.
4. Your weekly GPU quota is shown in Settings. Each multi-GPU test below takes a few minutes.

## K2. Start every session
```python
import os
from kaggle_secrets import UserSecretsClient
try:
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    print("no HF_TOKEN secret, public downloads still work")
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["OMP_NUM_THREADS"] = str(max(1, os.cpu_count() // 2))
```
```python
!git clone https://github.com/boiledpotatos67/llm0b5m_1m /kaggle/working/llm0b5m_1m || (cd /kaggle/working/llm0b5m_1m && git pull)
%cd /kaggle/working/llm0b5m_1m
!pip install -q -r requirements.txt
!nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
```
**Expect:** two lines, `0, Tesla T4` and `1, Tesla T4`.

## K3. Tests
```python
!python -m pytest -q
```

## K4. Distributed correctness checks on 2 GPUs
```python
for case in ["ep", "fsdp", "fsdp_ep", "dcp", "muon", "ablations", "meta", "global_balance"]:
    !torchrun --standalone --nproc_per_node 2 -m llm0b_0m.dist_check --case {case} --out /kaggle/working/dist --device cuda
```
**Expect:**
- One JSON line per case with `"ok": true`.
- Pass limits: `ep` and `dcp` need `max_diff` < 1e-5; `meta` checks the init statistics; the others need < 1e-4.
- Our Mac results (gloo, CPU), for comparison: ep 1.86e-08, fsdp 1.29e-05, fsdp_ep 4.05e-06, dcp 0.0.
- If a case says `"ok": false`, send me its line.

## K5. Smoke data
```python
!python -m llm0b_0m.prepare_data --out_dir /kaggle/working/smoke_data --train_tokens 1e7
```

## K6. DDP training on both GPUs
```python
!torchrun --standalone --nproc_per_node 2 -m llm0b_0m.train --preset micro_0p1b --data_dir /kaggle/working/smoke_data --out_dir /kaggle/working/runs/ddp --parallel ddp --micro_batch 16 --train_tokens 2.6e7 --warmup_steps 20 --log_every 5 --eval_every 50 --save_every 50 --keep_checkpoints 2
```
**Expect:**
- The header shows `gpus=2 parallel=ddp`.
- `grad_accum=8`: half of Colab's, because there are two GPUs.
- tok/s close to 2× Colab's about 9,800 (a prediction).
- The loss curve is close to the Colab smoke run (12.05 → about 6.2 by step 98).

## K7. FSDP + expert parallel, sharded checkpoint, resume, export
```python
!torchrun --standalone --nproc_per_node 2 -m llm0b_0m.train --preset micro_0p1b --data_dir /kaggle/working/smoke_data --out_dir /kaggle/working/runs/fsdp_ep --parallel fsdp --ep 2 --precision fp32 --ac selective --micro_batch 8 --global_batch_tokens 65536 --train_tokens 6.5e6 --warmup_steps 20 --log_every 5 --eval_every 50 --save_every 50
!torchrun --standalone --nproc_per_node 2 -m llm0b_0m.train --preset micro_0p1b --data_dir /kaggle/working/smoke_data --out_dir /kaggle/working/runs/fsdp_ep --parallel fsdp --ep 2 --precision fp32 --ac selective --micro_batch 8 --global_batch_tokens 65536 --train_tokens 9.8e6 --warmup_steps 20 --log_every 5 --eval_every 50 --save_every 50
!python -m llm0b_0m.export_hf --ckpt /kaggle/working/runs/fsdp_ep --out /kaggle/working/exports/fsdp_ep --check
```
**Expect:**
- The first run saves `dcp_…` folders.
- The second says `resumed from step 98` and continues to about step 148.
- The export reports `"ok": true`. That proves a sharded, expert-parallel checkpoint exports to a normal Hugging Face model.

## K8. Global-batch load balancing (A7)
```python
!torchrun --standalone --nproc_per_node 2 -m llm0b_0m.train --preset micro_0p1b --ablation a7_global_balance --data_dir /kaggle/working/smoke_data --out_dir /kaggle/working/runs/ddp_a7 --parallel ddp --micro_batch 16 --train_tokens 2.6e7 --warmup_steps 20 --log_every 5 --eval_every 50 --save_every 50 --keep_checkpoints 2
!grep -H "val ce" /kaggle/working/runs/ddp/train_log.txt /kaggle/working/runs/ddp_a7/train_log.txt
```
Compare `max/mean`, `min/mean` and `val ce` against K6.

## K9. Keep the results
Files in `/kaggle/working` disappear when an interactive session ends. Either download what you need from the **Output** panel, or click **Save Version → Save & Run All**, which reruns the notebook and keeps its outputs.

---

# Part 3: After Colab and Kaggle

1. **Batch 8 (after training):** eval suites (reasoning, code, security, safety, loops, adversarial loops, premature conclusion, reliability), gate and release reports, scaling-law fit, serving loop guard, W&B logging.
2. **mini_0p5b:** the same pipeline, on the code-heavy mix with more tokens, on a rented GPU.
3. **4b_a08b:** a rented multi-GPU node, the full mix, distillation from a large Qwen3 teacher, then RL.

## Working on the Mac
```bash
cd ~/Desktop/llm4b_project && source .venv/bin/activate
bash update_stepN.sh && pytest -q
git add -A && git commit -m "message" && git push
```
On Colab, pick up changes with Cell 2, but never while a training cell is running. The project memory for handing over to a new chat is `docs/llm_training_project_memory.jsonl`.

## 14b. Combined chat + thinking run (Kaggle, about 5 hours)
Base model -> SFT on `data/think_mix.jsonl` (tiny thinker + GSM8K traces) and `data/chat_mix.jsonl` (smoltalk everyday-conversations x3, smol-magpie-ultra cut to 2,500 chars, 20k direct answers) at `--think_ratio 0.5` -> distillation from Qwen3-1.7B (skipped if it fails) -> RL with `configs/micro_thinker.yaml`.
Exports land in `thinker/exports/sft` and `thinker/exports/final`.
Chat on the Mac from the repo folder: `python -m llm0b_0m.chat_hf --model <export dir>` (`/think`, `/chat`, `/reset`). Fixed before/after test: add `--samples`.

**Update 2026-12-31:** `chat_mix`, `natural_trace` and the chat_hf heuristics (auto mode, appended instruction, answer cleanup) were removed. Their runs are recorded in the project memory. The next version uses one planned SFT mix, teacher traces with rejection sampling, DPO and RL on harder problems.
