# Colab runbook

Every step you can run on a Colab GPU today, in order. Each step lists the cell to run, what it does, what you should see and what to send back. I'll add a section here with each new batch.

Conventions:
- Lines starting with `!` run shell commands inside a Colab cell. Use `!` cells, not `%%bash`, so output appears live.
- `$RUNS` is your runs folder on Google Drive. It's set in step 2, so checkpoints survive disconnects.
- Every run writes `train_log.txt` (all log lines) and, if anything goes wrong, `incidents.jsonl` into its folder.

---

## 0b. Current workflow (read this first)

This is how sessions actually run now. It replaces the token-based setup cells in section 2: the repo is public, so no GitHub token is needed. The package is `llm0b_0m`.

### Every new session (a new machine: code, packages and /content data are gone; Drive is kept)
Cell 1 (Python):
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
Cell 2 (bash):
```bash
%%bash
set -e
[ -d /content/llm0b5m_1m ] || git clone https://github.com/boiledpotatos67/llm0b5m_1m /content/llm0b5m_1m
cd /content/llm0b5m_1m && git pull
pip install -q -r requirements.txt fasttext-predict
mkdir -p $RUNS
```
Cell 3:
```python
%cd /content/llm0b5m_1m
![ -d /content/data_1b ] || cp -r /content/drive/MyDrive/llm4b/data_1b /content/
!nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```
After **Runtime → Restart session** (same machine), run only Cell 1 and `%cd /content/llm0b5m_1m`.

### The 1B pretraining run (resumes automatically from the latest checkpoint)
```python
!PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m llm0b_0m.train --preset micro_0p1b --data_dir /content/data_1b --out_dir $RUNS/main_1b --micro_batch 16 --train_tokens 1e9 --warmup_steps 200 --save_every 100 --keep_checkpoints 2 --max_hours 3.5
```
**Expect:**
- The header shows `steps=3814` and `epochs=1.00`.
- On a resume it prints `resumed from step N`.
- About 27 s per step, about 9,700 tok/s, about 10–11 GB of GPU memory.

### Rules learned the hard way
- **Never run GPU code inside the notebook before training** (loading a model, `import torch` GPU checks). The notebook keeps that memory and training runs out of memory. Use `python -m` tools (such as `route_check` below), or restart the session first.
- **Set `--max_hours` to the runtime you have left minus about 15 minutes.** Never change `--train_tokens`, `--micro_batch` or `--preset` between sessions.
- **Don't `git pull` while a training cell is running.**
- **Checkpoints save every 100 steps** (about 45 minutes on a T4), so a disconnect loses at most that much.

### Routing health (run after training stops)
```python
!python -m llm0b_0m.route_check --ckpt $RUNS/main_1b
```
One line per MoE layer. Healthy by about step 1000: every layer `max/mean` below 3 and `min/mean` above 0.1.

### Where everything is
- Smoke tests: steps 3–8 (done 2026-12-28).
- 1B data: step 9 (done; kept on Drive at `/content/drive/MyDrive/llm4b/data_1b`).
- Post-training on Qwen3-0.6B-Base: section 20.
- Can the 100M model genuinely reason (tiny thinker): section 22.
- Project memory for handing over to a new chat: `docs/llm_training_project_memory.jsonl`.

## 0. Once, on your Mac

1. Push the latest code: `git push`.
2. Create two tokens. Never paste them into cells, chat or the repo.
   - **Hugging Face:** huggingface.co → Settings → Access Tokens → a **read** token.
   - **GitHub:** Settings → Developer settings → fine-grained token → only `llm0b5m_1m`, **Contents: read-only**.
3. While logged in on huggingface.co, accept the terms for gated datasets: open `bigcode/the-stack-dedup` and click agree. It's needed for step 11.
4. Recommended: tokenize the 1B-token dataset on your Mac, which is about 7× faster than Colab's CPU, then upload it:
   ```bash
   cd ~/Desktop/llm4b_project && source .venv/bin/activate
   python -m llm0b_0m.prepare_data --out_dir data_1b --train_tokens 1e9
   hf upload <your-hf-username>/llm0b_0m-tokens-1b data_1b . --repo-type dataset --private
   ```

## 1. Open Colab and pick a GPU

1. colab.research.google.com → New notebook.
2. Runtime → Change runtime type → **T4 GPU** (free) or **L4 / A100** (Colab Pro).
3. Left sidebar → key icon (Secrets) → add `HF_TOKEN` and `GITHUB_TOKEN`, and switch **Notebook access** on for both.

## 2. Setup (run at the start of every session)

**Cell A** mounts Drive and loads your tokens from Secrets into environment variables:
```python
from google.colab import drive, userdata
import os
drive.mount("/content/drive")
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
os.environ["GH"] = userdata.get("GITHUB_TOKEN")
os.environ["RUNS"] = "/content/drive/MyDrive/llm0b_0m/runs"
os.environ["PYTHONUNBUFFERED"] = "1"
```

**Cell B** clones the repo (first time) or updates it, keeps the token out of the saved git config, and installs the dependencies:
```
!test -d /content/llm0b5m_1m || git clone -q https://x-access-token:$GH@github.com/boiledpotatos67/llm0b5m_1m.git /content/llm0b5m_1m
%cd /content/llm0b5m_1m
!git remote set-url origin https://github.com/boiledpotatos67/llm0b5m_1m.git
!git pull -q https://x-access-token:$GH@github.com/boiledpotatos67/llm0b5m_1m.git main
!pip install -q -r requirements.txt
!mkdir -p $RUNS
```
If your branch is called `master`, replace `main` in the pull line.

**Cell C** checks the GPU and shows which precision and expert kernel training will use:
```
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
!python -c "import torch; from llm0b_0m.model import grouped_supported as g; c = torch.cuda.get_device_capability(); dt = torch.bfloat16 if c[0] >= 8 else torch.float16; print('torch', torch.__version__, '| capability', c, '| precision', 'bf16' if c[0] >= 8 else 'fp16', '| experts', 'grouped' if g('cuda', dt) else 'loop')"
```
| GPU | Expected |
|---|---|
| T4 | `capability (7, 5) \| precision fp16 \| experts loop` |
| L4 | `capability (8, 9) \| precision bf16 \| experts grouped` (if your torch version supports it) |
| A100 | `capability (8, 0) \| precision bf16 \| experts grouped` |

**Send me:** the two output lines.

## 3. Run every test on the GPU machine

```
!python -m pytest -q
```
- **T4:** everything passes and 1 test is skipped (the grouped-kernel test needs an A100/L4-class GPU).
- **L4 / A100:** nothing should be skipped.
- The multi-process tests run on CPU here because Colab has one GPU. That's expected.

**Send me:** the last line.

## 4. Smoke data (10M tokens, 1–2 minutes)

```
!python -m llm0b_0m.prepare_data --out_dir /content/smoke_data --train_tokens 1e7
```
This streams FineWeb-Edu, tokenizes it with the Qwen3 tokenizer and writes 5M validation and 10M training tokens to local disk. Local disk is wiped between sessions, but this is quick to redo.

Ignore any `Bad file descriptor ... Retrying` line at the end.

## 5. Smoke training (99 steps)

```
!python -m llm0b_0m.train --preset micro_0p1b --data_dir /content/smoke_data --out_dir $RUNS/smoke --micro_batch 16 --train_tokens 2.6e7 --warmup_steps 20 --eval_every 50 --save_every 50 --log_every 5 --keep_checkpoints 2
```
| Flag | Meaning |
|---|---|
| `--preset micro_0p1b` | The 100M model (same architecture as the 4B) |
| `--micro_batch 16` | Sequences per forward pass. Halve it if you run out of memory; the global batch stays the same. |
| `--train_tokens 2.6e7` | Total tokens. 262,144 tokens per step gives 99 steps. |
| `--warmup_steps 20` | Steps for the learning rate to ramp up |
| `--eval_every / --save_every / --log_every` | How often to evaluate, save a checkpoint and print a line |
| `--keep_checkpoints 2` | Older checkpoints are deleted to save Drive space |

What healthy output looks like:
- The header shows `device=cuda amp=fp16 experts=loop` on T4, or `amp=bf16 experts=grouped` on L4/A100.
- Loss drops from about 12 to about 7 by step 98.
- `aux` stays between 1.0 and 1.3.
- `dead` falls to 0 and `[ok]` appears after the warmup.
- `val ce` lines appear at steps 49 and 98.
- No `rolled back` lines.

**Send me:** the header line, the last 3 `step` lines (they include tok/s and memory) and the `val ce` lines.

## 6. Resume test

Run the step 5 command again with `--train_tokens 3.9e7`. Expect `resumed from step 98`, then steps continuing to 147.

**Send me:** the `resumed from` line.

## 7. Export to Hugging Face format and check parity

```
!python -m llm0b_0m.export_hf --ckpt $RUNS/smoke --out /content/exports/smoke --check
```
This writes `safetensors` files in the Qwen3-MoE format, loads them with `transformers` and compares outputs with our model.

Expect `"ok": true`, `max_logit_diff` below 0.001, `greedy_match: true`, and empty `missing_keys` and `unexpected_keys`.

**Send me:** the JSON.

## 8. Talk to it

```
!python -m llm0b_0m.chat $RUNS/smoke "The capital of France is" --raw --max_new_tokens 40
```
After 100 steps, expect mostly noise with English-like fragments. That's normal. `--raw` is needed until SFT (batch 6). The interactive `>>>` mode works in a Mac terminal; in Colab, use this one-question form.

## 9. The 1B-token run (Phase 1 rehearsal for the 100M model)

**Data, option A** (prepared on your Mac in step 0, takes 1–2 minutes):
```
!hf download <your-hf-username>/llm0b_0m-tokens-1b --repo-type dataset --local-dir /content/data_1b
```
If `hf` isn't found, use `huggingface-cli download` with the same arguments.

**Data, option B** (tokenize on Colab, about 80 minutes):
```
!python -m llm0b_0m.prepare_data --out_dir /content/data_1b --train_tokens 1e9
```

**Train:**
```
!python -m llm0b_0m.train --preset micro_0p1b --data_dir /content/data_1b --out_dir $RUNS/main_1b --micro_batch 16 --train_tokens 1e9 --warmup_steps 200 --save_every 100 --keep_checkpoints 2 --max_hours 3.5
```
- That's 3,814 steps. After 3.5 hours the run saves and stops cleanly.
- **Next session:** run step 2, get the data again (local disk was wiped), then run the same train cell. It resumes from Drive.
- **Time:** hours ≈ 1e9 ÷ (tok/s from step 5) ÷ 3600. At 30k tok/s that's about 9.3 hours, or 3 sessions.

Watch for:
- `val ce` falling.
- `[ok]` routing.
- Incidents: `!cat $RUNS/main_1b/incidents.jsonl`. "No such file" means nothing went wrong.

**Send me:** the `val ce` lines from each session (`!grep "val ce" $RUNS/main_1b/train_log.txt`), any `[WATCH]` lasting more than 1,000 steps, and any incidents.

## 10. Ablation rehearsal (a small version of Phase 2)

These are short runs with identical data and seed. Compare their final `val ce`:
```
!for ab in a2_mtp a3_sigmoid_bias a4_shared_expert a6_fine_experts; do python -m llm0b_0m.train --preset micro_0p1b --ablation $ab --data_dir /content/data_1b --out_dir $RUNS/abl_$ab --micro_batch 16 --train_tokens 5e7 --warmup_steps 50 --eval_every 190 --save_every 190 --keep_checkpoints 1 --log_every 50; done
!python -m llm0b_0m.train --preset micro_0p1b --data_dir /content/data_1b --out_dir $RUNS/abl_base --micro_batch 16 --train_tokens 5e7 --warmup_steps 50 --eval_every 190 --save_every 190 --keep_checkpoints 1 --log_every 50
!python -m llm0b_0m.train --preset micro_0p1b --optimizer muon --data_dir /content/data_1b --out_dir $RUNS/abl_muon --micro_batch 16 --train_tokens 5e7 --warmup_steps 50 --eval_every 190 --save_every 190 --keep_checkpoints 1 --log_every 50
!grep -H "val ce" $RUNS/abl_*/train_log.txt
```
Notes:
- This uses one seed each. The doc's protocol needs 3 baseline seeds (`--seed 1`, `--seed 2`, `--seed 3`) to measure noise before trusting a difference.
- A5 (local attention) only changes anything when `--seq_len` is above 2048. Skip it on T4.
- A3, A4 and A5 can't be exported to the Qwen3-MoE format (the exporter says so). That's expected.

**Send me:** the grep output.

## 11. Multi-source data mix (batch 3)

**Prepare** (about 10 minutes on Colab; needs the dataset terms from step 0):
```
!python -m llm0b_0m.prepare_mix --config configs/data_colab.yaml
```
- This writes `/content/data_mix/<source>/` for each source, plus `manifest.json` (datasets, token counts, FIM rate, licenses).
- Half of the code documents are converted to fill-in-the-middle format.
- To rebuild one source: `--only code`.

**Check the FIM share** (expect about 0.5):
```
!python -c "import numpy as np, glob; from transformers import AutoTokenizer; tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B-Base'); p = tok.convert_tokens_to_ids('<|fim_prefix|>'); t = np.concatenate([np.fromfile(f, dtype=np.uint32) for f in glob.glob('/content/data_mix/code/train_*.bin')]); print('fim share', round(int((t == p).sum()) / int((t == tok.eos_token_id).sum()), 3))"
```

**Train on the staged mix:**
```
!python -m llm0b_0m.train --preset micro_0p1b --mix configs/data_colab.yaml --out_dir $RUNS/mix --micro_batch 16 --train_tokens 5e7 --warmup_steps 50 --eval_every 50 --save_every 50 --log_every 10
```
What you should see:
- One planned-windows line per source, with epochs. If a source shows many epochs, it's too small for the run.
- Step lines move from `stage=stage1` to `stage=stage2` at 70% and to `stage=decay` at 90%.
- `val ce` lines include each source, like `[code=… docs=… math=… reasoning=… web=…]`.

**Send me:** the planned-windows lines, the first line of each stage, the last `val ce` line and the FIM share.

## 12. Decay branch (how the 1T/2T decisions in G5 are made)

Take any stable checkpoint and branch a short decay into a new folder. The learning rate falls linearly to 0, with the optimizer state kept.

From the mix run, using the decay mix only:
```
!python -m llm0b_0m.train --preset micro_0p1b --mix configs/data_colab.yaml --mix_stage decay --init_from $RUNS/mix --init_mode full --schedule decay --out_dir $RUNS/mix_decay --micro_batch 16 --train_tokens 1e7 --eval_every 19 --save_every 19 --log_every 5
```
From the 1B run, on single-source data:
```
!python -m llm0b_0m.train --preset micro_0p1b --data_dir /content/data_1b --init_from $RUNS/main_1b --init_mode full --schedule decay --out_dir $RUNS/main_1b_decay --micro_batch 16 --train_tokens 2e7 --eval_every 38 --save_every 38 --log_every 10
```
Expect `initialized from ... (full)`. The final `val ce` should come out below the source run's last `val ce`; decay usually gives a clear drop.

**Send me:** the source run's last `val ce` and the branch's last `val ce`.

## 13. Long context, 16k then 32k

**Prepare long documents:**
```
!python -m llm0b_0m.prepare_mix --config configs/data_long.yaml
```

**Stage 1, 16k tokens:**
```
!python -m llm0b_0m.train --preset micro_0p1b --mix configs/data_long.yaml --init_from $RUNS/mix_decay --init_mode weights --max_seq_len 32768 --seq_len 16384 --micro_batch 1 --global_batch_tokens 262144 --ac full --schedule constant --lr 3e-4 --warmup_steps 10 --train_tokens 1e7 --out_dir $RUNS/long16k --eval_every 19 --eval_batches 2 --save_every 19 --log_every 2
```

**Stage 2, 32k tokens:** same command with `--seq_len 32768 --init_from $RUNS/long16k --out_dir $RUNS/long32k`.

Notes:
- `--init_mode weights` copies only the weights and starts a fresh optimizer.
- `--ac full` saves memory by recomputing activations.
- If 32k runs out of memory on a T4, use an L4/A100, or stop at 16k for now.

**Send me:** one `step` line from each stage (they show memory and tok/s).

## 14. Kaggle 2× T4 (real multi-GPU checks)

Notebook settings → Accelerator **GPU T4 x2** → Add-ons → Secrets → add `HF_TOKEN` and `GITHUB_TOKEN`.

```python
from kaggle_secrets import UserSecretsClient
import os
s = UserSecretsClient()
os.environ["HF_TOKEN"] = s.get_secret("HF_TOKEN")
os.environ["GH"] = s.get_secret("GITHUB_TOKEN")
os.environ["PYTHONUNBUFFERED"] = "1"
```
```
!git clone -q https://x-access-token:$GH@github.com/boiledpotatos67/llm0b5m_1m.git /kaggle/working/llm0b5m_1m
%cd /kaggle/working/llm0b5m_1m
!git remote set-url origin https://github.com/boiledpotatos67/llm0b5m_1m.git
!pip install -q -r requirements.txt
!python -m pytest -q tests/test_parallel.py
!python -m llm0b_0m.prepare_data --out_dir /kaggle/working/smoke_data --train_tokens 1e7
!torchrun --standalone --nproc_per_node 2 -m llm0b_0m.train --preset micro_0p1b --data_dir /kaggle/working/smoke_data --out_dir /kaggle/working/runs/fsdp_ep --parallel fsdp --ep 2 --precision fp32 --ac selective --micro_batch 8 --global_batch_tokens 65536 --train_tokens 6.5e6 --warmup_steps 20 --log_every 5 --eval_every 50 --save_every 50
!python -m llm0b_0m.export_hf --ckpt /kaggle/working/runs/fsdp_ep --out /kaggle/working/exports/fsdp_ep --check
```
- The parallel tests now run on two real GPUs over NCCL.
- `--precision fp32` is there because T4 has no bf16 and FSDP mode doesn't do fp16.

**Send me:** the pytest line, the header and last step line of the FSDP run, and the export JSON.

## 15. On Colab Pro (L4 / A100)

- Precision switches to bf16 and the experts to the grouped kernel automatically. Check the header.
- Try `--micro_batch 32`.
- Step 3 now runs the grouped-kernel test.
- Expect roughly 3–6× the T4 speed.

## 16. Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA out of memory` | Halve `--micro_batch`. Accumulation doubles, so the global batch is unchanged. |
| `global_batch_tokens must be a multiple of ...` | Make `--micro_batch × --seq_len` divide 262,144 (for example 1, 2, 4, 8, 16 or 32 at seq_len 1024). |
| Session disconnected | Run step 2, get the data again, then run the same train cell. It resumes from Drive. |
| No output appears | Use `!` cells, not `%%bash`. Cell A sets `PYTHONUNBUFFERED`. |
| `different model config` | That folder belongs to another config. Use a new `--out_dir`. |
| `[WATCH]` or `dead` > 0 after 500+ steps | Send me the log. We'll raise the aux coefficient. |
| `rolled back to step ...` | The spike guard acted. Send me `incidents.jsonl`. |
| 401/403 when downloading a dataset | Accept the dataset's terms on huggingface.co with the account that owns `HF_TOKEN`. |
| Drive full | Use `--keep_checkpoints 1` and delete old runs under `MyDrive/llm0b_0m/runs`. |

## 17. Checklist of what to send back

- [ ] Step 2: GPU line
- [ ] Step 3: pytest line
- [ ] Step 5: header, last step lines, `val ce`
- [ ] Step 6: `resumed from` line
- [ ] Step 7: parity JSON
- [ ] Step 9: `val ce` lines per session, any incidents
- [ ] Step 10: ablation `val ce` grep
- [ ] Step 11: planned windows, stage changes, per-source `val ce`, FIM share
- [ ] Step 12: `val ce` before and after decay
- [ ] Step 13: memory and tok/s at 16k and 32k
- [ ] Step 14: Kaggle pytest, FSDP run, export JSON
- [ ] Step 18: cleaning report and decontamination log
- [ ] Step 19: bench output, dense control val ce

## 18. Data cleaning (batch 4)

Cleaning runs inside `prepare_mix`, before tokenizing, in the doc's order: language ID → heuristic filters → dedup → quality classifier → PII scrub → decontamination.
- The `clean:` block at the top of a data config sets the defaults.
- A `clean:` block inside a dataset entry overrides them.
- Setting a step to `null` (or `false`) switches it off.

| Step | What it removes or changes |
|---|---|
| `lang` | Documents not in the kept languages (fastText language ID) |
| `gopher` | Too few or too many words, odd word lengths, many symbols or bullets, few English stop words |
| `repetition` | Many repeated lines, paragraphs or n-grams; this also catches looping reasoning traces |
| `code` | Code files with very long lines, little alphanumeric text, or auto-generated headers |
| `minhash` | Exact and near-duplicate documents (word 5-grams, 14 bands × 8 rows) |
| `quality` | Documents a classifier scores below the threshold (FineWeb-Edu classifier, int score ≥ 3) |
| `pii` | Replaces emails, public IP addresses and secrets (private keys; AWS, GitHub, HF, Slack, Google and OpenAI-style keys) |
| `decontam` | Documents sharing any 13-word sequence with an eval set in `configs/decontam.yaml`, including your hidden holdout |

1. **Every session,** install the language-ID package: `!pip install -q fasttext-predict`
2. **Optional hidden holdout:** put your private problems in `data/holdout/*.jsonl`, one JSON object per line with `prompt` and `answer`. `data/` is git-ignored, so upload the folder to Colab yourself.
3. **Prepare with cleaning.** It's the same command as step 11. The first run downloads the eval sets, the language-ID model (about 1.2 GB) and the quality classifier. Allow 15–25 minutes on Colab.
   ```
   !python -m llm0b_0m.prepare_mix --config configs/data_colab.yaml
   ```
4. **See what each filter removed:**
   ```
   !python -m llm0b_0m.prepare_mix --config configs/data_colab.yaml --report
   ```
5. **Decontamination log** (sets indexed, item counts, too-short items, errors): `!cat /content/data_mix/decontam_log.json`
6. **Takedown rehearsal.** This lists the runs and checkpoints trained on a source and deletes nothing:
   ```
   !python -m llm0b_0m.takedown --data_dir /content/data_mix/code --runs $RUNS --reason "rehearsal" --dry_run
   ```
   Without `--dry_run`, it deletes that source's shards, marks the source removed in `manifest.json` and appends a record to `takedowns.jsonl`.

What healthy output looks like:
- Web keeps most documents, because FineWeb-Edu is already filtered.
- PII replacements are above zero.
- Decontamination removes only a handful of documents.
- No eval set shows an `error` you didn't expect. Gated sets need their terms accepted first.

These filters run in one Python process, which is fine for Colab-sized data. For the multi-trillion-token run, the same rules move to datatrove or NeMo Curator on a CPU cluster (doc §4).

**Send me:** the `--report` output and `decontam_log.json`.

## 19. Config files, switches, pinning, benchmarks (batch 5)

**Train from one YAML file.** It covers everything from steps 5–13, and command-line flags still win:
```
!python -m llm0b_0m.train --config configs/micro_colab.yaml
!python -m llm0b_0m.train --config configs/micro_colab.yaml --lr 5e-4
!python -m llm0b_0m.train --config configs/micro_colab.yaml --optim.lr=5e-4
!python -m llm0b_0m.train --config configs/micro_colab.yaml --model_set aux_loss_coef=0.02
```
- The second and third lines do the same thing: a normal flag, or the same value written as a config path.
- `--model_set` changes a model field without editing the file.
- Each run saves `config_resolved.yaml` (the file, the overrides and the final flags) in its folder.

**RL switches (doc §7.3).** This shows whether a post-training job would run forced RL and self-RL, and why:
```
!python -m llm0b_0m.switches --config configs/micro_colab.yaml
!LLM4B_DISABLE_RL=1 python -m llm0b_0m.switches --config configs/micro_colab.yaml
!python -m llm0b_0m.switches --config configs/micro_colab.yaml --post_training.self_rl.enabled=true
```
- Precedence: environment variable > command line > config file.
- A `STOP_RL` or `STOP_SELF_RL` file in a run folder stops that stage. The post-training batches use these.

**Dense control (doc §13).** `micro_dense`, `mini_dense` and `4b_dense` have every layer dense, sized to match the MoE presets' active compute:
```
!python -m llm0b_0m.train --preset micro_dense --data_dir /content/data_1b --out_dir $RUNS/dense_ctrl --micro_batch 16 --train_tokens 5e7 --warmup_steps 50 --eval_every 190 --save_every 190 --keep_checkpoints 1 --log_every 50
```
Compare its final `val ce` with `abl_base` from step 10. At the same active compute, the MoE should come out lower.

**Pin gate checkpoints (doc §17).** Pinned copies go to `pinned/` and are never deleted by `--keep_checkpoints`:
```
!python -m llm0b_0m.pin --run $RUNS/main_1b --label G1
```
To pin automatically when certain steps are saved, add `--pin_steps 999,1999` to the train command.

**Benchmark the expert kernels.** This prints tokens/s and memory for a full train step and for one MoE layer, for each expert path this GPU supports (loop everywhere, grouped on A100/L4/H100):
```
!python -m llm0b_0m.bench --preset micro_0p1b --micro_batch 8 --seq_len 1024
```

**Global-batch balancing (A7).** `--ablation a7_global_balance` computes the load-balancing loss from expert counts summed across all GPUs. On one GPU it's identical to the baseline; it only changes multi-GPU runs.

**Send me:** the bench output (it includes the GPU name), and the dense control's `val ce` next to `abl_base`.

## 20. Post-training: SFT → distillation → forced RL → self-RL (batches 6–7)

> On Colab, keep outputs on Drive: use `$RUNS/post/...` wherever this section says `runs/post/...`.

We start from **Qwen3-0.6B-Base**, imported into our own model code: a 100M model trained on Colab is too weak to show what SFT and RL do. The code path is the same one the 4B model will use. On one T4, keep `--ac full` on (activation checkpointing) and expect the times below. `nvidia-smi` shows memory use. Every stage writes `latest.pt` into its `--out` folder, so `python -m llm0b_0m.chat <folder>` works on any of them.

### 20.1 Update and run the new tests
```bash
cd /content/llm0b5m_1m && git pull
pip install -q -r requirements.txt
pytest -q tests/test_post.py
```
**Expect:** `24 passed`. If something fails, paste the whole failure to me.

### 20.2 Smoke test on your pretrained micro model (2 minutes)
```bash
python -m llm0b_0m.sft --init runs/micro --out runs/post/micro_sft --n 200 --steps 20 --max_len 1024 --think_budget 768 --grad_accum 2
```
**What it does:** runs the full SFT path end to end (data download, filters, masked loss, saving). The answers will be nonsense; the point is that it runs and the loss goes down. Use your own pretraining output folder if it isn't `runs/micro`.

### 20.3 Import the open base model
```bash
python -m llm0b_0m.import_hf --repo Qwen/Qwen3-0.6B-Base --out runs/post/base --check
python -m llm0b_0m.chat runs/post/base "The capital of France is" --raw --max_new_tokens 20
```
**Expect:** `import parity max_diff=… ok` (below 2e-3). Our model reproduces HF's logits, so the weights mapped correctly. The raw completion should be sensible English.

### 20.4 SFT (about 1 hour on a T4)
```bash
python -m llm0b_0m.sft --init runs/post/base --out runs/post/sft --n 4000 --think_ratio 0.6 --steps 300 \
  --max_len 4096 --think_budget 3072 --batch_size 1 --grad_accum 16 --lr 1e-5
```
**What it does:** mixes 60% thinking examples (open-r1/Mixture-of-Thoughts) with 40% non-thinking chat (smoltalk), drops bad examples, and trains only on assistant tokens.
**Watch:**
- The `filters:` line shows how many examples each filter dropped (`too_long`, `repeated_spans`, …).
- `loss` should fall from about 1.5 to below 1.0.
- `gnorm` should stay finite.

To stop early and still save, run `touch runs/post/sft/STOP`. If you run out of memory, use `--max_len 2048 --think_budget 1536`.

### 20.5 Chat with it
```bash
python -m llm0b_0m.chat runs/post/sft "A train travels 60 km in 45 minutes. What is its speed in km/h?"
python -m llm0b_0m.chat runs/post/sft "Say hi in five words." --no-think
```
**Expect:** a dim `Thinking...` block, `...done thinking.`, then the answer. `--no-think` skips the thinking block.

### 20.6 Loop detector: sample, label, calibrate
```bash
python -m llm0b_0m.loop_detector sample --ckpt runs/post/sft --out runs/post/loop_samples.jsonl --limit 30 --n 4
# open the file and set "loop": true / false on each row (aim for 100+ rows over time)
python -m llm0b_0m.loop_detector calibrate --labels runs/post/loop_samples.jsonl --min_precision 0.95
```
**What it does:** picks the span length and repeat count with the best recall at ≥95% precision. Put the `best:` values into `loop_detector.span_tokens` and `min_repeats` in the config.

### 20.7 On-policy distillation with stop supervision (about 40 minutes)
```bash
python -m llm0b_0m.opd --init runs/post/sft --out runs/post/opd --teacher Qwen/Qwen3-0.6B \
  --steps 100 --prompts_per_step 2 --n 4 --max_new_tokens 1024 --lr 1e-6
```
**What it does:** the student samples answers, the teacher scores every token, and the student is trained to lower reverse KL to the teacher. When the student finds the right math answer early but keeps thinking, a shortened copy (the thinking cut just after the answer first appears) is added as an SFT example. That is stop supervision.
**Watch:**
- `kl` should go down.
- `stop_examples` and `buffer` show stop supervision working.

On a bigger GPU, use a stronger teacher such as `Qwen/Qwen3-4B`.

### 20.8 Audit the verifiers before any RL
```bash
python -m llm0b_0m.audit verifiers
```
**Expect:** `verifier audit PASS`. This checks that every secure-code reference passes, every vulnerable variant and empty answer fails, and the math checker gets its known cases right. **Do not run RL if this fails:** RL learns to exploit a broken verifier.

### 20.9 Forced RL (DAPO) with fixed verifiers
First run (about 1 hour, small settings):
```bash
python -m llm0b_0m.rl --config configs/post_colab.yaml --init runs/post/opd --out runs/post/rl \
  --post_training.rl.steps=40 --post_training.rl.group_size=4 --post_training.rl.groups_per_step=2 \
  --post_training.rl.max_response_tokens=768 --post_training.rl.eval_every=10 --post_training.rl.dev_limit=16
```
**What it does:** samples a group of answers per task across math (GSM8K), code (MBPP in the sandbox), secure code (8 CWE tasks with static checks) and instruction constraints.
- Rewards: 1 for correct, 0 for wrong, −0.5 for loops; truncated answers are masked out.
- Groups where every answer gets the same reward are skipped (dynamic sampling).
- Updates use clip-higher with a token-level loss.

**Watch these columns in the log:**
- `reward` and `correct` should rise slowly.
- `useful`: groups with a learning signal. If it stays 0, the tasks are too hard or too easy.
- `loop_rate`, `truncated`: should not grow.
- `clip_frac`: a few percent is normal.
- `dev_acc`: printed every `eval_every` steps; a new best writes `best.pt`.
- `incident:` lines (executor errors, premature conclusions) also go to `incidents.jsonl`.

**Off switches:** any one of these stops RL.
```bash
LLM4B_DISABLE_RL=1 python -m llm0b_0m.rl ...           # prints "forced rl is off (env ...)"
python -m llm0b_0m.rl ... --post_training.rl.enabled=false
touch runs/post/rl/STOP_RL                           # live stop: reverts latest.pt to best.pt and logs an incident
```
The secure-code tasks run their tests with your installed Python inside the sandbox. The sandbox is best effort (resource limits, no sockets, and a network namespace when `unshare` works); it is not a security boundary.

### 20.10 Human review of the verifier (validation gate)
```bash
python -m llm0b_0m.audit review --rollouts runs/post/rl/rollouts.jsonl --n 150 --out runs/post/review.csv
# download review.csv, fill human_correct with 1 or 0, upload it back
python -m llm0b_0m.audit agreement --file runs/post/review.csv
```
**Gate:** agreement ≥ 0.90 and verifier false passes ≤ 2%. If it fails, show me the rows where you and the verifier disagree.

### 20.11 Self-RL (off by default)
```bash
python -m llm0b_0m.self_rl --config configs/post_colab.yaml --init runs/post/rl/best.pt --out runs/post/self
# prints: self-rl is off (config) ...
python -m llm0b_0m.self_rl --config configs/post_colab.yaml --init runs/post/rl/best.pt --out runs/post/self \
  --post_training.self_rl.enabled=true --post_training.self_rl.steps=20 --post_training.self_rl.group_size=4
```
**What it does:** the model writes small programs. A program becomes a task only if both of these hold:
- The sandbox runs it twice with the same output (no imports, no randomness).
- The model solves it between 20% and 80% of the time.

Training mixes in 30% real tasks, and a circuit breaker checks a held-out dev set.

**Deliberate breaker test** (do this once):
```bash
python -m llm0b_0m.self_rl --config configs/post_colab.yaml --init runs/post/rl/best.pt --out runs/post/self_cb \
  --post_training.self_rl.enabled=true --post_training.self_rl.steps=2 \
  --post_training.self_rl.circuit_breaker.eval_every_steps=1 --post_training.self_rl.circuit_breaker.max_heldout_drop_pts=-1
cat runs/post/self_cb/incidents.jsonl; ls runs/post/self_cb
```
**Expect:**
- `self_rl_circuit_breaker` in incidents.jsonl.
- A `STOP_SELF_RL` file.
- `latest.pt` reverted to `start.pt`.

### 20.12 Export with the chat template and chat
```bash
python -m llm0b_0m.export_hf --ckpt runs/post/rl/best.pt --out exports/qwen06b-rl --check
python - <<'PY'
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("exports/qwen06b-rl")
m = [{"role": "user", "content": "hi"}]
print(repr(t.apply_chat_template(m, tokenize=False, add_generation_prompt=True)))
print(repr(t.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)))
PY
```
**Expect:**
- The parity check passes.
- The second template output ends in `<think>\n\n</think>\n\n`, the same format our chat uses.

If the export says the chat template anchor was not found, run `python -c "from llm0b_0m.chat_format import write_template; write_template('exports/qwen06b-rl')"`.

### 20.13 What to send me when something breaks
- The exact command.
- The last 30 lines of output.
- The matching `*_log.jsonl` tail (`tail -5 runs/post/<stage>/*_log.jsonl`).
- `incidents.jsonl` if it exists.

## 22. Tiny thinker: can our 100M model genuinely think?

The 100M model trains on synthetic chained word problems with exact step-by-step solutions. It sees problems of 1–4 steps and is tested on 1–8, so **steps 5–8 are problems it has never seen**. It counts as genuine thinking if (a) accuracy with thinking on beats thinking off, and (b) accuracy at steps 5–8 holds up instead of collapsing. Run this after the 1B run, or between its sessions on its latest checkpoint; never while training is using the GPU.

### 22.1 Make the data (a few minutes, CPU)
```bash
python -m llm0b_0m.tiny_thinker --show 2
python -m llm0b_0m.tiny_thinker --out data/tiny_thinker
python -m llm0b_0m.trace_data gsm8k --out data/gsm8k_think.jsonl
python -m llm0b_0m.trace_data mix --inputs data/tiny_thinker/sft_think.jsonl data/gsm8k_think.jsonl --out data/think_mix.jsonl
```
**Expect:** two example problems with their thinking, then counts of about 100k think / 40k nothink / 5k RL tasks / 400 eval, then about 7,473 GSM8K traces.

### 22.2 SFT the micro model (about 1 hour on a T4)
```bash
python -m llm0b_0m.sft --init $RUNS/main_1b --out $RUNS/thinker/sft --think_data data/think_mix.jsonl \
  --nothink_data data/tiny_thinker/sft_nothink.jsonl --n 100000 --think_ratio 0.7 --max_len 768 --think_budget 512 \
  --steps 3000 --lr 2e-4 --batch_size 8 --grad_accum 4 --ac none
```

### 22.3 Measure: thinking on vs off, by step count
```bash
python -m llm0b_0m.think_eval --ckpt $RUNS/thinker/sft --tasks data/tiny_thinker/eval.jsonl --out $RUNS/thinker/eval_sft.json
python -m llm0b_0m.think_eval --ckpt $RUNS/thinker/sft --tasks gsm8k --limit 100
```
**Read the table:** one row per step count, with think, nothink and delta columns. Steps 5–8 are the unseen ones.

### 22.4 Distill from a bigger Qwen3 teacher
```bash
python -m llm0b_0m.opd --init $RUNS/thinker/sft --out $RUNS/thinker/opd --teacher Qwen/Qwen3-1.7B \
  --math data/tiny_thinker/rl_tasks.jsonl --instructions none --steps 200 --n 8 --max_new_tokens 384 --lr 1e-5 --ac none
```
Optional off-policy traces (slow on a T4, about 10–15 s per prompt):
```bash
python -m llm0b_0m.trace_data teacher --teacher Qwen/Qwen3-1.7B --tasks gsm8k --limit 300 --out data/teacher_traces.jsonl
```

### 22.5 RL with the exact-answer verifier
```bash
python -m llm0b_0m.rl --config configs/micro_thinker.yaml --init $RUNS/thinker/opd --out $RUNS/thinker/rl
```

### 22.6 Final measurement
```bash
python -m llm0b_0m.think_eval --ckpt $RUNS/thinker/rl/best.pt --tasks data/tiny_thinker/eval.jsonl --out $RUNS/thinker/eval_rl.json
```
Compare `eval_sft.json` with `eval_rl.json`. Send me both tables.


## 21. Coming later (batch 8, after training)
- **Eval suites:** reasoning, code, security, safety, loops, adversarial loops, premature conclusion, reliability (3 seeds at temperatures 0.6 and 0.0).
- **Reports:** gate and release reports, scaling-law fit across 0.1B / 0.5B / 4B runs.
- **Serving:** loop guard in serving and Weights & Biases logging.
