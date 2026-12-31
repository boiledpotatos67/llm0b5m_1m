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
