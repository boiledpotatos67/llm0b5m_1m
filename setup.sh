#!/usr/bin/env bash
# update_step13.sh: nccl device_id (fixes the barrier warning), quiet pytest dcp warning, OMP line in the kaggle runbook
set -euo pipefail
cd "$(dirname "$0")"
python - <<'PY'
p = "llm0b_0m/parallel.py"
s = open(p).read()
old = 'dist.init_process_group("nccl" if device == "cuda" else "gloo")'
new = 'dist.init_process_group("nccl" if device == "cuda" else "gloo", device_id=torch.device("cuda", local) if device == "cuda" else None)'
if new not in s:
    assert old in s, "parallel.py anchor not found"
    open(p, "w").write(s.replace(old, new, 1))
    print("parallel.py: device_id passed to init_process_group")

p = "conftest.py"
s = open(p).read()
if "torch.distributed is disabled" not in s:
    if "def pytest_configure" in s:
        print("conftest.py already has pytest_configure; add the filter by hand")
    else:
        s = s.rstrip() + '\n\n\ndef pytest_configure(config):\n    config.addinivalue_line("filterwarnings", "ignore:torch.distributed is disabled:UserWarning")\n'
        open(p, "w").write(s)
        print("conftest.py: dcp single-process warning filtered")

p = "docs/colab_runbook.md"
s = open(p).read()
i = s.find("## K2.")
line = 'os.environ["OMP_NUM_THREADS"] = str(max(1, os.cpu_count() // 2))'
if i >= 0 and line not in s:
    anchor = 'os.environ["PYTHONUNBUFFERED"] = "1"'
    j = s.find(anchor, i)
    if j >= 0:
        k = j + len(anchor)
        s = s[:k] + "\n" + line + s[k:]
        open(p, "w").write(s)
        print("runbook: OMP_NUM_THREADS added to the Kaggle setup cell")
elif i < 0:
    print("runbook has no Kaggle section yet (run runbook_part1/2 first); skipped")
PY

pytest -q
