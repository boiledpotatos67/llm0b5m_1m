#!/usr/bin/env bash
# update_step12.sh: muon newton-schulz precision switch; the muon dist check compares in fp32
set -euo pipefail
cd "$(dirname "$0")"
python - <<'PY'
import re
p = "llm0b_0m/muon.py"
s = open(p).read()
old = "x = g.bfloat16() if g.is_cuda else g.float()"
new = 'x = g.bfloat16() if g.is_cuda and os.environ.get("LLM0B_MUON_NS_FP32") != "1" else g.float()'
if new not in s:
    assert old in s, "muon.py anchor not found"
    s = s.replace(old, new, 1)
    if not re.search(r"^import os$", s, flags=re.M):
        s = "import os\n" + s
    open(p, "w").write(s)
    print("muon.py: fp32 switch added")
p = "llm0b_0m/dist_check.py"
s = open(p).read()
if "LLM0B_MUON_NS_FP32" not in s:
    m = re.search(r"^(\s*)(\w+) = (\w+)\.parse_args\(\)\s*$", s, flags=re.M)
    assert m, "dist_check.py parse_args anchor not found"
    ind, name = m[1], m[2]
    s = s[:m.end()] + f'\n{ind}if {name}.case == "muon":\n{ind}    os.environ["LLM0B_MUON_NS_FP32"] = "1"' + s[m.end():]
    if not re.search(r"^import os$", s, flags=re.M):
        s = "import os\n" + s
    open(p, "w").write(s)
    print("dist_check.py: muon case compares in fp32")
PY
pytest -q
