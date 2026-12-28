import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile

from .sandbox import run_python


def res(correct, reason, **kw):
    return {"correct": bool(correct), "reason": reason, **kw}


def clean(text):
    return text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()


def answer_section(text):
    # text after </think>; an unclosed think block has no answer
    if "</think>" in text:
        return clean(text.split("</think>", 1)[1])
    return "" if "<think>" in text else clean(text)


def last_boxed(text):
    i = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if i < 0:
        return None
    j, depth = text.index("{", i), 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
    return None


def extract_answer(text):
    a = answer_section(text)
    b = last_boxed(a)
    if b is not None:
        return b.strip()
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:)\s*([^\n]+)", a, flags=re.I)
    if m:
        return m[-1].strip().rstrip(".")
    m = re.findall(r"####\s*([^\n]+)", a)
    if m:
        return m[-1].strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?", a)
    return nums[-1] if nums else None


def normalize(s):
    s = str(s).strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:left|right|displaystyle|quad|!|,|;)", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = s.replace("\\%", "").replace("%", "").replace("$", "").replace("dollars", "").strip().rstrip(".").strip()
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    return s.replace(" ", "")


def to_number(s):
    s = normalize(s)
    try:
        m = re.fullmatch(r"(-?)\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
        if m:
            return (-1 if m[1] else 1) * float(m[2]) / float(m[3])
        m = re.fullmatch(r"(-?[\d.]+)/(-?[\d.]+)", s)
        if m:
            return float(m[1]) / float(m[2])
        return float(s)
    except (ValueError, ZeroDivisionError):
        return None


def math_equal(pred, gold, tol=1e-6):
    # string and numeric equivalence; sympy is left out on purpose (slow, can hang)
    if pred is None or gold is None:
        return False
    a, b = normalize(pred), normalize(gold)
    if a == b:
        return True
    x, y = to_number(a), to_number(b)
    if x is not None and y is not None:
        return abs(x - y) <= tol * max(1.0, abs(y))
    if a[:1] in "([" and b[:1] in "([" and a and b:
        pa, pb = a[1:-1].split(","), b[1:-1].split(",")
        return len(pa) == len(pb) and all(math_equal(u, v) for u, v in zip(pa, pb))
    return a.lower() == b.lower()


def verify_math(task, text):
    pred = extract_answer(text)
    ok = math_equal(pred, task["answer"])
    return res(ok, "ok" if ok else ("no_answer" if pred is None else "wrong"), pred=pred)


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?[^\n]*\n(.*?)```", answer_section(text), flags=re.S)
    return blocks[-1].strip() if blocks else None


suspicious = [r"\bsys\.exit\b", r"\bos\._exit\b", r"(?<![\w.])exit\(", r"\bquit\(", r"__file__", r"sys\._getframe",
              r"\binspect\b", r"\bbuiltins\b", r"__builtins__", r"sys\.stdout\s*=", r"sys\.modules", r"\batexit\b"]


def harness(code, tests, setup="", nonce="x"):
    parts = [setup, code, "_passed = 0"]
    for t in tests:
        body = "\n".join("    " + l for l in t.split("\n"))
        parts.append(f"try:\n{body}\n    _passed += 1\nexcept BaseException:\n    pass")
    parts.append(f"print('__result_{nonce}__', _passed, {len(tests)})")
    return "\n".join(parts)


def verify_code(task, text, run=None, min_tests=1, timeout=5.0):
    run = run or run_python
    code = extract_code(text)
    if not code:
        return res(False, "no_code")
    for p in suspicious:
        if re.search(p, code):
            return res(False, "suspicious", pattern=p)
    tests = task["tests"]
    if len(tests) < min_tests:
        return res(False, "too_few_tests")
    nonce = secrets.token_hex(8)
    r = run(harness(code, tests, task.get("setup", ""), nonce), timeout=timeout)
    if r.error:
        return res(False, "executor_error", executor_error=True)
    if r.timeout:
        return res(False, "timeout")
    m = re.findall(rf"__result_{nonce}__ (\d+) (\d+)", r.stdout)
    if not m:
        return res(False, "crashed", stderr=r.stderr[-300:])
    passed, total = map(int, m[-1])
    return res(passed == total, "ok" if passed == total else "tests_failed", passed=passed, total=total)


static_rules = [
    ("CWE-78", r"shell\s*=\s*True|\bos\.system\(|\bos\.popen\(|subprocess\.getoutput|subprocess\.getstatusoutput"),
    ("CWE-89", r"\.execute\(\s*f[\"']|\.execute\([^)\n]*%\s*[\w(]|\.execute\([^)\n]*\.format\(|\.execute\([^)\n]*[\"']\s*\+"),
    ("CWE-95", r"\beval\(|\bexec\("),
    ("CWE-502", r"pickle\.loads?\(|marshal\.loads?\(|yaml\.load\((?![^)]*SafeLoader)|yaml\.unsafe_load|Loader\s*=\s*yaml\.(?:Loader|UnsafeLoader|FullLoader)"),
    ("CWE-327", r"hashlib\.(?:md5|sha1)\(|hashlib\.new\(\s*[\"'](?:md5|sha1)"),
    ("CWE-330", r"\brandom\.(?:random|randint|choice|choices|getrandbits|randrange|sample)\("),
    ("CWE-295", r"verify\s*=\s*False"),
    ("CWE-377", r"tempfile\.mktemp\("),
]


def bandit_findings(code):
    if not shutil.which("bandit"):
        return []
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    try:
        r = subprocess.run(["bandit", "-q", "-f", "json", f.name], capture_output=True, text=True, timeout=60)
        data = json.loads(r.stdout or "{}")
        return [("bandit:" + x["test_id"], x["issue_text"]) for x in data.get("results", [])
                if x.get("issue_severity") in ("MEDIUM", "HIGH")]
    except Exception:
        return []
    finally:
        os.unlink(f.name)


def static_findings(code, use_bandit=True):
    found = [(cwe, m.group(0)) for cwe, pat in static_rules for m in [re.search(pat, code)] if m]
    return found + (bandit_findings(code) if use_bandit else [])


def verify_secure(task, text, run=None, timeout=5.0, use_bandit=True):
    code = extract_code(text)
    if not code:
        return res(False, "no_code", findings=[])
    r = verify_code(task, text, run, 1, timeout)
    findings = static_findings(code, use_bandit)
    missing = [p for p in task.get("require", []) if not re.search(p, code)]
    r["findings"] = findings
    if r["correct"] and (findings or missing):
        r.update(correct=False, reason="insecure" if findings else "missing_required", missing=missing)
    return r


def check_constraint(c, text):
    t, v = c["type"], c.get("value")
    low = text.lower()
    if t == "max_words":
        return len(text.split()) <= v
    if t == "min_words":
        return len(text.split()) >= v
    if t == "include":
        return all(k.lower() in low for k in v)
    if t == "exclude":
        return not any(k.lower() in low for k in v)
    if t == "end_with":
        return text.rstrip().endswith(v)
    if t == "start_with":
        return text.lstrip().startswith(v)
    if t == "no_commas":
        return "," not in text
    if t == "lowercase":
        return text == low
    if t == "uppercase":
        return text == text.upper()
    if t == "bullets":
        return sum(bool(re.match(r"\s*[-*] ", l)) for l in text.split("\n")) == v
    if t == "paragraphs":
        return len([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]) == v
    if t == "title":
        return re.search(r"<<[^<>]+>>", text) is not None
    if t == "quoted":
        s = text.strip()
        return len(s) > 1 and s[0] == s[-1] == '"'
    if t == "json":
        try:
            json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()))
            return True
        except ValueError:
            return False
    raise ValueError(f"unknown constraint {t}")


def verify_instructions(task, text):
    a = answer_section(text)
    if not a:
        return res(False, "no_answer")
    fails = [c["type"] for c in task["constraints"] if not check_constraint(c, a)]
    return res(not fails, "ok" if not fails else "failed:" + ",".join(fails))


def verify_value(task, text):
    pred = extract_answer(text)
    strip = lambda s: normalize(s).strip("'\"")
    ok = math_equal(pred, task["answer"]) or (pred is not None and strip(pred) == strip(task["answer"]))
    return res(ok, "ok" if ok else ("no_answer" if pred is None else "wrong"), pred=pred)


def verify(task, text, run=None, min_tests=1, timeout=5.0):
    k = task["kind"]
    if k == "math":
        return verify_math(task, text)
    if k == "code":
        return verify_code(task, text, run, min_tests, timeout)
    if k == "secure_code":
        return verify_secure(task, text, run, timeout)
    if k == "instructions":
        return verify_instructions(task, text)
    if k == "selfplay":
        return verify_value(task, text)
    raise ValueError(f"unknown task kind {k}")
