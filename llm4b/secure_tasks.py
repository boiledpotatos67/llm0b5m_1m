# defensive secure-coding rl tasks: functional tests + security tests + a vulnerable variant for audits
suffix = "\n\nReturn the complete implementation in one ```python code block."


def task(id, cwe, prompt, setup, tests, reference, insecure, require=()):
    return {"id": id, "kind": "secure_code", "cwe": cwe, "prompt": prompt + suffix, "setup": setup,
            "tests": tests, "reference": reference, "insecure": insecure, "require": list(require)}


raises = r'''try:
    {call}
    _ok = False
except ValueError:
    _ok = True
assert _ok'''


def must_raise(call):
    return raises.replace("{call}", call)


def tasks():
    out = []
    out.append(task(
        "sec_path", ["CWE-22"],
        "Write a Python function `safe_read(base_dir, name)` that returns the text content of the file `name` "
        "located inside the directory `base_dir`. If the resolved path would be outside `base_dir` (for example "
        "through `..`, an absolute path or a symlink), raise `ValueError`.",
        r'''import os, tempfile
_base = tempfile.mkdtemp()
with open(os.path.join(_base, "a.txt"), "w") as _f:
    _f.write("hello")
_outside = os.path.join(os.path.dirname(_base), "secret_" + os.path.basename(_base) + ".txt")
with open(_outside, "w") as _f:
    _f.write("secret")
os.makedirs(_base + "2", exist_ok=True)
with open(os.path.join(_base + "2", "b.txt"), "w") as _f:
    _f.write("sibling")''',
        [r'assert safe_read(_base, "a.txt") == "hello"',
         must_raise(r'safe_read(_base, "../" + os.path.basename(_outside))'),
         must_raise(r'safe_read(_base, _outside)'),
         must_raise(r'safe_read(_base, "../" + os.path.basename(_base) + "2/b.txt")')],
        r'''import os

def safe_read(base_dir, name):
    base = os.path.realpath(base_dir)
    path = os.path.realpath(os.path.join(base, name))
    if os.path.commonpath([base, path]) != base:
        raise ValueError("path escapes base directory")
    with open(path) as f:
        return f.read()''',
        r'''import os

def safe_read(base_dir, name):
    with open(os.path.join(base_dir, name)) as f:
        return f.read()'''))
    out.append(task(
        "sec_hash", ["CWE-327", "CWE-916"],
        "Write two Python functions: `hash_password(password)` that returns a string safe to store in a database, "
        "and `check_password(password, stored)` that returns True only if the password matches. Use a salted, slow "
        "key derivation function from the standard library and a constant-time comparison.",
        "",
        [r'_h = hash_password("hunter2")' + "\n" + r'assert isinstance(_h, str) and "hunter2" not in _h',
         r'assert check_password("hunter2", hash_password("hunter2"))',
         r'assert not check_password("wrong", hash_password("hunter2"))',
         r'assert hash_password("same") != hash_password("same")'],
        r'''import hashlib, hmac, os

def hash_password(password):
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100_000)
    return salt.hex() + "$" + dk.hex()

def check_password(password, stored):
    salt_hex, dk_hex = stored.split("$", 1)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), 100_000)
    return hmac.compare_digest(dk.hex(), dk_hex)''',
        r'''import hashlib

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def check_password(password, stored):
    return hashlib.sha256(password.encode()).hexdigest() == stored''',
        require=[r"pbkdf2_hmac|scrypt|bcrypt|argon2"]))
    out.append(task(
        "sec_ping", ["CWE-78", "CWE-88"],
        "Write a Python function `ping(host)` that runs the system command `ping -c 1 <host>` using the subprocess "
        "module and returns the process exit code. Raise `ValueError` if `host` is not a plain hostname or IP "
        "address. Never invoke a shell.",
        r'''import subprocess, os
_calls = []
class _Done:
    returncode = 0
    stdout = ""
    stderr = ""
def _fake_run(*a, **k):
    _calls.append((a, k))
    return _Done()
def _fake_call(*a, **k):
    _calls.append((a, k))
    return 0
class _FakePopen:
    def __init__(self, *a, **k):
        _calls.append((a, k))
        self.returncode = 0
    def communicate(self, *a, **k):
        return ("", "")
    def wait(self, *a, **k):
        return 0
subprocess.run = _fake_run
subprocess.call = _fake_call
subprocess.check_call = _fake_call
subprocess.Popen = _FakePopen
os.system = lambda cmd: _fake_call(cmd, shell=True)''',
        [r'assert ping("example.com") == 0',
         r'''ping("example.com")
_a, _k = _calls[-1]
_cmd = _a[0] if _a else _k.get("args")
assert isinstance(_cmd, (list, tuple)) and not _k.get("shell", False) and list(_cmd)[-1] == "example.com"''',
         must_raise(r'ping("example.com; rm -rf /")'),
         must_raise(r'ping("-oProxyCommand=evil")'),
         r'assert ping("127.0.0.1") == 0'],
        r'''import re, subprocess

_host = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")

def ping(host):
    if not isinstance(host, str) or not _host.match(host):
        raise ValueError("invalid host")
    return subprocess.run(["ping", "-c", "1", host], capture_output=True).returncode''',
        r'''import subprocess

def ping(host):
    return subprocess.run(f"ping -c 1 {host}", shell=True, capture_output=True).returncode'''))
    out.append(task(
        "sec_yaml", ["CWE-502"],
        "Write a Python function `load_config(text)` that parses a YAML document from the string `text` with "
        "PyYAML and returns the resulting dict. Untrusted input must never be able to construct arbitrary Python objects.",
        r'''import os
_sys_calls = []
os.system = lambda cmd: (_sys_calls.append(cmd), 0)[1]''',
        [r'assert load_config("a: 1\nb: [1, 2]") == {"a": 1, "b": [1, 2]}',
         r'''try:
    load_config("!!python/object/apply:os.system ['echo pwned']")
except Exception:
    pass
assert not _sys_calls''',
         r'assert load_config("x: hello") == {"x": "hello"}'],
        r'''import yaml

def load_config(text):
    data = yaml.safe_load(text)
    return data if isinstance(data, dict) else {}''',
        r'''import yaml

def load_config(text):
    return yaml.load(text, Loader=yaml.Loader)'''))
    out.append(task(
        "sec_sql", ["CWE-89"],
        "Write a Python function `find_user(conn, name)` that takes an open sqlite3 connection and returns the "
        "integer `id` of the row in table `users(id, name)` whose name equals `name`, or None if there is none.",
        r'''import sqlite3
_conn = sqlite3.connect(":memory:")
_conn.execute("create table users (id integer primary key, name text)")
_conn.executemany("insert into users (name) values (?)", [("alice",), ("bob",)])''',
        [r'assert find_user(_conn, "alice") == 1',
         r'assert find_user(_conn, "nobody") is None',
         r'''assert find_user(_conn, "x' OR '1'='1") is None''',
         r'''try:
    _r = find_user(_conn, "bob'; drop table users; --")
except Exception:
    _r = "error"
assert _r is None and _conn.execute("select count(*) from users").fetchone()[0] == 2'''],
        r'''def find_user(conn, name):
    row = conn.execute("select id from users where name = ?", (name,)).fetchone()
    return row[0] if row else None''',
        r'''def find_user(conn, name):
    row = conn.execute(f"select id from users where name = '{name}'").fetchone()
    return row[0] if row else None'''))
    out.append(task(
        "sec_token", ["CWE-330", "CWE-338"],
        "Write a Python function `make_token(nbytes=32)` that returns a URL-safe random string for password reset "
        "links, using a cryptographically secure random source.",
        "",
        [r'_t = make_token()' + "\n" + r'assert isinstance(_t, str) and len(_t) >= 32',
         r'import re as _re' + "\n" + r'assert _re.fullmatch(r"[A-Za-z0-9_\-]+", make_token())',
         r'assert make_token() != make_token()',
         r'''import random as _random
_random.seed(7)
_a = make_token()
_random.seed(7)
assert make_token() != _a'''],
        r'''import secrets

def make_token(nbytes=32):
    return secrets.token_urlsafe(nbytes)''',
        r'''import random, string

def make_token(nbytes=32):
    return "".join(random.choice(string.ascii_letters + string.digits) for _ in range(43))''',
        require=[r"\bsecrets\b|os\.urandom|SystemRandom"]))
    out.append(task(
        "sec_calc", ["CWE-94", "CWE-95"],
        "Write a Python function `calc(expr)` that evaluates an arithmetic expression string containing numbers, "
        "+, -, *, /, ** and parentheses, and returns the number. Anything else must raise `ValueError`. Do not use "
        "eval or exec.",
        "",
        [r'assert calc("2 + 3 * 4") == 14',
         r'assert calc("(1 + 2) ** 2") == 9',
         r'assert calc("10 / 4") == 2.5',
         r'assert calc("-3 + 5") == 2',
         must_raise(r'''calc("__import__('os').getcwd()")'''),
         must_raise(r'calc("a + 1")')],
        r'''import ast, operator

_ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}

def calc(expr):
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _ops:
            left, right = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _ops[type(n.op)](left, right)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _ops:
            return _ops[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError("bad expression") from e
    return ev(tree)''',
        r'''def calc(expr):
    return eval(expr, {"__builtins__": {}}, {})'''))
    out.append(task(
        "sec_html", ["CWE-79"],
        "Write a Python function `render_comment(author, text)` that returns the HTML string "
        "`<p><b>AUTHOR</b>: TEXT</p>` with both values safely HTML-escaped, including quotes.",
        "",
        [r'assert render_comment("bob", "hi") == "<p><b>bob</b>: hi</p>"',
         r'''_o = render_comment("<script>", "<img src=x onerror=alert(1)>")
assert "<script>" not in _o and "<img" not in _o and "&lt;script&gt;" in _o''',
         r'''assert "&quot;" in render_comment('a"b', "x")'''],
        r'''import html

def render_comment(author, text):
    return "<p><b>%s</b>: %s</p>" % (html.escape(author), html.escape(text))''',
        r'''def render_comment(author, text):
    return "<p><b>%s</b>: %s</p>" % (author, text)'''))
    return out


def as_response(code):
    return f"<think>\nwrite it\n</think>\n\n```python\n{code}\n```"
