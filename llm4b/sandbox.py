import os
import shutil
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

# best effort isolation for verifier runs: rlimits, no sockets, own session, temp cwd,
# and a fresh network namespace when unshare works. not a security boundary.
prelude = """import resource as _r, socket as _s
def _lim(k, v):
    try:
        _r.setrlimit(k, (v, v))
    except Exception:
        pass
_lim(_r.RLIMIT_CPU, {cpu})
_lim(_r.RLIMIT_FSIZE, {fsize})
{mem}
def _no_net(*a, **k):
    raise OSError("network is disabled in the sandbox")
_s.socket = _no_net
_s.create_connection = _no_net
_s.getaddrinfo = _no_net
del _lim, _no_net, _r, _s
"""


@dataclass
class Result:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    timeout: bool = False
    error: bool = False


_unshare = None


def use_unshare():
    global _unshare
    if _unshare is None:
        _unshare = False
        if sys.platform.startswith("linux") and shutil.which("unshare"):
            try:
                _unshare = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=5).returncode == 0
            except Exception:
                _unshare = False
    return _unshare


def make_prelude(timeout, mem_mb):
    mem = f"_lim(_r.RLIMIT_AS, {mem_mb * 1024 * 1024})" if sys.platform.startswith("linux") else ""
    return prelude.format(cpu=int(timeout) + 1, fsize=10 * 1024 * 1024, mem=mem)


def run_python(code, timeout=5.0, mem_mb=1024):
    d = tempfile.mkdtemp(prefix="llm4b_sb_")
    path = os.path.join(d, "main.py")
    with open(path, "w") as f:
        f.write(make_prelude(timeout, mem_mb) + "\n" + code + "\n")
    cmd = [sys.executable, "-I", "-B", path]
    if use_unshare():
        cmd = ["unshare", "-rn"] + cmd
    env = {"PATH": "/usr/bin:/bin", "HOME": d, "PYTHONHASHSEED": "0", "LANG": "C.UTF-8"}
    try:
        try:
            p = subprocess.Popen(cmd, cwd=d, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 stdin=subprocess.DEVNULL, start_new_session=True, text=True)
        except OSError as e:
            return Result(False, -1, "", str(e), error=True)
        timed = False
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed = True
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            out, err = p.communicate()
        return Result(p.returncode == 0 and not timed, p.returncode, out[-20000:], err[-5000:], timed)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_many(codes, timeout=5.0, workers=4):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda c: run_python(c, timeout), codes))
