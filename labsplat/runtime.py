"""Run directories, STATUS logging, resumable step markers, detaching, process waits.

Conventions
-----------
* Every stage invocation writes into its own run directory ``<ws>/runs/<kind>_<stamp>``
  (or resumes one given with ``--resume``). Inputs and earlier runs are never modified.
* ``STATUS`` in the run dir gets exactly one line per event:
  ``2026-11-29T10:00:00 <stage> <step> <event> [key=value ...]``
* A step is done when ``.done/<step>`` exists; re-running skips it.
* Long stages re-exec themselves with ``setsid nohup`` so an SSH drop does not kill them.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence


def now_iso() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def stamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


class StepFailed(RuntimeError):
    pass


class Run:
    """A run directory with a STATUS log and step markers."""

    def __init__(self, root: Path, stage: str):
        self.root = Path(root)
        self.stage = stage
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / ".done").mkdir(exist_ok=True)
        self.status_path = self.root / "STATUS"

    # -- logging -----------------------------------------------------------
    def log(self, step: str, event: str, **kv) -> None:
        parts = [now_iso(), self.stage, step, event]
        for k, v in kv.items():
            if isinstance(v, float):
                v = f"{v:.6g}"
            v = str(v).replace("\n", " ")
            parts.append(f"{k}={v}")
        line = " ".join(parts)
        with open(self.status_path, "a") as fh:
            fh.write(line + "\n")
        print(line, flush=True)

    # -- markers -----------------------------------------------------------
    def marker(self, step: str) -> Path:
        return self.root / ".done" / step

    def is_done(self, step: str) -> bool:
        return self.marker(step).exists()

    def mark_done(self, step: str, info: Optional[dict] = None) -> None:
        self.marker(step).write_text(json.dumps(info or {}, indent=1, default=str))

    def done_info(self, step: str) -> dict:
        p = self.marker(step)
        if not p.exists():
            return {}
        txt = p.read_text().strip()
        return json.loads(txt) if txt else {}

    @contextlib.contextmanager
    def step(self, name: str):
        """``with run.step("x") as s: if s.todo: ...`` -- body only runs when not done."""
        st = _StepState(self, name)
        if self.is_done(name):
            self.log(name, "skip", reason="marker")
            st.todo = False
            yield st
            return
        self.log(name, "start")
        t0 = time.time()
        try:
            yield st
        except Exception as e:  # noqa: BLE001
            self.log(name, "fail", error=f"{type(e).__name__}: {e}")
            raise
        self.mark_done(name, st.info)
        self.log(name, "done", secs=round(time.time() - t0, 1), **{k: v for k, v in st.info.items() if _short(v)})

    # -- json helpers ------------------------------------------------------
    def write_json(self, rel: str, obj) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2, default=_json_default))
        os.replace(tmp, p)
        return p

    def read_json(self, rel: str):
        return json.loads((self.root / rel).read_text())


def _short(v) -> bool:
    return isinstance(v, (int, float, str, bool)) and len(str(v)) < 80


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


class _StepState:
    def __init__(self, run: Run, name: str):
        self.run = run
        self.name = name
        self.todo = True
        self.info: dict = {}


# ---------------------------------------------------------------------------
# run directory management
# ---------------------------------------------------------------------------

def new_run_dir(runs_dir: Path, kind: str) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    base = runs_dir / f"{kind}_{stamp()}"
    p = base
    i = 1
    while p.exists():
        p = Path(f"{base}_{i}")
        i += 1
    p.mkdir(parents=True)
    return p


def resolve_run(runs_dir: Path, kind: str, spec: str, require_marker: Optional[str] = None) -> Path:
    """Resolve ``latest`` (newest finished run of a kind) or an explicit path."""
    if spec and spec != "latest":
        p = Path(spec).expanduser()
        if not p.is_absolute():
            cand = runs_dir / spec
            p = cand if cand.exists() else p.resolve()
        if not p.exists():
            raise FileNotFoundError(f"run {spec} not found")
        return p
    cands = sorted(runs_dir.glob(f"{kind}_*"), key=lambda q: q.name, reverse=True)
    for c in cands:
        if require_marker is None or (c / ".done" / require_marker).exists():
            return c
    raise FileNotFoundError(f"no finished {kind}_* run in {runs_dir} (marker {require_marker})")


# ---------------------------------------------------------------------------
# subprocesses
# ---------------------------------------------------------------------------

def run_cmd(cmd: Sequence[str], run: Optional[Run] = None, step: str = "cmd", log_file: Optional[Path] = None,
            env: Optional[dict] = None, side_job: bool = False, oom_score: int = 1000, cwd: Optional[Path] = None) -> None:
    """Run a command to completion, teeing output to ``log_file``. Raises on failure."""
    cmd = [str(c) for c in cmd]
    if side_job:
        cmd = choom_wrap(cmd, oom_score)
    if run is not None:
        run.log(step, "exec", cmd=shlex.join(cmd)[:400])
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    if log_file is None and run is not None:
        log_file = run.root / "logs" / f"{step}.log"
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a") as lf:
            lf.write(f"\n# {now_iso()} $ {shlex.join(cmd)}\n")
            lf.flush()
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=full_env, cwd=cwd)
    else:
        proc = subprocess.run(cmd, env=full_env, cwd=cwd)
    if proc.returncode != 0:
        raise StepFailed(f"{cmd[0]} exited {proc.returncode} (log: {log_file})")


def choom_wrap(cmd: list[str], score: int = 1000) -> list[str]:
    """Prefix with ``choom -n <score> --`` so the OOM killer picks this job first."""
    if shutil.which("choom"):
        return ["choom", "-n", str(score), "--", *cmd]
    return cmd


def set_own_oom_score(score: int = 1000) -> None:
    try:
        Path("/proc/self/oom_score_adj").write_text(str(score))
    except OSError:
        pass


def detach(argv: list[str], run_dir: Path, side_job: bool = False) -> int:
    """Re-launch ``argv`` under ``setsid nohup`` with output in ``run_dir/detached.log``.

    Returns the child PID. The child survives the parent's terminal/SSH session.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "detached.log", "a")
    cmd = list(argv)
    if side_job:
        cmd = choom_wrap(cmd)
    if shutil.which("setsid") and shutil.which("nohup"):
        cmd = ["setsid", "nohup", *cmd]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True, close_fds=True)
    (run_dir / "PID").write_text(str(proc.pid))
    return proc.pid


# ---------------------------------------------------------------------------
# exact-argv process matching (never pgrep -f)
# ---------------------------------------------------------------------------

def list_processes() -> list[tuple[int, list[str]]]:
    """(pid, argv) of all processes, from /proc (exact argv, NUL separated)."""
    out = []
    proc = Path("/proc")
    if proc.exists():
        for d in proc.iterdir():
            if not d.name.isdigit():
                continue
            try:
                raw = (d / "cmdline").read_bytes()
            except OSError:
                continue
            if not raw:
                continue
            argv = [a.decode(errors="replace") for a in raw.rstrip(b"\0").split(b"\0")]
            out.append((int(d.name), argv))
        return out
    # fallback: ps (whitespace split, same as `ps -o args=` + awk)
    res = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True)
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out.append((int(parts[0]), parts[1:]))
    return out


def argv_matches(argv: list[str], pattern: Sequence[str]) -> bool:
    """True if argv starts with ``pattern`` token-for-token.

    Token 0 matches on basename (``/usr/bin/colmap`` == ``colmap``). A ``*`` token matches
    anything. A shell such as ``bash -c "... colmap mapper ..."`` never matches
    ``["colmap", "mapper"]`` because its argv[0] is ``bash`` -- that is the whole point.
    """
    if len(argv) < len(pattern):
        return False
    for i, p in enumerate(pattern):
        a = argv[i]
        if i == 0:
            a = os.path.basename(a)
            p = os.path.basename(p)
        if p != "*" and a != p:
            return False
    return True


def find_pids(pattern: Sequence[str], exclude_self: bool = True) -> list[int]:
    me = os.getpid()
    return [pid for pid, argv in list_processes() if argv_matches(argv, pattern) and not (exclude_self and pid == me)]


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # zombie check
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


def wait_for_argv(pattern: Sequence[str], poll_s: float = 30.0, timeout_s: Optional[float] = None,
                  run: Optional[Run] = None) -> None:
    """Block until no process with an argv prefix equal to ``pattern`` is running."""
    t0 = time.time()
    while True:
        pids = find_pids(pattern)
        if not pids:
            return
        if run is not None:
            run.log("wait", "waiting", pattern=" ".join(pattern), pids=",".join(map(str, pids)))
        if timeout_s is not None and time.time() - t0 > timeout_s:
            raise TimeoutError(f"still running after {timeout_s}s: {pattern} pids={pids}")
        time.sleep(poll_s)


# ---------------------------------------------------------------------------
# file helpers
# ---------------------------------------------------------------------------

def link_or_copy(src: Path, dst: Path) -> None:
    """Symlink (or copy if symlinks are unavailable). Never overwrites an existing dst."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        shutil.copy2(src, dst)


def guard_not_inside(path: Path, protected: Iterable[Path]) -> None:
    """Refuse to write into an input or the base model."""
    rp = Path(path).resolve()
    for p in protected:
        pp = Path(p).resolve()
        if rp == pp or pp in rp.parents:
            raise PermissionError(f"refusing to write into protected path {pp}: {rp}")


def python_argv() -> list[str]:
    return [sys.executable, "-m", "labsplat.cli"]
