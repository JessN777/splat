"""GPU scheduling: flock-protected claim of a GPU with enough free memory, plus a RAM gate.

One training per GPU: the claim holds an exclusive ``flock`` on ``<ws>/locks/gpu<N>.lock``
for the lifetime of the training process. The kernel drops the lock if the holder dies, so
there are no stale locks to clean up.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import subprocess
import time
from pathlib import Path
from typing import Iterator, Optional


def gpu_free_mb() -> dict[int, int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    res = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            res[int(parts[0])] = int(float(parts[1]))
    return res


def ram_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return float("inf")


class GpuClaim:
    def __init__(self, gpu: int, fd: int, lock_path: Path):
        self.gpu = gpu
        self.fd = fd
        self.lock_path = lock_path

    def release(self) -> None:
        if self.fd >= 0:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = -1


def try_claim(locks_dir: Path, min_free_gb: float, min_ram_gb: float, only: Optional[int] = None,
              free_fn=gpu_free_mb, ram_fn=ram_available_gb) -> tuple[Optional[GpuClaim], str]:
    ram = ram_fn()
    if ram <= min_ram_gb:
        return None, f"RAM available {ram:.1f} GB <= {min_ram_gb} GB"
    free = free_fn()
    if not free:
        return None, "no GPUs visible (nvidia-smi)"
    locks_dir.mkdir(parents=True, exist_ok=True)
    cands = sorted(((mb, g) for g, mb in free.items() if mb / 1024 > min_free_gb and (only is None or g == only)),
                   reverse=True)
    if not cands:
        return None, "no GPU with > %.0f GB free (%s)" % (min_free_gb, ", ".join(f"{g}:{mb}MB" for g, mb in free.items()))
    for _, g in cands:
        p = locks_dir / f"gpu{g}.lock"
        fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            continue
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        return GpuClaim(g, fd, p), ""
    return None, "all suitable GPUs are claimed by other trainings"


@contextlib.contextmanager
def claim_gpu(locks_dir: Path, min_free_gb: float = 9.0, min_ram_gb: float = 20.0, poll_s: float = 60.0,
              only: Optional[int] = None, log=None, timeout_s: Optional[float] = None) -> Iterator[GpuClaim]:
    t0 = time.time()
    while True:
        claim, why = try_claim(locks_dir, min_free_gb, min_ram_gb, only)
        if claim is not None:
            break
        if log:
            log("waiting", reason=why)
        if timeout_s is not None and time.time() - t0 > timeout_s:
            raise TimeoutError(why)
        time.sleep(poll_s)
    if log:
        log("claimed", gpu=claim.gpu)
    try:
        yield claim
    finally:
        claim.release()
