"""Stage 5 delivery: rclone the QC run's deliver/ folder to Drive and verify with `rclone check`."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..config import Config
from ..runtime import Run, resolve_run, run_cmd


def run_upload(cfg: Config, qc_run: str, run_dir: Path, remote: Optional[str] = None) -> Path:
    run = Run(run_dir, "upload")
    src = resolve_run(cfg.runs_dir, "qc", qc_run, "readme") / "deliver"
    if not (src / "README.md").exists():
        raise FileNotFoundError(f"{src} has no README.md; run `labsplat qc` first")
    dst = remote or cfg.upload.remote
    rc = cfg.upload.rclone
    run.write_json("upload.json", {"src": str(src), "dst": dst})
    with run.step("copy") as s:
        if s.todo:
            run_cmd([rc, "copy", str(src), dst, "--checksum", "--create-empty-src-dirs", "--transfers", "4"],
                    run=run, step="copy")
    with run.step("check") as s:
        if s.todo:
            run_cmd([rc, "check", str(src), dst, "--one-way"], run=run, step="check")
            s.info["verified"] = True
    return run_dir
