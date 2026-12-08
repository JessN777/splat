import os
import subprocess
import sys
import time

import pytest

from labsplat.config import ConfigError, load_config
from labsplat.runtime import Run, argv_matches, find_pids, resolve_run


def test_config_defaults_and_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("workspace: ws\nclean:\n  window: 10\nplace:\n  seed:\n    voxel_m: 0.02\n")
    cfg = load_config(p, ["clips.gate_tol=0.05", "colmap.use_gpu=false"])
    assert cfg.clean.window == 10 and cfg.clean.max_dev_m == 0.5
    assert cfg.place.seed.voxel_m == 0.02
    assert cfg.clips.gate_tol == 0.05
    assert cfg.ws == (tmp_path / "ws").resolve()


def test_config_rejects_unknown_and_bad_types(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("clean:\n  windw: 10\n")
    with pytest.raises(ConfigError):
        load_config(p)
    p.write_text("clean:\n  window: ten\n")
    with pytest.raises(ConfigError):
        load_config(p)


def test_run_markers_and_status(tmp_path):
    run = Run(tmp_path / "r", "base")
    calls = []
    for _ in range(2):
        with run.step("features") as s:
            if s.todo:
                calls.append(1)
                s.info["n"] = 3
    assert calls == [1]
    lines = (tmp_path / "r" / "STATUS").read_text().splitlines()
    assert [l.split()[3] for l in lines] == ["start", "done", "skip"]
    assert run.done_info("features") == {"n": 3}


def test_failed_step_has_no_marker(tmp_path):
    run = Run(tmp_path / "r", "x")
    with pytest.raises(ValueError):
        with run.step("boom"):
            raise ValueError("no")
    assert not run.is_done("boom")
    assert "fail" in (tmp_path / "r" / "STATUS").read_text()


def test_argv_matching_is_exact():
    assert argv_matches(["/usr/bin/colmap", "mapper", "--x"], ["colmap", "mapper"])
    assert not argv_matches(["bash", "-c", "colmap mapper --x"], ["colmap", "mapper"])
    assert not argv_matches(["colmap", "mapper_extra"], ["colmap", "mapper"])
    assert argv_matches(["python", "-m", "x"], ["python", "*", "x"])


def test_find_pids_ignores_launching_shell(tmp_path):
    marker = f"labsplat_test_{os.getpid()}"
    # The shell's own command line *contains* the text, but its argv[0] is sh -> must not match.
    p = subprocess.Popen(["sh", "-c", f"sleep 5; echo {marker}"])
    try:
        time.sleep(0.2)
        assert find_pids(["sleep", "5"]) != []          # the real child
        assert all(pid != p.pid for pid in find_pids(["sleep", "5"]))
        assert find_pids([marker]) == []                 # pgrep -f would have matched the shell
    finally:
        p.kill()


def test_resolve_latest(tmp_path):
    (tmp_path / "base_20260101_000000" / ".done").mkdir(parents=True)
    (tmp_path / "base_20260102_000000" / ".done").mkdir(parents=True)
    (tmp_path / "base_20260101_000000" / ".done" / "finished").write_text("{}")
    assert resolve_run(tmp_path, "base", "latest").name == "base_20260102_000000"
    assert resolve_run(tmp_path, "base", "latest", "finished").name == "base_20260101_000000"
