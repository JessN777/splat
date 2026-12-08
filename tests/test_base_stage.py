"""Stage 1+2 end to end with a fake COLMAP: scale, offset, clean, dataset, resumability."""
import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

from labsplat.colmap_io import read_model, write_binary
from labsplat.config import load_config
from labsplat.geometry import Sim3
from labsplat.plyio import read_points_ply
from labsplat.splat_frame import APPLIED_TRANSFORM, DataparserTransform, h4, load_ns_poses, splat_c2w
from labsplat.stages.base import run_base
from tests import synth
from tests.conftest import random_rotation

HERE = Path(__file__).parent


def make_fake_colmap(tmp_path) -> str:
    p = tmp_path / "colmap"
    p.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_colmap.py'} \"$@\"\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


@pytest.fixture
def base_setup(tmp_path, rng, monkeypatch):
    pts = synth.room_points(rng, 5000)
    n = 60
    poses = synth.walk_poses(n, yaw_span=1.5 * np.pi)
    obs, depths = [], []
    for R, t in poses:
        idx, xy, z = synth.visible(pts, R, t, rng, max_kp=300)
        obs.append((idx, xy))
        depths.append(synth.depth_image(xy, z))
    rec = tmp_path / "walkthrough_20260101_120000"
    synth.write_recording(rec, depths, depth_offset=2)
    model = synth.build_model(pts, poses, obs)
    bad = model.sorted_images()[30]
    C = bad.center + np.array([0, 1.5, 0])
    bad.set_pose(bad.R, -bad.R @ C)
    true_s = 3.0
    gauge = Sim3(1 / true_s, random_rotation(rng), rng.normal(size=3))
    model.apply_sim3(gauge)
    gm = tmp_path / "fake_glomap"
    write_binary(model, gm / "0")
    small = model.copy()
    for iid in list(small.images)[5:]:
        small.images.pop(iid)
    write_binary(small, gm / "1")
    vocab = tmp_path / "vocab.bin"
    vocab.write_text("x")
    monkeypatch.setenv("FAKE_GLOBAL_MODELS", str(gm))
    monkeypatch.setenv("FAKE_COLMAP_LOG", str(tmp_path / "colmap.log"))
    fake = make_fake_colmap(tmp_path)
    cfg = load_config(None, [f"workspace={tmp_path / 'ws'}", f"colmap.bin={fake}", f"colmap.global_bin={fake}",
                             f"colmap.vocab_tree={vocab}"])
    return cfg, rec, bad.name, true_s, tmp_path


def test_base_stage(base_setup):
    cfg, rec, bad_name, true_s, tmp = base_setup
    run_dir = cfg.runs_dir / "base_test"
    run_base(cfg, str(rec), run_dir)
    stats = json.loads((run_dir / "base_stats.json").read_text())
    assert stats["scale"]["offset"] == 2
    assert abs(stats["scale"]["scale"] - true_s) / true_s < 3e-3
    assert abs(stats["post_check"]["scale"] - 1.0) < 3e-3
    assert stats["clean"]["dropped_images"] == [bad_name]
    m = read_model(run_dir / "sparse" / "metric")
    assert len(m.images) == 59
    # COLMAP calls carried the required options
    log = (tmp / "colmap.log").read_text()
    assert "--ImageReader.single_camera 1" in log and "--ImageReader.camera_model PINHOLE" in log
    assert "--SiftExtraction.max_num_features 8192" in log
    assert "--SequentialMatching.overlap 25" in log and "--SequentialMatching.loop_detection 1" in log
    assert "--GlobalMapper.ba_refine_focal_length 0" in log and "--GlobalMapper.ba_refine_principal_point 0" in log
    assert "--SiftExtraction.use_gpu 0" in log  # fake build is "without CUDA"
    # dataset: splat-frame poses via nerfstudio's formula == direct formula
    tj = json.loads((run_dir / "ns_data" / "transforms.json").read_text())
    assert tj["applied_transform"] == APPLIED_TRANSFORM.tolist()
    assert len(tj["frames"]) == 59 and tj["ply_file_path"] == "sparse_pc.ply"
    T_orient = np.eye(4)
    T_orient[:3, :3] = random_rotation(np.random.default_rng(3))
    dp = DataparserTransform((T_orient @ h4(APPLIED_TRANSFORM))[:3], 0.25)
    loaded = dict(load_ns_poses(run_dir / "ns_data" / "transforms.json", dp))
    for im in m.images.values():
        assert np.abs(loaded[f"images/{im.name}"] - splat_c2w(im.R, im.tvec, dp)).max() < 1e-12
    xyz, _ = read_points_ply(run_dir / "ns_data" / "sparse_pc.ply")
    assert len(xyz) == len(m.points3D)
    # resumable: second run skips everything and does not call COLMAP again
    n_calls = len(log.splitlines())
    run_base(cfg, str(rec), run_dir)
    assert len((tmp / "colmap.log").read_text().splitlines()) == n_calls
    assert "skip" in (run_dir / "STATUS").read_text()
    # the input recording was not touched
    assert not any(p.name.endswith(".tmp") for p in rec.rglob("*"))
