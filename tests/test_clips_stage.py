"""Stage 3 end to end with a fake COLMAP whose mapper returns a renormalised model."""
import json

import numpy as np

from labsplat.colmap_io import read_model, write_binary, write_model
from labsplat.config import load_config
from labsplat.geometry import Sim3, rot_angle_between_deg
from labsplat.plyio import read_points_ply
from labsplat.splat_frame import APPLIED_TRANSFORM, DataparserTransform, h4, load_ns_poses, splat_c2w
from labsplat.stages.clips import cl_name, kf_name, run_clips
from labsplat.stages.common import latest_registry
from tests import synth
from tests.conftest import random_rotation
from tests.test_base_stage import make_fake_colmap


def _frames(pts, poses, rng):
    obs, depths = [], []
    for R, t in poses:
        idx, xy, z = synth.visible(pts, R, t, rng, max_kp=300)
        obs.append((idx, xy))
        depths.append(synth.depth_image(xy, z))
    return obs, depths


def make_world(tmp_path, rng, clip_offset=1):
    pts = synth.room_points(rng, 6000)
    # base: 120 frames, metric
    base_poses = synth.walk_poses(120, yaw_span=2 * np.pi)
    bobs, bdep = _frames(pts, base_poses, rng)
    base_rec = tmp_path / "walkthrough_20260101_100000"
    synth.write_recording(base_rec, bdep)
    base_model = synth.build_model(pts, base_poses, bobs)
    ws = tmp_path / "ws"
    brun = ws / "runs" / "base_20260101_000000"
    write_model(base_model, brun / "sparse" / "metric")
    (brun / ".done").mkdir(parents=True)
    (brun / ".done" / "finished").write_text("{}")
    (brun / "inputs.json").write_text(json.dumps({"recording": str(base_rec)}))
    (brun / "base_stats.json").write_text(json.dumps({"scale": {"offset": 0, "scale": 1.0}}))
    # base training output (dataparser transform)
    trun = ws / "runs" / "train_base_20260101_010000"
    (trun / ".done").mkdir(parents=True)
    (trun / ".done" / "exported").write_text("{}")
    T = np.eye(4)
    T[:3, :3] = random_rotation(rng)
    T[:3, 3] = [0.1, -0.2, 0.3]
    dp = DataparserTransform((T @ h4(APPLIED_TRANSFORM))[:3], 0.21)
    dp.save(trun / "dataparser_transforms.json")
    # clip: 30 frames with translation
    clip_poses = []
    for i in range(30):
        C = np.array([-1.0 + 0.05 * i, 0.1, 0.5])
        clip_poses.append(synth.pose_from_center(synth.look_rotation(0.3 + 0.01 * i), C))
    cobs, cdep = _frames(pts, clip_poses, rng)
    clip_rec = tmp_path / "walkthrough_20260102_090000"
    synth.write_recording(clip_rec, cdep, depth_offset=clip_offset)
    return pts, base_model, base_poses, bobs, clip_poses, cobs, clip_rec, ws, dp


def test_clips_stage(tmp_path, rng, monkeypatch):
    pts, base_model, base_poses, bobs, clip_poses, cobs, clip_rec, ws, dp = make_world(tmp_path, rng)
    clip = clip_rec.name
    # what the (fake) mapper returns: kf_ + clip images in a renormalised gauge, DB ids by sorted name
    kf_idx = list(range(0, 120, 12))
    entries = [(kf_name(i), base_poses[i], bobs[i]) for i in kf_idx]
    entries += [(cl_name(clip, i), clip_poses[i], cobs[i]) for i in range(30)]
    entries.sort(key=lambda e: e[0])
    mapped = synth.build_model(pts, [e[1] for e in entries], [e[2] for e in entries], [e[0] for e in entries])
    # one keyframe badly registered -> must be dropped by the robust refit
    bad = mapped.image_by_name()[kf_name(60)]
    C = bad.center + np.array([0.4, 0, 0])
    bad.set_pose(bad.R, -bad.R @ C)
    mapped.apply_sim3(Sim3(0.137, random_rotation(rng), rng.normal(size=3)))
    write_binary(mapped, tmp_path / "fake_mapped" / "0")
    monkeypatch.setenv("FAKE_MAPPER_MODEL", str(tmp_path / "fake_mapped"))
    vocab = tmp_path / "vocab.bin"
    vocab.write_text("x")
    fake = make_fake_colmap(tmp_path)
    cfg = load_config(None, [f"workspace={ws}", f"colmap.bin={fake}", f"colmap.vocab_tree={vocab}"])

    run_dir = cfg.runs_dir / "clips_test"
    run_clips(cfg, [str(clip_rec)], run_dir)

    sim = json.loads((run_dir / "sim3.json").read_text())
    assert kf_name(60) in sim["dropped_kf"]
    assert sim["residual_cm_median"] < 1e-6 and sim["rot_err_deg_median"] < 1e-6
    rep = json.loads((run_dir / "clips_report.json").read_text())[clip]
    assert rep["status"] == "aligned" and rep["gate_pass"]
    assert rep["depth_check"]["offset"] == 1
    assert abs(rep["depth_check"]["scale"] - 1) < 3e-3
    m = read_model(run_dir / "clips" / clip / "sparse")
    assert sorted(im.name for im in m.images.values())[0] == "000000.jpg"
    for im in m.images.values():
        R, t = clip_poses[int(im.name[:6])]
        assert np.linalg.norm(im.center - (-R.T @ t)) < 1e-9
        assert rot_angle_between_deg(im.R, R) < 1e-6
    # splat-frame transforms.json == base renderer formula
    ns = run_dir / "clips" / clip / "ns_data"
    tj = json.loads((ns / "transforms.json").read_text())
    assert "applied_transform" not in tj
    poses = dict(load_ns_poses(ns / "transforms.json"))
    for im in m.images.values():
        assert np.abs(poses[f"images/{im.name}"] - splat_c2w(im.R, im.tvec, dp)).max() < 1e-12
    seed, _ = read_points_ply(ns / "seed_points.ply")
    xyz, _ = m.points_xyz_rgb()
    assert np.abs(seed - dp.points(xyz)).max() < 1e-4  # float32 storage
    reg = latest_registry(cfg)
    assert reg[clip]["status"] == "aligned" and reg[clip]["dataset"] == str(ns)
    log = (run_dir / "logs" / "mapper.log").read_text()
    assert "--Mapper.fix_existing_images 1" in log and "--Mapper.ba_refine_focal_length 0" in log
    known = read_model(run_dir / "sparse" / "known")
    assert len(known.images) == 10 and not known.points3D


def test_gate_rejects_wrong_scale(tmp_path, rng, monkeypatch):
    """A clip that comes out at the wrong scale (what GLOMAP did) must fail the 1.00 +- 0.03 gate."""
    pts, base_model, base_poses, bobs, clip_poses, cobs, clip_rec, ws, dp = make_world(tmp_path, rng)
    clip = clip_rec.name
    entries = [(kf_name(i), base_poses[i], bobs[i]) for i in range(0, 120, 12)]
    # clip frames scaled about the first clip centre by 1.3 (kf stay right)
    c0 = -clip_poses[0][0].T @ clip_poses[0][1]
    wrong = []
    for R, t in clip_poses:
        C = -R.T @ t
        wrong.append((R, -R @ (c0 + 1.3 * (C - c0))))
    wrong_pts = pts.copy()
    entries += [(cl_name(clip, i), wrong[i], cobs[i]) for i in range(30)]
    entries.sort(key=lambda e: e[0])
    mapped = synth.build_model(wrong_pts, [e[1] for e in entries], [e[2] for e in entries], [e[0] for e in entries])
    # move only points seen exclusively by the clip
    write_binary(mapped, tmp_path / "fake_mapped" / "0")
    monkeypatch.setenv("FAKE_MAPPER_MODEL", str(tmp_path / "fake_mapped"))
    vocab = tmp_path / "vocab.bin"
    vocab.write_text("x")
    fake = make_fake_colmap(tmp_path)
    cfg = load_config(None, [f"workspace={ws}", f"colmap.bin={fake}", f"colmap.vocab_tree={vocab}"])
    run_dir = cfg.runs_dir / "clips_bad"
    run_clips(cfg, [str(clip_rec)], run_dir)
    rep = json.loads((run_dir / "clips_report.json").read_text())[clip]
    assert rep["status"] == "failed" and not rep["gate_pass"]
    assert not (run_dir / "clips" / clip / "ns_data").exists()
