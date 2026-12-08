import numpy as np

from labsplat.clean import clean_model
from labsplat.depth_scale import find_offset, metric_scale
from labsplat.geometry import Sim3
from labsplat.recording import Recording
from tests import synth
from tests.conftest import random_rotation


def _scene(rng, tmp_path, n=40, offset=0):
    pts = synth.room_points(rng, 5000)
    poses = synth.walk_poses(n, yaw_span=np.pi)
    obs, depths = [], []
    for R, t in poses:
        idx, xy, z = synth.visible(pts, R, t, rng, max_kp=300)
        obs.append((idx, xy))
        depths.append(synth.depth_image(xy, z))
    synth.write_recording(tmp_path / "rec", depths, depth_offset=offset)
    model = synth.build_model(pts, poses, obs)
    return pts, poses, model, Recording(tmp_path / "rec")


def test_metric_scale_recovers_known_scale(rng, tmp_path):
    _, _, model, rec = _scene(rng, tmp_path)
    true_s = 2.5  # metres per model unit
    model.apply_sim3(Sim3(1 / true_s, random_rotation(rng), rng.normal(size=3)))
    res = metric_scale(model, rec)
    assert abs(res.scale - true_s) / true_s < 2e-3   # mm quantisation of depth
    assert res.rel_mad < 5e-3
    model.apply_sim3(Sim3(res.scale, np.eye(3), np.zeros(3)))
    assert abs(metric_scale(model, rec).scale - 1.0) < 3e-3


def test_offset_search_finds_shift(rng, tmp_path):
    _, _, model, rec = _scene(rng, tmp_path, offset=4)
    res = find_offset(model, rec, max_offset=6)
    assert res.offset == 4
    assert abs(res.scale - 1.0) < 3e-3
    assert res.per_offset[0][1] > 10 * res.rel_mad


def test_clean_drops_jumps(rng, tmp_path):
    _, _, model, _ = _scene(rng, tmp_path)
    ims = model.sorted_images()
    bad = ims[17]
    C = bad.center + np.array([0.0, 2.0, 0.0])  # 2 m jump
    bad.set_pose(bad.R, -bad.R @ C)
    n_pts = len(model.points3D)
    res = clean_model(model, window=15, max_dev_m=0.5, metres_per_unit=1.0)
    assert res.dropped_images == [bad.name]
    assert bad.id not in model.images
    for p in model.points3D.values():
        assert bad.id not in p.image_ids
        assert len(set(p.image_ids.tolist())) >= 2
    assert len(model.points3D) <= n_pts
    # threshold is metric: same jump in a model with 0.1 m/unit units is 20 units -> still dropped
    _, _, model2, _ = _scene(np.random.default_rng(5), tmp_path / "b")
    model2.apply_sim3(Sim3(10.0, np.eye(3), np.zeros(3)))  # 1 unit = 0.1 m
    im = model2.sorted_images()[10]
    C = im.center + np.array([0, 3.0, 0])   # 0.3 m -> keep
    im.set_pose(im.R, -im.R @ C)
    assert clean_model(model2, metres_per_unit=0.1).dropped_images == []
