"""Stage 3 step 8: the direct splat-frame writer must equal the base renderer's formula."""
import numpy as np

from labsplat.geometry import camera_center, qvec_to_rotmat, rotmat_to_qvec
from labsplat.splat_frame import (APPLIED_TRANSFORM, FLIP_YZ, DataparserTransform, base_renderer_c2w,
                                  colmap_to_ns_c2w, h4, splat_c2w, splat_viewmat)
from tests.conftest import random_rotation


def _random_dp(rng):
    # what nerfstudio saves: transform = T_orient @ A (3x4), scale s
    T_orient = np.eye(4)
    T_orient[:3, :3] = random_rotation(rng)
    T_orient[:3, 3] = rng.normal(size=3)
    T = (T_orient @ h4(APPLIED_TRANSFORM))[:3]
    return DataparserTransform(T, float(rng.uniform(0.05, 2.0)))


def test_direct_writer_matches_base_renderer(rng):
    worst = 0.0
    for _ in range(500):
        dp = _random_dp(rng)
        R_cam = random_rotation(rng)
        t_cam = rng.normal(size=3) * 4
        M = colmap_to_ns_c2w(R_cam, t_cam, apply_A=True)      # base transforms.json frame
        ref = base_renderer_c2w(M, dp, APPLIED_TRANSFORM)     # T @ inv(A) @ M, t *= s
        direct = splat_c2w(R_cam, t_cam, dp)                  # clip writer
        worst = max(worst, float(np.abs(ref - direct).max()))
    assert worst <= 1e-12, worst


def test_points_and_cameras_agree(rng):
    """A metric point projects to the same pixel through the metric pose and the splat-frame pose."""
    dp = _random_dp(rng)
    R_cam, t_cam = random_rotation(rng), rng.normal(size=3)
    C = camera_center(R_cam, t_cam)
    X = C + (R_cam.T @ np.array([0.2, -0.1, 3.0]))
    x_metric = R_cam @ X + t_cam
    V = splat_viewmat(R_cam, t_cam, dp)
    Xs = dp.points(X[None])[0]
    x_splat = V[:3, :3] @ Xs + V[:3, 3]
    assert np.allclose(x_splat, dp.scale * x_metric, atol=1e-10)  # same ray, depth scaled by s


def test_seed_points_same_mapping(rng):
    """Base seed ply (A-rotated, then T_orient by nerfstudio) == dp.points(X)."""
    T_orient = np.eye(4)
    T_orient[:3, :3] = random_rotation(rng)
    T_orient[:3, 3] = rng.normal(size=3)
    s = 0.37
    dp = DataparserTransform((T_orient @ h4(APPLIED_TRANSFORM))[:3], s)
    X = rng.normal(size=(50, 3))
    saved = X @ APPLIED_TRANSFORM[:, :3].T + APPLIED_TRANSFORM[:, 3]  # create_ply_from_colmap
    ns_pts = s * (saved @ T_orient[:3, :3].T + T_orient[:3, 3])    # nerfstudio _load_3D_points
    assert np.abs(ns_pts - dp.points(X)).max() < 1e-12


def test_dataparser_roundtrip(tmp_path, rng):
    dp = _random_dp(rng)
    dp.save(tmp_path / "dp.json")
    dp2 = DataparserTransform.load(tmp_path / "dp.json")
    assert np.allclose(dp.transform, dp2.transform) and dp.scale == dp2.scale
    X = rng.normal(size=(5, 3))
    assert np.allclose(dp.points_to_metric(dp.points(X)), X, atol=1e-12)
