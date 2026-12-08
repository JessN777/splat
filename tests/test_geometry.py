import numpy as np

from labsplat.geometry import (Sim3, camera_center, qvec_to_rotmat, robust_umeyama, rot_angle_between_deg,
                               rotmat_to_qvec, umeyama)
from tests.conftest import random_rotation


def test_qvec_roundtrip(rng):
    for _ in range(50):
        R = random_rotation(rng)
        assert np.allclose(qvec_to_rotmat(rotmat_to_qvec(R)), R, atol=1e-12)


def test_sim3_recovery_exact(rng):
    """Synthetic Sim3 recovery: noise-free correspondences recover s, R, t to ~1e-15."""
    for _ in range(20):
        true = Sim3(float(rng.uniform(0.1, 20)), random_rotation(rng), rng.normal(size=3) * 5)
        X = rng.normal(size=(200, 3)) * 3
        est = umeyama(X, true.apply(X))
        assert abs(est.s - true.s) / true.s < 1e-13
        assert np.abs(est.R - true.R).max() < 1e-13
        assert np.abs(est.apply(X) - true.apply(X)).max() < 1e-12 * max(1.0, true.s)
    # canonical case reported in README: unit-ish scale
    true = Sim3(1.7, random_rotation(rng), np.array([0.3, -1.2, 2.0]))
    X = rng.normal(size=(100, 3))
    est = umeyama(X, true.apply(X))
    assert abs(est.s - true.s) < 5e-15 * 10
    assert np.abs(est.R - true.R).max() < 5e-15 * 10


def test_sim3_inverse_compose(rng):
    a = Sim3(2.0, random_rotation(rng), rng.normal(size=3))
    X = rng.normal(size=(10, 3))
    assert np.allclose(a.inverse().apply(a.apply(X)), X, atol=1e-12)
    b = Sim3(0.5, random_rotation(rng), rng.normal(size=3))
    assert np.allclose(a.compose(b).apply(X), a.apply(b.apply(X)), atol=1e-12)


def test_transform_pose_consistent(rng):
    """Moving the world by a Sim3 keeps projections identical (up to depth scale)."""
    sim = Sim3(3.0, random_rotation(rng), rng.normal(size=3))
    R, t = random_rotation(rng), rng.normal(size=3)
    X = rng.normal(size=(20, 3)) + np.array([0, 0, 5.0])
    x_cam = X @ R.T + t
    R2, t2 = sim.transform_pose(R, t)
    x_cam2 = sim.apply(X) @ R2.T + t2
    assert np.allclose(x_cam2, sim.s * x_cam, atol=1e-10)
    assert np.allclose(camera_center(R2, t2), sim.apply(camera_center(R, t)[None])[0], atol=1e-10)


def test_robust_umeyama_drops_outliers(rng):
    true = Sim3(1.3, random_rotation(rng), rng.normal(size=3))
    X = rng.normal(size=(60, 3)) * 2
    Y = true.apply(X) + rng.normal(size=X.shape) * 0.005
    Y[:6] += rng.normal(size=(6, 3)) * 2.0  # gross outliers
    res = robust_umeyama(X, Y, rounds=5, k=3.0, floor=0.05)
    assert not res.inliers[:6].any()
    assert res.inliers[6:].mean() > 0.9
    assert abs(res.sim3.s - 1.3) < 1e-2
    assert rot_angle_between_deg(res.sim3.R, true.R) < 0.5
