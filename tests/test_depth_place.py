"""Stage 4: PnP placement on synthetic RGB-D (pure pan clip, base keyframes as anchors)."""
import time

import numpy as np

from labsplat.config import PlaceCfg
from labsplat.depth_place import Frame, PlaceProblem, compare_poses, depth_seed_points, place
from labsplat.geometry import camera_center, rot_angle_between_deg
from tests import synth


def make_problem(rng, n_clip=25, with_known=True, depth_offset=0, n_kf=12, noise=0.3, second_clip=False):
    pts = synth.room_points(rng, 9000)
    frames, kps, truth = {}, {}, {}
    vis = {}
    iid = 0

    def add(name, clip, idx, R, t, known):
        nonlocal iid
        iid += 1
        p_idx, xy, z = synth.visible(pts, R, t, rng, max_kp=500, noise_px=noise)
        # depth from exact geometry at the (noisy) keypoint pixel
        d = synth.depth_image(xy, z).astype(np.float32) / 1000.0
        store = {0: d}
        frames[iid] = Frame(iid, name, clip, idx, synth.K.copy(), lambda k, s=store: s.get(k),
                            known=(R, t) if known else None)
        kps[iid] = xy
        vis[iid] = p_idx
        truth[iid] = (R, t)
        return iid

    # base keyframes: a loop through the room
    if with_known:
        for k, (R, t) in enumerate(synth.walk_poses(n_kf, radius=2.0, yaw_span=2 * np.pi)):
            add(f"kf_{k * 12:06d}.jpg", None, k * 12, R, t, True)
    # clip: camera stays at one spot and pans (no parallax)
    C = np.array([0.6, 0.2, -0.4])
    for i in range(n_clip):
        R = synth.look_rotation(-0.6 + 0.05 * i, pitch=0.05 * np.sin(i / 3))
        add(f"cl_A_{i:06d}.jpg", "A", i, *synth.pose_from_center(R, C), False)
    if second_clip:
        C2 = np.array([-0.8, -0.1, 0.9])
        for i in range(15):
            R = synth.look_rotation(2.0 + 0.04 * i)
            add(f"cl_B_{i:06d}.jpg", "B", i, *synth.pose_from_center(R, C2), False)
    pairs = []
    ids = sorted(frames)
    for a in ids:
        for b in ids:
            if b <= a:
                continue
            common, ia, ib = np.intersect1d(vis[a], vis[b], return_indices=True)
            if len(common) >= 20:
                pairs.append((a, b, np.stack([ia, ib], 1)))
    targets = {"A"} | ({"B"} if second_clip else set())
    return PlaceProblem(frames, lambda i: kps[i], pairs, targets), truth


def test_pnp_placement_pure_pan(rng):
    prob, truth = make_problem(rng)
    pc = PlaceCfg()
    t0 = time.time()
    res = place(prob, pc)
    dt = time.time() - t0
    r = res.clips["A"]
    assert r.status == "aligned", r.reason
    assert r.n_placed == 25 and r.n_anchored_frames >= 5
    by_name_est = {prob.frames[f].name: p for f, p in r.poses.items()}
    by_name_true = {prob.frames[f].name: truth[f] for f in r.poses}
    cmp = compare_poses(by_name_est, by_name_true)
    assert cmp["centre_cm_median"] < 1.0, cmp
    assert cmp["rot_deg_median"] < 0.2, cmp
    assert dt < 60, dt


def test_standalone_when_no_anchors(rng):
    prob, truth = make_problem(rng, with_known=False)
    res = place(prob, PlaceCfg())
    r = res.clips["A"]
    assert r.status == "standalone_not_aligned"
    f0 = min(r.poses, key=lambda f: prob.frames[f].name)
    R0, t0 = r.poses[f0]
    assert np.allclose(R0, np.eye(3), atol=1e-6) and np.allclose(t0, 0, atol=1e-6)
    # metric relative geometry is right: compare poses relative to frame 0
    Rt0, tt0 = truth[f0]
    for f, (R, t) in r.poses.items():
        Rt, tt = truth[f]
        R_rel_true = Rt @ Rt0.T
        assert rot_angle_between_deg(R, R_rel_true) < 0.3
        C_true = Rt0 @ camera_center(Rt, tt) + tt0   # true centre in frame-0 camera coords
        assert np.linalg.norm(camera_center(R, t) - C_true) < 0.02


def test_linked_clips_solved_as_group(rng):
    prob, truth = make_problem(rng, second_clip=True)
    res = place(prob, PlaceCfg())
    assert res.clips["A"].status == "aligned"
    assert res.clips["B"].status in ("aligned", "roughly_aligned", "standalone_not_aligned")
    for c in ("A", "B"):
        r = res.clips[c]
        if r.status == "aligned":
            cmp = compare_poses({prob.frames[f].name: p for f, p in r.poses.items()},
                                {prob.frames[f].name: truth[f] for f in r.poses})
            assert cmp["centre_cm_median"] < 2.0


def test_seed_points_land_on_geometry(rng):
    prob, truth = make_problem(rng)
    poses = {f: truth[f] for f, fr in prob.frames.items() if fr.clip == "A"}
    P, C = depth_seed_points(poses, prob.frames, lambda fr: None, every=3, stride=1, voxel=0.01)
    assert len(P) > 50
    # every seed lies on a wall of the 8 x 3 x 6 room
    half = np.array([4.0, 1.5, 3.0])
    dist = np.min(np.abs(np.abs(P) - half), axis=1)
    assert np.median(dist) < 0.01
