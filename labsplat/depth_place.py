"""Depth-based placement of low-parallax clips (camera turns in place; SfM cannot initialise).

Every verified pair in the COLMAP database that touches a target clip is turned into a metric
pose measurement by lifting the source frame's keypoints with its sensor depth and running
PnP into the other frame:

* target <-> known frame (base keyframe or an already placed clip)  -> absolute anchor
* target <-> target (same clip within ``same_clip_max_gap`` frames,
  or cross-clip with >= ``cross_clip_min_inliers`` inliers)        -> relative edge

Poses are initialised from anchors and propagated over relative edges, then refined in a
sparse pose graph (scipy least_squares, Cauchy loss, jac_sparsity).

This module is pure computation over a :class:`PlaceProblem`; ``stages/place.py`` builds the
problem from a clips run and writes the outputs.
"""
from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .config import PlaceCfg
from .geometry import camera_center, rot_angle_between_deg
from .recording import sample_depth


# ---------------------------------------------------------------------------
# problem description
# ---------------------------------------------------------------------------

@dataclass
class Frame:
    image_id: int
    name: str                      # database image name
    clip: Optional[str]            # None for base keyframes
    index: int                     # colour frame index in its recording
    K: np.ndarray
    depth_fn: Callable[[int], Optional[np.ndarray]]   # offset -> depth in metres (or None)
    offset: int = 0
    known: Optional[tuple[np.ndarray, np.ndarray]] = None  # metric w2c (R, t) if known

    def depth(self, offset: Optional[int] = None):
        return self.depth_fn(self.offset if offset is None else offset)


@dataclass
class PlaceProblem:
    frames: dict[int, Frame]
    keypoints: Callable[[int], np.ndarray]           # image_id -> (N,2)
    pairs: list[tuple[int, int, np.ndarray]]         # (id1, id2, matches[:, (idx1, idx2)])
    targets: set[str]                                 # clips to place


@dataclass
class Measurement:
    src: int
    dst: int
    R: np.ndarray        # x_dst = R x_src + t
    t: np.ndarray
    inliers: int


@dataclass
class Anchor:
    frame: int
    R: np.ndarray        # metric w2c of the target frame implied by the known frame
    t: np.ndarray
    inliers: int
    via: int             # known image_id

    @property
    def center(self):
        return camera_center(self.R, self.t)


@dataclass
class RelEdge:
    i: int
    j: int
    R: np.ndarray        # T_ji: x_j = R x_i + t
    t: np.ndarray
    inliers: int
    cross_clip: bool


@dataclass
class ClipResult:
    clip: str
    status: str                       # aligned | roughly_aligned | standalone_not_aligned | failed
    poses: dict[int, tuple[np.ndarray, np.ndarray]]
    n_frames: int
    n_placed: int
    n_anchored_frames: int
    n_anchors: int
    anchor_err_median_m: float
    anchor_frac_within: float
    offset: int
    reason: str = ""

    def stats(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "poses"}


@dataclass
class PlaceResult:
    clips: dict[str, ClipResult]
    groups: list[list[str]]
    n_anchors: int
    n_edges: int
    solver: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# PnP
# ---------------------------------------------------------------------------

def backproject(xy: np.ndarray, z: np.ndarray, K: np.ndarray) -> np.ndarray:
    x = (xy[:, 0] - K[0, 2]) / K[0, 0]
    y = (xy[:, 1] - K[1, 2]) / K[1, 1]
    return np.stack([x * z, y * z, z], 1)


def pnp(kp_src, depth_src, K_src, kp_dst, K_dst, matches, pc: PlaceCfg) -> Optional[Measurement]:
    """Lift src keypoints with depth, solve src->dst pose with EPnP-RANSAC + LM refine."""
    if depth_src is None or len(matches) < pc.pnp_min_inliers:
        return None
    xy_s = kp_src[matches[:, 0]].astype(np.float64)
    z = sample_depth(depth_src, xy_s).astype(np.float64)
    ok = (z >= pc.depth_min_m) & (z <= pc.depth_max_m)
    if ok.sum() < max(pc.pnp_min_inliers, 6):
        return None
    X = backproject(xy_s[ok], z[ok], K_src)
    img = kp_dst[matches[ok, 1]].astype(np.float64)
    try:
        good, rvec, tvec, inl = cv2.solvePnPRansac(X, img, K_dst, None, iterationsCount=pc.pnp_iters,
                                                   reprojectionError=pc.pnp_px, confidence=0.999,
                                                   flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        return None
    if not good or inl is None or len(inl) < pc.pnp_min_inliers:
        return None
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(X[inl], img[inl], K_dst, None, rvec, tvec)
    proj, _ = cv2.projectPoints(X, rvec, tvec, K_dst, None)
    err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
    Xc = X @ cv2.Rodrigues(rvec)[0].T + tvec.ravel()
    n_inl = int(((err <= pc.pnp_px) & (Xc[:, 2] > 0)).sum())
    if n_inl < pc.pnp_min_inliers:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return Measurement(-1, -1, R, tvec.ravel().copy(), n_inl)


def compose(Ra, ta, Rb, tb):
    """(Ra,ta) ∘ (Rb,tb)."""
    return Ra @ Rb, Ra @ tb + ta


def invert(R, t):
    return R.T, -R.T @ t


# ---------------------------------------------------------------------------
# measurements
# ---------------------------------------------------------------------------

def pick_offset_by_inliers(scores: dict[int, int], margin: float = 0.10) -> int:
    """Most PnP inliers wins, but keep offset 0 unless the winner beats it by more than ``margin``."""
    best = max(scores, key=lambda k: (scores[k], -k))
    if best != 0 and 0 in scores and not scores[best] > (1.0 + margin) * scores[0]:
        return 0
    return best


def choose_offsets(prob: PlaceProblem, pc: PlaceCfg, max_offset: int, fixed: dict[str, int],
                   sample: int = 40, log=None) -> dict[str, int]:
    """Per target clip, pick the depth frame offset that maximises PnP inliers on a sample of pairs."""
    by_clip = defaultdict(list)
    for id1, id2, m in prob.pairs:
        for s, d, mm in ((id1, id2, m), (id2, id1, m[:, ::-1])):
            fs = prob.frames.get(s)
            if fs is not None and fs.clip in prob.targets and fs.clip not in fixed and d in prob.frames:
                by_clip[fs.clip].append((s, d, mm))
    out = dict(fixed)
    rng = np.random.default_rng(0)
    for clip in prob.targets:
        if clip in out:
            continue
        cand = by_clip.get(clip, [])
        if not cand:
            out[clip] = 0
            continue
        pick = [cand[i] for i in rng.choice(len(cand), min(sample, len(cand)), replace=False)]
        scores = {}
        for k in range(max_offset + 1):
            tot = 0
            for s, d, mm in pick:
                fs, fd = prob.frames[s], prob.frames[d]
                meas = pnp(prob.keypoints(s), fs.depth(k), fs.K, prob.keypoints(d), fd.K, mm, pc)
                tot += meas.inliers if meas else 0
            scores[k] = tot
        best = pick_offset_by_inliers(scores, pc.offset_margin)
        out[clip] = best
        if log:
            log("offset", clip=clip, offset=best, scores=",".join(f"{k}:{v}" for k, v in scores.items()))
    return out


def build_measurements(prob: PlaceProblem, pc: PlaceCfg, log=None) -> tuple[list[Anchor], list[RelEdge]]:
    """PnP over every relevant verified pair, both directions. Groups work by source frame so each
    depth map is loaded once."""
    work = defaultdict(list)  # src -> [(dst, matches src->dst)]
    for id1, id2, m in prob.pairs:
        if len(m) < pc.min_pair_inliers:
            continue
        f1, f2 = prob.frames.get(id1), prob.frames.get(id2)
        if f1 is None or f2 is None:
            continue
        t1, t2 = f1.clip in prob.targets, f2.clip in prob.targets
        if not (t1 or t2):
            continue
        if t1 and t2 and f1.clip == f2.clip and abs(f1.index - f2.index) > pc.same_clip_max_gap:
            continue
        work[id1].append((id2, m))
        work[id2].append((id1, m[:, ::-1]))
    anchors, edges = [], []
    n_try = n_ok = 0
    for src in sorted(work, key=lambda i: prob.frames[i].name):
        fs = prob.frames[src]
        depth = fs.depth()
        if depth is None:
            continue
        kp_s = prob.keypoints(src)
        for dst, mm in work[src]:
            fd = prob.frames[dst]
            n_try += 1
            meas = pnp(kp_s, depth, fs.K, prob.keypoints(dst), fd.K, mm, pc)
            if meas is None:
                continue
            s_t, d_t = fs.clip in prob.targets, fd.clip in prob.targets
            if s_t and d_t:
                cross = fs.clip != fd.clip
                if cross and meas.inliers < pc.cross_clip_min_inliers:
                    continue
                edges.append(RelEdge(src, dst, meas.R, meas.t, meas.inliers, cross))
            elif s_t and fd.known is not None:
                # x_dst = T x_src  ->  w2c_src = inv(T) @ w2c_dst
                R, t = compose(*invert(meas.R, meas.t), *fd.known)
                anchors.append(Anchor(src, R, t, meas.inliers, dst))
            elif d_t and fs.known is not None:
                R, t = compose(meas.R, meas.t, *fs.known)
                anchors.append(Anchor(dst, R, t, meas.inliers, src))
            else:
                continue
            n_ok += 1
    if log:
        log("pnp", tried=n_try, ok=n_ok, anchors=len(anchors), edges=len(edges))
    return anchors, edges


# ---------------------------------------------------------------------------
# initialisation + pose graph
# ---------------------------------------------------------------------------

def initialise(frames: list[int], anchors: list[Anchor], edges: list[RelEdge],
               gauge: Optional[int] = None) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Anchored frames take the anchor closest to their per-frame median centre; the rest are
    reached by best-first propagation over relative edges (highest inlier count first)."""
    by_frame = defaultdict(list)
    for a in anchors:
        by_frame[a.frame].append(a)
    init: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for f, al in by_frame.items():
        C = np.stack([a.center for a in al])
        med = np.median(C, axis=0)
        best = al[int(np.argmin(np.linalg.norm(C - med, axis=1)))]
        init[f] = (best.R, best.t)
    if not init and gauge is not None:
        init[gauge] = (np.eye(3), np.zeros(3))
    adj = defaultdict(list)
    for e in edges:
        adj[e.i].append((e.j, e.R, e.t, e.inliers))            # T_j = T_ji T_i
        Ri, ti = invert(e.R, e.t)
        adj[e.j].append((e.i, Ri, ti, e.inliers))              # T_i = T_ij T_j
    heap = []
    cnt = 0
    for f in init:
        for (g, R, t, n) in adj[f]:
            heapq.heappush(heap, (-n, cnt, f, g, R, t))
            cnt += 1
    fs = set(frames)
    while heap:
        _, _, f, g, R, t = heapq.heappop(heap)
        if g in init or g not in fs:
            continue
        init[g] = compose(R, t, *init[f])
        for (h, R2, t2, n2) in adj[g]:
            if h not in init:
                heapq.heappush(heap, (-n2, cnt, g, h, R2, t2))
                cnt += 1
    return init


def solve_pose_graph(init: dict[int, tuple[np.ndarray, np.ndarray]], anchors: list[Anchor], edges: list[RelEdge],
                     pc: PlaceCfg, gauge: Optional[int] = None) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], dict]:
    ids = sorted(init)
    col = {f: k for k, f in enumerate(ids)}
    n = len(ids)
    A = [a for a in anchors if a.frame in col]
    E = [e for e in edges if e.i in col and e.j in col]
    priors = []
    if not A and gauge is not None and gauge in col:
        R0, t0 = init[gauge]
        priors = [Anchor(gauge, R0, t0, 10 ** 6, -1)]
    AA = A + priors
    if n == 0:
        return {}, {"n": 0}
    x0 = np.zeros((n, 6))
    for f, (R, t) in init.items():
        x0[col[f], :3] = Rotation.from_matrix(R).as_rotvec()
        x0[col[f], 3:] = t
    sr = np.radians(pc.sigma_rot_deg)
    st = pc.sigma_trans_m
    a_idx = np.array([col[a.frame] for a in AA], dtype=int)
    a_Rinv = Rotation.from_matrix(np.stack([a.R for a in AA])).inv() if AA else None
    a_C = np.stack([a.center for a in AA]) if AA else np.zeros((0, 3))
    a_w = np.array([100.0 if a.via == -1 else 1.0 for a in AA])
    e_i = np.array([col[e.i] for e in E], dtype=int)
    e_j = np.array([col[e.j] for e in E], dtype=int)
    e_Rinv = Rotation.from_matrix(np.stack([e.R for e in E])).inv() if E else None
    e_t = np.stack([e.t for e in E]) if E else np.zeros((0, 3))

    def fun(x):
        x = x.reshape(n, 6)
        Rs = Rotation.from_rotvec(x[:, :3])
        ts = x[:, 3:]
        out = []
        if len(AA):
            Ri = Rs[a_idx]
            r_rot = (Ri * a_Rinv).as_rotvec() / sr
            C = -Ri.inv().apply(ts[a_idx])
            r_c = (C - a_C) / st
            out.append((np.hstack([r_rot, r_c]) * a_w[:, None]).ravel())
        if len(E):
            Rj, Ri = Rs[e_j], Rs[e_i]
            Rji = Rj * Ri.inv()
            tji = ts[e_j] - Rji.apply(ts[e_i])
            r_rot = (Rji * e_Rinv).as_rotvec() / sr
            r_t = (tji - e_t) / st
            out.append(np.hstack([r_rot, r_t]).ravel())
        return np.concatenate(out) if out else np.zeros(0)

    m = 6 * (len(AA) + len(E))
    S = lil_matrix((m, 6 * n), dtype=np.int8)
    r = 0
    for k in a_idx:
        S[r:r + 6, 6 * k:6 * k + 6] = 1
        r += 6
    for i, j in zip(e_i, e_j):
        S[r:r + 6, 6 * i:6 * i + 6] = 1
        S[r:r + 6, 6 * j:6 * j + 6] = 1
        r += 6
    res = least_squares(fun, x0.ravel(), jac_sparsity=S, loss="cauchy", f_scale=pc.cauchy_scale, method="trf",
                        x_scale="jac", max_nfev=pc.max_nfev)
    x = res.x.reshape(n, 6)
    out = {f: (Rotation.from_rotvec(x[col[f], :3]).as_matrix(), x[col[f], 3:].copy()) for f in ids}
    info = {"n_frames": n, "n_anchor_res": len(A), "n_edge_res": len(E), "cost0": float(0.5 * np.sum(fun(x0.ravel()) ** 2)),
            "cost": float(res.cost), "nfev": int(res.nfev), "status": int(res.status)}
    return out, info


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def clip_groups(targets: set[str], frames: dict[int, Frame], edges: list[RelEdge]) -> list[list[str]]:
    parent = {c: c for c in targets}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c
    for e in edges:
        if e.cross_clip:
            a, b = find(frames[e.i].clip), find(frames[e.j].clip)
            if a != b:
                parent[a] = b
    groups = defaultdict(list)
    for c in targets:
        groups[find(c)].append(c)
    return sorted([sorted(g) for g in groups.values()])


def evaluate_anchors(poses, anchors: list[Anchor]) -> tuple[np.ndarray, int]:
    errs = []
    frames = set()
    for a in anchors:
        if a.frame in poses:
            R, t = poses[a.frame]
            errs.append(np.linalg.norm(camera_center(R, t) - a.center))
            frames.add(a.frame)
    return np.array(errs), len(frames)


def place(prob: PlaceProblem, pc: PlaceCfg, log=None) -> PlaceResult:
    log = log or (lambda *a, **k: None)
    anchors, edges = build_measurements(prob, pc, log)
    groups = clip_groups(prob.targets, prob.frames, edges)
    results: dict[str, ClipResult] = {}
    solver = []
    for g in groups:
        gset = set(g)
        gframes = sorted([f for f, fr in prob.frames.items() if fr.clip in gset], key=lambda f: prob.frames[f].name)
        gA = [a for a in anchors if prob.frames[a.frame].clip in gset]
        gE = [e for e in edges if prob.frames[e.i].clip in gset and prob.frames[e.j].clip in gset]
        gauge = gframes[0] if gframes else None
        init = initialise(gframes, gA, gE, gauge=gauge)
        poses, info = solve_pose_graph(init, gA, gE, pc, gauge=gauge)
        info["group"] = g
        solver.append(info)
        log("solve", group="+".join(g), **{k: v for k, v in info.items() if k != "group"})
        for c in g:
            cframes = [f for f in gframes if prob.frames[f].clip == c]
            cA = [a for a in gA if prob.frames[a.frame].clip == c]
            cposes = {f: poses[f] for f in cframes if f in poses}
            errs, n_anch = evaluate_anchors(cposes, cA)
            med = float(np.median(errs)) if len(errs) else float("nan")
            frac = float(np.mean(errs <= pc.accept_within_m)) if len(errs) else 0.0
            offset = prob.frames[cframes[0]].offset if cframes else 0
            if not cposes:
                status, reason = "failed", "no frame could be placed"
            elif not gA:
                status, reason = "standalone_not_aligned", "no anchors to known frames; built in its own metric frame"
            elif n_anch >= pc.accept_min_anchored and med < pc.accept_median_m and frac >= pc.accept_frac:
                status, reason = "aligned", ""
            else:
                status = "roughly_aligned"
                reason = (f"anchored_frames={n_anch} (need {pc.accept_min_anchored}), median={med * 100:.1f} cm "
                          f"(need <{pc.accept_median_m * 100:.0f}), within={frac:.0%} (need {pc.accept_frac:.0%})")
            results[c] = ClipResult(c, status, cposes, len(cframes), len(cposes), n_anch, len(cA), med, frac, offset,
                                    reason)
            log("clip", clip=c, status=status, placed=f"{len(cposes)}/{len(cframes)}", anchored=n_anch,
                median_cm=med * 100, within=frac)
    return PlaceResult(results, groups, len(anchors), len(edges), solver)


# ---------------------------------------------------------------------------
# seeds
# ---------------------------------------------------------------------------

def depth_seed_points(poses: dict[int, tuple[np.ndarray, np.ndarray]], frames: dict[int, Frame],
                      color_fn: Callable[[Frame], Optional[np.ndarray]], every: int = 3, stride: int = 8,
                      voxel: float = 0.01, min_m: float = 0.15, max_m: float = 6.0):
    """Back-project every ``every``-th placed frame on an ``stride``-px grid, voxel-average at ``voxel`` m."""
    ids = sorted(poses, key=lambda f: frames[f].name)[::every]
    P, Cc = [], []
    for f in ids:
        fr = frames[f]
        d = fr.depth()
        if d is None:
            continue
        h, w = d.shape
        v, u = np.mgrid[stride // 2:h:stride, stride // 2:w:stride]
        u, v = u.ravel(), v.ravel()
        z = d[v, u].astype(np.float64)
        ok = (z >= min_m) & (z <= max_m)
        if not ok.any():
            continue
        xy = np.stack([u[ok] + 0.5, v[ok] + 0.5], 1)
        Xc = backproject(xy, z[ok], fr.K)
        R, t = poses[f]
        P.append((Xc - t) @ R)          # R^T (Xc - t)
        img = color_fn(fr)
        if img is not None:
            Cc.append(img[v[ok], u[ok]].astype(np.float64))
        else:
            Cc.append(np.full((ok.sum(), 3), 128.0))
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
    P = np.concatenate(P)
    Cc = np.concatenate(Cc)
    return voxel_downsample(P, Cc, voxel)


def voxel_downsample(P: np.ndarray, C: np.ndarray, voxel: float):
    keys = np.floor(P / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    n = len(counts)
    Ps = np.zeros((n, 3))
    Cs = np.zeros((n, 3))
    np.add.at(Ps, inv, P)
    np.add.at(Cs, inv, C)
    return Ps / counts[:, None], np.clip(np.round(Cs / counts[:, None]), 0, 255).astype(np.uint8)


def compare_poses(a: dict[str, tuple[np.ndarray, np.ndarray]], b: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """Centre (cm) and rotation (deg) agreement between two pose sets keyed by name."""
    common = sorted(set(a) & set(b))
    if not common:
        return {"n": 0}
    dc = np.array([np.linalg.norm(camera_center(*a[k]) - camera_center(*b[k])) for k in common])
    dr = np.array([rot_angle_between_deg(a[k][0], b[k][0]) for k in common])
    return {"n": len(common), "centre_cm_median": float(np.median(dc) * 100), "centre_cm_max": float(dc.max() * 100),
            "rot_deg_median": float(np.median(dr)), "rot_deg_max": float(dr.max())}
