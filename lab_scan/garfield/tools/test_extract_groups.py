import json
import math
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

import extract_groups as eg

FIELDS = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{k}" for k in range(3)] + [f"f_rest_{k}" for k in range(45)]
          + ["opacity"] + [f"scale_{k}" for k in range(3)] + [f"rot_{k}" for k in range(4)])


def make_rows(n, groups, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros(n, dtype=[(f, "<f4") for f in FIELDS] + [("group_id", "<i4")])
    for f in FIELDS:
        a[f] = rng.normal(size=n)
    a["group_id"] = rng.choice(groups, n)
    return a


def write(path, a):
    PlyData([PlyElement.describe(a, "vertex")]).write(str(path))
    return path


def read(path):
    return PlyData.read(str(path))["vertex"].data


def args(split, out, *extra):
    return eg.parse([str(split), str(out), *extra])


def test_round_trip(tmp_path):
    a = make_rows(500, [-1, 0, 3, 17])
    split = write(tmp_path / "s.ply", a)
    eg.run(args(split, tmp_path / "o"))
    parts = [read(p) for p in sorted((tmp_path / "o" / "splat").glob("*.ply"))]
    back = np.concatenate(parts)
    assert len(back) == len(a)
    key = lambda arr: sorted(map(tuple, arr.tolist()))
    assert key(back) == key(a)
    assert (tmp_path / "o" / "splat" / "group_unassigned.ply").exists()
    for p in parts:
        assert len(set(p["group_id"].tolist())) == 1
        assert p["group_id"].dtype == np.int32


def test_point_colours():
    a = make_rows(3, [0])
    a["f_dc_0"], a["f_dc_1"], a["f_dc_2"] = [0, 100, -100], 0, 0
    rgb = eg.colours(a)
    assert rgb[0].tolist() == [128, 128, 128]
    assert rgb[1, 0] == 255 and rgb[2, 0] == 0


def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def test_metric_frame(tmp_path):
    R, t, s = rot_z(30), np.array([0.2, -0.1, 0.5]), 0.43259
    tf = {"transform": np.hstack([R, t[:, None]]).tolist(), "scale": s}
    fr = eg.Frame(tf)
    x_m = np.array([[1.0, 2.0, 3.0]])
    x_s = s * (x_m @ R.T + t)                               # forward: x_s = s (R x_m + t)
    assert np.allclose(fr.points(x_s), x_m, atol=1e-6)
    a = make_rows(1, [5])
    a["x"], a["y"], a["z"] = x_s[0]
    a["rot_0"], a["rot_1"], a["rot_2"], a["rot_3"] = 1, 0, 0, 0
    a["scale_0"] = a["scale_1"] = a["scale_2"] = math.log(0.1)
    b = fr.splat_rows(a)
    assert np.allclose([b["x"][0], b["y"][0], b["z"][0]], x_m[0], atol=1e-5)
    assert np.allclose(np.exp(b["scale_0"]), 0.1 / s, rtol=1e-5)
    Rm = eg.quat_to_mat(np.array([[b[f"rot_{k}"][0] for k in range(4)]], dtype=np.float64))[0]
    assert np.allclose(Rm, R.T, atol=1e-6)                  # identity Gaussian rotated by R^T
    # also through the command line
    split = write(tmp_path / "s.ply", a)
    (tmp_path / "tf.json").write_text(json.dumps(tf))
    eg.run(args(split, tmp_path / "o", "--frame", "metric", "--transforms", str(tmp_path / "tf.json")))
    p = read(tmp_path / "o" / "points" / "group_0005.ply")
    assert np.allclose([p["x"][0], p["y"][0], p["z"][0]], x_m[0], atol=1e-5)


def test_dense_covariance():
    a = make_rows(1, [0])
    q = np.array([0.9, 0.1, 0.3, -0.2])
    for k in range(4):
        a[f"rot_{k}"] = q[k]
    sc = np.array([0.5, 0.2, 0.05])
    for k in range(3):
        a[f"scale_{k}"] = math.log(sc[k])
    a["x"] = a["y"] = a["z"] = 0
    p, rgb = eg.sample_points(a, 20000, np.random.default_rng(1), clip=False)
    R = eg.quat_to_mat(q[None])[0]
    expect = R @ np.diag(sc ** 2) @ R.T
    got = np.cov(p.T)
    assert np.allclose(got, expect, atol=0.05 * np.abs(expect).max())
    assert len(rgb) == 20000


def test_min_opacity(tmp_path):
    a = make_rows(200, [1, 2])
    a["opacity"] = np.linspace(-6, 6, 200)
    split = write(tmp_path / "s.ply", a)
    eg.run(args(split, tmp_path / "o", "--min-opacity", "0.5", "--format", "splat"))
    n = sum(len(read(p)) for p in (tmp_path / "o" / "splat").glob("*.ply"))
    assert n == int((1 / (1 + np.exp(-a["opacity"].astype(np.float64))) >= 0.5).sum())


def test_groups_filter(tmp_path):
    a = make_rows(300, [-1, 4, 9, 12])
    split = write(tmp_path / "s.ply", a)
    eg.run(args(split, tmp_path / "o", "--groups", "4,12"))
    assert sorted(p.name for p in (tmp_path / "o" / "splat").glob("*.ply")) == ["group_0004.ply", "group_0012.ply"]
    assert sorted(p.name for p in (tmp_path / "o" / "points").glob("*.ply")) == ["group_0004.ply", "group_0012.ply"]


def test_refuses_without_group_id(tmp_path):
    a = np.zeros(3, dtype=[(f, "<f4") for f in FIELDS])
    split = write(tmp_path / "s.ply", a)
    with pytest.raises(SystemExit, match="group_id"):
        eg.run(args(split, tmp_path / "o"))


def test_no_overwrite_without_force(tmp_path):
    a = make_rows(20, [0])
    split = write(tmp_path / "s.ply", a)
    eg.run(args(split, tmp_path / "o"))
    with pytest.raises(SystemExit, match="--force"):
        eg.run(args(split, tmp_path / "o"))
    eg.run(args(split, tmp_path / "o", "--force"))


def test_merge_and_index(tmp_path):
    a = make_rows(100, [-1, 2])
    split = write(tmp_path / "s.ply", a)
    eg.run(args(split, tmp_path / "o", "--merge", "--dense", "3"))
    m = read(tmp_path / "o" / "merged_by_group.ply")
    assert len(m) == 300
    rows = (tmp_path / "o" / "index.csv").read_text().strip().splitlines()
    assert len(rows) == 3 and rows[0].startswith("group_id")
