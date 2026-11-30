import numpy as np

from labsplat.colmap_io import (Camera, Database, Image, Model, Point3D, read_binary, read_text, write_binary,
                                write_text, image_ids_to_pair_id, pair_id_to_image_ids)
from labsplat.geometry import rotmat_to_qvec
from labsplat.plyio import read_points_ply, read_splat_ply, write_points_ply, write_splat_ply
from labsplat.splat_frame import DataparserTransform, load_ns_poses, nerfstudio_train_eval_split, splat_c2w, write_transforms
from labsplat.recording import Intrinsics
from tests.conftest import random_rotation


def _model(rng):
    m = Model()
    m.cameras[1] = Camera(1, "PINHOLE", 1280, 720, np.array([640.0, 641.0, 639.5, 359.5]))
    for i in range(1, 6):
        xys = rng.uniform(0, 700, size=(10, 2))
        m.images[i] = Image(i, rotmat_to_qvec(random_rotation(rng)), rng.normal(size=3), 1, f"{i:06d}.jpg",
                            xys, np.full(10, -1, np.int64))
    for p in range(1, 8):
        ids = np.array([1, 2, 3], np.int64)
        idx = np.array([p, p, p], np.int64)
        m.points3D[p] = Point3D(p, rng.normal(size=3), np.array([1, 2, 3], np.uint8), 0.5, ids, idx)
    m.relink()
    return m


def _assert_same(a: Model, b: Model):
    assert a.cameras.keys() == b.cameras.keys()
    for k in a.cameras:
        assert np.allclose(a.cameras[k].params, b.cameras[k].params)
    for k in a.images:
        assert a.images[k].name == b.images[k].name
        assert np.allclose(a.images[k].qvec, b.images[k].qvec)
        assert np.allclose(a.images[k].tvec, b.images[k].tvec)
        assert np.allclose(a.images[k].xys, b.images[k].xys)
        assert (a.images[k].point3D_ids == b.images[k].point3D_ids).all()
    for k in a.points3D:
        assert np.allclose(a.points3D[k].xyz, b.points3D[k].xyz)
        assert (a.points3D[k].image_ids == b.points3D[k].image_ids).all()


def test_model_text_binary_roundtrip(tmp_path, rng):
    m = _model(rng)
    write_text(m, tmp_path / "t")
    write_binary(m, tmp_path / "b")
    _assert_same(m, read_text(tmp_path / "t"))
    _assert_same(m, read_binary(tmp_path / "b"))


def test_pair_ids():
    for a, b in [(1, 2), (7, 3), (100000, 5)]:
        assert pair_id_to_image_ids(image_ids_to_pair_id(a, b)) == (min(a, b), max(a, b))


def test_database_roundtrip(tmp_path, rng):
    db = Database(tmp_path / "d.db", write=True)
    db.create_tables()
    cid = db.add_camera("PINHOLE", 640, 480, [500, 500, 320, 240])
    i1 = db.add_image("a.jpg", cid)
    i2 = db.add_image("b.jpg", cid)
    kp = rng.uniform(0, 400, (30, 6)).astype(np.float32)
    db.add_keypoints(i1, kp)
    m = np.stack([np.arange(25), np.arange(25)[::-1]], 1)
    db.add_two_view_geometry(i2, i1, m)  # reversed order on purpose
    db.commit()
    db.close()
    with Database(tmp_path / "d.db") as db:
        assert db.images()["b.jpg"][0] == i2
        assert np.allclose(db.keypoints(i1), kp[:, :2])
        (id1, id2, mm), = list(db.two_view_geometries(20))
        assert (id1, id2) == (i1, i2)
        assert (mm == m[:, ::-1]).all()
        assert list(db.two_view_geometries(26)) == []


def test_points_ply_roundtrip(tmp_path, rng):
    xyz = rng.normal(size=(100, 3)).astype(np.float32)
    rgb = rng.integers(0, 255, (100, 3)).astype(np.uint8)
    write_points_ply(tmp_path / "p.ply", xyz, rgb)
    x2, c2 = read_points_ply(tmp_path / "p.ply")
    assert np.allclose(x2, xyz) and (c2 == rgb).all()


def test_export_roundtrip(tmp_path, rng):
    """Splat export round trip: nerfstudio field layout in -> identical Gaussians out,
    and clip transforms.json -> nerfstudio pose loading (identity dataparser) -> same poses."""
    n, deg = 500, 3
    K = (deg + 1) ** 2 - 1
    means = rng.normal(size=(n, 3)).astype(np.float32)
    quats = rng.normal(size=(n, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    log_scales = rng.normal(size=(n, 3)).astype(np.float32) - 4
    opac = rng.normal(size=n).astype(np.float32)
    dc = rng.normal(size=(n, 3)).astype(np.float32)
    rest = rng.normal(size=(n, K, 3)).astype(np.float32)
    write_splat_ply(tmp_path / "splat.ply", means, quats, log_scales, opac, dc, rest)
    g = read_splat_ply(tmp_path / "splat.ply")
    assert g["sh_degree"] == deg
    assert np.allclose(g["means"], means)
    assert np.allclose(g["quats"], quats, atol=1e-6)
    assert np.allclose(g["log_scales"], log_scales, atol=1e-6)
    assert np.allclose(g["opacity_logits"], opac)
    assert np.allclose(g["sh"][:, 0], dc) and np.allclose(g["sh"][:, 1:], rest)
    # header field order identical to nerfstudio 1.1.5
    header = (tmp_path / "splat.ply").read_bytes().split(b"end_header")[0].decode()
    names = [l.split()[-1] for l in header.splitlines() if l.startswith("property")]
    assert names[:9] == ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    assert names[-8:] == ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]

    dp = DataparserTransform(np.hstack([random_rotation(rng), rng.normal(size=(3, 1))]), 0.4)
    frames = []
    for i in range(7):
        R, t = random_rotation(rng), rng.normal(size=3)
        frames.append((f"images/{i:06d}.jpg", splat_c2w(R, t, dp)))
    intr = Intrinsics(600, 600, 640, 360, 1280, 720)
    write_transforms(tmp_path / "transforms.json", intr, frames[::-1], ply_file_path="seed.ply")
    loaded = load_ns_poses(tmp_path / "transforms.json")
    assert [f for f, _ in loaded] == [f for f, _ in frames]
    for (_, a), (_, b) in zip(loaded, frames):
        assert np.abs(a - b).max() < 1e-15


def test_train_eval_split():
    i_tr, i_ev = nerfstudio_train_eval_split(100)
    assert len(i_tr) == 90 and len(i_ev) == 10
    assert set(i_tr) | set(i_ev) == set(range(100))
    i_tr, i_ev = nerfstudio_train_eval_split(11)
    assert len(i_tr) == 10 and len(i_ev) == 1
