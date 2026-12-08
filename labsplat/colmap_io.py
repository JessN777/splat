"""COLMAP sparse models (text + binary) and database.db access, dependency-free.

Binary layout follows COLMAP's scripts/python/read_write_model.py, which COLMAP 3.8 and
4.x both read and write for cameras/images/points3D.
"""
from __future__ import annotations

import copy
import sqlite3
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable

import numpy as np

from .geometry import Sim3, camera_center, qvec_to_rotmat, rotmat_to_qvec

CAMERA_MODELS = {
    # name: (model_id, num_params)
    "SIMPLE_PINHOLE": (0, 3), "PINHOLE": (1, 4), "SIMPLE_RADIAL": (2, 4), "RADIAL": (3, 5),
    "OPENCV": (4, 8), "OPENCV_FISHEYE": (5, 8), "FULL_OPENCV": (6, 12), "FOV": (7, 5),
    "SIMPLE_RADIAL_FISHEYE": (8, 4), "RADIAL_FISHEYE": (9, 5), "THIN_PRISM_FISHEYE": (10, 12),
}
MODEL_BY_ID = {v[0]: (k, v[1]) for k, v in CAMERA_MODELS.items()}
MAX_IMAGE_ID = 2147483647


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def K(self) -> np.ndarray:
        p = self.params
        if self.model == "SIMPLE_PINHOLE" or self.model.startswith("SIMPLE_RADIAL"):
            f, cx, cy = p[0], p[1], p[2]
            fx = fy = f
        else:
            fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


@dataclass
class Image:
    id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    point3D_ids: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))

    @property
    def R(self) -> np.ndarray:
        return qvec_to_rotmat(self.qvec)

    @property
    def center(self) -> np.ndarray:
        return camera_center(self.R, self.tvec)

    def set_pose(self, R, t) -> None:
        self.qvec = rotmat_to_qvec(R)
        self.tvec = np.asarray(t, dtype=np.float64).copy()


@dataclass
class Point3D:
    id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    image_ids: np.ndarray
    point2D_idxs: np.ndarray


@dataclass
class Model:
    cameras: Dict[int, Camera] = field(default_factory=dict)
    images: Dict[int, Image] = field(default_factory=dict)
    points3D: Dict[int, Point3D] = field(default_factory=dict)

    def copy(self) -> "Model":
        return copy.deepcopy(self)

    def image_by_name(self) -> Dict[str, Image]:
        return {im.name: im for im in self.images.values()}

    def sorted_images(self) -> list[Image]:
        return sorted(self.images.values(), key=lambda im: im.name)

    def apply_sim3(self, sim: Sim3) -> None:
        for im in self.images.values():
            R, t = sim.transform_pose(im.R, im.tvec)
            im.set_pose(R, t)
        for p in self.points3D.values():
            p.xyz = sim.apply(p.xyz[None])[0]

    def remove_images(self, ids: Iterable[int]) -> None:
        """Delete images and strip their observations from tracks."""
        ids = set(int(i) for i in ids)
        if not ids:
            return
        for i in ids:
            self.images.pop(i, None)
        for p in self.points3D.values():
            keep = ~np.isin(p.image_ids, list(ids))
            if not keep.all():
                p.image_ids = p.image_ids[keep]
                p.point2D_idxs = p.point2D_idxs[keep]

    def filter_points(self, min_track: int = 2) -> int:
        """Drop points with fewer than ``min_track`` views; unlink them from images."""
        drop = [pid for pid, p in self.points3D.items() if len(set(p.image_ids.tolist())) < min_track]
        for pid in drop:
            del self.points3D[pid]
        self.relink()
        return len(drop)

    def relink(self) -> None:
        """Make image.point3D_ids consistent with point tracks."""
        for im in self.images.values():
            im.point3D_ids = np.full(len(im.xys), -1, dtype=np.int64)
        for pid, p in self.points3D.items():
            for iid, idx in zip(p.image_ids, p.point2D_idxs):
                im = self.images.get(int(iid))
                if im is not None and 0 <= idx < len(im.xys):
                    im.point3D_ids[idx] = pid

    def points_xyz_rgb(self):
        if not self.points3D:
            return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
        xyz = np.stack([p.xyz for p in self.points3D.values()])
        rgb = np.stack([p.rgb for p in self.points3D.values()]).astype(np.uint8)
        return xyz, rgb


# ---------------------------------------------------------------------------
# text
# ---------------------------------------------------------------------------

def read_text(path: Path) -> Model:
    path = Path(path)
    m = Model()
    for line in _lines(path / "cameras.txt"):
        e = line.split()
        m.cameras[int(e[0])] = Camera(int(e[0]), e[1], int(e[2]), int(e[3]), np.array(e[4:], float))
    lines = list(_lines(path / "images.txt", keep_empty=True))
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        e = lines[i].split()
        pts = lines[i + 1].split() if i + 1 < len(lines) else []
        xys = np.array(pts, float).reshape(-1, 3) if pts else np.zeros((0, 3))
        m.images[int(e[0])] = Image(
            int(e[0]), np.array(e[1:5], float), np.array(e[5:8], float), int(e[8]), " ".join(e[9:]),
            xys[:, :2].copy(), xys[:, 2].astype(np.int64))
        i += 2
    if (path / "points3D.txt").exists():
        for line in _lines(path / "points3D.txt"):
            e = line.split()
            track = np.array(e[8:], dtype=np.int64).reshape(-1, 2)
            m.points3D[int(e[0])] = Point3D(int(e[0]), np.array(e[1:4], float), np.array(e[4:7], np.uint8),
                                            float(e[7]), track[:, 0].copy(), track[:, 1].copy())
    return m


def _lines(p: Path, keep_empty: bool = False):
    with open(p) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("#"):
                continue
            if not keep_empty and not line.strip():
                continue
            yield line


def write_text(m: Model, path: Path) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "cameras.txt", "w") as fh:
        fh.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        for c in sorted(m.cameras.values(), key=lambda c: c.id):
            fh.write(f"{c.id} {c.model} {c.width} {c.height} " + " ".join(repr(float(x)) for x in c.params) + "\n")
    with open(path / "images.txt", "w") as fh:
        fh.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n# POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for im in sorted(m.images.values(), key=lambda i: i.id):
            fh.write(" ".join([str(im.id), *[repr(float(x)) for x in im.qvec], *[repr(float(x)) for x in im.tvec],
                               str(im.camera_id), im.name]) + "\n")
            fh.write(" ".join(f"{x!r} {y!r} {int(p)}" for (x, y), p in
                              zip(im.xys.astype(float).tolist(), im.point3D_ids)) + "\n")
    with open(path / "points3D.txt", "w") as fh:
        fh.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        for p in sorted(m.points3D.values(), key=lambda p: p.id):
            track = " ".join(f"{int(a)} {int(b)}" for a, b in zip(p.image_ids, p.point2D_idxs))
            x0, x1, x2 = (float(v) for v in p.xyz)
            fh.write(f"{p.id} {x0!r} {x1!r} {x2!r} {int(p.rgb[0])} {int(p.rgb[1])} {int(p.rgb[2])} "
                     f"{float(p.error)!r} {track}\n")


# ---------------------------------------------------------------------------
# binary
# ---------------------------------------------------------------------------

def read_binary(path: Path) -> Model:
    path = Path(path)
    m = Model()
    with open(path / "cameras.bin", "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        for _ in range(n):
            cid, mid, w, h = struct.unpack("<iiQQ", fh.read(24))
            name, npar = MODEL_BY_ID[mid]
            params = np.frombuffer(fh.read(8 * npar), dtype="<f8").copy()
            m.cameras[cid] = Camera(cid, name, int(w), int(h), params)
    with open(path / "images.bin", "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        for _ in range(n):
            iid = struct.unpack("<i", fh.read(4))[0]
            q = np.frombuffer(fh.read(32), "<f8").copy()
            t = np.frombuffer(fh.read(24), "<f8").copy()
            cid = struct.unpack("<i", fh.read(4))[0]
            name = bytearray()
            while True:
                ch = fh.read(1)
                if ch == b"\x00":
                    break
                name += ch
            (npts,) = struct.unpack("<Q", fh.read(8))
            rec = np.frombuffer(fh.read(24 * npts), dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")]))
            xys = np.stack([rec["x"], rec["y"]], 1) if npts else np.zeros((0, 2))
            m.images[iid] = Image(iid, q, t, cid, name.decode(), xys.copy(), rec["id"].astype(np.int64).copy())
    if (path / "points3D.bin").exists():
        with open(path / "points3D.bin", "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            for _ in range(n):
                pid = struct.unpack("<Q", fh.read(8))[0]
                xyz = np.frombuffer(fh.read(24), "<f8").copy()
                rgb = np.frombuffer(fh.read(3), np.uint8).copy()
                err = struct.unpack("<d", fh.read(8))[0]
                (tl,) = struct.unpack("<Q", fh.read(8))
                tr = np.frombuffer(fh.read(8 * tl), "<i4").reshape(-1, 2)
                m.points3D[int(pid)] = Point3D(int(pid), xyz, rgb, err, tr[:, 0].astype(np.int64), tr[:, 1].astype(np.int64))
    return m


def write_binary(m: Model, path: Path) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "cameras.bin", "wb") as fh:
        fh.write(struct.pack("<Q", len(m.cameras)))
        for c in sorted(m.cameras.values(), key=lambda c: c.id):
            mid, npar = CAMERA_MODELS[c.model]
            fh.write(struct.pack("<iiQQ", c.id, mid, c.width, c.height))
            fh.write(np.asarray(c.params, "<f8")[:npar].tobytes())
    with open(path / "images.bin", "wb") as fh:
        fh.write(struct.pack("<Q", len(m.images)))
        for im in sorted(m.images.values(), key=lambda i: i.id):
            fh.write(struct.pack("<i", im.id))
            fh.write(np.asarray(im.qvec, "<f8").tobytes())
            fh.write(np.asarray(im.tvec, "<f8").tobytes())
            fh.write(struct.pack("<i", im.camera_id))
            fh.write(im.name.encode() + b"\x00")
            fh.write(struct.pack("<Q", len(im.xys)))
            rec = np.zeros(len(im.xys), dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")]))
            if len(im.xys):
                rec["x"] = im.xys[:, 0]
                rec["y"] = im.xys[:, 1]
                rec["id"] = im.point3D_ids
            fh.write(rec.tobytes())
    with open(path / "points3D.bin", "wb") as fh:
        fh.write(struct.pack("<Q", len(m.points3D)))
        for p in sorted(m.points3D.values(), key=lambda p: p.id):
            fh.write(struct.pack("<Q", p.id))
            fh.write(np.asarray(p.xyz, "<f8").tobytes())
            fh.write(np.asarray(p.rgb, np.uint8).tobytes())
            fh.write(struct.pack("<d", float(p.error)))
            fh.write(struct.pack("<Q", len(p.image_ids)))
            fh.write(np.stack([p.image_ids, p.point2D_idxs], 1).astype("<i4").tobytes())


def read_model(path: Path) -> Model:
    path = Path(path)
    if (path / "images.bin").exists():
        return read_binary(path)
    if (path / "images.txt").exists():
        return read_text(path)
    raise FileNotFoundError(f"no COLMAP model in {path}")


def write_model(m: Model, path: Path, text: bool = True, binary: bool = True) -> None:
    if binary:
        write_binary(m, path)
    if text:
        write_text(m, path)


def find_models(root: Path) -> list[Path]:
    """All model directories at or below ``root`` (``root`` itself, ``root/0``, ``root/1`` ...)."""
    root = Path(root)
    out = []
    if (root / "images.bin").exists() or (root / "images.txt").exists():
        out.append(root)
    if root.exists():
        for d in sorted(root.iterdir()):
            if d.is_dir() and ((d / "images.bin").exists() or (d / "images.txt").exists()):
                out.append(d)
    return out


def largest_model(root: Path) -> tuple[Path, Model, list[tuple[str, int]]]:
    """Return the model with the most registered images (GLOMAP may produce several)."""
    found = []
    for d in find_models(root):
        m = read_model(d)
        found.append((d, m))
    if not found:
        raise FileNotFoundError(f"mapper produced no model under {root}")
    found.sort(key=lambda dm: len(dm[1].images), reverse=True)
    sizes = [(str(d), len(m.images)) for d, m in found]
    return found[0][0], found[0][1], sizes


# ---------------------------------------------------------------------------
# database
# ---------------------------------------------------------------------------

def pair_id_to_image_ids(pair_id: int) -> tuple[int, int]:
    id2 = pair_id % MAX_IMAGE_ID
    id1 = (pair_id - id2) // MAX_IMAGE_ID
    return int(id1), int(id2)


def image_ids_to_pair_id(id1: int, id2: int) -> int:
    if id1 > id2:
        id1, id2 = id2, id1
    return id1 * MAX_IMAGE_ID + id2


class Database:
    """Read-mostly access to a COLMAP database.db. Opened read-only unless ``write=True``."""

    def __init__(self, path: Path, write: bool = False):
        self.path = Path(path)
        if write:
            self.conn = sqlite3.connect(str(self.path))
        else:
            self.conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def cameras(self) -> Dict[int, Camera]:
        out = {}
        for cid, model, w, h, params in self.conn.execute("SELECT camera_id, model, width, height, params FROM cameras"):
            name, npar = MODEL_BY_ID[model]
            out[cid] = Camera(cid, name, w, h, np.frombuffer(params, "<f8").copy())
        return out

    def images(self) -> Dict[str, tuple[int, int]]:
        """name -> (image_id, camera_id)"""
        return {n: (i, c) for i, n, c in self.conn.execute("SELECT image_id, name, camera_id FROM images")}

    def keypoints(self, image_id: int) -> np.ndarray:
        row = self.conn.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (image_id,)).fetchone()
        if row is None or row[2] is None:
            return np.zeros((0, 2), np.float32)
        r, c, data = row
        return np.frombuffer(data, "<f4").reshape(r, c)[:, :2].copy()

    def two_view_geometries(self, min_inliers: int = 0):
        """Yield (id1, id2, matches[N,2]) for verified pairs (id1 < id2, column order matches)."""
        q = "SELECT pair_id, rows, cols, data FROM two_view_geometries WHERE rows >= ?"
        for pair_id, r, c, data in self.conn.execute(q, (max(min_inliers, 1),)):
            if data is None:
                continue
            id1, id2 = pair_id_to_image_ids(pair_id)
            yield id1, id2, np.frombuffer(data, "<u4").reshape(r, c).astype(np.int64)

    # -- writing (tests / tooling) -------------------------------------------
    CREATE = """
    CREATE TABLE IF NOT EXISTS cameras (camera_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, model INTEGER NOT NULL,
        width INTEGER NOT NULL, height INTEGER NOT NULL, params BLOB, prior_focal_length INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS images (image_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, name TEXT NOT NULL UNIQUE,
        camera_id INTEGER NOT NULL, prior_qw REAL, prior_qx REAL, prior_qy REAL, prior_qz REAL, prior_tx REAL,
        prior_ty REAL, prior_tz REAL);
    CREATE TABLE IF NOT EXISTS keypoints (image_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL,
        cols INTEGER NOT NULL, data BLOB);
    CREATE TABLE IF NOT EXISTS descriptors (image_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL,
        cols INTEGER NOT NULL, data BLOB);
    CREATE TABLE IF NOT EXISTS matches (pair_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL,
        cols INTEGER NOT NULL, data BLOB);
    CREATE TABLE IF NOT EXISTS two_view_geometries (pair_id INTEGER PRIMARY KEY NOT NULL, rows INTEGER NOT NULL,
        cols INTEGER NOT NULL, data BLOB, config INTEGER NOT NULL, F BLOB, E BLOB, H BLOB, qvec BLOB, tvec BLOB);
    """

    def create_tables(self):
        self.conn.executescript(self.CREATE)

    def add_camera(self, model: str, w: int, h: int, params) -> int:
        cur = self.conn.execute("INSERT INTO cameras (model, width, height, params, prior_focal_length) VALUES (?,?,?,?,1)",
                                (CAMERA_MODELS[model][0], w, h, np.asarray(params, "<f8").tobytes()))
        return cur.lastrowid

    def add_image(self, name: str, camera_id: int) -> int:
        cur = self.conn.execute("INSERT INTO images (name, camera_id) VALUES (?,?)", (name, camera_id))
        return cur.lastrowid

    def add_keypoints(self, image_id: int, kps) -> None:
        kps = np.asarray(kps, "<f4")
        self.conn.execute("INSERT INTO keypoints VALUES (?,?,?,?)", (image_id, kps.shape[0], kps.shape[1], kps.tobytes()))

    def add_two_view_geometry(self, id1: int, id2: int, matches) -> None:
        matches = np.asarray(matches, np.int64)
        if id1 > id2:
            id1, id2 = id2, id1
            matches = matches[:, ::-1]
        data = np.ascontiguousarray(matches, "<u4")
        self.conn.execute("INSERT INTO two_view_geometries (pair_id, rows, cols, data, config) VALUES (?,?,?,?,2)",
                          (image_ids_to_pair_id(id1, id2), data.shape[0], 2, data.tobytes()))

    def commit(self):
        self.conn.commit()
