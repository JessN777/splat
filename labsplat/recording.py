"""Orbbec Gemini 335L walkthrough folders: ``walkthrough_YYYYMMDD_HHMMSS/``.

color/NNNNNN.jpg, depth/NNNNNN.png (uint16, aligned to the colour grid, 0 = no reading),
intrinsics.json {intrinsics_color{fx,fy,cx,cy}, frames, seconds, timestamps[], sharpness[], depth_units}.
"""
from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

FRAME_RE = re.compile(r"(\d+)\.(jpg|jpeg|png)$", re.I)


def frame_index(name: str) -> int:
    m = FRAME_RE.search(Path(name).name)
    if not m:
        raise ValueError(f"cannot parse frame index from {name}")
    return int(m.group(1))


def frame_name(idx: int, ext: str = "jpg", width: int = 6) -> str:
    return f"{idx:0{width}d}.{ext}"


def parse_depth_units(value, override: str = "auto") -> float:
    """Return metres per depth unit.

    ``override`` (config) wins unless ``auto``. ``value`` from intrinsics.json may be a
    number (metres per unit if < 1, else units per metre) or a string such as ``"mm"``.
    """
    if override not in ("auto", "", None):
        return float(override)
    if value is None:
        return 0.001
    if isinstance(value, (int, float)):
        v = float(value)
        if v <= 0:
            raise ValueError(f"bad depth_units {value}")
        return v if v < 1 else 1.0 / v
    s = str(value).strip().lower()
    table = {"mm": 0.001, "millimeter": 0.001, "millimeters": 0.001, "millimetre": 0.001, "millimetres": 0.001,
             "m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0, "cm": 0.01}
    if s in table:
        return table[s]
    try:
        return parse_depth_units(float(s))
    except ValueError:
        raise ValueError(f"unrecognised depth_units {value!r}; set depth.units in the config") from None


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def colmap_params(self) -> str:
        return f"{self.fx!r},{self.fy!r},{self.cx!r},{self.cy!r}"

    def rel_diff(self, other: "Intrinsics") -> float:
        a = np.array([self.fx, self.fy, self.cx, self.cy])
        b = np.array([other.fx, other.fy, other.cx, other.cy])
        return float(np.max(np.abs(a - b) / np.abs(a)))


class Recording:
    def __init__(self, root: Path, depth_units_override: str = "auto"):
        self.root = Path(root)
        if not (self.root / "intrinsics.json").exists():
            raise FileNotFoundError(f"{self.root} has no intrinsics.json -- not a walkthrough folder")
        self.meta = json.loads((self.root / "intrinsics.json").read_text())
        ic = self.meta["intrinsics_color"]
        w, h = self.meta.get("width"), self.meta.get("height")
        if w is None or h is None:
            w, h = self._probe_size()
        self.intr = Intrinsics(float(ic["fx"]), float(ic["fy"]), float(ic["cx"]), float(ic["cy"]), int(w), int(h))
        self.depth_scale = parse_depth_units(self.meta.get("depth_units"), depth_units_override)
        self.color_dir = self.root / "color"
        self.depth_dir = self.root / "depth"
        self._depth_index = None

    @property
    def name(self) -> str:
        return self.root.name

    def _probe_size(self):
        import cv2
        first = next(iter(sorted((self.root / "color").glob("*.jpg"))), None)
        if first is None:
            return 1280, 720
        im = cv2.imread(str(first), cv2.IMREAD_UNCHANGED)
        return im.shape[1], im.shape[0]

    def color_frames(self) -> list[Path]:
        return sorted(p for p in self.color_dir.iterdir() if FRAME_RE.search(p.name))

    def depth_path(self, color_idx: int, offset: int = 0) -> Optional[Path]:
        if self._depth_index is None:
            self._depth_index = {frame_index(p.name): p for p in self.depth_dir.glob("*.png")}
        return self._depth_index.get(color_idx + offset)

    def load_depth_m(self, color_idx: int, offset: int = 0) -> Optional[np.ndarray]:
        """Depth in metres (float32, 0 = invalid) for colour frame ``color_idx`` with frame offset."""
        p = self.depth_path(color_idx, offset)
        if p is None:
            return None
        return _load_depth(str(p), self.depth_scale)

    def load_color(self, color_idx: int) -> np.ndarray:
        import cv2
        p = self.color_dir / frame_name(color_idx)
        if not p.exists():
            cands = list(self.color_dir.glob(f"*{color_idx}.jpg"))
            cands = [c for c in cands if frame_index(c.name) == color_idx]
            if not cands:
                raise FileNotFoundError(p)
            p = cands[0]
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        return im[:, :, ::-1].copy()  # RGB


@lru_cache(maxsize=64)
def _load_depth(path: str, scale: float) -> np.ndarray:
    import cv2
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if d is None:
        raise IOError(f"cannot read depth {path}")
    return d.astype(np.float32) * np.float32(scale)


def sample_depth(depth: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Nearest-pixel depth at COLMAP keypoint coords (pixel centres at +0.5)."""
    h, w = depth.shape
    u = np.floor(xy[:, 0]).astype(np.int64)
    v = np.floor(xy[:, 1]).astype(np.int64)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    out = np.zeros(len(xy), np.float32)
    out[ok] = depth[v[ok], u[ok]]
    return out


def resolve_recording(path: str | Path, recordings_dir: Path, depth_units: str = "auto") -> Recording:
    """Accept a walkthrough folder or a .zip of one. Zips are extracted (once) into the workspace."""
    p = Path(path).expanduser()
    if p.suffix.lower() == ".zip":
        recordings_dir.mkdir(parents=True, exist_ok=True)
        dest = recordings_dir / p.stem
        done = dest / ".extracted"
        if not done.exists():
            with zipfile.ZipFile(p) as zf:
                names = zf.namelist()
                for n in names:
                    if n.startswith("/") or ".." in Path(n).parts:
                        raise ValueError(f"unsafe path in zip: {n}")
                zf.extractall(dest)
            done.write_text(str(p))
        hits = [q.parent for q in dest.rglob("intrinsics.json")]
        if len(hits) != 1:
            raise FileNotFoundError(f"expected exactly one intrinsics.json in {p}, found {len(hits)}")
        return Recording(hits[0], depth_units)
    if not p.exists():
        cand = recordings_dir / p.name
        if cand.exists():
            p = cand
    return Recording(p, depth_units)
