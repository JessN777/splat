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


_UNIT_PREFIXES = (  # checked in order; first match wins
    ("millimet", 0.001), ("mm", 0.001), ("centimet", 0.01), ("cm", 0.01), ("met", 1.0), ("m", 1.0),
)


def _parse_unit_word(s: str):
    """Leading unit word of a free-form string, e.g. 'millimeters, uint16, 0 = no reading' -> 0.001."""
    word = re.split(r"[\s,;:()/]+", s.strip().lower(), maxsplit=1)[0]
    for prefix, val in _UNIT_PREFIXES:
        if word.startswith(prefix) and (len(prefix) > 2 or word == prefix):
            return val
    return None


def parse_depth_units(value, override="auto") -> float:
    """Return metres per depth unit.

    ``override`` (config ``depth.units``) wins unless ``auto``; it may be a number such as
    ``0.001`` or a word such as ``mm`` / ``millimeters``. ``value`` from intrinsics.json may be a
    number (metres per unit if < 1, else units per metre) or a string. Strings are matched on
    their leading unit word, so ``"millimeters, uint16, 0 = no reading"`` reads as 0.001.
    """
    if override not in ("auto", "", None):
        return parse_depth_units(override)
    if value is None:
        return 0.001
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = float(value)
        if v <= 0:
            raise ValueError(f"bad depth_units {value}")
        return v if v < 1 else 1.0 / v
    s = str(value).strip()
    try:
        return parse_depth_units(float(s))
    except ValueError:
        pass
    unit = _parse_unit_word(s)
    if unit is None:
        raise ValueError(f"unrecognised depth_units {value!r}; set depth.units in the config (e.g. mm or 0.001)")
    return unit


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


ZIP_MEMBER_SEP = "::"


def _extract_zip(p: Path, recordings_dir: Path) -> Path:
    """Extract a Drive zip (once) into ``recordings_dir/<zip stem>/``; the zip is never modified."""
    recordings_dir.mkdir(parents=True, exist_ok=True)
    dest = recordings_dir / p.stem
    done = dest / ".extracted"
    if not done.exists():
        with zipfile.ZipFile(p) as zf:
            for n in zf.namelist():
                if n.startswith("/") or ".." in Path(n).parts or ":" in Path(n).parts[0]:
                    raise ValueError(f"unsafe path in zip: {n}")
            zf.extractall(dest)
        done.write_text(str(p))
    return dest


def recordings_in(root: Path) -> list[Path]:
    """All walkthrough folders (dirs holding intrinsics.json) below ``root``, sorted by name."""
    return sorted({q.parent for q in Path(root).rglob("intrinsics.json")}, key=lambda q: (q.name, str(q)))


def _split_member(path: str | Path) -> tuple[Path, Optional[str]]:
    s = str(path)
    if ZIP_MEMBER_SEP in s:
        z, m = s.split(ZIP_MEMBER_SEP, 1)
        return Path(z).expanduser(), m.strip("/\\") or None
    return Path(s).expanduser(), None


def resolve_recordings(path: str | Path, recordings_dir: Path, depth_units: str = "auto") -> list[Recording]:
    """Accept a walkthrough folder, a .zip, or ``archive.zip::<recording name>``.

    A zip may hold many recordings (the Drive zips hold 10-20). Without a ``::name`` selector
    every recording in it is returned; with one, only the recording whose folder name equals
    (or, if unambiguous, ends with) the selector. A bare name that is not a path is looked up
    among recordings already extracted into the workspace.
    """
    p, member = _split_member(path)
    if p.suffix.lower() == ".zip":
        recs = recordings_in(_extract_zip(p, recordings_dir))
        if not recs:
            raise FileNotFoundError(f"no recording (intrinsics.json) inside {p}")
        if member is None:
            return [Recording(r, depth_units) for r in recs]
        exact = [r for r in recs if r.name == member]
        hits = exact or [r for r in recs if r.name.endswith(member)]
        if len(hits) != 1:
            names = ", ".join(r.name for r in recs)
            raise FileNotFoundError(f"{member!r} matches {len(hits)} recordings in {p.name}; available: {names}")
        return [Recording(hits[0], depth_units)]
    if member is not None:
        raise ValueError(f"'{ZIP_MEMBER_SEP}name' selectors only work on .zip files: {path}")
    if p.exists():
        if (p / "intrinsics.json").exists():
            return [Recording(p, depth_units)]
        recs = recordings_in(p)
        if recs:
            return [Recording(r, depth_units) for r in recs]
        raise FileNotFoundError(f"{p} contains no walkthrough recording")
    # bare name: search what was already extracted into the workspace
    hits = [r for r in recordings_in(recordings_dir) if r.name == p.name] if recordings_dir.exists() else []
    if len(hits) == 1:
        return [Recording(hits[0], depth_units)]
    if len(hits) > 1:
        raise FileNotFoundError(f"{p.name} is ambiguous in {recordings_dir}: {[str(h) for h in hits]}")
    raise FileNotFoundError(f"recording {path} not found (not a path, and not in {recordings_dir})")


def resolve_recording(path: str | Path, recordings_dir: Path, depth_units: str = "auto") -> Recording:
    """Exactly one recording (the base walkthrough). Multi-recording zips need ``zip::name``."""
    recs = resolve_recordings(path, recordings_dir, depth_units)
    if len(recs) != 1:
        p, _ = _split_member(path)
        names = ", ".join(r.name for r in recs)
        raise ValueError(f"{p.name} holds {len(recs)} recordings; pick one with "
                         f"'{p}{ZIP_MEMBER_SEP}<name>'. Available: {names}")
    return recs[0]
