"""COLMAP command wrappers.

Option names differ between COLMAP 3.8 and 4.x (e.g. SiftExtraction.use_gpu vs
FeatureExtraction.use_gpu), so every wrapper asks ``colmap <cmd> -h`` which options exist
and picks the first candidate that is present. Missing required options are an error, not
a silent skip.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

from .recording import Intrinsics
from .runtime import Run, run_cmd

HEADLESS_ENV = {"QT_QPA_PLATFORM": "offscreen"}


@lru_cache(maxsize=None)
def _help_text(bin_: str, command: Optional[str]) -> str:
    cmd = [bin_] + ([command, "-h"] if command else ["-h"])
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                             env={**__import__("os").environ, **HEADLESS_ENV})
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"cannot run {' '.join(cmd)}: {e}") from e
    return (res.stdout or "") + (res.stderr or "")


def available_options(bin_: str, command: str) -> set[str]:
    return set(re.findall(r"--([A-Za-z0-9_.]+)", _help_text(bin_, command)))


def colmap_has_cuda(bin_: str) -> bool:
    txt = _help_text(bin_, None)
    if re.search(r"without CUDA", txt, re.I):
        return False
    return bool(re.search(r"with CUDA", txt, re.I))


def colmap_version(bin_: str) -> str:
    m = re.search(r"COLMAP\s+([0-9][0-9.]*\S*)", _help_text(bin_, None))
    return m.group(1) if m else "unknown"


class Colmap:
    def __init__(self, bin_: str, run: Optional[Run] = None, use_gpu: str = "auto", num_threads: int = -1,
                 extra_env: Optional[dict] = None):
        if shutil.which(bin_) is None and not Path(bin_).exists():
            raise FileNotFoundError(f"COLMAP binary not found: {bin_}")
        self.bin = bin_
        self.run = run
        self.num_threads = num_threads
        self.env = {**HEADLESS_ENV, **(extra_env or {})}
        if use_gpu == "auto":
            self.gpu = colmap_has_cuda(bin_)
        else:
            self.gpu = str(use_gpu).lower() in ("1", "true", "yes")
        if run is not None:
            run.log("colmap", "detect", bin=bin_, version=colmap_version(bin_), cuda=self.gpu)

    # -- option handling ---------------------------------------------------
    def _opt(self, command: str, candidates: Sequence[str], value, required: bool = True) -> list[str]:
        opts = available_options(self.bin, command)
        for c in candidates:
            if c in opts:
                return [f"--{c}", _fmt(value)]
        if required:
            raise RuntimeError(f"{self.bin} {command}: none of the options {list(candidates)} exist")
        return []

    def _all_matching(self, command: str, pattern: str, value) -> list[str]:
        opts = available_options(self.bin, command)
        out = []
        for o in sorted(opts):
            if re.search(pattern, o):
                out += [f"--{o}", _fmt(value)]
        return out

    def _exec(self, command: str, args: list[str], step: str) -> None:
        run_cmd([self.bin, command, *args], run=self.run, step=step, env=self.env)

    # -- commands ----------------------------------------------------------
    def feature_extractor(self, db: Path, image_path: Path, intr: Intrinsics, max_num_features: int = 8192,
                          camera_model: str = "PINHOLE", image_list: Optional[Path] = None, step: str = "features"):
        c = "feature_extractor"
        a = ["--database_path", str(db), "--image_path", str(image_path)]
        if image_list is not None:
            a += ["--image_list_path", str(image_list)]
        a += self._opt(c, ["ImageReader.camera_model"], camera_model)
        a += self._opt(c, ["ImageReader.single_camera"], 1)
        a += self._opt(c, ["ImageReader.camera_params"], intr.colmap_params())
        a += self._opt(c, ["SiftExtraction.max_num_features"], max_num_features)
        a += self._opt(c, ["SiftExtraction.use_gpu", "FeatureExtraction.use_gpu"], int(self.gpu))
        a += self._opt(c, ["SiftExtraction.num_threads", "FeatureExtraction.num_threads"], self.num_threads, False)
        self._exec(c, a, step)

    def sequential_matcher(self, db: Path, overlap: int, quadratic: bool, loop_detection: bool,
                           vocab_tree: Optional[str], step: str = "seq_match"):
        c = "sequential_matcher"
        a = ["--database_path", str(db)]
        a += self._opt(c, ["SequentialMatching.overlap"], overlap)
        a += self._opt(c, ["SequentialMatching.quadratic_overlap"], int(quadratic))
        a += self._opt(c, ["SequentialMatching.loop_detection"], int(loop_detection))
        if loop_detection:
            _need_file(vocab_tree, "vocab tree")
            a += self._opt(c, ["SequentialMatching.vocab_tree_path"], vocab_tree)
        a += self._opt(c, ["SiftMatching.use_gpu", "FeatureMatching.use_gpu"], int(self.gpu))
        a += self._opt(c, ["SiftMatching.num_threads", "FeatureMatching.num_threads"], self.num_threads, False)
        self._exec(c, a, step)

    def vocab_tree_matcher(self, db: Path, vocab_tree: str, num_images: int, step: str = "vocab_match"):
        c = "vocab_tree_matcher"
        _need_file(vocab_tree, "vocab tree")
        a = ["--database_path", str(db)]
        a += self._opt(c, ["VocabTreeMatching.vocab_tree_path"], vocab_tree)
        a += self._opt(c, ["VocabTreeMatching.num_images"], num_images)
        a += self._opt(c, ["SiftMatching.use_gpu", "FeatureMatching.use_gpu"], int(self.gpu))
        a += self._opt(c, ["SiftMatching.num_threads", "FeatureMatching.num_threads"], self.num_threads, False)
        self._exec(c, a, step)

    def global_mapper(self, db: Path, image_path: Path, out: Path, step: str = "global_mapper"):
        """GLOMAP inside COLMAP >= 4.2 with focal length, principal point and extra params held fixed."""
        c = "global_mapper"
        out.mkdir(parents=True, exist_ok=True)
        a = ["--database_path", str(db), "--image_path", str(image_path), "--output_path", str(out)]
        fix = self._all_matching(c, r"(refine|optimize)_?(focal|principal|extra|intrinsics)", 0)
        if not fix:
            raise RuntimeError(f"{self.bin} global_mapper: found no option to fix intrinsics; check `-h`")
        if self.run:
            self.run.log(step, "intrinsics_fixed", opts=",".join(fix[::2]))
        self._exec(c, a + fix, step)

    def point_triangulator(self, db: Path, image_path: Path, input_path: Path, out: Path, step: str = "triangulate"):
        c = "point_triangulator"
        out.mkdir(parents=True, exist_ok=True)
        a = ["--database_path", str(db), "--image_path", str(image_path), "--input_path", str(input_path),
             "--output_path", str(out)]
        a += self._opt(c, ["refine_intrinsics"], 0, required=False)
        a += self._all_matching(c, r"^Mapper\.ba_refine_(focal_length|principal_point|extra_params)$", 0)
        self._exec(c, a, step)

    def mapper(self, db: Path, image_path: Path, input_path: Optional[Path], out: Path, fix_existing: bool = True,
               step: str = "mapper"):
        c = "mapper"
        out.mkdir(parents=True, exist_ok=True)
        a = ["--database_path", str(db), "--image_path", str(image_path), "--output_path", str(out)]
        if input_path is not None:
            a += ["--input_path", str(input_path)]
        if fix_existing:
            a += self._opt(c, ["Mapper.fix_existing_images", "Mapper.fix_existing_frames"], 1)
        a += self._all_matching(c, r"^Mapper\.ba_refine_(focal_length|principal_point|extra_params)$", 0)
        a += self._opt(c, ["Mapper.num_threads"], self.num_threads, False)
        self._exec(c, a, step)


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    return str(v)


def _need_file(p: Optional[str], what: str) -> None:
    if not p or not Path(p).exists():
        raise FileNotFoundError(f"{what} not found: {p} (set colmap.vocab_tree in the config)")
