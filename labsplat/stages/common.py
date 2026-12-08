"""Helpers shared by stages: scale+clean pipeline, nerfstudio dataset writers, registry."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..clean import clean_model
from ..colmap_io import Model
from ..config import Config
from ..depth_scale import ScaleResult, find_offset, metric_scale
from ..geometry import Sim3
from ..plyio import write_points_ply
from ..recording import Recording, frame_index
from ..runtime import link_or_copy, now_iso
from ..splat_frame import (APPLIED_TRANSFORM, DataparserTransform, colmap_to_ns_c2w, splat_c2w, write_transforms)


def scale_and_clean(model: Model, rec: Recording, cfg: Config, log: Callable[..., None],
                    expect_metric: bool = False, name_to_index=None) -> tuple[Model, ScaleResult, dict]:
    """Stage 1 steps 4-6 (also used for clips with ``expect_metric=True``).

    1. rough scale (offset search on a subsample) so the 0.5 m clean threshold is metric;
    2. neighbour clean;
    3. offset search 0..max_offset (lowest relative MAD) on the cleaned model;
    4. final scale on all images with that offset; apply it unless ``expect_metric``.
    """
    d = cfg.depth
    kw = dict(min_m=d.min_m, max_m=d.max_m, max_obs_per_image=d.max_obs_per_image, name_to_index=name_to_index)
    okw = dict(kw, margin=d.offset_margin)
    if expect_metric:
        mpu = 1.0
    else:
        rough = find_offset(model, rec, d.max_offset, every=d.offset_search_every, **okw)
        mpu = rough.scale
        log("rough_scale", scale=rough.scale, rel_mad=rough.rel_mad, offset=rough.offset)
    cl = clean_model(model, cfg.clean.window, cfg.clean.max_dev_m, metres_per_unit=mpu, min_track=cfg.clean.min_track)
    log("clean", dropped_images=len(cl.dropped_images), dropped_points=cl.dropped_points,
        max_dev_m=cl.max_dev * mpu)
    off = find_offset(model, rec, d.max_offset, every=d.offset_search_every, **okw)
    final = metric_scale(model, rec, off.offset, **kw)
    final.per_offset = off.per_offset
    log("scale", scale=final.scale, rel_mad=final.rel_mad, offset=final.offset, n_obs=final.n_obs)
    if not expect_metric:
        model.apply_sim3(Sim3(final.scale, np.eye(3), np.zeros(3)))
    stats = {"clean": {"dropped_images": cl.dropped_images, "dropped_points": cl.dropped_points,
                       "threshold_m": cfg.clean.max_dev_m, "max_dev_m": cl.max_dev * mpu},
             "scale": final.to_dict()}
    return model, final, stats


def write_base_dataset(model: Model, rec: Recording, out: Path, depth_offset: int, extra: Optional[dict] = None) -> dict:
    """nerfstudio dataset for the base walkthrough, written like ns-process-data (applied_transform A)."""
    out.mkdir(parents=True, exist_ok=True)
    link_or_copy(rec.color_dir, out / "images")
    frames = [(f"images/{im.name}", colmap_to_ns_c2w(im.R, im.tvec, apply_A=True)) for im in model.sorted_images()]
    xyz, rgb = model.points_xyz_rgb()
    A = APPLIED_TRANSFORM
    write_points_ply(out / "sparse_pc.ply", xyz @ A[:, :3].T + A[:, 3], rgb)
    write_transforms(out / "transforms.json", rec.intr, frames, ply_file_path="sparse_pc.ply", applied_transform=A)
    meta = {"kind": "base", "recording": str(rec.root), "depth_offset": depth_offset,
            "frames": {fp: frame_index(fp) for fp, _ in frames}, "created": now_iso(), **(extra or {})}
    (out / "labsplat_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def write_splat_frame_dataset(model: Model, rec: Recording, out: Path, dp: DataparserTransform, depth_offset: int,
                              seed_xyz_metric: Optional[np.ndarray] = None, seed_rgb: Optional[np.ndarray] = None,
                              extra: Optional[dict] = None) -> dict:
    """Clip dataset written directly in the SPLAT FRAME (no applied_transform).

    Train with nerfstudio-data --orientation-method none --center-method none
    --auto-scale-poses False --load-3D-points True; then the exported splat lines up with the base.
    Images in ``model`` must be named like the recording's colour frames (NNNNNN.jpg).
    """
    out.mkdir(parents=True, exist_ok=True)
    if (out / "colmap").exists():
        raise RuntimeError(f"{out}/colmap exists: nerfstudio would apply a legacy applied_transform")
    frames = []
    for im in model.sorted_images():
        link_or_copy(rec.color_dir / im.name, out / "images" / im.name)
        frames.append((f"images/{im.name}", splat_c2w(im.R, im.tvec, dp)))
    if seed_xyz_metric is None:
        seed_xyz_metric, seed_rgb = model.points_xyz_rgb()
    write_points_ply(out / "seed_points.ply", dp.points(seed_xyz_metric), seed_rgb)
    write_transforms(out / "transforms.json", rec.intr, frames, ply_file_path="seed_points.ply")
    meta = {"kind": "splat_frame", "recording": str(rec.root), "depth_offset": depth_offset,
            "dataparser_transform": {"transform": dp.transform.tolist(), "scale": dp.scale},
            "frames": {fp: frame_index(fp) for fp, _ in frames}, "created": now_iso(), **(extra or {})}
    (out / "labsplat_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


# ---------------------------------------------------------------------------
# registry of placed clips (append-only: one file per placement)
# ---------------------------------------------------------------------------

def register_clip(cfg: Config, clip: str, status: str, model_dir: Path, recording: Path, depth_offset: int,
                  run_dir: Path, dataset: Optional[Path], stats: dict) -> Path:
    """status: aligned | roughly_aligned | standalone_not_aligned | failed"""
    cfg.registry_dir.mkdir(parents=True, exist_ok=True)
    rec = {"clip": clip, "status": status, "model_dir": str(model_dir), "recording": str(recording),
           "depth_offset": depth_offset, "run_dir": str(run_dir), "dataset": str(dataset) if dataset else None,
           "stats": stats, "time": now_iso()}
    p = cfg.registry_dir / f"{clip}__{Path(run_dir).name}.json"
    p.write_text(json.dumps(rec, indent=2, default=str))
    return p


def latest_registry(cfg: Config) -> dict[str, dict]:
    """clip -> newest registry record."""
    out: dict[str, dict] = {}
    if not cfg.registry_dir.exists():
        return out
    for p in sorted(cfg.registry_dir.glob("*.json")):
        r = json.loads(p.read_text())
        if r["clip"] not in out or r["time"] >= out[r["clip"]]["time"]:
            out[r["clip"]] = r
    return out


def clip_name(rec: Recording) -> str:
    return rec.name
