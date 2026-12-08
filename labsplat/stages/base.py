"""Stage 1 (base map) + stage 2 dataset: walkthrough -> metric COLMAP model -> nerfstudio dataset.

Run dir layout::

    runs/base_<stamp>/
      STATUS  config.yaml  inputs.json  logs/
      database.db
      sparse/glomap/<k>/     raw GLOMAP output (all models)
      sparse/raw/            largest model, untouched
      sparse/metric/         cleaned + scaled (metres)   <- "the base model"
      base_stats.json        scale, rel. MAD, depth offset, clean report
      ns_data/               transforms.json (+applied_transform), sparse_pc.ply, images -> recording/color
"""
from __future__ import annotations

from pathlib import Path

from ..colmap_io import largest_model, read_model, write_model
from ..colmap_run import Colmap
from ..config import Config, dump_config
from ..depth_scale import metric_scale
from ..recording import resolve_recording
from ..runtime import Run, guard_not_inside
from .common import scale_and_clean, write_base_dataset


def run_base(cfg: Config, recording: str, run_dir: Path) -> Path:
    run = Run(run_dir, "base")
    rec = resolve_recording(recording or cfg.base_recording, cfg.recordings_dir, cfg.depth.units)
    guard_not_inside(run_dir, [rec.root])
    if not (run_dir / "config.yaml").exists():
        dump_config(cfg, run_dir / "config.yaml")
        run.write_json("inputs.json", {"recording": str(rec.root), "intrinsics": rec.intr.__dict__,
                                       "depth_m_per_unit": rec.depth_scale,
                                       "n_color_frames": len(rec.color_frames())})
    run.log("init", "recording", path=rec.root, frames=len(rec.color_frames()))
    db = run_dir / "database.db"
    cm = None

    def colmap(bin_=None):
        return Colmap(bin_ or cfg.colmap.bin, run, cfg.colmap.use_gpu, cfg.colmap.num_threads, cfg.colmap.extra_env)

    with run.step("features") as s:
        if s.todo:
            cm = colmap()
            cm.feature_extractor(db, rec.color_dir, rec.intr, cfg.sfm.max_num_features, cfg.sfm.camera_model)
    with run.step("seq_match") as s:
        if s.todo:
            cm = cm or colmap()
            cm.sequential_matcher(db, cfg.sfm.seq_overlap, cfg.sfm.quadratic_overlap, cfg.sfm.loop_detection,
                                  cfg.colmap.vocab_tree)
    with run.step("global_mapper") as s:
        if s.todo:
            colmap(cfg.colmap.global_bin).global_mapper(db, rec.color_dir, run_dir / "sparse" / "glomap")
    with run.step("select_largest") as s:
        if s.todo:
            path, model, sizes = largest_model(run_dir / "sparse" / "glomap")
            write_model(model, run_dir / "sparse" / "raw")
            s.info.update({"chosen": str(path), "registered": len(model.images), "models": sizes,
                           "colour_frames": len(rec.color_frames())})
    with run.step("scale_clean") as s:
        if s.todo:
            model = read_model(run_dir / "sparse" / "raw")
            model, res, stats = scale_and_clean(model, rec, cfg, lambda ev, **kv: run.log("scale_clean", ev, **kv))
            check = metric_scale(model, rec, res.offset, cfg.depth.min_m, cfg.depth.max_m)
            stats["post_check"] = check.to_dict()
            stats["registered_after_clean"] = len(model.images)
            stats["points_after_clean"] = len(model.points3D)
            write_model(model, run_dir / "sparse" / "metric")
            run.write_json("base_stats.json", stats)
            s.info.update({"scale": res.scale, "rel_mad": res.rel_mad, "offset": res.offset,
                           "post_check": check.scale})
    with run.step("dataset") as s:
        if s.todo:
            model = read_model(run_dir / "sparse" / "metric")
            stats = run.read_json("base_stats.json")
            write_base_dataset(model, rec, run_dir / "ns_data", stats["scale"]["offset"],
                               extra={"base_run": str(run_dir), "metric_model": str(run_dir / "sparse" / "metric")})
            s.info["frames"] = len(model.images)
    with run.step("finished") as s:
        pass
    run.log("next", "hint", cmd=f"labsplat train base {run_dir}")
    return run_dir
