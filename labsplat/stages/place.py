"""Stage 4: `labsplat place` -- depth-based placement of low-parallax clips.

Reads the database of a clips run (stage 3 already extracted and matched the clip frames
together with the base keyframes), uses base keyframes and already placed clips as known
poses, and writes per-clip models + datasets.

Run dir layout::

    runs/place_<stamp>/
      offsets.json  place_report.json  validation.json (optional)
      clips/<clip>/sparse/      cameras+images (metres; base frame, or own frame if standalone)
      clips/<clip>/ns_data/     transforms.json (splat frame / own frame) + depth seed points
      render_check/<clip>.jpg   base splat rendered from the placed cameras | photo  (needs gsplat)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from ..colmap_io import Camera, Database, Image, Model, read_model, write_model
from ..config import Config, dump_config
from ..depth_place import Frame, PlaceProblem, choose_offsets, compare_poses, depth_seed_points, place
from ..geometry import rotmat_to_qvec
from ..recording import Recording, frame_index, frame_name
from ..runtime import Run, guard_not_inside, resolve_run
from ..splat_frame import DataparserTransform
from .clips import BaseContext, cl_name
from .common import latest_registry, register_clip, write_splat_frame_dataset


def poses_model(rec: Recording, poses: dict[str, tuple[np.ndarray, np.ndarray]]) -> Model:
    m = Model()
    i = rec.intr
    m.cameras[1] = Camera(1, "PINHOLE", i.width, i.height, np.array([i.fx, i.fy, i.cx, i.cy]))
    for k, name in enumerate(sorted(poses), start=1):
        R, t = poses[name]
        m.images[k] = Image(k, rotmat_to_qvec(R), np.asarray(t, float), 1, name)
    return m


def build_problem(cfg: Config, base: BaseContext, dbrun: Path, targets: set[str], db: Database, log):
    mapping = json.loads((dbrun / "images_map.json").read_text())
    clip_recs = {c: Recording(Path(p), cfg.depth.units)
                 for c, p in json.loads((dbrun / "inputs.json").read_text())["clips"].items()}
    missing = targets - set(clip_recs)
    if missing:
        raise ValueError(f"clips {sorted(missing)} are not in {dbrun} (stage 3 must extract/match them first)")
    registry = latest_registry(cfg)
    known_clip_poses: dict[str, dict[str, tuple]] = {}
    known_clip_recs: dict[str, tuple[Recording, int]] = {}
    for c, r in registry.items():
        if c in targets or r["status"] != "aligned" or c not in clip_recs:
            continue
        m = read_model(Path(r["model_dir"]))
        known_clip_poses[c] = {cl_name(c, frame_index(im.name)): (im.R, im.tvec) for im in m.images.values()}
        known_clip_recs[c] = (clip_recs[c], int(r.get("depth_offset", 0)))
    base_poses = {im.name: (im.R, im.tvec) for im in base.model.images.values()}
    ids = db.images()
    frames: dict[int, Frame] = {}
    for name, info in mapping.items():
        if name not in ids:
            continue
        iid = ids[name][0]
        idx = info["index"]
        if info["kind"] == "kf":
            pose = base_poses.get(frame_name(idx))
            if pose is None:
                continue
            rec, off, clip = base.rec, base.offset, None
        elif info["clip"] in targets:
            rec, off, clip, pose = clip_recs[info["clip"]], 0, info["clip"], None
        elif info["clip"] in known_clip_poses:
            pose = known_clip_poses[info["clip"]].get(name)
            if pose is None:
                continue
            rec, off = known_clip_recs[info["clip"]]
            clip = info["clip"]
        else:
            continue
        frames[iid] = Frame(iid, name, clip, idx, rec.intr.K(),
                            (lambda k, rec=rec, idx=idx: rec.load_depth_m(idx, k)), off, pose)
    kp_cache: dict[int, np.ndarray] = {}

    def keypoints(i):
        if i not in kp_cache:
            kp_cache[i] = db.keypoints(i)
        return kp_cache[i]

    pairs = [(a, b, m) for a, b, m in db.two_view_geometries(cfg.place.min_pair_inliers)
             if a in frames and b in frames]
    log("problem", frames=len(frames), targets=",".join(sorted(targets)), known_clips=len(known_clip_poses),
        pairs=len(pairs))
    return PlaceProblem(frames, keypoints, pairs, targets), clip_recs


def run_place(cfg: Config, db_run: str, clips: list[str], run_dir: Path, validate_against: Optional[str] = None,
              offsets: Optional[dict[str, int]] = None, render: bool = True) -> Path:
    run = Run(run_dir, "place")
    base = BaseContext(cfg)
    dbrun = resolve_run(cfg.runs_dir, "clips", db_run)
    guard_not_inside(run_dir, base.protected() + [dbrun])
    targets = set(clips)
    val_truth = None
    if validate_against:
        reg = latest_registry(cfg).get(validate_against)
        if reg is None or reg["status"] != "aligned":
            raise ValueError(f"--validate-against {validate_against}: needs a clip placed correctly by stage 3")
        vm = read_model(Path(reg["model_dir"]))
        val_truth = {im.name: (im.R, im.tvec) for im in vm.images.values()}
        targets.add(validate_against)
    if not (run_dir / "config.yaml").exists():
        dump_config(cfg, run_dir / "config.yaml")
        run.write_json("inputs.json", {"db_run": str(dbrun), "clips": sorted(targets),
                                       "validate_against": validate_against, "offsets": offsets or {}})
    lg = lambda step: (lambda ev, **kv: run.log(step, ev, **kv))  # noqa: E731
    with Database(dbrun / "database.db") as db:
        prob, clip_recs = build_problem(cfg, base, dbrun, targets, db, lg("problem"))
        with run.step("offsets") as s:
            if s.todo:
                offs = choose_offsets(prob, cfg.place, cfg.depth.max_offset, offsets or {}, log=lg("offsets"))
                run.write_json("offsets.json", offs)
        offs = run.read_json("offsets.json")
        for f in prob.frames.values():
            if f.clip in targets:
                f.offset = int(offs.get(f.clip, 0))
        with run.step("solve") as s:
            if s.todo:
                res = place(prob, cfg.place, log=lg("solve"))
                report = {"groups": res.groups, "n_anchors": res.n_anchors, "n_edges": res.n_edges,
                          "solver": res.solver, "clips": {}}
                for c, r in res.clips.items():
                    report["clips"][c] = r.stats()
                    named = {frame_name(prob.frames[f].index): p for f, p in r.poses.items()}
                    if named:
                        write_model(poses_model(clip_recs[c], named), run_dir / "clips" / c / "sparse")
                run.write_json("place_report.json", report)
                s.info["statuses"] = ",".join(f"{c}:{r.status}" for c, r in res.clips.items())
    report = run.read_json("place_report.json")
    if val_truth is not None:
        with run.step("validate") as s:
            if s.todo:
                m = read_model(run_dir / "clips" / validate_against / "sparse")
                est = {im.name: (im.R, im.tvec) for im in m.images.values()}
                cmp = compare_poses(est, val_truth)
                run.write_json("validation.json", {"clip": validate_against, **cmp})
                s.info.update(cmp)
    try:
        dp_base = BaseContext(cfg).dp
    except FileNotFoundError:
        dp_base = None
    with run.step("datasets") as s:
        if s.todo:
            written = []
            for c, st in report["clips"].items():
                if c == validate_against or st["status"] == "failed":
                    continue
                rec = clip_recs[c]
                cdir = run_dir / "clips" / c
                m = read_model(cdir / "sparse")
                poses = {}
                pframes = {}
                for im in m.images.values():
                    idx = frame_index(im.name)
                    fr = Frame(im.id, im.name, c, idx, rec.intr.K(),
                               (lambda k, idx=idx: rec.load_depth_m(idx, k)), st["offset"])
                    pframes[im.id] = fr
                    poses[im.id] = (im.R, im.tvec)
                sc = cfg.place.seed
                P, C = depth_seed_points(poses, pframes, lambda fr: rec.load_color(fr.index), sc.every, sc.stride,
                                         sc.voxel_m, cfg.place.depth_min_m, cfg.place.depth_max_m)
                if st["status"] == "standalone_not_aligned":
                    dp = DataparserTransform.identity()
                elif dp_base is not None:
                    dp = dp_base
                else:
                    run.log("datasets", "deferred", clip=c, reason="no trained base yet")
                    register_clip(cfg, c, st["status"], cdir / "sparse", rec.root, st["offset"], run_dir, None, st)
                    continue
                write_splat_frame_dataset(m, rec, cdir / "ns_data", dp, st["offset"], P, C,
                                          extra={"clip": c, "status": st["status"], "place_run": str(run_dir)})
                register_clip(cfg, c, st["status"], cdir / "sparse", rec.root, st["offset"], run_dir,
                              cdir / "ns_data", st)
                written.append(c)
                run.log("datasets", "clip", clip=c, status=st["status"], seeds=len(P))
            s.info["written"] = ",".join(written)
    if render:
        with run.step("render_check") as s:
            if s.todo:
                from .qc import render_check_available, render_comparison
                if not render_check_available() or base.train_dir is None:
                    run.log("render_check", "skipped", reason="gsplat/torch or trained base missing",
                            cmd=f"labsplat qc place {run_dir}")
                else:
                    for c, st in report["clips"].items():
                        if st["status"] in ("aligned", "roughly_aligned") or c == validate_against:
                            render_comparison(cfg, base, run_dir / "clips" / c / "sparse", clip_recs[c],
                                              run_dir / "render_check" / f"{c}.jpg")
    with run.step("finished"):
        pass
    return run_dir
