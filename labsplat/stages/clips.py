"""Stage 3: place clips (with real camera motion) into the base frame and write splat-frame datasets.

No GLOMAP here: it cannot hold the base frames fixed, so weakly linked clips came out at the
wrong scale. Instead the base keyframes are written as a fixed known-pose model, points are
triangulated, and the incremental mapper registers the clips with existing images fixed.

Run dir layout::

    runs/clips_<stamp>/
      images/                kf_NNNNNN.jpg (every 12th registered base image) + cl_<clip>_NNNNNN.jpg
      images_map.json        db name -> {kind, clip, index}
      database.db            shared by all clips of this run (stage 4 reads it)
      sparse/known/          kf_ images at metric base poses, no points (text)
      sparse/triangulated/   point_triangulator output (poses must be unchanged)
      sparse/mapped/         mapper output (renormalised gauge)
      sparse/aligned/        mapped model after Sim3 back to metric base frame
      clips/<clip>/sparse/   per-clip model, renamed NNNNNN.jpg, cleaned (metres, base frame)
      clips/<clip>/ns_data/  transforms.json in the SPLAT FRAME + seed_points.ply
      clips_report.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np

from ..colmap_io import Camera, Database, Image, Model, Point3D, largest_model, read_model, write_model, write_text
from ..colmap_run import Colmap
from ..config import Config, dump_config
from ..depth_scale import find_offset
from ..clean import clean_model
from ..geometry import Sim3, robust_umeyama, rot_angle_between_deg
from ..recording import Recording, frame_index, resolve_recordings
from ..runtime import Run, guard_not_inside, link_or_copy, resolve_run
from ..splat_frame import DataparserTransform
from .common import register_clip, write_splat_frame_dataset

KF_PREFIX = "kf_"
CL_PREFIX = "cl_"


def clip_id(rec: Recording) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", rec.name)


def kf_name(idx: int) -> str:
    return f"{KF_PREFIX}{idx:06d}.jpg"


def cl_name(clip: str, idx: int) -> str:
    return f"{CL_PREFIX}{clip}_{idx:06d}.jpg"


# ---------------------------------------------------------------------------
# base context
# ---------------------------------------------------------------------------

class BaseContext:
    """The base run (metric model + recording) and, if trained, its dataparser transform."""

    def __init__(self, cfg: Config, need_dp: bool = False):
        self.run_dir = resolve_run(cfg.runs_dir, "base", cfg.base_run, "finished")
        inputs = json.loads((self.run_dir / "inputs.json").read_text())
        self.stats = json.loads((self.run_dir / "base_stats.json").read_text())
        self.offset = int(self.stats["scale"]["offset"])
        self.rec = Recording(Path(inputs["recording"]), cfg.depth.units)
        self.model_dir = self.run_dir / "sparse" / "metric"
        self.model = read_model(self.model_dir)
        self.dp: Optional[DataparserTransform] = None
        self.train_dir: Optional[Path] = None
        try:
            self.train_dir = resolve_run(cfg.runs_dir, "train_base", cfg.base_train_run, "exported")
            self.dp = DataparserTransform.load(self.train_dir / "dataparser_transforms.json")
        except FileNotFoundError:
            if need_dp:
                raise FileNotFoundError("no finished base training (train_base_* with dataparser_transforms.json); "
                                        "run `labsplat train base` first or set base_train_run") from None

    def protected(self) -> list[Path]:
        out = [self.run_dir, self.rec.root]
        if self.train_dir:
            out.append(self.train_dir)
        return out

    def keyframes(self, every: int) -> list[Image]:
        ims = self.model.sorted_images()
        return ims[::every]


# ---------------------------------------------------------------------------
# model helpers
# ---------------------------------------------------------------------------

def known_pose_model(db_path: Path, kf_images: list[Image], base_camera: Camera) -> Model:
    """Text model of kf_ images at metric base poses with the database's image/camera ids."""
    with Database(db_path) as db:
        ids = db.images()
        cams = db.cameras()
    m = Model()
    for im in kf_images:
        name = kf_name(frame_index(im.name))
        if name not in ids:
            continue
        iid, cid = ids[name]
        if cid not in m.cameras:
            c = cams.get(cid, base_camera)
            m.cameras[cid] = Camera(cid, c.model, c.width, c.height, np.asarray(c.params, float))
        m.images[iid] = Image(iid, im.qvec.copy(), im.tvec.copy(), cid, name)
    return m


def pose_change(a: Model, b: Model) -> tuple[float, float, int]:
    """Max centre shift (model units) and rotation change (deg) of images present in both, by name."""
    bn = b.image_by_name()
    dc, dr, n = 0.0, 0.0, 0
    for im in a.images.values():
        o = bn.get(im.name)
        if o is None:
            continue
        n += 1
        dc = max(dc, float(np.linalg.norm(im.center - o.center)))
        dr = max(dr, rot_angle_between_deg(im.R, o.R))
    return dc, dr, n


def fit_sim3_to_base(mapped: Model, base_kf: dict[str, Image], rounds: int, k: float, floor: float):
    """Robust Umeyama from mapped kf_ centres to base centres. Returns (sim3, report)."""
    names, src, dst, Rm, Rb = [], [], [], [], []
    for im in mapped.images.values():
        b = base_kf.get(im.name)
        if b is None:
            continue
        names.append(im.name)
        src.append(im.center)
        dst.append(b.center)
        Rm.append(im.R)
        Rb.append(b.R)
    if len(src) < 3:
        raise RuntimeError(f"only {len(src)} keyframes registered in the mapped model; cannot fit Sim3")
    res = robust_umeyama(np.array(src), np.array(dst), rounds=rounds, k=k, floor=floor)
    sim = res.sim3
    rot_err = [rot_angle_between_deg(Ra @ sim.R.T, Rbb) for Ra, Rbb in zip(Rm, Rb)]
    inl = res.inliers
    report = {"n_kf": len(src), "n_inliers": int(inl.sum()), "scale": sim.s,
              "residual_cm_median": float(np.median(res.residuals[inl]) * 100),
              "residual_cm_max": float(res.residuals[inl].max() * 100),
              "rot_err_deg_median": float(np.median(np.array(rot_err)[inl])),
              "rot_err_deg_max": float(np.max(np.array(rot_err)[inl])),
              "dropped_kf": [n for n, ok in zip(names, inl) if not ok],
              "rounds": [{"n_used": a, "median_resid_cm": b * 100} for a, b in res.rounds]}
    return sim, report


def split_clip(model: Model, clip: str, min_track: int = 2) -> Model:
    """Sub-model of one clip's images, renamed to NNNNNN.jpg; points need >= min_track of its views."""
    prefix = f"{CL_PREFIX}{clip}_"
    keep = {iid: im for iid, im in model.images.items() if im.name.startswith(prefix)}
    out = Model()
    for iid, im in keep.items():
        out.cameras[im.camera_id] = model.cameras[im.camera_id]
        out.images[iid] = Image(iid, im.qvec.copy(), im.tvec.copy(), im.camera_id, im.name[len(prefix):],
                                im.xys.copy(), np.full(len(im.xys), -1, np.int64))
    for pid, p in model.points3D.items():
        sel = np.isin(p.image_ids, list(keep))
        if len(set(p.image_ids[sel].tolist())) >= min_track:
            out.points3D[pid] = Point3D(pid, p.xyz.copy(), p.rgb.copy(), p.error, p.image_ids[sel].copy(),
                                        p.point2D_idxs[sel].copy())
    out.relink()
    return out


# ---------------------------------------------------------------------------
# stage
# ---------------------------------------------------------------------------

def run_clips(cfg: Config, clip_paths: list[str], run_dir: Path) -> Path:
    run = Run(run_dir, "clips")
    base = BaseContext(cfg)
    guard_not_inside(run_dir, base.protected())
    recs = [r for p in clip_paths for r in resolve_recordings(p, cfg.recordings_dir, cfg.depth.units)]
    base_root = base.rec.root.resolve()
    recs = [r for r in recs if r.root.resolve() != base_root]   # a Drive zip may also hold the base walkthrough
    clips = {clip_id(r): r for r in recs}
    if len(clips) != len(recs):
        raise ValueError("duplicate clip names")
    for r in recs:
        guard_not_inside(run_dir, [r.root])
        d = r.intr.rel_diff(base.rec.intr)
        if d > cfg.clips.intrinsics_tol_rel:
            raise ValueError(f"{r.name}: intrinsics differ from base by {d:.2%} (> {cfg.clips.intrinsics_tol_rel:.2%}); "
                             "single_camera would be wrong")
    if not (run_dir / "config.yaml").exists():
        dump_config(cfg, run_dir / "config.yaml")
        run.write_json("inputs.json", {"base_run": str(base.run_dir), "clips": {k: str(v.root) for k, v in clips.items()}})
    db = run_dir / "database.db"
    img_dir = run_dir / "images"
    cm: Optional[Colmap] = None

    def colmap():
        return Colmap(cfg.colmap.bin, run, cfg.colmap.use_gpu, cfg.colmap.num_threads, cfg.colmap.extra_env)

    kfs = base.keyframes(cfg.clips.kf_every)
    base_kf = {kf_name(frame_index(im.name)): im for im in kfs}

    with run.step("images") as s:
        if s.todo:
            mapping = {}
            for im in kfs:
                idx = frame_index(im.name)
                link_or_copy(base.rec.color_dir / im.name, img_dir / kf_name(idx))
                mapping[kf_name(idx)] = {"kind": "kf", "clip": None, "index": idx}
            for cid, r in clips.items():
                for p in r.color_frames():
                    idx = frame_index(p.name)
                    link_or_copy(p, img_dir / cl_name(cid, idx))
                    mapping[cl_name(cid, idx)] = {"kind": "clip", "clip": cid, "index": idx}
            run.write_json("images_map.json", mapping)
            s.info.update({"keyframes": len(kfs), "clip_frames": len(mapping) - len(kfs)})
    with run.step("features") as s:
        if s.todo:
            cm = colmap()
            cm.feature_extractor(db, img_dir, base.rec.intr, cfg.sfm.max_num_features, cfg.sfm.camera_model)
    with run.step("seq_match") as s:
        if s.todo:
            cm = cm or colmap()
            cm.sequential_matcher(db, cfg.clips.seq_overlap, cfg.clips.quadratic_overlap, False, None)
    with run.step("vocab_match") as s:
        if s.todo:
            cm = cm or colmap()
            cm.vocab_tree_matcher(db, cfg.colmap.vocab_tree, cfg.clips.vocab_num_images)
    known = run_dir / "sparse" / "known"
    tri = run_dir / "sparse" / "triangulated"
    mapped_dir = run_dir / "sparse" / "mapped"
    aligned_dir = run_dir / "sparse" / "aligned"
    with run.step("known_model") as s:
        if s.todo:
            cam = next(iter(base.model.cameras.values()))
            km = known_pose_model(db, kfs, cam)
            write_text(km, known)
            s.info["keyframes"] = len(km.images)
    with run.step("triangulate") as s:
        if s.todo:
            cm = cm or colmap()
            cm.point_triangulator(db, img_dir, known, tri)
            dc, dr, n = pose_change(read_model(known), read_model(tri))
            s.info.update({"max_centre_shift_m": dc, "max_rot_change_deg": dr, "n": n})
            if dc > cfg.clips.triangulator_pose_tol_m or dr > 1e-4:
                raise RuntimeError(f"point_triangulator moved fixed poses: {dc} m / {dr} deg")
    with run.step("mapper") as s:
        if s.todo:
            cm = cm or colmap()
            cm.mapper(db, img_dir, tri, mapped_dir, fix_existing=True)
            path, m, sizes = largest_model(mapped_dir)
            s.info.update({"model": str(path), "registered": len(m.images), "models": sizes})
    with run.step("sim3") as s:
        if s.todo:
            path = Path(run.done_info("mapper")["model"])
            m = read_model(path)
            sim, rep = fit_sim3_to_base(m, base_kf, cfg.clips.sim3_rounds, cfg.clips.sim3_drop_k,
                                        cfg.clips.sim3_drop_floor_m)
            m.apply_sim3(sim)
            write_model(m, aligned_dir)
            run.write_json("sim3.json", {"sim3": sim.to_dict(), **rep})
            s.info.update({k: rep[k] for k in ("n_inliers", "residual_cm_median", "rot_err_deg_median", "scale")})
    report = json.loads((run_dir / "clips_report.json").read_text()) if (run_dir / "clips_report.json").exists() else {}
    sim_rep = run.read_json("sim3.json")
    for cid, r in clips.items():
        cdir = run_dir / "clips" / cid
        with run.step(f"clip_{cid}") as s:
            if s.todo:
                m = read_model(aligned_dir)
                cm_ = split_clip(m, cid, cfg.clean.min_track)
                entry = {"clip": cid, "recording": str(r.root), "frames": len(r.color_frames()),
                         "registered": len(cm_.images), "sim3": {k: sim_rep[k] for k in (
                             "residual_cm_median", "residual_cm_max", "rot_err_deg_median", "n_inliers")}}
                status = "failed"
                if len(cm_.images) < max(3, cfg.place.accept_min_anchored):
                    entry["reason"] = "too few registered frames -> use `labsplat place`"
                else:
                    cl = clean_model(cm_, cfg.clean.window, cfg.clean.max_dev_m, 1.0, cfg.clean.min_track)
                    entry["clean_dropped"] = cl.dropped_images
                    d = cfg.depth
                    gate = find_offset(cm_, r, d.max_offset, d.min_m, d.max_m, max_obs_per_image=d.max_obs_per_image,
                                       margin=d.offset_margin)
                    entry["depth_check"] = gate.to_dict()
                    ok = abs(gate.scale - 1.0) <= cfg.clips.gate_tol
                    entry["gate_pass"] = bool(ok)
                    write_model(cm_, cdir / "sparse")
                    if ok:
                        status = "aligned"
                    else:
                        entry["reason"] = f"depth check {gate.scale:.3f} outside 1.00 +- {cfg.clips.gate_tol}"
                entry["status"] = status
                report[cid] = entry
                run.write_json("clips_report.json", report)
                register_clip(cfg, cid, status, cdir / "sparse", r.root, report[cid].get("depth_check", {}).get("offset", 0),
                              run_dir, None, entry)
                s.info.update({"status": status, "registered": entry["registered"],
                               "depth_check": entry.get("depth_check", {}).get("scale", float("nan"))})
    base_dp = BaseContext(cfg)
    if base_dp.dp is None and not run.is_done("datasets"):
        run.log("datasets", "deferred", reason="no trained base yet (dataparser_transforms.json)",
                cmd=f"labsplat train base, then re-run: labsplat clips --resume {run_dir} ...")
        return run_dir
    with run.step("datasets") as s:
        if s.todo:
            written = []
            for cid, r in clips.items():
                e = report[cid]
                if e["status"] != "aligned":
                    continue
                cdir = run_dir / "clips" / cid
                m = read_model(cdir / "sparse")
                write_splat_frame_dataset(m, r, cdir / "ns_data", base_dp.dp, e["depth_check"]["offset"],
                                          extra={"clip": cid, "status": "aligned", "clips_run": str(run_dir),
                                                 "base_train_run": str(base_dp.train_dir)})
                register_clip(cfg, cid, "aligned", cdir / "sparse", r.root, e["depth_check"]["offset"], run_dir,
                              cdir / "ns_data", e)
                written.append(cid)
            s.info["written"] = ",".join(written)
    with run.step("finished"):
        pass
    failed = [c for c, e in report.items() if e["status"] != "aligned"]
    if failed:
        run.log("next", "hint", cmd=f"labsplat place --db-run {run_dir} " + " ".join(failed))
    return run_dir
