"""Stage 2 step 4 (base eval) and stage 5 QC: metrics, contact sheets, delivery folder.

All rendering uses gsplat ``rasterization`` (packed=False) on the exported splat.ply.

Run dir layout::

    runs/qc_<stamp>/
      <name>/qc.json  <name>/contact.jpg
      base_eval.json  (if a base splat is included)
      deliver/README.md
      deliver/aligned/<name>/{splat.ply,qc.json,contact.jpg}
      deliver/roughly_aligned/<name>/...
      deliver/standalone_not_aligned/<name>/...
      qc_summary.json
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

from ..colmap_io import read_model
from ..config import Config, dump_config
from ..metrics import aggregate_depth, depth_errors, psnr, ssim
from ..recording import Recording, frame_index
from ..runtime import Run, resolve_run
from ..splat_frame import FLIP_YZ, DataparserTransform, load_ns_poses, nerfstudio_train_eval_split, splat_viewmat
from .common import latest_registry

CATEGORIES = {"aligned": "aligned", "roughly_aligned": "roughly_aligned",
              "standalone_not_aligned": "standalone_not_aligned"}


def render_check_available() -> bool:
    try:
        import gsplat  # noqa: F401
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# contact sheets (numpy/cv2 only)
# ---------------------------------------------------------------------------

def make_contact_sheet(rows: list[list[np.ndarray]], out: Path, width: int = 640,
                       labels: Optional[list[str]] = None, header: Optional[str] = None) -> Path:
    """rows of RGB float [0,1] or uint8 images -> one JPEG, each row tiled horizontally."""
    import cv2
    tiles = []
    for r, row in enumerate(rows):
        cells = []
        for im in row:
            a = im if im.dtype == np.uint8 else np.clip(im * 255 + 0.5, 0, 255).astype(np.uint8)
            if a.ndim == 2:
                a = cv2.applyColorMap(a, cv2.COLORMAP_TURBO)[:, :, ::-1]
            h = int(round(a.shape[0] * width / a.shape[1]))
            cells.append(cv2.resize(a, (width, h), interpolation=cv2.INTER_AREA))
        hh = max(c.shape[0] for c in cells)
        cells = [np.pad(c, ((0, hh - c.shape[0]), (0, 0), (0, 0))) for c in cells]
        line = np.concatenate(cells, 1)
        if labels:
            cv2.putText(line, labels[r], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
        tiles.append(line)
    wmax = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 0), (0, wmax - t.shape[1]), (0, 0))) for t in tiles]
    sheet = np.concatenate(tiles, 0)
    if header:
        bar = np.zeros((36, sheet.shape[1], 3), np.uint8)
        cv2.putText(bar, header, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        sheet = np.concatenate([bar, sheet], 0)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out


def _depth_vis(d: np.ndarray, max_m: float = 6.0) -> np.ndarray:
    return np.clip(d / max_m * 255, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def _gl_to_viewmat(c2w_gl: np.ndarray) -> np.ndarray:
    return np.linalg.inv(np.asarray(c2w_gl) @ FLIP_YZ)


def evaluate_frames(renderer, frames: list[tuple[str, np.ndarray]], rec: Recording, offset: int, m_per_unit: float,
                    cfg: Config, sheet_n: int = 8):
    """Render each (file_path, OpenGL c2w in splat frame); PSNR/SSIM vs photo; depth vs sensor."""
    i = rec.intr
    K = i.K()
    rows, labels, per, depth_per, ratios = [], [], [], [], []
    pick = set(np.linspace(0, len(frames) - 1, min(sheet_n, len(frames)), dtype=int).tolist()) if frames else set()
    for k, (fp, c2w) in enumerate(frames):
        idx = frame_index(fp)
        rgb, ed, alpha = renderer.render(_gl_to_viewmat(c2w), K, i.width, i.height)
        gt = rec.load_color(idx).astype(np.float32) / 255.0
        rec_ = {"frame": fp, "psnr": psnr(rgb, gt), "ssim": ssim(rgb, gt)}
        sensor = rec.load_depth_m(idx, offset)
        if sensor is not None:
            pred_m = ed / m_per_unit
            de = depth_errors(pred_m, sensor, alpha, 0.5, cfg.depth.min_m, cfg.depth.max_m, 0.05)
            if de["n"]:
                ok = (alpha > 0.5) & (sensor >= cfg.depth.min_m) & (sensor <= cfg.depth.max_m) & (pred_m > 1e-6)
                ratios.append(sensor[ok] / pred_m[ok])
                rec_.update({"depth_median_abs_m": de["median_abs_m"], "depth_frac_5cm": de["frac_within"]})
                depth_per.append(de)
        per.append(rec_)
        if k in pick:
            row = [gt, rgb]
            if sensor is not None:
                row += [_depth_vis(sensor), _depth_vis(ed / m_per_unit)]
            rows.append(row)
            labels.append(f"{fp}  PSNR {rec_['psnr']:.1f}")
    agg = aggregate_depth(depth_per, 0.05)
    r = np.concatenate(ratios) if ratios else np.zeros(0)
    summary = {"n_frames": len(per),
               "psnr_mean": float(np.mean([p["psnr"] for p in per])) if per else float("nan"),
               "ssim_mean": float(np.mean([p["ssim"] for p in per])) if per else float("nan"),
               "depth_median_abs_m": agg["median_abs_m"], "depth_frac_within_5cm": agg["frac_within"],
               "render_depth_scale": float(np.median(r)) if len(r) else float("nan")}
    return summary, per, rows, labels


def _train_context(train_run: Path, cfg: Config):
    info = json.loads((train_run / "train_info.json").read_text())
    ds = Path(info["dataset"])
    meta = json.loads((ds / "labsplat_meta.json").read_text())
    rec = Recording(Path(meta["recording"]), cfg.depth.units)
    if info["kind"] == "base":
        dp = DataparserTransform.load(train_run / "dataparser_transforms.json")
        frames = load_ns_poses(ds / "transforms.json", dp)
        m_per_unit = dp.scale
    else:
        frames = load_ns_poses(ds / "transforms.json")
        m_per_unit = float(meta.get("dataparser_transform", {}).get("scale", 1.0))
    return info, meta, rec, frames, m_per_unit


def qc_base_eval(cfg: Config, train_run: Path, out_dir: Path) -> dict:
    """Stage 2 step 4: nerfstudio's held-out frames (sorted by name, i_train = linspace(0, n-1, ceil(0.9 n)))."""
    from ..render import SplatRenderer
    info, meta, rec, frames, s = _train_context(train_run, cfg)
    _, i_eval = nerfstudio_train_eval_split(len(frames))
    ev = [frames[i] for i in i_eval]
    r = SplatRenderer(train_run / "splat.ply")
    summ, per, rows, labels = evaluate_frames(r, ev, rec, int(meta["depth_offset"]), s, cfg, cfg.qc.contact_frames)
    out = {"train_run": str(train_run), "n_eval": len(ev), **summ, "per_frame": per}
    (out_dir / "base_eval.json").write_text(json.dumps(out, indent=2))
    make_contact_sheet(rows, out_dir / "base_eval_contact.jpg", cfg.qc.contact_width, labels,
                       header=f"base eval  PSNR {summ['psnr_mean']:.2f}  SSIM {summ['ssim_mean']:.3f}  "
                              f"depth med {summ['depth_median_abs_m'] * 100:.1f} cm")
    return out


def alignment_stats(cfg: Config, info: dict, meta: dict) -> dict:
    if info["kind"] == "base":
        base_run = meta.get("base_run")
        if base_run and (Path(base_run) / "base_stats.json").exists():
            st = json.loads((Path(base_run) / "base_stats.json").read_text())
            return {"defines_frame": True, "sfm_depth_scale": st["scale"]["scale"], "rel_mad": st["scale"]["rel_mad"],
                    "post_check": st.get("post_check", {}).get("scale"), "depth_offset": st["scale"]["offset"]}
        return {"defines_frame": True}
    reg = latest_registry(cfg).get(meta.get("clip") or info.get("clip"), {})
    st = reg.get("stats", {})
    out = {"status": reg.get("status", meta.get("status"))}
    if "sim3" in st:
        out.update({"method": "sfm (stage 3)", **st["sim3"], "sfm_depth_check": st.get("depth_check", {}).get("scale")})
    elif "anchor_err_median_m" in st:
        out.update({"method": "depth_place (stage 4)", "anchor_err_cm_median": st["anchor_err_median_m"] * 100,
                    "anchor_frac_within_5cm": st["anchor_frac_within"], "anchored_frames": st["n_anchored_frames"],
                    "placed": f"{st['n_placed']}/{st['n_frames']}"})
    return out


def qc_splat(cfg: Config, train_run: Path, out_dir: Path) -> dict:
    from ..render import SplatRenderer
    info, meta, rec, frames, s = _train_context(train_run, cfg)
    frames = frames[::max(1, cfg.qc.psnr_every)]
    r = SplatRenderer(train_run / "splat.ply")
    summ, per, rows, labels = evaluate_frames(r, frames, rec, int(meta.get("depth_offset", 0)), s, cfg,
                                              cfg.qc.contact_frames)
    name = "base_" + Path(meta["recording"]).name if info["kind"] == "base" else meta.get("clip") or info.get("clip")
    status = "aligned" if info["kind"] == "base" else (meta.get("status") or "aligned")
    q = {"name": name, "status": status, "train_run": str(train_run), "recording": meta["recording"], **summ,
         "alignment": alignment_stats(cfg, info, meta), "per_frame": per}
    d = out_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "qc.json").write_text(json.dumps(q, indent=2, default=str))
    make_contact_sheet(rows, d / "contact.jpg", cfg.qc.contact_width, labels,
                       header=f"{name}  [{status}]  PSNR {summ['psnr_mean']:.2f}  depth scale {summ['render_depth_scale']:.3f}")
    return q


def render_comparison(cfg: Config, base, model_dir: Path, rec: Recording, out: Path) -> Path:
    """Stage 4 visual check: base splat rendered from the placed cameras, next to the photos."""
    from ..render import SplatRenderer
    m = read_model(model_dir)
    ims = m.sorted_images()
    pick = np.linspace(0, len(ims) - 1, min(cfg.qc.contact_frames, len(ims)), dtype=int)
    r = SplatRenderer(base.train_dir / "splat.ply")
    rows, labels = [], []
    i = rec.intr
    for k in pick:
        im = ims[k]
        rgb, _, _ = r.render(splat_viewmat(im.R, im.tvec, base.dp), i.K(), i.width, i.height)
        rows.append([rec.load_color(frame_index(im.name)), rgb])
        labels.append(im.name)
    return make_contact_sheet(rows, out, cfg.qc.contact_width, labels, header=f"{rec.name}: photo | base splat")


# ---------------------------------------------------------------------------
# stage
# ---------------------------------------------------------------------------

README_QC = """# labsplat delivery

Every splat in `aligned/` shares one coordinate frame (the SPLAT FRAME of the base walkthrough):
load them together and they line up with no manual moves.

* `aligned/` -- base splat plus clips that passed alignment (SfM depth check 1.00 +- {tol}, or
  depth placement with median anchor error < {amed:.0f} cm, >= {afrac:.0%} anchors within {awithin:.0f} cm, >= {amin} anchored frames).
* `roughly_aligned/` -- placed in the shared frame but failed a gate; expect cm-to-dm offsets.
* `standalone_not_aligned/` -- no link to the map; metric, but in its own frame (first camera at the origin).

Each folder has `splat.ply` (nerfstudio 1.1.5 export), `qc.json` and `contact.jpg`
(photo | render | sensor depth | rendered depth).

## QC numbers
| key | meaning | good |
|---|---|---|
| psnr_mean / ssim_mean | render vs. the splat's own photos (training views, so optimistic) | PSNR > 25 |
| depth_median_abs_m | median abs. difference rendered vs. sensor depth (alpha > 0.5) | < 0.05 |
| depth_frac_within_5cm | fraction of those pixels within 5 cm | > 0.6 |
| render_depth_scale | median(sensor / rendered depth): metric scale of the splat | 1.00 +- 0.03 |
| alignment.residual_cm_* | Sim3 keyframe residual after mapping (stage 3) | < 5 cm |
| alignment.rot_err_deg_* | keyframe rotation error after the Sim3 (stage 3) | < 1 deg |
| alignment.sfm_depth_check | sensor/COLMAP depth ratio of the placed clip (stage 3 gate) | 1.00 +- 0.03 |
| alignment.anchor_err_cm_median | placed vs. anchor-implied camera centres (stage 4) | < 5 cm |

## Splats
{table}
"""


def run_qc(cfg: Config, train_runs: list[str], run_dir: Path, base_eval: bool = True) -> Path:
    run = Run(run_dir, "qc")
    dump_config(cfg, run_dir / "config.yaml")
    trs = [resolve_run(cfg.runs_dir, "train", t) for t in train_runs]
    summary = json.loads((run_dir / "qc_summary.json").read_text()) if (run_dir / "qc_summary.json").exists() else {}
    for tr in trs:
        info = json.loads((tr / "train_info.json").read_text())
        if info["kind"] == "base" and base_eval:
            with run.step(f"base_eval_{tr.name}") as s:
                if s.todo:
                    be = qc_base_eval(cfg, tr, run_dir)
                    s.info.update({k: be[k] for k in ("psnr_mean", "ssim_mean", "depth_median_abs_m",
                                                      "depth_frac_within_5cm")})
        with run.step(f"qc_{tr.name}") as s:
            if s.todo:
                q = qc_splat(cfg, tr, run_dir)
                cat = CATEGORIES.get(q["status"], "roughly_aligned")
                dst = run_dir / "deliver" / cat / q["name"]
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(tr / "splat.ply", dst / "splat.ply")
                for f in ("qc.json", "contact.jpg"):
                    shutil.copy2(run_dir / q["name"] / f, dst / f)
                summary[q["name"]] = {k: q[k] for k in ("status", "psnr_mean", "ssim_mean", "depth_median_abs_m",
                                                         "depth_frac_within_5cm", "render_depth_scale")}
                summary[q["name"]]["category"] = cat
                summary[q["name"]]["alignment"] = q["alignment"]
                run.write_json("qc_summary.json", summary)
                s.info.update({"name": q["name"], "category": cat, "psnr": q["psnr_mean"],
                               "depth_scale": q["render_depth_scale"]})
    with run.step("readme") as s:
        if s.todo:
            write_delivery_readme(cfg, run_dir / "deliver", summary)
    return run_dir


def write_delivery_readme(cfg: Config, deliver: Path, summary: dict) -> Path:
    lines = ["| name | folder | PSNR | depth scale | depth med (cm) | alignment |", "|---|---|---|---|---|---|"]
    for n, q in sorted(summary.items()):
        a = q.get("alignment", {})
        al = ""
        if "residual_cm_median" in a:
            al = f"Sim3 {a['residual_cm_median']:.1f} cm / {a.get('rot_err_deg_median', float('nan')):.2f} deg"
        elif "anchor_err_cm_median" in a:
            al = f"anchors {a['anchor_err_cm_median']:.1f} cm, {a['anchor_frac_within_5cm']:.0%} < 5 cm"
        elif a.get("defines_frame"):
            al = "defines frame"
        lines.append(f"| {n} | {q['category']} | {q['psnr_mean']:.2f} | {q['render_depth_scale']:.3f} | "
                     f"{q['depth_median_abs_m'] * 100:.1f} | {al} |")
    pc = cfg.place
    txt = README_QC.format(tol=cfg.clips.gate_tol, amed=pc.accept_median_m * 100, afrac=pc.accept_frac,
                           awithin=pc.accept_within_m * 100, amin=pc.accept_min_anchored, table="\n".join(lines))
    deliver.mkdir(parents=True, exist_ok=True)
    for c in CATEGORIES.values():
        (deliver / c).mkdir(exist_ok=True)
    (deliver / "README.md").write_text(txt)
    return deliver / "README.md"


def run_qc_place(cfg: Config, place_run: Path, run_dir: Path) -> Path:
    """Visual check for a place run (render base splat from the placed cameras)."""
    from .clips import BaseContext
    run = Run(run_dir, "qc")
    base = BaseContext(cfg, need_dp=True)
    rep = json.loads((place_run / "place_report.json").read_text())
    inputs = json.loads((place_run / "inputs.json").read_text())
    clips_in = json.loads((Path(inputs["db_run"]) / "inputs.json").read_text())["clips"]
    for c, st in rep["clips"].items():
        if st["status"] == "failed" or not (place_run / "clips" / c / "sparse").exists():
            continue
        with run.step(f"render_{c}") as s:
            if s.todo:
                render_comparison(cfg, base, place_run / "clips" / c / "sparse", Recording(Path(clips_in[c]), cfg.depth.units),
                                  run_dir / f"{c}_vs_base.jpg")
    return run_dir
