"""GPU claim, training/export wrapper (fake ns-train), QC evaluation logic (fake renderer), CLI."""
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from labsplat.config import load_config
from labsplat.gpu import try_claim
from labsplat.metrics import depth_errors, psnr, ssim
from labsplat.recording import Recording
from labsplat.splat_frame import DataparserTransform, FLIP_YZ, splat_c2w
from labsplat.stages.qc import evaluate_frames, make_contact_sheet, write_delivery_readme
from tests import synth
from tests.conftest import random_rotation

ROOT = Path(__file__).resolve().parents[1]


def test_gpu_claim_one_training_per_gpu(tmp_path):
    free = lambda: {0: 12000, 1: 30000, 2: 4000}  # noqa: E731
    ram = lambda: 64.0  # noqa: E731
    a, why = try_claim(tmp_path, 9.0, 20.0, free_fn=free, ram_fn=ram)
    assert a is not None and a.gpu == 1            # most free memory first
    b, _ = try_claim(tmp_path, 9.0, 20.0, free_fn=free, ram_fn=ram)
    assert b is not None and b.gpu == 0            # gpu1 is locked
    c, why = try_claim(tmp_path, 9.0, 20.0, free_fn=free, ram_fn=ram)
    assert c is None and "claimed" in why           # gpu2 has < 9 GB
    a.release()
    d, _ = try_claim(tmp_path, 9.0, 20.0, free_fn=free, ram_fn=ram)
    assert d.gpu == 1
    e, why = try_claim(tmp_path, 9.0, 20.0, free_fn=free, ram_fn=lambda: 10.0)
    assert e is None and "RAM" in why
    b.release()
    d.release()


def test_metrics():
    rng = np.random.default_rng(0)
    a = rng.uniform(size=(64, 64, 3))
    assert psnr(a, a) == float("inf")
    assert abs(ssim(a, a) - 1.0) < 1e-9
    b = np.clip(a + 0.1, 0, 1)
    assert 15 < psnr(a, b) < 25 and ssim(a, b) < 1.0
    d = np.full((10, 10), 2.0)
    e = depth_errors(d + 0.03, d, np.ones_like(d))
    assert e["n"] == 100 and abs(e["median_abs_m"] - 0.03) < 1e-9 and e["frac_within"] == 1.0


class PerfectRenderer:
    """Renders the recording's own photo and true depth (in splat units) for known cameras."""

    def __init__(self, rec, truth, s):
        self.rec, self.truth, self.s = rec, truth, s

    def render(self, viewmat, K, w, h):
        key = np.round(viewmat, 6).tobytes()
        idx, depth = self.truth[key]
        return self.rec.load_color(idx).astype(np.float32) / 255.0, depth * self.s, np.ones((h, w), np.float32)


def test_evaluate_frames_logic(tmp_path, rng):
    pts = synth.room_points(rng, 3000)
    poses = synth.walk_poses(6)
    depths = []
    for R, t in poses:
        idx, xy, z = synth.visible(pts, R, t, rng)
        depths.append(synth.depth_image(xy, z))
    synth.write_recording(tmp_path / "rec", depths, depth_offset=3)
    rec = Recording(tmp_path / "rec")
    dp = DataparserTransform(np.hstack([random_rotation(rng), rng.normal(size=(3, 1))]), 0.3)
    frames, truth = [], {}
    for i, (R, t) in enumerate(poses):
        c2w = splat_c2w(R, t, dp)
        vm = np.linalg.inv(c2w @ FLIP_YZ)
        truth[np.round(vm, 6).tobytes()] = (i, rec.load_depth_m(i, 3))
        frames.append((f"images/{i:06d}.jpg", c2w))
    cfg = load_config(None, [])
    summ, per, rows, labels = evaluate_frames(PerfectRenderer(rec, truth, dp.scale), frames, rec, 3, dp.scale, cfg, 4)
    assert summ["n_frames"] == 6 and summ["psnr_mean"] == float("inf")
    assert summ["depth_median_abs_m"] < 1e-6 and summ["depth_frac_within_5cm"] == 1.0
    assert abs(summ["render_depth_scale"] - 1.0) < 1e-6
    out = make_contact_sheet(rows, tmp_path / "sheet.jpg", 320, labels, header="test")
    assert out.exists() and out.stat().st_size > 1000


def test_delivery_readme(tmp_path):
    cfg = load_config(None, [])
    summary = {"base_x": {"category": "aligned", "psnr_mean": 28.1, "render_depth_scale": 1.002,
                          "depth_median_abs_m": 0.02, "alignment": {"defines_frame": True}},
               "clipA": {"category": "roughly_aligned", "psnr_mean": 25.0, "render_depth_scale": 0.99,
                         "depth_median_abs_m": 0.04, "alignment": {"anchor_err_cm_median": 7.2,
                                                                   "anchor_frac_within_5cm": 0.3}}}
    p = write_delivery_readme(cfg, tmp_path / "deliver", summary)
    txt = p.read_text()
    assert "roughly_aligned" in txt and "anchors 7.2 cm" in txt
    for c in ("aligned", "roughly_aligned", "standalone_not_aligned"):
        assert (tmp_path / "deliver" / c).is_dir()


FAKE_NS_TRAIN = r'''#!/usr/bin/env python3
import json, os, sys
a = sys.argv
out = a[a.index("--output-dir") + 1]
d = os.path.join(out, "splat", "splatfacto", "run")
os.makedirs(d, exist_ok=True)
open(os.path.join(d, "config.yml"), "w").write("fake")
ident = "--orientation-method" in a and a[a.index("--orientation-method") + 1] == "none"
T = [[1,0,0,0],[0,1,0,0],[0,0,1,0]] if ident else [[0,1,0,0.1],[1,0,0,0],[0,0,-1,0.2]]
json.dump({"transform": T, "scale": 1.0 if ident else 0.25}, open(os.path.join(d, "dataparser_transforms.json"), "w"))
open(os.environ["FAKE_NS_LOG"], "a").write(" ".join(a[1:]) + "\n")
'''
FAKE_NS_EXPORT = r'''#!/usr/bin/env python3
import os, sys
a = sys.argv
out = a[a.index("--output-dir") + 1]
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "splat.ply"), "w").write("ply")
'''
FAKE_SMI = "#!/bin/sh\necho '0, 24000'\n"


def _exe(p: Path, txt: str):
    p.write_text(txt)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def test_train_and_cli_detached(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _exe(bindir / "ns-train", FAKE_NS_TRAIN.replace("/usr/bin/env python3", sys.executable))
    _exe(bindir / "ns-export", FAKE_NS_EXPORT.replace("/usr/bin/env python3", sys.executable))
    _exe(bindir / "nvidia-smi", FAKE_SMI)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "FAKE_NS_LOG": str(tmp_path / "ns.log"),
           "PYTHONPATH": str(ROOT)}
    # a minimal clip dataset
    ds = tmp_path / "ns_data"
    ds.mkdir()
    (ds / "transforms.json").write_text("{}")
    (ds / "labsplat_meta.json").write_text(json.dumps({"kind": "splat_frame", "clip": "clipX", "status": "aligned",
                                                       "recording": "/nowhere", "depth_offset": 0}))
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text(f"workspace: {tmp_path / 'ws'}\ntrain:\n  min_ram_gb: 0.0\n  poll_s: 1.0\n")
    # detached launch: returns immediately, child finishes in the background
    r = subprocess.run([sys.executable, "-m", "labsplat.cli", "-c", str(cfgp), "train", "clip", str(ds)],
                       env=env, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert "detached pid" in r.stdout
    runs = list((tmp_path / "ws" / "runs").glob("train_clip_clipX_*"))
    assert len(runs) == 1
    t0 = time.time()
    while not (runs[0] / ".done" / "exported").exists():
        assert time.time() - t0 < 60, (runs[0] / "detached.log").read_text()
        time.sleep(0.2)
    log = (tmp_path / "ns.log").read_text()
    for flag in ["--orientation-method none", "--center-method none", "--auto-scale-poses False",
                 "--load-3D-points True", "--pipeline.datamanager.cache-images-type uint8", "--vis tensorboard",
                 "--max-num-iterations 30000", "nerfstudio-data"]:
        assert flag in log, flag
    status = (runs[0] / "STATUS").read_text()
    assert "claimed gpu=0" in status and "export done" in status
    st = subprocess.run([sys.executable, "-m", "labsplat.cli", "-c", str(cfgp), "status", str(runs[0])],
                        env=env, capture_output=True, text=True, cwd=ROOT)
    assert "exported" in st.stdout

    # a base-kind dataset must not get the identity flags and keeps its dataparser
    (ds / "labsplat_meta.json").write_text(json.dumps({"kind": "base", "recording": "/nowhere", "depth_offset": 0}))
    r = subprocess.run([sys.executable, "-m", "labsplat.cli", "-c", str(cfgp), "train", "base", str(ds),
                        "--foreground"], env=env, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    last = (tmp_path / "ns.log").read_text().splitlines()[-1]
    assert "--orientation-method" not in last and "--load-3D-points True" in last
    base_runs = list((tmp_path / "ws" / "runs").glob("train_base_*"))
    dp = DataparserTransform.load(base_runs[0] / "dataparser_transforms.json")
    assert dp.scale == 0.25


def test_clip_training_rejects_non_identity_dataparser(tmp_path):
    """If someone trains a clip dataset with base flags, export must fail loudly."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _exe(bindir / "ns-train", FAKE_NS_TRAIN.replace("/usr/bin/env python3", sys.executable))
    _exe(bindir / "ns-export", FAKE_NS_EXPORT.replace("/usr/bin/env python3", sys.executable))
    _exe(bindir / "nvidia-smi", FAKE_SMI)
    os.environ["FAKE_NS_LOG"] = str(tmp_path / "ns.log")
    ds = tmp_path / "ns_data"
    ds.mkdir()
    (ds / "labsplat_meta.json").write_text(json.dumps({"kind": "splat_frame", "clip": "c", "recording": "/x"}))
    cfg = load_config(None, [f"workspace={tmp_path / 'ws'}", "train.min_ram_gb=0.0",
                             f"train.ns_train={bindir / 'ns-train'}", f"train.ns_export={bindir / 'ns-export'}",
                             "train.extra_args=[]"])
    from labsplat.stages import train as tr
    old = tr.CLIP_DATAPARSER
    tr.CLIP_DATAPARSER = tr.BASE_DATAPARSER
    old_path = os.environ["PATH"]
    os.environ["PATH"] = f"{bindir}:{old_path}"
    try:
        with pytest.raises(RuntimeError, match="not identity"):
            tr.run_train(cfg, ds, tmp_path / "ws" / "runs" / "train_clip_c_x")
    finally:
        tr.CLIP_DATAPARSER = old
        os.environ["PATH"] = old_path
