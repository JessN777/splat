"""Training + export: `ns-train splatfacto` then `ns-export gaussian-splat`.

Run dir layout::

    runs/train_<base|clip>_<name>_<stamp>/
      train_info.json            dataset, kind, status, flags
      ns/splat/splatfacto/run/   nerfstudio output (config.yml, nerfstudio_models/, dataparser_transforms.json)
      dataparser_transforms.json copy -> defines the SPLAT FRAME (base) / must be identity (clips)
      splat.ply                  exported Gaussians
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from ..config import Config, dump_config
from ..gpu import claim_gpu
from ..runtime import Run, run_cmd
from ..splat_frame import DataparserTransform

BASE_DATAPARSER = ["nerfstudio-data", "--load-3D-points", "True"]
CLIP_DATAPARSER = ["nerfstudio-data", "--orientation-method", "none", "--center-method", "none",
                   "--auto-scale-poses", "False", "--load-3D-points", "True"]


def dataset_kind(dataset: Path) -> dict:
    p = Path(dataset) / "labsplat_meta.json"
    if not p.exists():
        raise FileNotFoundError(f"{dataset} has no labsplat_meta.json -- not a labsplat dataset")
    return json.loads(p.read_text())


def train_command(cfg: Config, dataset: Path, out: Path, kind: str) -> list[str]:
    t = cfg.train
    cmd = [t.ns_train, "splatfacto", "--data", str(dataset), "--output-dir", str(out),
           "--experiment-name", "splat", "--timestamp", "run",
           "--max-num-iterations", str(t.iterations), "--vis", t.vis,
           "--pipeline.datamanager.cache-images-type", t.cache_images_type,
           "--viewer.quit-on-train-completion", "True", *t.extra_args]
    cmd += BASE_DATAPARSER if kind == "base" else CLIP_DATAPARSER
    return cmd


def run_train(cfg: Config, dataset: Path, run_dir: Path, gpu: int | None = None) -> Path:
    run = Run(run_dir, "train")
    dataset = Path(dataset).resolve()
    meta = dataset_kind(dataset)
    kind = "base" if meta["kind"] == "base" else "clip"
    ns_out = run_dir / "ns"
    if not (run_dir / "train_info.json").exists():
        dump_config(cfg, run_dir / "config.yaml")
        run.write_json("train_info.json", {"dataset": str(dataset), "kind": kind, "meta_kind": meta["kind"],
                                           "clip": meta.get("clip"), "status": meta.get("status", "aligned"),
                                           "recording": meta.get("recording"), "depth_offset": meta.get("depth_offset", 0),
                                           "cmd": train_command(cfg, dataset, ns_out, kind)})
    cfg_yml = ns_out / "splat" / "splatfacto" / "run" / "config.yml"
    with run.step("train") as s:
        if s.todo:
            lg = lambda ev, **kv: run.log("gpu", ev, **kv)  # noqa: E731
            with claim_gpu(cfg.locks_dir, cfg.train.min_gpu_free_gb, cfg.train.min_ram_gb, cfg.train.poll_s,
                           only=gpu, log=lg) as claim:
                run_cmd(train_command(cfg, dataset, ns_out, kind), run=run, step="train",
                        env={"CUDA_VISIBLE_DEVICES": str(claim.gpu)})
                s.info["gpu"] = claim.gpu
            if not cfg_yml.exists():
                raise FileNotFoundError(f"training finished but {cfg_yml} is missing")
    with run.step("export") as s:
        if s.todo:
            run_cmd([cfg.train.ns_export, "gaussian-splat", "--load-config", str(cfg_yml),
                     "--output-dir", str(run_dir / "export")], run=run, step="export")
            shutil.copy2(run_dir / "export" / "splat.ply", run_dir / "splat.ply")
            shutil.copy2(cfg_yml.parent / "dataparser_transforms.json", run_dir / "dataparser_transforms.json")
            dp = DataparserTransform.load(run_dir / "dataparser_transforms.json")
            s.info["dp_scale"] = dp.scale
            if kind == "clip":
                dev = float(np.abs(dp.transform - np.eye(4)[:3]).max())
                s.info["dp_identity_dev"] = dev
                if dev > 1e-6 or abs(dp.scale - 1.0) > 1e-6:
                    raise RuntimeError(f"clip dataparser is not identity (dev {dev}, scale {dp.scale}); "
                                       "the splat would not line up with the base -- check dataparser flags")
    with run.step("exported"):
        pass
    return run_dir
