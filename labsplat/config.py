"""Typed configuration schema loaded from YAML.

Every section is a dataclass with defaults that match the values we validated on
the lab data. A YAML file only needs to override what differs. Unknown keys are an
error (a typo should never silently fall back to a default).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class ColmapCfg:
    bin: str = "colmap"                 # COLMAP 3.8: features, matching, triangulation, mapper
    global_bin: str = "colmap"          # COLMAP >= 4.2: `global_mapper` (GLOMAP)
    vocab_tree: str = "vocab_tree_32K.bin"
    use_gpu: str = "auto"               # auto | true | false
    num_threads: int = -1
    extra_env: dict = field(default_factory=dict)


@dataclass
class SfmCfg:
    max_num_features: int = 8192
    camera_model: str = "PINHOLE"
    seq_overlap: int = 25
    quadratic_overlap: bool = True
    loop_detection: bool = True


@dataclass
class CleanCfg:
    window: int = 15                    # +- neighbours (by image name)
    max_dev_m: float = 0.5              # metres from neighbour median centre
    min_track: int = 2                  # drop 3D points with fewer views


@dataclass
class DepthCfg:
    min_m: float = 0.15
    max_m: float = 10.0
    max_offset: int = 6                 # test depth frame i+k for k in 0..max_offset
    units: str = "auto"                 # auto (intrinsics.json depth_units), a word ("mm") or metres per unit ("0.001")
    offset_margin: float = 0.10         # keep offset 0 unless another offset's rel. MAD is >10 % lower
    max_obs_per_image: int = 0          # 0 = use every observation
    offset_search_every: int = 5        # offset search uses every n-th image (final scale uses all)


@dataclass
class ClipsCfg:
    kf_every: int = 12
    seq_overlap: int = 20
    quadratic_overlap: bool = True
    vocab_num_images: int = 40
    sim3_rounds: int = 5
    sim3_drop_k: float = 3.0            # drop kf with residual > max(k*median, floor)
    sim3_drop_floor_m: float = 0.05
    gate_tol: float = 0.03              # depth scale must read 1.00 +- tol
    triangulator_pose_tol_m: float = 1e-6
    intrinsics_tol_rel: float = 0.005   # clip intrinsics must match base within 0.5 %


@dataclass
class SeedCfg:
    every: int = 3
    stride: int = 8
    voxel_m: float = 0.01


@dataclass
class PlaceCfg:
    min_pair_inliers: int = 20          # two_view_geometries rows
    depth_min_m: float = 0.15
    depth_max_m: float = 6.0
    pnp_px: float = 3.0
    pnp_iters: int = 500
    pnp_min_inliers: int = 15
    same_clip_max_gap: int = 6
    cross_clip_min_inliers: int = 30
    offset_margin: float = 0.10         # keep offset 0 unless another gets >10 % more PnP inliers
    sigma_rot_deg: float = 1.0
    sigma_trans_m: float = 0.02
    cauchy_scale: float = 1.0
    max_nfev: int = 200
    accept_median_m: float = 0.05
    accept_within_m: float = 0.05
    accept_frac: float = 0.5
    accept_min_anchored: int = 5
    seed: SeedCfg = field(default_factory=SeedCfg)


@dataclass
class TrainCfg:
    ns_train: str = "ns-train"
    ns_export: str = "ns-export"
    iterations: int = 30000
    cache_images_type: str = "uint8"
    vis: str = "tensorboard"
    min_gpu_free_gb: float = 9.0
    min_ram_gb: float = 20.0
    poll_s: float = 60.0
    extra_args: list = field(default_factory=list)


@dataclass
class QcCfg:
    contact_frames: int = 8
    contact_width: int = 640
    psnr_every: int = 1                 # evaluate every n-th frame for clip PSNR
    side_job_oom_score: int = 1000


@dataclass
class UploadCfg:
    rclone: str = "rclone"
    remote: str = "gdrive:labsplat_delivery"


@dataclass
class Config:
    workspace: str = "./labsplat_ws"
    base_recording: str = ""            # folder or .zip of the base walkthrough
    base_run: str = "latest"            # runs/base_* to use downstream
    base_train_run: str = "latest"      # runs/train_base_* with dataparser_transforms.json + splat.ply
    colmap: ColmapCfg = field(default_factory=ColmapCfg)
    sfm: SfmCfg = field(default_factory=SfmCfg)
    clean: CleanCfg = field(default_factory=CleanCfg)
    depth: DepthCfg = field(default_factory=DepthCfg)
    clips: ClipsCfg = field(default_factory=ClipsCfg)
    place: PlaceCfg = field(default_factory=PlaceCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    qc: QcCfg = field(default_factory=QcCfg)
    upload: UploadCfg = field(default_factory=UploadCfg)

    # ---- derived paths -------------------------------------------------
    @property
    def ws(self) -> Path:
        return Path(self.workspace).expanduser().resolve()

    @property
    def runs_dir(self) -> Path:
        return self.ws / "runs"

    @property
    def recordings_dir(self) -> Path:
        return self.ws / "recordings"

    @property
    def registry_dir(self) -> Path:
        return self.ws / "registry"

    @property
    def locks_dir(self) -> Path:
        return self.ws / "locks"


class ConfigError(ValueError):
    pass


def _build(cls, data: dict, where: str):
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(fields)}")
    kwargs: dict[str, Any] = {}
    for name, val in data.items():
        f = fields[name]
        default = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default  # type: ignore
        if dataclasses.is_dataclass(default):
            kwargs[name] = _build(type(default), val, f"{where}.{name}")
        else:
            kwargs[name] = _coerce(default, val, f"{where}.{name}")
    return cls(**kwargs)


def _coerce(default, val, where):
    if isinstance(default, bool):
        if not isinstance(val, bool):
            raise ConfigError(f"{where}: expected bool, got {val!r}")
        return val
    if isinstance(default, int) and not isinstance(default, bool):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ConfigError(f"{where}: expected int, got {val!r}")
        return val
    if isinstance(default, float):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ConfigError(f"{where}: expected number, got {val!r}")
        return float(val)
    if isinstance(default, str):
        return str(val)
    if isinstance(default, list):
        if not isinstance(val, list):
            raise ConfigError(f"{where}: expected list, got {val!r}")
        return [str(v) for v in val]
    if isinstance(default, dict):
        if not isinstance(val, dict):
            raise ConfigError(f"{where}: expected mapping, got {val!r}")
        return {str(k): str(v) for k, v in val.items()}
    return val


def load_config(path: Optional[str | Path] = None, overrides: Optional[list[str]] = None) -> Config:
    """Load YAML (optional) and apply `a.b.c=value` overrides (YAML-parsed values)."""
    data: dict = {}
    if path is not None:
        with open(path, "r") as fh:
            data = yaml.safe_load(fh) or {}
    for ov in overrides or []:
        if "=" not in ov:
            raise ConfigError(f"override {ov!r} must be key=value")
        key, raw = ov.split("=", 1)
        cur = data
        parts = key.strip().split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(raw)
    cfg = _build(Config, data, "config")
    if path is not None and not Path(cfg.workspace).is_absolute():
        cfg.workspace = str((Path(path).resolve().parent / cfg.workspace).resolve())
    return cfg


def config_to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)


def dump_config(cfg: Config, path: Path) -> None:
    with open(path, "w") as fh:
        yaml.safe_dump(config_to_dict(cfg), fh, sort_keys=False)
