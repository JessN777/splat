# labsplat

`labsplat` turns Orbbec Gemini 335L RGB-D walkthroughs of the lab into Gaussian splats. Every splat shares **one coordinate frame**. The
base walkthrough defines that frame. Clips are placed into it with SfM (stage 3) or, if the camera
only pans in place, with depth + PnP (stage 4). Each clip splat then lines up with the base `splat.ply` with no manual moves.

```
labsplat base   <walkthrough.zip>              # stage 1+2: metric COLMAP map + nerfstudio dataset
labsplat train  base                           # splatfacto 30k + export -> defines the SPLAT FRAME
labsplat qc     train_base_<stamp>             # base eval (held-out PSNR/SSIM/depth)
labsplat clips  <clip1.zip> <clip2.zip> ...    # stage 3: clips with real camera motion
labsplat place  --db-run clips_<stamp> <clip>  # stage 4: low-parallax clips (depth + PnP)
labsplat train  clip <clip> [<clip> ...]       # one detached training per clip, one per GPU
labsplat qc     train_base_* train_clip_*      # stage 5: QC + delivery folder
labsplat upload qc_<stamp>                     # rclone to Drive + rclone check
labsplat status [run]                          # tail a run's STATUS log
```

Every stage detaches with `setsid nohup` (an SSH drop does not kill it) and prints its run dir.
Add `--foreground` to run inline. Re-run any stage with `--resume <run_dir>` to continue: steps that
already have a `.done/<step>` marker are skipped. Each event is one line in `<run_dir>/STATUS`. Inputs, the base
run and earlier runs are never modified. Every invocation writes a new `runs/<kind>_<stamp>/`.

## Setup

Tested combination: Python 3.10, PyTorch 2.1.2 + CUDA 11.8, nerfstudio 1.1.5, gsplat 1.4.0,
COLMAP 3.8 + COLMAP ≥ 4.2 (for `global_mapper` = GLOMAP).

```bash
conda create -n labsplat python=3.10 -y && conda activate labsplat
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install nerfstudio==1.1.5 gsplat==1.4.0 plyfile open3d
pip install -e ".[test]"              # this repo (numpy, scipy, opencv, pyyaml)

# COLMAP 3.8 on PATH as `colmap` (CPU build is fine; CUDA build is detected and used for SIFT)
# COLMAP >= 4.2 somewhere else, e.g. /opt/colmap-4.2/bin/colmap  -> colmap.global_bin
# vocab tree (32K words): https://demuc.de/colmap/  -> colmap.vocab_tree
rclone config                         # create a Drive remote, e.g. "gdrive"
cp config.example.yaml config.yaml    # edit paths
pytest -q                             # 62 tests, no GPU/COLMAP needed
```

Run every command with `-c config.yaml` or put it next to your shell's working dir and pass it once:
`alias labsplat='labsplat -c /data/labsplat/config.yaml'`.

Inputs: `walkthrough_YYYYMMDD_HHMMSS/` folders or the `.zip` files from Drive. A Drive zip can hold many
recordings (one day's worth). Each zip is extracted once, whole, into `<workspace>/recordings/<zip name>/`, and
nothing is ever written inside an input folder. `preview.mp4` is ignored.

* `labsplat clips Nov21.zip` takes every recording in the zip (the base walkthrough is skipped if it is in there).
* `labsplat clips Nov21.zip::walkthrough_20261121_121958` (or just `Nov21.zip::121958`) takes one.
* `labsplat base` needs exactly one recording, so a multi-recording zip must use `zip::name`.
* After extraction, a bare recording name such as `walkthrough_20261121_121958` also resolves.

`depth_units` in `intrinsics.json` is read from its leading word, so `"millimeters, uint16, 0 = no reading"` means
0.001 m per unit. `depth.units` in the config overrides it with a word (`mm`) or a number (`0.001`).

The colour/depth frame offset stays at 0 unless another offset is clearly better: more than 10% lower relative MAD
(stages 1 and 3) or more than 10% more PnP inliers (stage 4). On real clips all offsets can score within about 1% of
each other, and picking the minimum would then choose a wrong offset from noise (`depth.offset_margin`,
`place.offset_margin`).

## What each stage does

**Stage 1 – base map (`labsplat base`).** SIFT (8192 features, single PINHOLE camera fixed to
`intrinsics.json`). Sequential matcher (overlap 25, quadratic, vocab-tree loop detection). Then
`colmap global_mapper` with focal length, principal point and extra params fixed. The option names are discovered from `-h`, so 3.8 and
4.x both work. The largest model is kept. Then the outlier clean, the metric scale and the frame offset are computed:

* The clean threshold is metric (0.5 m), but the clean runs before the scale is known. So a rough scale is
  measured first, the clean uses `0.5 m / rough_scale`, and the final scale is measured on the cleaned model.
* Scale = median(sensor depth / COLMAP depth) over all registered keypoints with sensor depth in 0.15–10 m.
  The spread is reported as the relative MAD.
* Colour/depth frame offset: offsets 0..6 are tried (depth frame i+k paired with colour frame i). The one with the lowest relative MAD
  wins and is stored in `base_stats.json`.

Output: `sparse/metric/` is the base model in metres.

**Stage 2 – base splat.** `ns_data/transforms.json` is written exactly like `ns-process-data` (OpenCV camera, zero
distortion, `applied_transform`, `sparse_pc.ply` seed). `labsplat train base` runs splatfacto for 30k iterations
with default settings, `cache-images-type uint8` and `--vis tensorboard`. The base also gets `--load-3D-points True`:
without that flag nerfstudio-data ignores the seed PLY. Then `ns-export gaussian-splat`. The run keeps
`dataparser_transforms.json`, which defines the **SPLAT FRAME**:

    x_splat = s * (R @ x_metric + t)      # R, t = transform[:, :3], transform[:, 3]; s = scale

**Stage 3 – clips (`labsplat clips`).** The run builds one image folder: `cl_<clip>_NNNNNN.jpg` plus every 12th registered
base frame as `kf_NNNNNN.jpg`. All clips in the run share one database. Matching is the sequential matcher (20, quadratic) followed by
the vocab tree matcher (40). **GLOMAP is not used**, because it cannot hold the base fixed and short clips drifted
in scale (0.2–83×). Instead:

1. The kf_ images are written at their metric base poses, using the database's ids.
2. `point_triangulator` runs, and the stage checks the fixed poses did not move.
3. `mapper --Mapper.fix_existing_images 1` runs with intrinsics refinement off.
4. The mapper renormalises its output, so a Umeyama Sim3 is fitted from the kf_ centres back to the base: 5 robust rounds, dropping kf with residual > max(3×median, 5 cm).
5. The model is split per clip, cleaned, and passed through the **gate**: the depth check must read **1.00 ± 0.03**.
6. Each passing clip gets a `transforms.json` written directly in the splat frame
   (`c2w = [R R_cam^T | s(R C + t)]`, columns 1–2 flipped) and seed points transformed the same way.

Clips that fail the gate, or barely register, are listed for stage 4.

**Stage 4 – low-parallax clips (`labsplat place`).** This stage reuses the clips run's database. Known poses are the base keyframes
plus clips already registered as `aligned`. For every verified pair with at least 20 inliers that touches a target clip:

1. The source keypoints are lifted with sensor depth (0.15–6 m).
2. `solvePnPRansac` (EPnP, 3 px, 500 iterations) and then `solvePnPRefineLM` run, requiring at least 15 inliers.
3. The result is used two ways:
   * clip→known pairs become absolute anchors;
   * clip→clip pairs become relative edges (same clip within 6 frames, or cross-clip with at least 30 inliers).

The per-clip depth offset is the one that maximises PnP inliers; force it with `--offset clip=k` if needed.

Clips linked by cross-clip edges are solved jointly. Each frame starts from its anchor closest to the median of its anchors, and the start is
propagated over the edges. Then the pose graph is solved with `least_squares` (Cauchy loss, **jac_sparsity**).

A clip is accepted when the median anchor error is under 5 cm, at least 50% of anchors are within 5 cm, and at least 5 frames are anchored.
Clips that fall short go to `roughly_aligned`. Clips with no anchors become `standalone_not_aligned`: metric, with the first frame at the origin.

Seed points come from depth back-projection: every 3rd frame, 8 px stride, 1 cm voxels. `--validate-against <stage-3 clip>` also places a clip
that SfM already placed and reports the agreement in `validation.json`. On the lab data we saw 1.4 cm and 0.3°.

The visual check renders the base splat from the placed cameras next to the photos. It is saved in `render_check/`, or produced later with `labsplat qc place <run>`.

**Train.** A GPU is claimed with an exclusive `flock` on `locks/gpuN.lock`, and only if it has more than 9 GB free and the machine has more than 20 GB RAM
available. That gives one training per GPU, and the lock disappears if the process dies. Clip datasets train with
`nerfstudio-data --orientation-method none --center-method none --auto-scale-poses False --load-3D-points True`.
After export, the stage asserts that the clip's dataparser transform is the identity. If it is not, the splat could not line up, so the run fails loudly.

**Stage 5 – QC + upload.** `labsplat qc` renders every splat with gsplat `rasterization(packed=False, render_mode="RGB+ED")`
and writes `qc.json` + `contact.jpg` (photo | render | sensor depth | rendered depth). It then builds
`deliver/{aligned,roughly_aligned,standalone_not_aligned}/<name>/` with a README table. QC runs as a side job
(`oom_score_adj 1000`, `choom` for children). `labsplat upload` runs `rclone copy` and then `rclone check`.

## QC numbers

| number | where | meaning | good |
|---|---|---|---|
| `scale.scale` | base_stats.json | metres per GLOMAP unit (median sensor/COLMAP depth) | – |
| `scale.rel_mad` | base_stats.json | spread of that ratio. A high value means a bad depth offset or bad poses | < 0.03 |
| `scale.offset` | base_stats.json | depth frame paired with colour frame i is i+offset | usually 0 |
| `post_check.scale` | base_stats.json | the depth check re-run on the scaled model | 1.000 |
| `clean.dropped_images` | base_stats.json | images more than 0.5 m from their ±15-neighbour median centre | few |
| `psnr_mean`, `ssim_mean` | base_eval.json | render vs photo on nerfstudio's held-out frames (every ~10th) | PSNR > 25 |
| `depth_median_abs_m` | base_eval / qc.json | median \|rendered depth / s − sensor depth\| where alpha > 0.5 | < 0.05 m |
| `depth_frac_within_5cm` | base_eval / qc.json | share of those pixels within 5 cm | > 0.6 |
| `render_depth_scale` | qc.json | median(sensor / rendered depth). Is the splat metric? | 1.00 ± 0.03 |
| `residual_cm_median/max` | clips sim3.json | kf centre residual after the Sim3 (inliers) | < 5 cm |
| `rot_err_deg_median/max` | clips sim3.json | kf rotation error after the Sim3 | < 1° |
| `depth_check.scale` | clips_report.json | **gate**: sensor/COLMAP depth on the placed clip | 1.00 ± 0.03 |
| `anchor_err_median_m`, `anchor_frac_within` | place_report.json | placed centre vs each anchor's implied centre | < 5 cm, ≥ 50 % |
| `n_anchored_frames` | place_report.json | clip frames with at least one anchor | ≥ 5 |
| `centre_cm_median`, `rot_deg_median` | place validation.json | depth placement vs SfM placement of the same clip | ~1–2 cm, < 0.5° |

`psnr_mean` in `qc.json` covers all of the splat's own (training) frames, so it is optimistic. Use the base eval number for
generalisation.

## Operational notes

* Waiting on a process: `labsplat wait colmap mapper` or `scripts/wait_for_argv.sh colmap mapper` match the
  **exact argv** (`/proc/<pid>/cmdline`, or `ps -o args=` + awk on `$2`). Never use `pgrep -f "<text>"`: it also matches
  the launching shell's own command line, and that hung waiters for hours.
* Matching is the slow stage on CPU, at about 1.6–2.7 s per image. A CUDA COLMAP build is detected from `colmap -h` and used
  automatically (`colmap.use_gpu: auto`).
* Several clips can share one `labsplat clips` run (one database). Later `place` runs read that database read-only.
* `registry/<clip>__<run>.json` records each placement (status, model, dataset). The newest entry wins. `labsplat train clip <name>`
  looks the dataset up there.
* A clip dataset dir must never contain `colmap/sparse/0`. If it did, nerfstudio would apply a legacy `applied_transform` silently.
  The writer refuses.

## Layout

```
labsplat/
  cli.py          labsplat base|clips|place|train|qc|upload|status|wait
  config.py       typed YAML schema (unknown keys are errors)
  runtime.py      run dirs, STATUS, markers, setsid/nohup detach, choom, exact-argv waits
  gpu.py          flock GPU claim + RAM gate
  recording.py    walkthrough folders / zips, depth with frame offset
  colmap_io.py    COLMAP text+binary models, database.db
  colmap_run.py   COLMAP wrappers, CUDA detection, option discovery
  geometry.py     quaternions, Umeyama Sim3, robust refit
  clean.py        trajectory outlier clean
  depth_scale.py  metric scale, rel. MAD, offset search
  splat_frame.py  SPLAT FRAME maths, transforms.json, train/eval split
  depth_place.py  stage 4 core: PnP measurements, init, sparse pose graph, seeds
  plyio.py        seed PLY + nerfstudio splat PLY (no plyfile needed)
  render.py       gsplat renderer (lazy torch import)
  metrics.py      PSNR, SSIM, depth errors
  stages/         base, clips, place, train, qc, upload
scripts/wait_for_argv.sh
tests/            62 tests incl. fake colmap / ns-train, synthetic RGB-D scenes
```

## Tests

`pytest -q` runs without a GPU, COLMAP or nerfstudio:

* **Sim3 recovery**: Umeyama on synthetic correspondences recovers s, R and t to about 1e-15. The robust refit drops gross outliers.
* **Pose convention**: the direct splat-frame writer equals nerfstudio's `T @ inv(applied_transform) @ M` (translation × s)
  to ≤ 1e-12 over 500 random poses and dataparser transforms. The seed points follow the same mapping.
* **PnP placement**: a synthetic room with a pure-pan clip is placed to < 1 cm and < 0.2°. A standalone clip comes out metric in its own frame,
  and linked clips are solved as a group. The full DB-backed `place` stage finds the right depth offset per clip and validates against a stage-3 clip.
* **Export round-trip**: the nerfstudio 1.1.5 splat PLY layout survives write→read, including SH order. A clip `transforms.json` loads back
  to identical poses through nerfstudio's sorting and dataparser path.
* **Stages end to end** with a fake `colmap` and fake `ns-train`/`ns-export`:
  * base scale, offset and clean;
  * clips Sim3 with a dropped keyframe, and a wrong-scale clip rejected by the gate;
  * resumability, detached launch and the GPU lock.

## Recording a walkthrough (`record_walkthrough.py`)

Records the handheld RGB-D walkthroughs that `labsplat base` / `labsplat clips` take as input, with one
Orbbec Gemini 335L through `pyorbbecsdk2` (OpenCV's `CAP_OBSENSOR` lists the cameras on the lab PC but
delivers no frames).

```
record_walkthrough.cmd                                   # Windows: double-click
python record_walkthrough.py --seconds 480               # 8 min, like the Nov 19 base scan
python record_walkthrough.py --serial CP2G8530008H --seconds 30 --out D:\scans
```

A window shows every connected camera (0, 1, 2 left to right): press the number of the one you carry,
SPACE starts a 3 s countdown, Q stops early.

| Option | Default | What it does |
|---|---|---|
| `--serial` | none (pick on screen) | Orbbec serial number of the camera to record with |
| `--index` | none (pick on screen) | SDK index 0, 1 or 2; ignored when `--serial` is set |
| `--seconds` | 30 | Recording length |
| `--max-fps` | 15 | Cap on saved frames per second |
| `--out` | `lab_scan/` next to the script | Folder that gets `walkthrough_<time>/` |

Before opening a camera the recorder checks that no other program (ROS publishers, Orbbec Viewer) holds
the cameras, and stops with the offending command line if one does.

Each recording is saved as `walkthrough_<time>/` with `color/000000.jpg …`, `depth/000000.png …`
(16-bit millimetres, aligned to colour), `intrinsics.json` and `preview.mp4`.

### From recording to splat

1. On the lab PC (Windows), close ROS / Orbbec Viewer and double-click `record_walkthrough.cmd`
   (or run it with `--seconds 480` for a full base scan). Walk slowly.
2. Zip the recording without `preview.mp4`: edit `SRC` in `pack_walkthrough2.cmd` to the new
   `lab_scan\walkthrough_<time>` folder and double-click it. It writes the zip to the Desktop and opens
   Google Drive to upload it.
3. On the GPU machine, give the zip to `labsplat`: `labsplat base <zip>` for a new base scan, or
   `labsplat clips <zip>` to add it into the existing splat frame (see the stages above).

| File | What it is |
|---|---|
| `record_walkthrough.py` | The recorder |
| `record_walkthrough.cmd` | Finds Python, checks no program holds the cameras, runs the recorder |
| `camera_busy.ps1` | That check: fails if ROS, Orbbec Viewer or a camera publisher is running |
| `pack_walkthrough2.cmd` | Zips one recording (colour + depth + intrinsics, no preview) to the Desktop for upload; edit `SRC` for another recording |

## GARField object split (`lab_scan/garfield`, `view_groups.py`)

Code for splitting the A-Lab Gaussian-splat lab scan into separate objects with
[GARField](https://github.com/chungmin99/garfield) (nerfstudio), cutting each object out as its own file,
and browsing them on a local page.

The base scan is the Nov 19 v4 model (walkthrough `walkthrough_20261119_145852`, 5,831 posed frames).
Each Gaussian gets a `group_id` (−1 = unassigned) at three scales:

| Scale | GARField scale | ≈ object size | What separates |
|---|---|---|---|
| fine | 0.05 | 0.12 m | trays, vials, small parts |
| medium | 0.3 | 0.69 m | robot arm, rack, each instrument and furnace |
| coarse | 0.6 | 1.39 m | whole bench tops and areas |

### Layout

Paths match `robotics/` in the lab machine's working copy.

| Path | What it is |
|---|---|
| `lab_scan/garfield/garfield_split_nov19/scripts/run_train.sh` | Trains `garfield` then `garfield-gauss` on a GPU machine (SAM ViT-H masks, every 3rd frame) and checks the frame matches v4's splat |
| `lab_scan/garfield/garfield_split_nov19/scripts/cluster_export.py` | Headless "Cluster Scene" (HDBSCAN on grouping features) at chosen scales; writes `split_<scale>.ply` and `split_<scale>_v4.ply` with `group_id` |
| `lab_scan/garfield/garfield_split_nov19/scripts/render_ply.py` | Renders a split PLY from look-at cameras, in real or per-group colours |
| `lab_scan/garfield/garfield_split_nov19/README.md` | Run notes: scale sweep, group counts, largest groups |
| `lab_scan/garfield/tools/extract_groups.py` | Cuts a split PLY into one file per group (splat and/or point cloud, splat or metric frame) plus `index.csv` |
| `lab_scan/garfield/tools/test_extract_groups.py` | Tests for `extract_groups.py` (`pytest`) |
| `lab_scan/states/garfield/garfield_groups_nov19/export_groups.py` | Earlier, simpler per-group exporter |
| `view_groups.py`, `view_groups.cmd` | Objects page at http://localhost:8791: click an object for its id and size in metres, measure, export |
| `lab_scan/groups_viewer/index.html` | The page itself |

### Not included

Data is kept out of the repo (see `.gitignore`): the split PLYs and `garfield_split_nov19.zip`
(≈ 494 MB), per-group exports, screenshots, and the objects page's data
(`lab_scan/groups_viewer/data.bin`, `meta.json`). `view_groups.py` needs those two files in
`lab_scan/groups_viewer/` to run.

### Requirements

- Training: a CUDA GPU with at least ~10 GB free (peak was ~8.5 GB on an 11 GB RTX 2080 Ti), about
  18 GB of disk for the environment and ~25 GB for the SAM mask cache.
- `extract_groups.py`: Python 3 with `numpy` and `plyfile`.
- `view_groups.py`: Python 3 only, and a browser.

### Training GARField, step by step

The Nov 19 split used `~/lab_garfield` as the working folder and `~/lab_splat_v4` as the base scan folder.
For another scan or account, edit the hard-coded paths in `run_train.sh`, `cluster_export.py` (`V4`),
and `render_ply.py` to point to your folders.

The Git repository contains the GARField scripts only. A fresh account will have none of the run's local
dependencies: `~/lab_garfield/env`, `~/lab_garfield/lab_ns`, `~/lab_garfield/models/sam_vit_h_4b8939.pth`,
or `~/lab_splat_v4`. Bring the base scan's nerfstudio dataset and delivery files (`splat.ply` and
`dataparser_transforms.json`) to the GPU machine before preparing the dataset in step 2.

**1. Environment.** Use a separate conda env so the main `labsplat` env is not touched:

```bash
mkdir -p ~/lab_garfield/{models,logs} && cd ~/lab_garfield
conda create -p ./env python=3.10 -y && conda activate ./env
conda install -y -c nvidia/label/cuda-11.8.0 cuda-nvcc cuda-cccl cuda-cudart-dev cuda-libraries-dev
export CUDA_HOME=$CONDA_PREFIX
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install nerfstudio==1.1.5 "setuptools<70"            # setuptools>=70 breaks the tiny-cuda-nn build
pip install gsplat==1.4.0 --index-url https://docs.gsplat.studio/whl/pt21cu118
TCNN_CUDA_ARCHITECTURES=75 pip install --no-build-isolation \
    "git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"   # 75 = RTX 2080 Ti; use your GPU's
pip install --no-build-isolation git+https://github.com/facebookresearch/segment-anything.git
pip install --extra-index-url=https://pypi.nvidia.com "cuml-cu11==24.4.*"     # GARField imports cuML at start-up
git clone https://github.com/chungmin99/garfield && (cd garfield && git checkout 6ac813b && pip install -e .)
pip install transformers==4.46.3 numpy==1.26.4 plyfile    # pin last: newer versions break with torch 2.1
wget -P models https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
ns-train garfield --help && ns-train garfield-gauss --help   # both must load
```

**2. Dataset copy (`~/lab_garfield/lab_ns`).** Reuse the base scan's nerfstudio dataset with the same poses.
Do not re-run COLMAP. Keep **all** frames in `transforms.json` and pick the training frames with
`train_filenames`. nerfstudio computes orientation, centring and scale from every frame in the file, so
deleting frames would change the coordinate frame and the groups would no longer line up with `splat.ply`.

```bash
mkdir -p ~/lab_garfield/lab_ns && cd ~/lab_garfield/lab_ns
ln -s ~/lab_splat_v4/lab_ns/images images && cp ~/lab_splat_v4/lab_ns/sparse_pc.ply .
python - <<'PY'
import json, os
t = json.load(open(os.path.expanduser("~/lab_splat_v4/lab_ns/transforms.json")))
names = sorted(f["file_path"] for f in t["frames"])
train = names[::3]                                   # every 3rd frame: SAM takes ~3 s per frame
rest = [n for n in names if n not in set(train)]
val = rest[:: max(1, len(rest) // 20)][:20]
t.update(train_filenames=train, val_filenames=val, test_filenames=val)
json.dump(t, open("transforms.json", "w"), indent=2)
open("frame_list_train.txt", "w").write("\n".join(train) + "\n")
PY
```

Training reads half-size images (`--downscale-factor 2`) from `images_2/`. Create that folder inside the copy
(half size, JPEG quality 95) so nothing is written into the base dataset.

**3. Train.** In Bash on the Linux GPU machine, clone this repository and run the copy command from
the clone. The relative `lab_scan/` path is inside the clone, so the command fails from your home
directory. This Bash command sequence also fails in PowerShell on the lab PC.

```bash
git clone https://github.com/JessN777/splat.git
cd splat
mkdir -p ~/lab_garfield
cp lab_scan/garfield/garfield_split_nov19/scripts/run_train.sh ~/lab_garfield/
```

`run_train.sh` can start only after steps 1 and 2 are complete and `ls` can see all five required paths.
From the working folder, check them before launching:

```bash
cd ~/lab_garfield
ls -ld env lab_ns models/sam_vit_h_4b8939.pth logs ~/lab_splat_v4/deliver/dataparser_transforms.json
```

Once the check succeeds, launch from the same Bash session. The script runs both stages in order, skips
finished stages (`.garfield_done`, `.gauss_done`), logs to `logs/` and adds one line per event to `STATUS`.

```bash
GPU=0 setsid nohup bash run_train.sh > /dev/null 2>&1 &
tail -F STATUS
```

* Stage A, `ns-train garfield`: SAM ViT-H masks plus the grouping field, 30k steps. At step 2000 it
  pauses to run SAM on every training frame. Nov 19 run: 2 h 23 min, of which SAM took 1 h 40 min.
* Stage B, `ns-train garfield-gauss`: a splat trained with the stage A field, at full resolution. Nov 19 run: 16 min.
* Frame check: the script compares both runs' `dataparser_transforms.json` with the base one and writes
  `MATCH` or `DIFFERENT` to `STATUS`. On `DIFFERENT`, `run_train.sh` logs the failure and exits with an
  error. Clustering is a separate step and must be skipped after a frame-check failure.

**4. Cluster and export.** Pick scales with a sweep, rendered with `render_ply.py ... 1` for group colours.
Then write the split PLYs:

```bash
python cluster_export.py outputs/unnamed/garfield-gauss/<stamp>/config.yml split fine=0.05 medium=0.3 coarse=0.6
```

This takes about 1 min per scale. It writes `split_<scale>.ply` (the garfield-gauss splat) and
`split_<scale>_v4.ply` (the base `splat.ply` plus `group_id`; use these). Metres = scale ÷ the dataparser scale (0.4326 for v4).

**5. Use the groups.** Use `lab_scan/garfield/tools/extract_groups.py split_medium_v4.ply out_medium` for one file per
object (see `lab_scan/garfield/tools/README.md`), or `view_groups.py` to browse them.
