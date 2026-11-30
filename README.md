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
