# GARField split of the Nov 19 lab scan

**Base:** the Nov 19 v4 model, recording `walkthrough_20261119_145852` (5,831 posed frames). These groups are on that scan, not the Nov 6 one.

Every Gaussian has an integer `group_id` (−1 = unassigned) at three scales. No names, only group numbers.

## Files
| File | What it is |
|---|---|
| `split_fine.ply`, `split_medium.ply`, `split_coarse.ply` | The GARField run's own splat (355,211 Gaussians), standard 3DGS layout (ns-export) + `group_id` |
| `split_fine_v4.ply`, `split_medium_v4.ply`, `split_coarse_v4.ply` | **v4's own `splat.ply`** (377,106 Gaussians, all fields unchanged) + `group_id` from the same GARField grouping field. Use these to colour/hide items on the v4 splat in the viewer. |
| `garfield_dataparser_transforms.json`, `v4_dataparser_transforms.json` | Identical (max difference 0.0), so all PLYs are in v4's splat frame and line up with v4's `splat.ply` with no moves |
| `frame_list_train.txt` | The 1,944 frames used (every 3rd of the 5,831) |
| `screenshots/` | Each scale in random group colours (grey = unassigned), from above the robot bench and beside the tray rack, for both splats; `reference_v4_rgb_*` are the same views in normal colour |
| `scripts/` | `cluster_export.py` (headless clustering + export), `render_ply.py` (screenshots), `run_train.sh` |

The two PLY sets are clustered separately, so a group number in `split_medium.ply` is not the same item as that number in `split_medium_v4.ply`.

## Scales and group counts
Scale is GARField's scale (the viewer's "Cluster Scale"), in splat units; metres = scale ÷ 0.4326 (v4's dataparser scale).

| Scale | GARField scale | ≈ size | Groups (GARField splat) | Unassigned | Groups (v4 splat) | Unassigned |
|---|---|---|---|---|---|---|
| fine | 0.05 | 0.12 m | 337 | 35.4% | 326 | 30.0% |
| medium | 0.3 | 0.69 m | 259 | 34.2% | 224 | 26.1% |
| coarse | 0.6 | 1.39 m | 185 | 31.1% | 159 | 21.8% |

Chosen by rendering sweeps (0.05, 0.1, 0.2, 0.25, 0.3, 0.35, 0.6, 1.0) and looking:
- **fine 0.05**: trays, vials, small parts on the bench come out separately.
- **medium 0.3**: the robot arm is mostly one group, the tray rack is one group, and the instruments and furnaces on the bench are separate. At 0.2–0.25 and 0.35 the arm split into 2–3 pieces.
- **coarse 0.6**: whole bench tops and areas merge. At 1.0 almost the whole scene is one group, so that was too coarse.

## 15 largest groups at medium
Metric centres are in the metric COLMAP frame (y points down). Splat centres are in v4's splat frame (z up).

**v4 splat (`split_medium_v4.ply`)**

| group_id | Gaussians | centre (splat frame) | centre (metric COLMAP frame, m) |
|---|---|---|---|
| 222 | 60,248 | [0.484, -0.096, -0.113] | [1.17, 0.25, -0.18] |
| 216 | 13,384 | [0.264, 0.646, -0.184] | [0.66, 0.59, 1.5] |
| 183 | 13,154 | [0.116, -0.074, -0.049] | [0.33, 0.09, -0.12] |
| 182 | 12,881 | [-0.091, -0.165, -0.028] | [-0.15, 0.0, -0.32] |
| 146 | 11,431 | [0.065, 0.465, -0.056] | [0.21, 0.24, 1.12] |
| 210 | 10,731 | [0.426, -0.254, -0.202] | [1.03, 0.41, -0.57] |
| 199 | 10,434 | [-0.074, 0.037, -0.2] | [-0.12, 0.45, 0.1] |
| 217 | 8,425 | [-0.094, 0.319, -0.221] | [-0.17, 0.57, 0.74] |
| 162 | 5,313 | [0.754, -0.622, 0.152] | [1.81, -0.47, -1.33] |
| 221 | 5,305 | [1.015, -0.094, -0.111] | [2.4, 0.28, -0.18] |
| 181 | 4,610 | [-0.079, -0.131, -0.026] | [-0.12, 0.01, -0.24] |
| 131 | 4,452 | [0.279, -0.13, -0.052] | [0.7, 0.09, -0.25] |
| 201 | 4,299 | [0.637, 0.506, 0.029] | [1.53, 0.09, 1.23] |
| 166 | 4,290 | [0.081, -0.302, -0.538] | [0.21, 1.15, -0.77] |
| 198 | 4,250 | [0.215, -0.113, -0.109] | [0.55, 0.22, -0.22] |

**GARField splat (`split_medium.ply`)**

| group_id | Gaussians | centre (splat frame) | centre (metric COLMAP frame, m) |
|---|---|---|---|
| 252 | 22,005 | [0.473, -0.118, -0.09] | [1.15, 0.2, -0.23] |
| 180 | 12,516 | [-0.092, -0.165, 0.019] | [-0.15, -0.1, -0.31] |
| 182 | 11,157 | [0.118, -0.072, -0.05] | [0.33, 0.09, -0.11] |
| 145 | 9,535 | [0.075, 0.486, -0.05] | [0.23, 0.23, 1.17] |
| 89 | 6,490 | [-1.684, -0.949, 0.19] | [-3.81, -0.8, -2.06] |
| 204 | 5,415 | [0.753, -0.643, 0.222] | [1.82, -0.64, -1.36] |
| 256 | 5,369 | [-0.088, 0.342, -0.208] | [-0.16, 0.55, 0.8] |
| 154 | 4,932 | [0.614, -1.127, 0.827] | [1.54, -2.16, -2.32] |
| 165 | 4,825 | [1.096, 0.269, 0.5] | [2.63, -1.02, 0.81] |
| 251 | 4,472 | [0.566, -0.018, -0.191] | [1.36, 0.46, -0.02] |
| 230 | 4,416 | [0.25, 0.646, -0.187] | [0.62, 0.6, 1.5] |
| 245 | 4,273 | [0.417, -0.254, -0.219] | [1.01, 0.45, -0.57] |
| 171 | 4,242 | [-0.176, 0.947, 0.663] | [-0.31, -1.31, 2.41] |
| 217 | 4,234 | [-0.356, 0.577, -0.558] | [-0.8, 1.39, 1.25] |
| 194 | 4,216 | [-0.979, 0.058, 0.154] | [-2.19, -0.42, 0.24] |

## Steps
1. Data: v4's nerfstudio dataset (`~/lab_splat_v4/lab_ns`), unchanged poses. A copy of `transforms.json` keeps all 5,831 frames (so nerfstudio's orientation, centring and scale are computed exactly as for v4) and selects every 3rd frame with `train_filenames` (20 others as `val`). No COLMAP, no new poses, no renormalisation.
2. Environment (new conda env `~/lab_garfield/env`, nothing existing changed): Python 3.10, PyTorch 2.1.2+cu118, nerfstudio 1.1.5, gsplat 1.4.0, tiny-cuda-nn (compiled for sm_75), segment-anything with the SAM ViT-H checkpoint (`sam_fb`, as in the paper), cuML 24.4 for HDBSCAN. GARField repo at commit 6ac813b.
3. `ns-train garfield` with SAM ViT-H, on half-resolution images (640×360). SAM ran at about 3 s/frame, so all 5,831 frames would have taken about 5 h (over the 4 h limit). Every 3rd frame took 1 h 40 min. Total GARField training 2 h 23 min (8,600 s), 30k steps.
4. `ns-train garfield-gauss --pipeline.garfield-ckpt …` at full resolution, 30k steps: 16 min (956 s).
5. Frame check: both runs' `dataparser_transforms.json` equal v4's exactly (max |ΔT| = 0, |Δscale| = 0).
6. Clustering with `scripts/cluster_export.py`, a headless copy of GARField's "Cluster Scene" button: grouping features at each Gaussian centre at the chosen scale, voxel downsample (0.01 × scale), cuML HDBSCAN (`cluster_selection_epsilon=0.1, min_samples=30, min_cluster_size=30`), and every Gaussian takes its voxel's label. About 1 min per scale per splat.

GPU: RTX 2080 Ti (11 GB), so less than the 16 GB asked for. Peak use was about 8.5 GB, and no settings had to be reduced.

## What went wrong / caveats
- 17.9% of v4's Gaussians lie outside GARField's unit cube (far walls, benches at the edges, floaters). GARField squeezes that space, so features there are coarser: 43% of those are unassigned, against 22.5% inside.
- **Unassigned Gaussians: 22–35%.** HDBSCAN's "noise" points are kept as −1, as asked. (GARField's viewer would instead snap them to the nearest group.) Most are floor, walls, ceiling, blurry background and floaters, which appear grey in the screenshots. If you'd rather have no −1, they can be given their nearest group's id.
- Images for the SAM stage were half resolution. Full resolution would have needed about 70 GB of mask cache, more than the free disk. SAM resizes to 1024 px internally anyway.
- The `garfield-gauss` stage first failed after 24 s because of a path bug in my driver script, and it was restarted the next morning. Training itself was unaffected.
- The GARField splat is coarser than v4's (it trained on a third of the frames). That's why the `_v4` files are provided too.
- Groups don't always follow object boundaries. Some large flat surfaces (bench tops, wall panels) are single groups even at fine scale, and thin items (cables, the arm's joints) can split or merge with neighbours.
