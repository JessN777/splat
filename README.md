# A-Lab GARField object split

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

## Layout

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

## Not included

Data is kept out of the repo (see `.gitignore`): the split PLYs and `garfield_split_nov19.zip`
(≈ 494 MB), per-group exports, screenshots, and the objects page's data
(`lab_scan/groups_viewer/data.bin`, `meta.json`). `view_groups.py` needs those two files in
`lab_scan/groups_viewer/` to run.

## Requirements

- Training: a CUDA GPU with nerfstudio, the GARField plugin and the SAM ViT-H checkpoint.
- `extract_groups.py`: Python 3 with `numpy` and `plyfile`.
- `view_groups.py`: Python 3 only, and a browser.
