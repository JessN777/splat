# extract_groups.py

Cuts a GARField split PLY (`split_<scale>_v4.ply` from `garfield_split_nov19.zip`) into one file per group,
one per segmented object. Needs only `numpy` and `plyfile` (`pip install plyfile`).

## Usage

```bash
# every group, as splats (rows unchanged) and as point clouds, in v4's splat frame
python extract_groups.py split_medium_v4.ply out_medium

# a few groups, solid-looking point clouds, plus one cloud coloured by group to check the split
python extract_groups.py split_medium_v4.ply out_pick --groups 222,216,183 --format points --dense 8 --merge

# point clouds in metres (metric COLMAP frame), without near-transparent floaters
python extract_groups.py split_medium_v4.ply out_metric --frame metric \
    --transforms v4_dataparser_transforms.json --min-opacity 0.05
```

| Option | Default | What it does |
|---|---|---|
| `--groups 12,40` | all, plus unassigned | only these group ids |
| `--format splat\|points\|both` | both | which files to write |
| `--frame splat\|metric` | splat | metric: `x_m = Rᵀ(x_s / s − t)`, Gaussians rotated and sizes ÷ s (needs `--transforms`) |
| `--min-opacity 0.05` | 0 | skip Gaussians with sigmoid(opacity) below this |
| `--dense N` | 0 | N points sampled per Gaussian (clipped at 2σ, fixed seed); 0 = one point per centre |
| `--merge` | off | also `merged_by_group.ply`, coloured by group (grey = unassigned) |
| `--force` | off | write into an existing, non-empty output folder |

## Output

- `splat/group_NNNN.ply`: that group's rows, every field unchanged (`group_unassigned.ply` for −1). In the
  splat frame these line up with v4's `splat.ply`.
- `points/group_NNNN.ply`: `x y z` + `red green blue`, colour = clamp(f_dc · 0.2821 + 0.5, 0, 1) · 255.
- `index.csv`: group_id, n_gaussians, centre, bbox min/max, extent, mean colour (hex), in the chosen frame.

With no `--groups`, `--min-opacity` or points-only format, the splat files together hold exactly the input's rows
(checked by an assertion). In the metric frame the view-dependent colour (`f_rest_*`) is not rotated.

Tests: `python -m pytest test_extract_groups.py`
