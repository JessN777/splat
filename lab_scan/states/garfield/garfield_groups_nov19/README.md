# GARField groups as separate files (Nov 19 v4 scan, walkthrough_20261119_145852)

One file per group, cut from split_<scale>_v4.ply (v4's splat.ply + group_id), at each scale:

- `<scale>/splat/group_NNNN.ply`: that group's Gaussians, same 3DGS layout as v4's splat.ply (opens in any splat viewer, lines up with splat.ply).
- `<scale>/points/group_NNNN.ply`: the same group as a plain coloured point cloud (x y z red green blue; one point per Gaussian centre, colour from the base SH colour). Opens in CloudCompare, MeshLab, Open3D.
- `group_unassigned.ply`: the Gaussians HDBSCAN left unassigned (group_id -1).
- `<scale>/index.csv`: every group's Gaussian count, centre and bounding box.

Scales: fine 0.05 (~12 cm), medium 0.3 (~69 cm), coarse 0.6 (~1.4 m).

Coordinates are v4's splat frame (z up), the same as splat.ply. To get metres in the metric COLMAP frame:
x_m = R^T (x_s / s - t), with R, t = v4_dataparser_transforms.json "transform" (3x4) and s = its "scale" (0.43259).

Point clouds are Gaussian centres only, so they are sparser than the splat looks (large flat Gaussians are one point each).
`export_groups.py` regenerates these from any split PLY.
