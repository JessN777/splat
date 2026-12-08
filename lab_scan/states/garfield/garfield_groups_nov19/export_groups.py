"""Write each group of a split PLY as its own file.
usage: export_groups.py <split_X.ply> <out_dir>
Per group g: splat/group_<g>.ply (same 3DGS layout as the input, all fields) and points/group_<g>.ply (x y z red green blue,
colour from the SH DC term). Unassigned (-1) goes to *_unassigned.ply. index.csv: group, count, centre, bbox (splat frame)."""
import sys, os, numpy as np
from plyfile import PlyData, PlyElement
src, out = sys.argv[1:3]
v = PlyData.read(src)["vertex"].data
gid = np.asarray(v["group_id"])
os.makedirs(f"{out}/splat", exist_ok=True); os.makedirs(f"{out}/points", exist_ok=True)
rgb = np.clip(np.stack([v[f"f_dc_{i}"] for i in range(3)], 1) * 0.28209479177387814 + 0.5, 0, 1)
rgb = (rgb * 255).round().astype(np.uint8)
xyz = np.stack([v["x"], v["y"], v["z"]], 1)
rows = ["group_id,n_gaussians,centre_x,centre_y,centre_z,min_x,min_y,min_z,max_x,max_y,max_z"]
for g in np.unique(gid):
    m = gid == g; name = "unassigned" if g < 0 else f"{g:04d}"
    PlyData([PlyElement.describe(v[m], "vertex")]).write(f"{out}/splat/group_{name}.ply")
    pc = np.empty(m.sum(), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    pc["x"], pc["y"], pc["z"] = xyz[m].T; pc["red"], pc["green"], pc["blue"] = rgb[m].T
    PlyData([PlyElement.describe(pc, "vertex")]).write(f"{out}/points/group_{name}.ply")
    p = xyz[m]; rows.append(",".join([str(g), str(m.sum())] + [f"{x:.4f}" for x in (*p.mean(0), *p.min(0), *p.max(0))]))
open(f"{out}/index.csv", "w").write("\n".join(rows) + "\n")
print(src, "->", out, len(rows) - 1, "files each")
