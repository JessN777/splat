"""Headless version of GARField's "Cluster Scene" button (garfield_gaussian_pipeline._cluster_scene), plus PLY export.

usage: cluster_export.py <garfield-gauss config.yml> <out_dir> <name>=<scale> [<name>=<scale> ...]
  e.g. cluster_export.py outputs/.../config.yml split fine=0.05 medium=0.2 coarse=0.6

Scales are GARField scales (dataparser units, same as the viewer's "Cluster Scale" slider).
Metres = scale / dataparser scale (0.4326 for this dataset).

Same as GARField: grouping features at each Gaussian centre at the given scale, voxel downsample, HDBSCAN
(cluster_selection_epsilon=0.1, min_samples=30, min_cluster_size=30, allow_single_cluster=True) on the
downsampled points, every Gaussian takes the label of its voxel's representative.
Differences: HDBSCAN noise is kept as group_id -1 (GARField's viewer snaps noise to the nearest cluster); the
voxel grid is not clipped to [-1,1]; the voxel is enlarged if needed so at most MAX_REPS points are clustered.

Writes, per scale:
  split_<name>.ply     the garfield-gauss splat's Gaussians (ns-export gaussian-splat layout) + int32 group_id
  split_<name>_v4.ply  v4's own splat.ply Gaussians (all its fields kept) + group_id from the same grouping field
Both are in v4's splat frame (the run's dataparser transform must equal v4's; checked separately).
"""
import sys, json, time
from pathlib import Path
import numpy as np, torch
from plyfile import PlyData, PlyElement
from nerfstudio.utils.eval_utils import eval_setup

try:
    from cuml.cluster.hdbscan import HDBSCAN
    BACKEND = "cuml"
except Exception:
    from hdbscan import HDBSCAN
    BACKEND = "hdbscan"

MAX_REPS = 300_000
V4 = Path.home() / "lab_splat_v4/deliver/splat.ply"
cfg, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
jobs = [(a.split("=")[0], float(a.split("=")[1])) for a in sys.argv[3:]]

_, pipe, _, _ = eval_setup(cfg, test_mode="inference")
gm = pipe.garfield_pipeline[0].model
m = pipe.model
dev = m.means.device


def finite_mask(fields):
    ok = np.ones(len(next(iter(fields.values()))), bool)
    for v in fields.values(): ok &= np.isfinite(v)
    return ok


# ---- garfield-gauss splat: the standard 3DGS fields, as ns-export writes them ----
with torch.no_grad():
    pos = m.means.detach().cpu().numpy(); N = len(pos)
    g_fields = {"x": pos[:, 0], "y": pos[:, 1], "z": pos[:, 2],
                "nx": np.zeros(N, np.float32), "ny": np.zeros(N, np.float32), "nz": np.zeros(N, np.float32)}
    dc = m.shs_0.contiguous().cpu().numpy()
    for i in range(dc.shape[1]): g_fields[f"f_dc_{i}"] = dc[:, i]
    rest = m.shs_rest.transpose(1, 2).contiguous().cpu().numpy().reshape(N, -1)
    for i in range(rest.shape[1]): g_fields[f"f_rest_{i}"] = rest[:, i]
    g_fields["opacity"] = m.opacities.data.cpu().numpy().reshape(-1)
    sc = m.scales.data.cpu().numpy(); q = m.quats.data.cpu().numpy()
    for i in range(3): g_fields[f"scale_{i}"] = sc[:, i]
    for i in range(4): g_fields[f"rot_{i}"] = q[:, i]

# ---- v4's splat.ply, unchanged fields ----
v4d = PlyData.read(str(V4))["vertex"].data
v4_fields = {k: np.asarray(v4d[k], np.float32) for k in v4d.dtype.names}
v4_pos = np.stack([v4_fields["x"], v4_fields["y"], v4_fields["z"]], 1)

SETS = {"garfield": (pos, g_fields), "v4": (v4_pos, v4_fields)}
OK = {k: finite_mask(f) for k, (_, f) in SETS.items()}
PT = {k: torch.tensor(p, dtype=torch.float32, device=dev) for k, (p, _) in SETS.items()}
print(f"garfield splat: {N} Gaussians ({N - OK['garfield'].sum()} non-finite, dropped as ns-export does); "
      f"v4 splat: {len(v4_pos)} Gaussians; HDBSCAN backend: {BACKEND}", flush=True)


def cluster(P, Pt, ok, scale):
    vox = max(0.01 * scale, 1e-4)
    while True:
        key = np.floor(P[ok] / vox).astype(np.int64)
        _, rep_idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        if len(rep_idx) <= MAX_REPS: break
        vox *= 1.25
    fin_idx = np.nonzero(ok)[0]; reps = fin_idx[rep_idx]
    with torch.no_grad():
        feats = torch.cat([gm.get_grouping_at_points(Pt[torch.as_tensor(reps[i:i + 100_000], device=dev)], scale).float().cpu()
                           for i in range(0, len(reps), 100_000)]).numpy()
    cl = HDBSCAN(cluster_selection_epsilon=0.1, min_samples=30, min_cluster_size=30, allow_single_cluster=True).fit(feats)
    gid = np.full(len(P), -1, np.int32)
    gid[fin_idx] = np.asarray(cl.labels_).astype(np.int32)[inv.reshape(-1)]
    return gid, vox, len(reps)


def write_ply(path, fields, ok, gid):
    arr = np.empty(int(ok.sum()), dtype=[(k, "f4") for k in fields] + [("group_id", "i4")])
    for k, v in fields.items(): arr[k] = v[ok]
    arr["group_id"] = gid[ok]
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(path))


summary = {"backend": BACKEND, "garfield_n_gaussians": int(N), "garfield_n_nonfinite_dropped": int(N - OK["garfield"].sum()),
           "v4_ply": str(V4), "v4_n_gaussians": int(len(v4_pos)), "scales": {}}
for name, scale in jobs:
    t0 = time.time(); rec = {"scale": scale}
    for tag, (P, F) in SETS.items():
        fn = f"split_{name}.ply" if tag == "garfield" else f"split_{name}_v4.ply"
        gid, vox, nrep = cluster(P, PT[tag], OK[tag], scale)
        np.save(out / fn.replace(".ply", "_group_id.npy"), gid)
        write_ply(out / fn, F, OK[tag], gid)
        ng = int(gid.max() + 1)
        cnt = np.bincount(gid[gid >= 0], minlength=ng) if ng else np.zeros(0, int)
        top = [{"group_id": int(g), "n": int(cnt[g]), "centre_splat": P[gid == g].mean(0).round(4).tolist()}
               for g in np.argsort(-cnt)[:15]]
        un = float((gid[OK[tag]] < 0).mean())
        rec[tag] = {"file": fn, "voxel": vox, "n_clustered_points": nrep, "n_groups": ng, "unassigned_fraction": un, "top15": top}
        print(f"{name} [{tag}]: scale {scale}, voxel {vox:.4f}, {nrep} points clustered, {ng} groups, {100*un:.1f}% unassigned", flush=True)
    rec["seconds"] = round(time.time() - t0, 1); summary["scales"][name] = rec
json.dump(summary, open(out / "split_summary.json", "w"), indent=1)
