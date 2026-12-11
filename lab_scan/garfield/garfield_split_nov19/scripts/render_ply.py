"""Render a 3DGS PLY (nerfstudio layout, splat frame) from look-at cameras.
usage: render_ply.py <ply> <out_prefix> <views.json> [group_id_colours:0/1]
views.json: {"name": {"eye":[x,y,z], "target":[x,y,z], "fov":deg, "up":[0,0,1]}}"""
import sys, json, numpy as np, torch
from plyfile import PlyData
from gsplat import rasterization
import imageio.v2 as imageio
ply, outp, vj = sys.argv[1:4]; groups = len(sys.argv) > 4 and sys.argv[4] == "1"
v = PlyData.read(ply)["vertex"]; d = v.data; names = d.dtype.names
dev = "cuda"
g = lambda k: torch.tensor(np.asarray(d[k], dtype=np.float32), device=dev)
means = torch.stack([g("x"), g("y"), g("z")], 1)
quats = torch.stack([g(f"rot_{i}") for i in range(4)], 1); quats = quats / quats.norm(dim=1, keepdim=True)
scales = torch.exp(torch.stack([g(f"scale_{i}") for i in range(3)], 1))
opac = torch.sigmoid(g("opacity"))
if groups:
    gid = np.asarray(d["group_id"]); rng = np.random.default_rng(0)
    pal = rng.uniform(0.15, 1.0, (max(gid.max() + 1, 1), 3)).astype(np.float32)
    col = np.where(gid[:, None] >= 0, pal[np.clip(gid, 0, None)], 0.35).astype(np.float32)
    colors = torch.tensor(col, device=dev); sh = None
else:
    C0 = 0.28209479177387814
    colors = torch.clamp(torch.stack([g(f"f_dc_{i}") for i in range(3)], 1) * C0 + 0.5, 0, 1); sh = None
import os
W, H = 1280, 800
TF = json.load(open(os.path.expanduser("~/lab_garfield/lab_ns/transforms.json")))
DP = json.load(open(os.path.expanduser("~/lab_splat_v4/deliver/dataparser_transforms.json")))
def frame_view(n, back):
    """vm (OpenCV world->cam, splat frame) of recorded frame n: pose = T @ inv(applied_transform) @ M, translation * scale."""
    A = np.eye(4); A[:3] = np.array(TF["applied_transform"]); T = np.array(DP["transform"])
    hits = [f["transform_matrix"] for f in TF["frames"] if int(os.path.basename(f["file_path"]).split(".")[0].split("_")[-1]) == int(n)]
    if not hits: sys.exit(f"frame {n} not found in transforms.json")
    M = np.linalg.inv(A) @ np.array(hits[0])
    c2w = np.eye(4); c2w[:3, :3] = T[:, :3] @ M[:3, :3]; c2w[:3, 3] = DP["scale"] * (T[:, :3] @ M[:3, 3] + T[:, 3])
    c2w[:3, 1:3] *= -1; c2w[:3, 3] -= back * c2w[:3, 2]
    return np.linalg.inv(c2w)
for name, c in json.load(open(vj)).items():
  if "frame" in c:
    vm = frame_view(c["frame"], c.get("back", 0.0))
  else:
    eye, tgt = np.array(c["eye"], float), np.array(c["target"], float); up = np.array(c.get("up", [0, 0, 1]), float)
    f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6: r = np.cross(f, [0, 1, 0])   # looking straight along `up`: pick another up
    r /= np.linalg.norm(r); u = np.cross(r, f)
    R = np.stack([r, -u, f])                      # world->cam rows (OpenCV: x right, y down, z fwd)
    vm = np.eye(4); vm[:3, :3] = R; vm[:3, 3] = -R @ eye
  if True:
    keep = means[:, 2] < c.get("zmax", 1e9)
    fl = 0.5 * W / np.tan(np.radians(c.get("fov", 70)) / 2)
    K = torch.tensor([[fl, 0, W / 2], [0, fl, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
    img, _, _ = rasterization(means[keep], quats[keep], scales[keep], opac[keep], colors[keep], torch.tensor(vm, dtype=torch.float32, device=dev)[None], K[None], W, H,
                              packed=False, near_plane=0.01, backgrounds=torch.ones(1, 3, device=dev))
    imageio.imwrite(f"{outp}_{name}.jpg", (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    print("wrote", f"{outp}_{name}.jpg")
