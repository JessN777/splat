"""Render an exported splat.ply with gsplat (1.4) -- torch/gsplat are imported lazily."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .plyio import read_splat_ply

# splatfacto's eval background when background_color="random" (nerfstudio 1.1.5)
NS_EVAL_BACKGROUND = (0.1490, 0.1647, 0.2157)


class SplatRenderer:
    def __init__(self, ply: Path, device: str = "cuda", background=NS_EVAL_BACKGROUND):
        import torch  # noqa: F401  (lazy)
        g = read_splat_ply(ply)
        self.torch = torch
        self.device = device
        self.means = torch.from_numpy(g["means"]).to(device)
        self.quats = torch.from_numpy(g["quats"]).to(device)
        self.scales = torch.from_numpy(g["scales"]).to(device)
        self.opacities = torch.from_numpy(g["opacities"]).to(device)
        self.sh = torch.from_numpy(g["sh"]).to(device)
        self.sh_degree = g["sh_degree"]
        self.background = torch.tensor(background, dtype=torch.float32, device=device)

    def render(self, viewmat: np.ndarray, K: np.ndarray, width: int, height: int):
        """viewmat: 4x4 OpenCV world->camera in the splat frame.

        Returns rgb (H,W,3 in [0,1], composited on the nerfstudio eval background),
        expected depth (H,W, splat units), alpha (H,W)."""
        torch = self.torch
        from gsplat import rasterization
        vm = torch.as_tensor(viewmat, dtype=torch.float32, device=self.device)[None]
        Ks = torch.as_tensor(K, dtype=torch.float32, device=self.device)[None]
        with torch.no_grad():
            colors, alphas, _ = rasterization(
                self.means, self.quats, self.scales, self.opacities, self.sh, vm, Ks, width, height,
                sh_degree=self.sh_degree, packed=False, render_mode="RGB+ED")
        out = colors[0]
        alpha = alphas[0, ..., 0]
        rgb = out[..., :3] + (1.0 - alpha[..., None]) * self.background
        rgb = torch.clamp(rgb, 0.0, 1.0)
        depth = out[..., 3]
        return rgb.cpu().numpy(), depth.cpu().numpy(), alpha.cpu().numpy()
