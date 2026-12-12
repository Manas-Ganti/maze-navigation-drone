"""Pictures made from the ray-caster: the 6.6 frame grid and the video frames. PURE (no Isaac).

Used by tools/preview_camera.py (laptop) and eval/validate_sim.py (ARC), so the
two grids show the same viewpoints.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from env.raycast import MazeCamera, look_at, project
from maze.routes import densify
from maze.spec import MazeSpec


def route_views(maze: MazeSpec, n: int) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """``n`` poses, half along each route, facing along the path: (pos (n,3), yaw (n,), labels)."""
    views = []
    for kind, count in (("fast", n // 2), ("slow", n - n // 2)):
        pts = densify(maze.route(kind).waypoints, 0.05)
        last = len(pts) - 1
        for i in torch.linspace(0.12 * last, 0.88 * last, count).long().tolist():
            d = pts[min(i + 5, last)] - pts[max(i - 5, 0)]
            views.append((kind, pts[i], math.atan2(float(d[1]), float(d[0]))))
    pos = torch.stack([v[1] for v in views])
    yaw = torch.tensor([v[2] for v in views])
    labels = [f"{kind} @({p[0]:.1f},{p[1]:.1f})" for kind, p, _ in views]
    return pos, yaw, labels


def save_frame_grid(imgs: torch.Tensor, labels: Sequence[str], out: Path) -> Path:
    """``imgs`` (n, 3, H, W) in [0, 1] -> ``out/frames_grid.png``."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    n, _, H, W = imgs.shape
    cols = min(8, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.2), squeeze=False)
    for i, ax in enumerate(axes.reshape(-1)):
        ax.axis("off")
        if i < n:
            ax.imshow(imgs[i].permute(1, 2, 0).cpu().numpy(), interpolation="nearest")
            ax.set_title(labels[i], fontsize=6, color="tab:red" if labels[i].startswith("fast") else "tab:blue")
    fig.suptitle(f"policy camera frames at native {W}x{H} (red = fast route, blue = slow route)", fontsize=9)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "frames_grid.png", dpi=150)
    plt.close(fig)
    return out / "frames_grid.png"


def to_uint8(img: torch.Tensor) -> np.ndarray:
    """(3, H, W) in [0, 1] -> (H, W, 3) uint8."""
    return (img.clamp(0, 1).permute(1, 2, 0) * 255.0).round().to(torch.uint8).cpu().numpy()


class Overview:
    """Video frame: the maze from above, the flown trail, the drone, and the policy's own view."""

    def __init__(self, maze: MazeSpec, video: Mapping[str, Any], device: str | torch.device = "cpu"):
        self.width, self.height = (int(v) for v in video["resolution"])
        self.eye = [float(v) for v in video["overview_eye"]]
        self.rot = look_at(self.eye, video["overview_lookat"])
        self.scale = int(video["fpv_inset_scale"])
        # perimeter walls are hidden here only: from this angle they would cover the southern corridor
        cam = MazeCamera(maze, self.width, self.height, float(video["overview_hfov_deg"]),
                         clipping_range=(0.05, 200.0), device=device, hide_tags=("perimeter",))
        self.focal_px = cam.focal_px
        self.background = to_uint8(cam.view(self.eye, self.rot))   # static scene: rendered once

    def frame(self, trail: Sequence[Sequence[float]], fpv: Optional[torch.Tensor], label: str) -> np.ndarray:
        """``trail``: maze-local positions, newest last. ``fpv``: (3, h, w) policy image."""
        from PIL import Image, ImageDraw  # noqa: PLC0415

        img = Image.fromarray(self.background)
        draw = ImageDraw.Draw(img)
        if len(trail):
            uv = project(torch.tensor(trail, dtype=torch.float32), self.eye, self.rot, self.focal_px,
                         self.width, self.height).tolist()
            if len(uv) > 1:
                draw.line([tuple(p) for p in uv], fill=(25, 230, 255), width=3)
            u, v = uv[-1]
            draw.ellipse([u - 6, v - 6, u + 6, v + 6], fill=(255, 255, 255), outline=(0, 0, 0))
        if fpv is not None:
            small = Image.fromarray(to_uint8(fpv))
            inset = small.resize((small.width * self.scale, small.height * self.scale), Image.NEAREST)
            x = img.width - inset.width - 12
            draw.rectangle([x - 3, 9, x + inset.width + 2, 12 + inset.height], fill=(255, 255, 255))
            img.paste(inset, (x, 12))
            draw.text((x, 16 + inset.height), "policy camera", fill=(0, 0, 0))
        draw.text((12, 12), label, fill=(0, 0, 0))
        return np.asarray(img)
