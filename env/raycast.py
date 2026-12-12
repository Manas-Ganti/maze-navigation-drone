"""The policy's camera: a batched pinhole ray-caster over the maze primitives. PURE torch.

Replaces Isaac's TiledCamera, whose RTX renderer segfaults at start-up on ARC's
L40S nodes (driver 595). Every maze is boxes and vertical cylinders, so each
pixel is an exact ray/primitive intersection against the same list PhysX is
built from (``MazeSpec.scene_primitives``). It runs on whatever device the env
uses; no display, no Omniverse.

Images are flat-shaded RGB in [0, 1]: primitive colour times a fixed
directional term. No textures, shadows, anti-aliasing or motion blur.

Frames: everything is maze-local. The camera looks along body +x with +y left
and +z up (Isaac's "world" camera convention).
"""

from __future__ import annotations

import math
from typing import Any, List, Mapping, Sequence, Tuple

import torch

from maze.spec import MazeSpec, Primitive

_INF = float("inf")
_EPS = 1e-8


def _nonzero(d: torch.Tensor) -> torch.Tensor:
    """Keep ray components away from 0 so slab divisions stay finite."""
    return torch.where(d.abs() < _EPS, torch.full_like(d, _EPS), d)


class MazeCamera:
    def __init__(
        self,
        spec: MazeSpec,
        width: int,
        height: int,
        hfov_deg: float,
        offset_pos: Sequence[float] = (0.0, 0.0, 0.0),
        clipping_range: Sequence[float] = (0.05, 40.0),
        sky_color: Sequence[float] = (0.75, 0.80, 0.90),
        ambient: float = 0.55,
        diffuse: float = 0.30,
        sun_dir: Sequence[float] = (0.45, 0.70, 0.55),
        device: str | torch.device = "cpu",
        chunk_rays: int = 1 << 18,
        hide_tags: Sequence[str] = (),
    ):
        self.width, self.height = int(width), int(height)
        self.device = torch.device(device)
        self.near, self.far = float(clipping_range[0]), float(clipping_range[1])
        self.ambient, self.diffuse = float(ambient), float(diffuse)
        self.chunk_rays = int(chunk_rays)
        f32 = dict(dtype=torch.float32, device=self.device)
        self.offset = torch.tensor(list(offset_pos), **f32)
        self.sky = torch.tensor(list(sky_color), **f32)
        sun = torch.tensor(list(sun_dir), **f32)
        self.sun = sun / sun.norm()

        # square pixels: one focal length in pixel units for both axes
        f = (self.width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        self.focal_px = f
        u = (torch.arange(self.width, **f32) + 0.5 - self.width / 2.0) / f
        v = (torch.arange(self.height, **f32) + 0.5 - self.height / 2.0) / f
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        dirs = torch.stack([torch.ones_like(uu), -uu, -vv], dim=-1).reshape(-1, 3)
        self.dirs_cam = dirs / dirs.norm(dim=-1, keepdim=True)   # (H*W, 3)

        self._set_scene([p for p in spec.scene_primitives() if p.tag not in hide_tags])

    @classmethod
    def from_config(cls, spec: MazeSpec, cam: Mapping[str, Any], device: str | torch.device) -> "MazeCamera":
        hfov = 2.0 * math.degrees(math.atan(float(cam["horizontal_aperture"]) / (2.0 * float(cam["focal_length"]))))
        return cls(spec, cam["width"], cam["height"], hfov, cam["offset_pos"], cam["clipping_range"],
                   cam["sky_color"], cam["ambient"], cam["diffuse"], cam["sun_dir"], device=device)

    def _set_scene(self, prims: List[Primitive]) -> None:
        f32 = dict(dtype=torch.float32, device=self.device)
        boxes = [p for p in prims if p.type == "box"]
        cyls = [p for p in prims if p.type == "cylinder"]
        self.box_c = torch.tensor([p.pos for p in boxes], **f32).reshape(-1, 3)
        self.box_h = torch.tensor([p.half_extents for p in boxes], **f32).reshape(-1, 3)
        yaw = torch.tensor([math.radians(p.yaw_deg) for p in boxes], **f32)
        self.box_cos, self.box_sin = torch.cos(yaw), torch.sin(yaw)
        self.cyl_c = torch.tensor([p.pos for p in cyls], **f32).reshape(-1, 3)
        self.cyl_r = torch.tensor([p.radius for p in cyls], **f32)
        self.cyl_hh = torch.tensor([p.height / 2.0 for p in cyls], **f32)
        self.colors = torch.tensor([p.color for p in boxes + cyls], **f32).reshape(-1, 3)

    # ------------------------------------------------------------------
    def _to_box(self, v: torch.Tensor) -> torch.Tensor:
        """(..., B, 3) world-axis vectors -> each box's own frame (rotate by -yaw)."""
        x = self.box_cos * v[..., 0] + self.box_sin * v[..., 1]
        y = -self.box_sin * v[..., 0] + self.box_cos * v[..., 1]
        return torch.stack([x, y, v[..., 2].expand_as(x)], dim=-1)

    def _first_hit(self, t_in: torch.Tensor, t_out: torch.Tensor) -> torch.Tensor:
        """Entry distance, or the exit if the ray starts inside; inf on a miss."""
        t = torch.where(t_in >= self.near, t_in, t_out)
        ok = (t_out >= t_in) & (t >= self.near) & (t <= self.far)
        return torch.where(ok, t, torch.full_like(t, _INF))

    def _box_hits(self, o: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        ob = self._to_box(o[:, None, :] - self.box_c[None])            # (R, B, 3)
        db = _nonzero(self._to_box(d[:, None, :]))
        t1 = (-self.box_h[None] - ob) / db
        t2 = (self.box_h[None] - ob) / db
        return self._first_hit(torch.minimum(t1, t2).amax(dim=-1), torch.maximum(t1, t2).amin(dim=-1))

    def _cylinder_hits(self, o: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        rel = o[:, None, :] - self.cyl_c[None]                          # (R, C, 3)
        d = d[:, None, :]
        a = (d[..., 0] ** 2 + d[..., 1] ** 2).clamp(min=_EPS)
        b = rel[..., 0] * d[..., 0] + rel[..., 1] * d[..., 1]
        c = rel[..., 0] ** 2 + rel[..., 1] ** 2 - self.cyl_r[None] ** 2
        disc = b * b - a * c
        root = disc.clamp(min=0.0).sqrt()
        dz = _nonzero(d[..., 2])
        z1 = (-self.cyl_hh[None] - rel[..., 2]) / dz
        z2 = (self.cyl_hh[None] - rel[..., 2]) / dz
        t_in = torch.maximum((-b - root) / a, torch.minimum(z1, z2))
        t_out = torch.minimum((-b + root) / a, torch.maximum(z1, z2))
        t = self._first_hit(t_in, t_out)
        return torch.where(disc > 0.0, t, torch.full_like(t, _INF))

    def raycast(self, origins: torch.Tensor, dirs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(R, 3) origins and unit directions -> (distance (R,), primitive index (R,)).
        Distance is inf where the ray hits nothing within the clipping range."""
        parts = []
        if self.box_c.shape[0]:
            parts.append(self._box_hits(origins, dirs))
        if self.cyl_c.shape[0]:
            parts.append(self._cylinder_hits(origins, dirs))
        t, idx = torch.cat(parts, dim=-1).min(dim=-1)
        return t, idx

    def _normals(self, points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        n_box = self.box_c.shape[0]
        out = torch.zeros_like(points)
        is_box = idx < n_box
        if bool(is_box.any()):
            i = idx[is_box]
            rel = points[is_box] - self.box_c[i]
            cos, sin = self.box_cos[i], self.box_sin[i]
            local = torch.stack([cos * rel[:, 0] + sin * rel[:, 1], -sin * rel[:, 0] + cos * rel[:, 1], rel[:, 2]], -1)
            axis = (local.abs() / self.box_h[i]).argmax(dim=-1, keepdim=True)
            n = torch.zeros_like(local).scatter_(1, axis, torch.sign(local.gather(1, axis)))
            out[is_box] = torch.stack([cos * n[:, 0] - sin * n[:, 1], sin * n[:, 0] + cos * n[:, 1], n[:, 2]], -1)
        if bool((~is_box).any()):
            i = idx[~is_box] - n_box
            rel = points[~is_box] - self.cyl_c[i]
            radial = torch.linalg.norm(rel[:, :2], dim=-1)
            cap = (rel[:, 2].abs() / self.cyl_hh[i]) > (radial / self.cyl_r[i])
            side = torch.cat([rel[:, :2] / radial.clamp(min=_EPS)[:, None], torch.zeros_like(radial)[:, None]], -1)
            top = torch.zeros_like(rel)
            top[:, 2] = torch.sign(rel[:, 2])
            out[~is_box] = torch.where(cap[:, None], top, side)
        return out

    def shade(self, origins: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
        """(R, 3) rays -> (R, 3) RGB in [0, 1]."""
        out = []
        for o, d in zip(origins.split(self.chunk_rays), dirs.split(self.chunk_rays)):
            t, idx = self.raycast(o, d)
            hit = torch.isfinite(t)
            points = o + d * torch.where(hit, t, torch.zeros_like(t))[:, None]
            light = self.ambient + self.diffuse * (self._normals(points, idx) @ self.sun)
            rgb = (self.colors[idx] * light[:, None]).clamp(0.0, 1.0)
            out.append(torch.where(hit[:, None], rgb, self.sky))
        return torch.cat(out)

    def view(self, eye: Sequence[float], rot: torch.Tensor) -> torch.Tensor:
        """One image (3, H, W) from a fixed viewpoint with camera->world rotation ``rot``."""
        dirs = self.dirs_cam @ rot.to(self.device, torch.float32).T
        origins = torch.tensor(list(eye), dtype=torch.float32, device=self.device).expand_as(dirs)
        return self.shade(origins, dirs).reshape(self.height, self.width, 3).permute(2, 0, 1)

    def render(self, pos: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
        """Drone positions (N, 3) and body->world rotations (N, 3, 3) -> (N, 3, H, W)."""
        pos = pos.to(self.device, torch.float32)
        rot = rot.to(self.device, torch.float32)
        n, p = pos.shape[0], self.dirs_cam.shape[0]
        origins = pos + rot @ self.offset
        dirs = torch.einsum("nij,pj->npi", rot, self.dirs_cam).reshape(n * p, 3)
        rgb = self.shade(origins.repeat_interleave(p, dim=0), dirs)
        return rgb.reshape(n, self.height, self.width, 3).permute(0, 3, 1, 2)


# ----------------------------------------------------------------------
# Fixed viewpoint (videos)
# ----------------------------------------------------------------------
def look_at(eye: Sequence[float], target: Sequence[float]) -> torch.Tensor:
    """(3, 3) camera->world rotation: x toward ``target``, y left, z up."""
    fwd = torch.tensor(list(target), dtype=torch.float32) - torch.tensor(list(eye), dtype=torch.float32)
    fwd = fwd / fwd.norm()
    left = torch.linalg.cross(torch.tensor([0.0, 0.0, 1.0]), fwd)
    left = left / left.norm()
    return torch.stack([fwd, left, torch.linalg.cross(fwd, left)], dim=1)


def project(points: torch.Tensor, eye: Sequence[float], rot: torch.Tensor, focal_px: float,
            width: int, height: int) -> torch.Tensor:
    """World points (K, 3) -> pixel (u, v) (K, 2) for a camera at ``eye`` with rotation ``rot``.
    Points behind the camera come back as NaN."""
    rel = (points.to(torch.float32).cpu() - torch.tensor(list(eye), dtype=torch.float32)) @ rot.cpu()
    depth = torch.where(rel[:, 0] > 1e-3, rel[:, 0], torch.full_like(rel[:, 0], float("nan")))
    return torch.stack([width / 2.0 - focal_px * rel[:, 1] / depth, height / 2.0 - focal_px * rel[:, 2] / depth], -1)
