import math

import pytest
import torch

from drone.math3d import quat_from_yaw, quat_to_rotmat
from env.raycast import MazeCamera, look_at, project
from maze.geometry import MazeGeometry
from maze.spec import Primitive, load_maze, maze_from_dict

MAZES = ["configs/mazes/maze_a_window.yaml", "configs/mazes/maze_b_overpass.yaml",
         "configs/mazes/maze_c_slalom.yaml"]
RED, GREEN = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)


def room(*prims):
    route = {"design_speed_mps": 1.0, "waypoints": [[1, 1, 1], [9, 9, 1]],
             "signature": [{"pos": [5, 5, 1], "size": [1, 1, 1]}]}
    return maze_from_dict({
        "name": "room", "bounds": [10, 10, 5], "start": {"pos": [1, 1, 1]},
        "goal": {"pos": [9, 9, 1], "radius": 0.5}, "primitives": list(prims),
        "routes": {"fast": dict(route), "slow": dict(route)},
    })


def box(name, pos, size, color=RED, **kw):
    return {"id": name, "type": "box", "pos": pos, "size": size, "color": list(color), **kw}


def cast(cam, origin, direction):
    d = torch.tensor([direction], dtype=torch.float32)
    t, idx = cam.raycast(torch.tensor([origin], dtype=torch.float32), d / d.norm())
    return t.item(), idx.item()


def render(cam, pos, yaw):
    R = quat_to_rotmat(quat_from_yaw(torch.tensor([yaw], dtype=torch.float32)))
    return cam.render(torch.tensor([pos], dtype=torch.float32), R)[0]


def test_distance_to_box_cylinder_floor_and_yawed_box():
    pillar = {"id": "p", "type": "cylinder", "pos": [5, 8, 1], "radius": 0.5, "height": 2.0}
    cam = MazeCamera(room(box("w", [6, 5, 2], [0.4, 2, 4]), pillar,
                          box("diag", [2, 5, 2], [1, 1, 4], yaw_deg=45.0)), 8, 8, 90.0)
    assert cast(cam, [4, 5, 1], [1, 0, 0])[0] == pytest.approx(1.8, abs=1e-4)
    assert cast(cam, [5, 6, 1], [0, 1, 0])[0] == pytest.approx(1.5, abs=1e-4)
    assert cast(cam, [4, 2, 1], [0, 0, -1])[0] == pytest.approx(1.0, abs=1e-4)
    # the 45-degree box presents its corner, sqrt(2)/2 from its centre
    assert cast(cam, [4, 5, 1], [-1, 0, 0])[0] == pytest.approx(2 - math.sqrt(0.5), abs=1e-4)
    # looking down onto the cylinder cap
    assert cast(cam, [5, 8, 4], [0, 0, -1])[0] == pytest.approx(2.0, abs=1e-4)


def test_image_orientation_left_is_left_and_up_is_up():
    # camera at (2,5,2) facing +x: +y is on its LEFT; a low green block is in the BOTTOM half
    cam = MazeCamera(room(box("left", [5, 6.5, 2.5], [0.3, 1, 5], RED),
                          box("low", [5, 4.0, 0.5], [0.3, 1, 1], GREEN)), 64, 64, 90.0)
    img = render(cam, [2, 5, 2], 0.0)
    red = ((img[0] > 0.3) & (img[1] < 0.1) & (img[2] < 0.1)).nonzero().float()
    green = ((img[1] > 0.3) & (img[0] < 0.1) & (img[2] < 0.1)).nonzero().float()
    assert red[:, 1].mean() < 32      # column: left half
    assert green[:, 1].mean() > 32    # column: right half
    assert green[:, 0].mean() > 32    # row: below the horizon


def test_turning_the_drone_turns_the_view():
    cam = MazeCamera(room(box("north", [5, 7, 2.5], [1, 0.3, 5], RED)), 32, 32, 90.0)
    centre = lambda img: img[:, 16, 16]   # noqa: E731
    facing, away = centre(render(cam, [5, 5, 2], math.pi / 2)), centre(render(cam, [5, 5, 2], -math.pi / 2))
    assert facing[0] > 0.3 and facing[1] < 0.1
    assert not torch.allclose(facing, away)


@pytest.mark.parametrize("path", MAZES)
def test_hits_lie_on_the_collision_geometry(path):
    """The camera must agree with the collision ground truth: every ray hit is on a
    surface, and nothing solid lies between the eye and the hit."""
    maze = load_maze(path)
    cam = MazeCamera(maze, 8, 8, 90.0)
    geom = MazeGeometry(maze)
    torch.manual_seed(0)
    origins = torch.rand(4000, 3) * torch.tensor(maze.bounds)
    origins = origins[geom.clearance(origins) > 0.2][:400]
    dirs = torch.randn(len(origins), 3)
    dirs /= dirs.norm(dim=-1, keepdim=True)
    t, idx = cam.raycast(origins, dirs)
    decor = {i for i, p in enumerate(sorted(maze.scene_primitives(), key=lambda p: p.type)) if not p.collision}
    solid = torch.tensor([i not in decor for i in idx.tolist()]) & torch.isfinite(t)
    assert solid.sum() > 200
    hits = origins[solid] + dirs[solid] * t[solid, None]
    assert geom.clearance(hits).abs().max() < 1e-3
    s = torch.linspace(0.0, 0.999, 200)
    along = origins[solid, None, :] + dirs[solid, None, :] * (t[solid, None] * s[None, :])[..., None]
    assert geom.clearance(along.reshape(-1, 3)).min() > -1e-3


def test_chunked_rendering_matches_unchunked():
    maze = load_maze(MAZES[0])
    a = MazeCamera(maze, 16, 16, 90.0)
    b = MazeCamera(maze, 16, 16, 90.0, chunk_rays=100)
    pos = torch.tensor([[2.0, 10.0, 1.2], [9.0, 10.0, 1.3], [14.0, 2.0, 1.2]])
    R = quat_to_rotmat(quat_from_yaw(torch.tensor([0.0, 0.5, 2.0])))
    assert torch.equal(a.render(pos, R), b.render(pos, R))


def test_overview_projection_matches_rays():
    cam = MazeCamera(room(), 96, 54, 60.0)
    eye, target = [5.0, -4.0, 30.0], [5.0, 5.0, 0.0]
    R = look_at(eye, target)
    uv = project(torch.tensor([target, [8.0, 5.0, 0.0]]), eye, R, cam.focal_px, 96, 54)
    assert uv[0].tolist() == pytest.approx([48.0, 27.0], abs=1e-3)
    assert uv[1, 0] > 48.0             # +x (east) is on the right of a south-side view


def test_scene_includes_floor_pads_and_perimeter():
    names = {p.id for p in load_maze(MAZES[0]).scene_primitives()}
    assert {"floor", "start_pad", "goal_pad", "perim_n", "divider_s"} <= names
    assert isinstance(load_maze(MAZES[0]).scene_primitives()[0], Primitive)


def test_video_frame_draws_trail_and_policy_view():
    from eval.frames import Overview
    from training.config import load_yaml

    video = load_yaml("configs/train.yaml")["video"]
    ov = Overview(load_maze(MAZES[0]), video)
    frame = ov.frame([[2.0, 10.0, 1.2], [9.0, 10.0, 1.3]], torch.zeros(3, 64, 64), "t")
    assert frame.shape == (video["resolution"][1], video["resolution"][0], 3)
    assert (frame != ov.background).any()
