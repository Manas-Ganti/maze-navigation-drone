"""Render the policy's camera along both routes of every maze, on a laptop (6.6).

    python tools/preview_camera.py                 # -> results/maze_checks/<maze>/frames_grid.png
    python tools/preview_camera.py --set camera.width=96 --set camera.height=96
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drone.math3d import quat_from_yaw, quat_to_rotmat  # noqa: E402
from env.raycast import MazeCamera  # noqa: E402
from eval.frames import route_views, save_frame_grid  # noqa: E402
from maze.spec import load_maze  # noqa: E402
from training.config import apply_overrides, load_yaml  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--views", type=int, default=32)
    ap.add_argument("--out", default="results/maze_checks")
    args = ap.parse_args()
    data = apply_overrides(load_yaml(args.config), args.set)

    for path in sorted(Path("configs/mazes").glob("*.yaml")):
        maze = load_maze(path)
        cam = MazeCamera.from_config(maze, data["camera"], "cpu")
        pos, yaw, labels = route_views(maze, args.views)
        imgs = cam.render(pos, quat_to_rotmat(quat_from_yaw(yaw)))
        print(save_frame_grid(imgs, labels, Path(args.out) / maze.name))


if __name__ == "__main__":
    main()
