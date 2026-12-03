"""Apply saved cubic displacement grids in the original aligned coordinate frame."""

import argparse
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import map_coordinates


def apply(v, o, h, g):
    q = ((v - o) / h).T
    return v + np.column_stack(
        [
            map_coordinates(g[..., j], q, order=3, prefilter=False, mode="nearest")
            for j in range(3)
        ]
    )


def rotate(mesh, sign):
    return mesh.apply_transform(
        trimesh.transformations.rotation_matrix(sign * np.pi / 2, [1, 0, 0])
    )


def export(mesh, out):
    out.mkdir(parents=True, exist_ok=True)
    mesh.export(out / "refined.ply")
    gray = rotate(mesh.copy(), -1)
    gray.visual.vertex_colors = np.tile([177, 184, 193, 255], (len(gray.vertices), 1))
    gray.export(out / "refined.glb")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--viewer-y-up",
        action="store_true",
        help="Undo the viewer rotation on the input",
    )
    p.add_argument("grids", nargs="+", type=Path)
    a = p.parse_args()
    mesh = trimesh.load(a.mesh, force="mesh", process=False)
    if a.viewer_y_up:
        rotate(mesh, 1)
    for path in a.grids:
        with np.load(path, allow_pickle=False) as grid:
            mesh.vertices = apply(mesh.vertices, grid["o"], grid["h"], grid["g"])
    export(mesh, a.out)


if __name__ == "__main__":
    main()
