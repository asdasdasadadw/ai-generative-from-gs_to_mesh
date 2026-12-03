"""Independent common-view evaluation of an aligned mesh and its refinements.

Usage: python evaluate.py --case books --method base=... --method nearest=... --method bounded=...
Input convention: world to OpenCV cameras, z forward in normalized object units.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import trimesh


def rays_for(k, world_to_camera, height, width):
    R, t = world_to_camera[:3, :3], world_to_camera[:3, 3]
    if not (
        np.allclose(R.T @ R, np.eye(3), atol=0.002)
        and abs(np.linalg.det(R) - 1) < 0.002
    ):
        raise ValueError("w2c rotation must be a rigid right-handed OpenCV rotation.")
    y, x = np.indices((height, width))
    pixel = np.stack([x, y, np.ones_like(x)], axis=-1)
    dirs = pixel @ np.linalg.inv(k).T
    dirs /= dirs[..., 2:3]
    world_dirs = dirs @ R
    eye = -R.T @ t
    return np.concatenate(
        [np.broadcast_to(eye, world_dirs.shape), world_dirs], axis=-1
    ).astype(np.float32)


def make_scene(mesh):
    scene = o3d.t.geometry.RaycastingScene(nthreads=3)
    scene.add_triangles(
        o3d.core.Tensor(np.ascontiguousarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.ascontiguousarray(mesh.faces, dtype=np.uint32)),
    )
    return scene


def edge(mask):
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def silhouette_scores(pred, mask):
    intersection = int((pred & mask).sum())
    rec = intersection / max(1, int(mask.sum()))
    prec = intersection / max(1, int(pred.sum()))
    gt_edge, pred_edge = edge(mask), edge(pred)
    boundary_f, boundary_mean = 0.0, None
    if gt_edge.any() and pred_edge.any():
        from_pred = ndimage.distance_transform_edt(~gt_edge)[pred_edge]
        from_ref = ndimage.distance_transform_edt(~pred_edge)[gt_edge]
        bprec, brec = (from_pred <= 2).mean(), (from_ref <= 2).mean()
        boundary_f = float(2 * bprec * brec / max(1e-15, bprec + brec))
        boundary_mean = float((from_pred.mean() + from_ref.mean()) * 0.5)
    return dict(
        iou=intersection / max(1, int((pred | mask).sum())),
        recall=rec,
        precision=prec,
        boundary_f1_2px=boundary_f,
        boundary_mean_px=boundary_mean,
    )
