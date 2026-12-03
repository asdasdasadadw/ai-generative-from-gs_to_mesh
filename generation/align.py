"""Fit a seven-parameter similarity pose to reserved fitting views of a generated mesh."""

import argparse
from itertools import product
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation
import torch
import trimesh
import nvdiffrast.torch as dr


ROOT = Path.cwd()
RES = 144


def fit_views(path):
    with np.load(path) as d:
        cameras = d["w2c"].copy()
        intrinsics = d["K"].copy()
        masks = d["mask"].copy().astype(bool)
        alpha = d["gs_alpha"].copy()
        depths = d["gs_depth"].copy().astype(np.float32)
        names = d["names"].tolist()
    Ks, target, depth_targets, valid_depths, points = [], [], [], [], []
    rng = np.random.default_rng(4321)
    for cam, K, mask, opacity, depth in zip(cameras, intrinsics, masks, alpha, depths):
        H, W = mask.shape
        valid = mask & (opacity > 127) & np.isfinite(depth) & (depth > 0)
        ys, xs = np.nonzero(mask)
        if not len(xs) or not valid.any():
            raise ValueError("Empty fit mask or depth")
        # Enlarge the mask crop 15% to expose silhouette mismatches just outside the subject.
        padx = max(2, round(0.15 * (xs.max() - xs.min() + 1)))
        pady = max(2, round(0.15 * (ys.max() - ys.min() + 1)))
        x0 = max(0, xs.min() - padx)
        x1 = min(W, xs.max() + padx + 1)
        y0 = max(0, ys.min() - pady)
        y1 = min(H, ys.max() + pady + 1)
        # Coordinate transform agrees with OpenCV's half-pixel center convention after resize.
        sx, sy = RES / (x1 - x0), RES / (y1 - y0)
        k = K.copy()
        k[0] *= sx
        k[1] *= sy
        k[0, 2] += sx * (0.5 - x0) - 0.5
        k[1, 2] += sy * (0.5 - y0) - 0.5
        Ks.append(k)

        def nearest(x):
            return cv2.resize(
                x[y0:y1, x0:x1].astype(np.float32),
                (RES, RES),
                interpolation=cv2.INTER_NEAREST,
            )

        target.append(nearest(mask))
        valid_depths.append(nearest(valid))
        depth_targets.append(nearest(np.where(valid, depth, 0)))
        yy, xx = np.nonzero(valid)
        choice = rng.choice(len(xx), size=min(5000, len(xx)), replace=False)
        d = depth[yy[choice], xx[choice], None]
        pixel = np.column_stack((xx[choice], yy[choice], np.ones(len(choice))))
        camera_xyz = (pixel @ np.linalg.inv(K).T) * d
        points.append((camera_xyz - cam[:3, 3]) @ cam[:3, :3])
    return (
        cameras,
        np.stack(Ks),
        np.stack(target),
        np.stack(depth_targets),
        np.stack(valid_depths),
        np.concatenate(points),
        names,
    )


def decimate(mesh, count):
    if len(mesh.faces) <= count:
        return mesh.copy()
    o = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices),
        o3d.utility.Vector3iVector(mesh.faces),
    )
    o = o.simplify_quadric_decimation(count)
    m = trimesh.Trimesh(
        vertices=np.asarray(o.vertices), faces=np.asarray(o.triangles), process=False
    )
    m.remove_unreferenced_vertices()
    return m


def incremental_rotation(a):
    x, y, z = a
    one = x * 0 + 1
    zero = x * 0
    cx, sx = x.cos(), x.sin()
    cy, sy = y.cos(), y.sin()
    cz, sz = z.cos(), z.sin()
    rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx]).reshape(3, 3)
    ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy]).reshape(3, 3)
    rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one]).reshape(3, 3)
    return rz @ ry @ rx


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--fit", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    start_all = time.perf_counter()
    fit_path = args.fit or ROOT / "data" / args.name / "fit.npz"
    out = args.out or ROOT / "gen" / args.name
    dev = "cuda"
    ctx = dr.RasterizeCudaContext()
    mesh = trimesh.load(out / "generated_raw.ply", force="mesh", process=False)
    lowres = decimate(mesh, 18000)
    dec = decimate(mesh, 50000)
    lo, hi = mesh.vertices.min(0), mesh.vertices.max(0)
    mid = (lo + hi) / 2
    rawunit = max(hi - lo)

    def T(x, dtype=torch.float32):
        return torch.as_tensor(x, device=dev, dtype=dtype)

    v = T((lowres.vertices - mid) / rawunit)
    f = T(lowres.faces, dtype=torch.int32).contiguous()
    cams, ks, targets, depths, valid, points, names = fit_views(fit_path)
    lo, hi = np.percentile(points, [1, 99], axis=0)
    center = (lo + hi) / 2
    unit = max(hi - lo)
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("Invalid fit-depth scene extent")
    C = T(center)
    R = T(cams[:, :3, :3])
    tr = T(cams[:, :3, 3])
    K = T(ks)
    gt, depths, valid = T(targets), T(depths), T(valid)

    def loss(w, detail=False):
        cam = w @ R.transpose(1, 2) + tr[:, None]
        p = cam @ K.transpose(1, 2)
        z = cam[:, :, 2]
        # x/y pixel centers -> clip; preserve perspective z for first-surface depth.
        clip = torch.stack(
            (
                2 * (p[:, :, 0] + 0.5 * z) / RES - z,
                2 * (p[:, :, 1] + 0.5 * z) / RES - z,
                1.00002 * z - 0.002,
                z,
            ),
            dim=-1,
        ).contiguous()
        rast, _ = dr.rasterize(ctx, clip, f, resolution=(RES, RES))
        occupied = (rast[..., 3:] > 0).float()
        alpha = dr.antialias(occupied, rast, clip, f)[..., 0].clamp(0, 1)
        zd, _ = dr.interpolate(z[..., None].contiguous(), rast, f)
        overlap = occupied[..., 0].detach() * valid
        silhouette = (
            (alpha - gt).square().sum((1, 2)) / gt.sum((1, 2)).clamp_min(1)
        ).mean()
        error = torch.abs(zd[..., 0] - depths) / unit
        d = (torch.minimum(error, torch.full_like(error, 0.60)) * overlap).sum(
            (1, 2)
        ) / overlap.sum((1, 2)).clamp_min(1)
        objective = silhouette + 1.0 * d.mean()
        if detail:
            a = alpha > 0.5
            b = gt > 0.5
            ious = ((a & b).sum((1, 2)) / (a | b).sum((1, 2))).cpu().numpy().tolist()
            return dict(
                objective=float(objective),
                fit_sil_iou=ious,
                fit_mean_iou=float(np.mean(ious)),
                fit_camera_depth_clipped_mae_norm=d.cpu().numpy().tolist(),
            )
        return objective

    all_states = []
    candidates = []
    for mat, angle in product(Rotation.create_group("O").as_matrix(), (0, 30, 60)):
        yaw = Rotation.from_euler("z", angle, degrees=True).as_matrix()
        candidates.append(yaw @ mat)
    with torch.no_grad():
        for i, mat in enumerate(candidates):
            w = (v @ T(mat).T) * unit + C
            all_states.append((float(loss(w)), i))
    best = None
    history = []
    for _, idx in sorted(all_states)[:4]:
        rot0 = T(candidates[idx])
        p = torch.nn.Parameter(torch.zeros(7, device=dev))
        opt = torch.optim.Adam([p], lr=0.015)

        def transform():
            rot = incremental_rotation(p[:3]) @ rot0
            scale = unit * torch.exp(p[3].clamp(-1.25, 1.25))
            translation = C + unit * p[4:]
            return rot, scale, translation

        best_local = None
        for step in range(111):
            rot, scale, translation = transform()
            objective = loss((v @ rot.T) * scale + translation)
            item = float(objective.detach())
            if best_local is None or item < best_local[0]:
                best_local = (
                    item,
                    rot.detach().cpu().numpy().copy(),
                    float(scale.detach()),
                    translation.detach().cpu().numpy().copy(),
                )
            if step == 110:
                break
            if step == 75:
                opt.param_groups[0]["lr"] = 0.004
            opt.zero_grad(set_to_none=True)
            objective.backward()
            opt.step()
        history.append(dict(coarse_index=idx, best_loss=best_local[0]))
        if best is None or best_local[0] < best[0]:
            best = best_local
    _, rot, scale, translation = best
    pose = np.eye(4)
    pose[:3, :3] = rot * scale / rawunit
    pose[:3, 3] = translation - pose[:3, :3] @ mid
    with torch.no_grad():
        scores = loss(v @ T(rot).T * scale + T(translation), detail=True)
    dec.apply_transform(pose)
    dec.export(out / "base_aligned.ply")
    report = dict(
        case=args.name,
        fit_names=names,
        fit_npz_sha256=hashlib.sha256(fit_path.read_bytes()).hexdigest(),
        fit_views=len(names),
        coordinate_system="normalized GS, Z up; homogeneous T maps raw xyz to canonical GS xyz",
        raw_to_canonical=pose.tolist(),
        dof="isotropic-scale proper rotation translation",
        input_faces=len(mesh.faces),
        optimization_faces=len(lowres.faces),
        output_faces=len(dec.faces),
        initial_scale_from_fit_depth=unit,
        hypotheses=len(candidates),
        optimizations=history,
        timing_s=time.perf_counter() - start_all,
        **scores,
    )
    (out / "pose.json").write_text(json.dumps(report, indent=2))
    print(
        "ALIGNED",
        args.name,
        len(dec.faces),
        report["fit_mean_iou"],
        report["timing_s"],
        flush=True,
    )


if __name__ == "__main__":
    main()
