"""Fit-only multi-camera vertex colors. Inputs share the normalized scene coordinate system."""

import argparse
import json
import struct
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy import ndimage as nd
from scipy import sparse
from scipy.spatial import cKDTree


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
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene(nthreads=3)
    scene.add_triangles(
        o3d.core.Tensor(np.ascontiguousarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.ascontiguousarray(mesh.faces, dtype=np.uint32)),
    )
    return scene


def unit(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=1, keepdims=True))


def remap(a, x, y):
    shape = x.shape
    return nd.map_coordinates(
        a, [y.ravel(), x.ravel()], order=1, mode="nearest"
    ).reshape(shape)


def sd(mask):
    return (
        cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5)
        - cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5)
    ).astype("f")


def flow(a, b):
    # Fit smooth image-space offsets to silhouette distances. Mesh coordinates stay fixed.
    y, x = np.indices(a.shape, dtype="f")
    u = np.zeros_like(x)
    v = u.copy()
    for sig, n in [(15, 22), (8, 16), (4, 12)]:
        l = cv2.GaussianBlur(a, (0, 0), sig * 0.4)
        r = cv2.GaussianBlur(b, (0, 0), sig * 0.4)
        gy, gx = np.gradient(r)
        for _ in range(n):
            sample = lambda z, u=u, v=v: cv2.remap(
                z, x + u, y + v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            dx, dy = sample(gx), sample(gy)
            e = l - sample(r)
            diff = e / (dx * dx + dy * dy + e * e / 16 + 0.05) * np.exp(-abs(l) / 45)
            blur = lambda z, s: cv2.GaussianBlur(z, (0, 0), s)
            u = blur(u + blur(dx * diff, sig), 1.6)
            v = blur(v + blur(dy * diff, sig), 1.6)
    return u, v


def smooth(A, x, n):
    for _ in range(n):
        x = 0.16 * x + 0.84 * (A @ x)
    return x


def gather(f, med, m, A, out):
    import open3d as o3d

    V = np.asarray(m.vertices)
    Nsoft = unit(smooth(A, np.asarray(m.vertex_normals), 45))
    S = make_scene(m)
    names = list(med["names"].astype(str))
    colors = []
    weights = []
    sheets = []
    if not len(f["names"]) or len(set(names)) != len(names):
        raise ValueError("Need fit views and unique photo names")
    # Match exposure toward this object's observed median. Do not force all materials to middle gray.
    luma = np.array([0.2126, 0.7152, 0.0722], dtype="f")
    mids = np.array(
        [
            np.median((im @ luma)[mask.astype(bool)]) if mask.any() else np.nan
            for im, mask in zip(f["rgb"], f["mask"])
        ]
    )
    ok = np.isfinite(mids) & (f["reliability"] > 0)
    if not ok.any():
        raise ValueError("No usable fit views")
    med_lum = np.median(mids[ok])
    print("target luma", med_lum)
    for i, name in enumerate(f["names"].astype(str)):
        if not ok[i]:
            continue
        K, T = f["K"][i], f["w2c"][i]
        mask = f["mask"][i].astype(bool)
        h, w = mask.shape
        photo = med["gt_" + str(names.index(str(name)))].astype("f")
        if photo.ndim != 3 or photo.shape[-1] != 3 or not mask.any():
            raise ValueError(f"Expected RGB photo and nonempty mask for {name}")
        rays = rays_for(K, T, h, w)
        hit = (
            S.cast_rays(o3d.core.Tensor(rays), nthreads=3)["t_hit"]
            .numpy()
            .reshape(h, w)
        )
        a = sd(np.isfinite(hit))
        b = sd(mask)
        u, v = flow(a, b)
        c = -T[:3, :3].T @ T[:3, 3]
        direction = unit(c - V)
        cos = (Nsoft * direction).sum(1)
        z = (V @ T[:3, :3].T + T[:3, 3]) @ K.T
        x, y = z[:, 0] / z[:, 2], z[:, 1] / z[:, 2]
        du, dv = remap(u, x, y), remap(v, x, y)
        drift = np.hypot(du, dv)
        xx = x + du
        yy = y + dv
        dist = remap(b, xx, yy)
        ray = np.c_[np.broadcast_to(c, V.shape), V - c].astype("f")
        depth = S.cast_rays(o3d.core.Tensor(ray), nthreads=3)["t_hit"].numpy()
        vis = (
            (z[:, 2] > 0)
            & (depth > 0.996)
            & (x > 0)
            & (x < w - 1)
            & (y > 0)
            & (y < h - 1)
            & (xx > 2)
            & (xx < w - 3)
            & (yy > 2)
            & (yy < h - 3)
            & (dist > 1.5)
            & (cos > 0.08)
        )
        dz = abs(remap(f["gs_depth"][i], xx, yy) - z[:, 2])
        alpha = remap(f["gs_alpha"][i].astype("f"), xx, yy) / 255.0
        vis &= (dz < 0.19) & (alpha > 0.18)
        # Penalize extreme image-space correction and low-confidence evidence.
        evidence = f["reliability"][i] * np.sqrt(alpha) / (1 + (drift / 10.0) ** 2)
        # Normalize broad illumination differences without smoothing engraved detail.
        obj = cv2.resize(
            mask.astype("uint8"), photo.shape[1::-1], interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        preview = (
            f["rgb"][i].copy()
            if "rgb" in f
            else cv2.resize(photo, (w, h)).astype(np.uint8)
        )
        lum = photo @ np.array([0.2126, 0.7152, 0.0722], dtype="f")
        mid = np.median(lum[obj])
        gain = np.clip(med_lum / max(mid, 1), 0.75, 1.30) ** 0.58
        low = cv2.GaussianBlur(lum, (0, 0), 2.1)
        photo = (photo + 0.45 * (lum - low)[:, :, None]) * gain
        rgb = np.stack(
            [
                remap(
                    ch,
                    (xx + 0.5) * photo.shape[1] / w - 0.5,
                    (yy + 0.5) * photo.shape[0] / h - 0.5,
                )
                for ch in photo.transpose(2, 0, 1)
            ],
            1,
        )
        # Keep saturated edge colors of the object. Visibility and depth drive rejection.
        q = evidence * (
            np.maximum(cos, 0) ** 6
            * np.clip(dist / 8, 0.05, 1) ** 0.7
            / (1 + (dz / 0.075) ** 2)
            / (np.maximum(z[:, 2], 1e-8) ** 1.2)
        )
        colors.append(rgb)
        weights.append(np.where(vis, q, 0))
        preview[np.abs(a) < 1.6] = [255, 85, 15]
        sheets.append(preview)
        print(name, int(vis.sum()), mid, flush=True)

    cols = min(4, len(sheets))
    sheets.extend([np.zeros_like(sheets[0])] * (-len(sheets) % cols))
    panel = np.vstack(
        [np.hstack(sheets[j : j + cols]) for j in range(0, len(sheets), cols)]
    )
    if not cv2.imwrite(str(out / "overlay.jpg"), panel[:, :, ::-1]):
        raise OSError("Could not write overlay.jpg")
    return np.array(colors), np.array(weights, dtype="f")


def bake(m, A, rgb, w):
    V = np.asarray(m.vertices)
    score = smooth(A, w.T, 36).T
    # Favor a small set of views which together see most of the surface.
    # This discourages changing source camera in the middle of text or facial features.
    utility = np.minimum(
        1.0, score / np.maximum(1e-9, score.max(0, keepdims=True)) / 0.8
    )
    area = m.area_faces
    mass = np.bincount(
        m.faces.ravel(), np.repeat(area / 3, 3), minlength=len(m.vertices)
    )
    bonus = np.ones(len(w))
    for factor in [8.0, 3.0, 1.9, 1.35]:
        gain = utility @ mass
        gain[bonus > 1] = -1
        k = int(np.argmax(gain))
        if gain[k] <= 0:
            break
        bonus[k] = factor
        mass *= 1 - utility[k]
    print("view preference", bonus, flush=True)
    score = score / np.maximum(1e-9, score.max(0, keepdims=True))
    w = (w > 0) * (w**0.28) * (score**0.84 * bonus[:, None]) ** 3.3
    w /= np.maximum(w.sum(0), 1e-25)
    valid = w.sum(0) > 0.9
    col = (w[:, :, None] * rgb).sum(0)
    col = np.clip(col, 0, 255)
    # Extend neighboring colors along the mesh in unobserved regions.
    if not valid.any():
        raise ValueError("No visible vertices. Check pose, scale and masks.")
    # Extend low frequencies only. Carry a normalized diffusion of observed
    # colors over the surface so missing areas do not copy isolated dark details.
    mass = valid.astype("f")[:, None]
    weighted = smooth(A, np.concatenate([col, mass], 1).astype("f"), 55)
    local = weighted[:, :3] / np.maximum(1e-8, weighted[:, 3:4])
    nn = cKDTree(V[valid]).query(V[~valid], k=1)[1]
    col[~valid] = local[valid][nn]
    close = (~valid) & (weighted[:, 3] > 0.005)
    col[close] = local[close]
    idx = np.flatnonzero(~valid)
    B = A[idx]
    linked = np.asarray(B.sum(1)).ravel() > 0
    B = B[linked]
    idx = idx[linked]
    for _ in range(180):
        col[idx] = 0.95 * (B @ col) + 0.05 * col[idx]
    col = 0.9 * col + 0.1 * (A @ col)
    col = np.clip(col, 0, 255) / 255
    linear = np.where(col <= 0.04045, col / 12.92, ((col + 0.055) / 1.055) ** 2.4)
    rgba = np.c_[np.rint(linear * 255), np.full(len(V), 255)].astype("uint8")

    return rgba, valid


def export(m, rgba, out):
    # Change axes exactly once when converting the fitted Z-up PLY to glTF.
    b = m.copy()
    b.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    b.visual = trimesh.visual.ColorVisuals(mesh=b, vertex_colors=rgba)
    raw = b.export(file_type="glb")
    size = struct.unpack_from("<I", raw, 12)[0]
    g = json.loads(raw[20 : 20 + size])
    data = raw[28 + size :]
    prim = g["meshes"][0]["primitives"][0]
    g["materials"] = [
        {
            "name": "Observed colors",
            "doubleSided": True,
            "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.72},
        }
    ]
    prim["material"] = 0
    meta = json.dumps(g, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 4)

    out.write_bytes(
        struct.pack(
            "<4sIIII", b"glTF", 2, 28 + len(meta) + len(data), len(meta), 0x4E4F534A
        )
        + meta
        + struct.pack("<II", len(data), 0x004E4942)
        + data
    )
    painted = trimesh.load(out, force="mesh", process=False)
    # Some trimesh versions expose materials as TextureVisuals, so check
    # the actual glTF vertex attribute rather than the loader's color view.
    acc = g["accessors"][prim["attributes"]["COLOR_0"]]
    bv = g["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    if not (
        np.array_equal(m.faces, painted.faces)
        and np.array_equal(b.vertices.astype("f"), painted.vertices)
        and acc["componentType"] == 5121
        and acc.get("normalized")
        and acc["count"] == len(rgba)
        and data[offset : offset + rgba.nbytes] == rgba.tobytes()
    ):
        raise RuntimeError("GLB round-trip changed geometry or vertex colors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="Fitted Z-up PLY")
    parser.add_argument(
        "--fit",
        type=Path,
        required=True,
        help="Fitting cameras, masks and GS depth NPZ",
    )
    parser.add_argument(
        "--photos",
        type=Path,
        required=True,
        help="NPZ with names and gt_0, gt_1, ... RGB photos",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    m = trimesh.load(args.mesh, force="mesh", process=False)
    A = trimesh.graph.edges_to_coo(m.edges, count=len(m.vertices)).tocsr().astype("f")
    A = sparse.diags(1 / np.maximum(1, np.asarray(A.sum(1)).ravel())) @ A
    with (
        np.load(args.fit, allow_pickle=False) as fit,
        np.load(args.photos, allow_pickle=False) as med,
    ):
        f = {
            k: fit[k]
            for k in (
                "names",
                "K",
                "w2c",
                "mask",
                "gs_depth",
                "gs_alpha",
                "rgb",
                "reliability",
            )
        }
        rgb, w = gather(f, med, m, A, args.out)
    rgba, valid = bake(m, A, rgb, w)
    out = args.out / "refinedcolor.glb"
    export(m, rgba, out)
    gray = m.copy()
    gray.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    gray.visual.vertex_colors = np.tile([177, 184, 193, 255], (len(gray.vertices), 1))
    gray.export(args.out / "refined.glb")
    np.savez_compressed(args.out / "observed.npz", observed=valid)
    report = {
        "fit_sha256": sha256(args.fit.read_bytes()).hexdigest(),
        "reliability": f["reliability"].tolist(),
        "source_ply_sha256": sha256(args.mesh.read_bytes()).hexdigest(),
        "colored_glb_sha256": sha256(out.read_bytes()).hexdigest(),
        "color_encoding": "linear RGB, normalized uint8 RGBA",
        "views": list(map(str, f["names"])),
        "vertices": len(m.vertices),
        "faces": len(m.faces),
        "observed": int(valid.sum()),
        "extended": int((~valid).sum()),
        "fraction": float(valid.mean()),
        "same_geometry": True,
    }
    (args.out / "paint.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
