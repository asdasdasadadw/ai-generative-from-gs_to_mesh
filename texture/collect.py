import argparse, time, sys, json
from pathlib import Path
import numpy as np, cv2, trimesh, open3d as o3d
from baseline import make_scene, rays_for, unit
from paths import P, inputs, original

cv2.setNumThreads(1)


def collect(mesh, fit, photos, out):
    out.mkdir(parents=True, exist_ok=True)
    m = trimesh.load(mesh, process=False)
    scene = make_scene(m)
    f = dict(np.load(fit))
    h, w = f["mask"].shape[1:]
    med = np.load(photos)
    names = list(med["names"].astype(str))
    for i, (name, k, t, mask, a, d, r) in enumerate(
        zip(
            *(
                f[key]
                for key in [
                    "names",
                    "K",
                    "w2c",
                    "mask",
                    "gs_alpha",
                    "gs_depth",
                    "reliability",
                ]
            )
        )
    ):
        path = out / f"{i:02d}.npz"
        if path.exists():
            continue
        photo = med[f"gt_{names.index(str(name))}"]
        # Sample up to 2x standard resolution. Ignore silhouettes and partially covered pixels.
        ratio = min(2, max(1, round(min(photo.shape[0] / h, photo.shape[1] / w))))
        H, W = h * ratio, w * ratio
        K = (
            np.array(
                [[ratio, 0, (ratio - 1) / 2], [0, ratio, (ratio - 1) / 2], [0, 0, 1]]
            )
            @ k
        )
        mask = mask.astype(bool) & (a >= 180) & np.isfinite(d) & (d > 0)
        dist = cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5)
        y, x = np.where(cv2.resize(dist, (W, H), interpolation=cv2.INTER_NEAREST) > 1.5)
        rays = rays_for(K, t, H, W)[y, x]
        hit = scene.cast_rays(o3d.core.Tensor(rays), nthreads=2)
        depth = hit["t_hit"].numpy()
        dz = np.abs(depth - d[y // ratio, x // ratio])
        valid = np.isfinite(depth) & (dz < 0.13)
        iy, ix = y[valid], x[valid]
        uv = hit["primitive_uvs"].numpy()[valid]
        bary = np.c_[1 - uv.sum(1), uv].astype("f")
        tri = m.faces[hit["primitive_ids"].numpy()[valid]]
        normal = (m.vertex_normals[tri] * bary[:, :, None]).sum(1)
        cos = np.maximum(0, -(unit(normal) * unit(rays[valid, 3:])).sum(1))
        q = (
            r
            * np.clip(cos, 0, 1) ** 1.8
            * np.clip(dist[iy // ratio, ix // ratio] / 6, 0.07, 1)
            / (1 + (dz[valid] / 0.045) ** 2)
        ).astype("f")
        rgb = cv2.resize(photo, (W, H), interpolation=cv2.INTER_AREA)[iy, ix].astype(
            "uint8"
        )
        np.savez(
            path,
            tri=tri.astype("i"),
            bary=bary,
            q=q,
            rgb=rgb,
            iy=iy.astype("i"),
            ix=ix.astype("i"),
            size=[H, W],
        )
        print(name, len(q), flush=True)
    med.close()


if __name__ == "__main__":
    for c in sys.argv[1:] or original:
        d = inputs(c)
        collect(d["mesh"], d["fit"], d["photos"], P / "samples" / c)
