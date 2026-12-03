"""Optional multi-camera surface correction. Selection reads fitting views only."""

import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "engine"))
from rank import *
import cv2
from scipy.sparse import diags


def field(m, f, D):
    v = np.array(m.vertices)
    n = np.array(m.vertex_normals)
    scene = make_scene(m)
    vals = []
    weights = []
    for K, T, d, a, mask, r in zip(
        *(f[k] for k in ("K", "w2c", "gs_depth", "gs_alpha", "mask", "reliability"))
    ):
        h, w = d.shape
        R = T[:3, :3]
        t = T[:3, 3]
        p = v @ R.T + t
        q = p @ K.T
        uv = q[:, :2] / np.maximum(q[:, 2:], 1e-6)
        x, y = np.rint(np.clip(uv, [0, 0], [w - 1, h - 1])).astype(int).T
        front = (
            scene.cast_rays(
                o3d.core.Tensor(rays_for(K, T, h, w), dtype=o3d.core.Dtype.Float32),
                nthreads=2,
            )["t_hit"]
            .numpy()
            .reshape(h, w)
        )
        z = p[:, 2]
        cos = -np.sum((n @ R.T) * p, 1) / np.maximum(np.linalg.norm(p, axis=1), 1e-9)
        good = cv2.erode(
            (mask.astype(bool) & (a > 180) & np.isfinite(d) & (d > 0)).astype("uint8"),
            np.ones((5, 5), "uint8"),
        )
        valid = (good[y, x] > 0) & (np.max(abs(uv - np.c_[x, y]), axis=1) < 0.8)
        valid &= (
            (cos > 0.38)
            & (abs(front[y, x] - z) < 0.009 * D)
            & (abs(d[y, x] - z) < 0.042 * D)
        )
        delta = np.nan_to_num(
            (z - d[y, x]) * cos * np.linalg.norm(p, axis=1) / np.maximum(z, 1e-6) / D
        )
        vals.append(np.where(valid, delta, 0))
        weights.append(valid * r * cos**2)
    a = np.array(vals)
    w = np.array(weights)
    order = np.argsort(a, axis=0)
    sw = np.take_along_axis(w, order, axis=0)
    idx = np.argmax(np.cumsum(sw, axis=0) >= 0.5 * sw.sum(0), axis=0)
    med = np.take_along_axis(a, order, axis=0)[idx, np.arange(len(v))]
    w = w / (1 + ((a - med) / 0.006) ** 2)
    s = w.sum(0)
    support = (w > 0.09).sum(0) >= 2
    conf = support * s / (s + 0.65)
    # Smooth displacement vectors, leaving the mesh's original high frequencies intact.
    i, j = m.edges_unique.T
    length = np.linalg.norm(v[i] - v[j], axis=1) / D
    l = np.exp(-np.maximum(0, 1 - (n[i] * n[j]).sum(1)) * 3) / (length + 0.002)
    A = coo_matrix((l, (i, j)), shape=(len(v),) * 2).tocsr()
    A = A + A.T
    A = diags(1 / np.maximum(1e-8, A.sum(axis=1).A1)) @ A
    target = n * np.clip((w * a).sum(0) / (s + 1e-9), -0.018, 0.018)[:, None]
    u = np.zeros_like(v)
    for _ in range(55):
        u = (target * conf[:, None] + 6 * (A @ u)) / (6.09 + conf[:, None])
    return D * u, float(support.mean())


def continuous(v, u, D):
    # Trilinear interpolation with a global Lipschitz bound. Neighbouring vertices
    # sample the same continuous displacement, including opposite sides of thin parts.
    from scipy.ndimage import gaussian_filter, map_coordinates

    h = D / 72
    origin = v.min(0) - 5 * h
    q = (v - origin) / h
    shape = tuple(np.ceil(q.max(0)).astype(int) + 6)
    if np.prod(shape) > 12000000:
        raise ValueError("Input not normalized")
    idx = tuple(np.rint(q).astype(int).T)

    def blur(a):
        z = np.zeros(shape)
        np.add.at(z, idx, a)
        return gaussian_filter(z, 1.35)

    den = blur(np.ones(len(v)))
    g = np.stack([blur(x) / (den + 0.06) for x in u.T], -1)
    bound = (
        np.sqrt(sum(np.max(np.sum(np.diff(g, axis=i) ** 2, axis=-1)) for i in range(3)))
        / h
    )
    g *= min(1.0, 0.62 / max(bound, 1e-8))
    return np.stack(
        [map_coordinates(a, q.T, order=1) for a in np.moveaxis(g, -1, 0)], 1
    )


def run(mesh, fitpath, D, dest):
    dest.mkdir(parents=True, exist_ok=True)
    start = time.time()
    f = dict(np.load(fitpath))
    m = read(mesh)
    delta, frac = field(m, f, D)
    delta = continuous(m.vertices, delta, D)
    bad = intersections(mesh)
    rows = []
    best = -np.inf
    winner = None
    for gain in [0.0, 0.55, 1.0]:
        g = m.copy()
        g.vertices += gain * delta
        p = dest / ("gain%.2f.ply" % gain)
        g.export(p)
        g = read(p)
        flip = int(
            (
                ((g.face_normals * m.face_normals).sum(1) < 0.1)
                & (m.area_faces > 1e-13 * D * D)
            ).sum()
        )
        b = intersections(p) if gain else bad
        a = means(observe(g, f, D), f["reliability"])
        score = a["iou"] + 0.25 * a["f1"] - 4 * a["depth"] - (0.00035 if gain else 0)
        rows.append(dict(gain=gain, flip=flip, intersections=b, score=score, fit=a))
        if (not gain or (not flip and b <= bad)) and score > best:
            best = score
            winner = p
    shutil.copyfile(winner, dest / "mesh.ply")
    save(
        dest / "decision.json",
        dict(
            source=sha(mesh),
            supported=frac,
            candidates=rows,
            winner=winner.name,
            seconds=time.time() - start,
        ),
    )


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser(description=__doc__)
    for k in ["mesh", "fit", "out"]:
        a.add_argument("--" + k, required=True, type=Path)
    a.add_argument("--scale", type=float, default=1)
    x = a.parse_args()
    run(x.mesh, x.fit, x.scale, x.out)
