"""Fit-only ranking. Test images are opened only by audit.py after selection."""

from common import *
import sys, trimesh, cv2, os

sys.path.insert(0, str(R / "eval"))
from evaluate import make_scene, rays_for, silhouette_scores, o3d

cv2.setNumThreads(1)


def baseline(c):
    return old(c) / ("deform/refined.ply" if c == "ding" else "refined.ply")


def candidates(c):
    yield "base", old(c) / "full.ply"
    yield "old", baseline(c)
    for p in sorted((P / "runs" / c).glob("*/ready")):
        if p.parent.name.startswith("regen"):
            continue
        for path in sorted(p.parent.glob("level*.ply")):
            yield p.parent.name + "/" + path.stem, path


def ratio(m, b):
    assert np.array_equal(m.faces, b.faces)
    i = b.faces[:: max(1, len(b.faces) // 60000)]

    def lengths(v):
        return np.linalg.norm(v[i] - v[np.roll(i, 1, axis=1)], axis=2).ravel()

    a = lengths(m.vertices)
    z = lengths(b.vertices)
    r = np.log(np.maximum(a, 1e-10) / np.maximum(z, 1e-10))
    return float(np.percentile(abs(r - np.median(r)), 95))


def observe(m, f, D, subset=None):
    scene = make_scene(m)
    rows = []
    for i in range(len(f["mask"])) if subset is None else subset:
        mask = f["mask"][i].astype(bool)
        d = f["gs_depth"][i]
        valid = (f["gs_alpha"][i] >= 128) & (d > 0) & np.isfinite(d) & mask
        rays = rays_for(f["K"][i], f["w2c"][i], *mask.shape)
        z = (
            scene.cast_rays(o3d.core.Tensor(rays), nthreads=2)["t_hit"]
            .numpy()
            .reshape(mask.shape)
        )
        hit = np.isfinite(z)
        overlap = valid & hit
        s = silhouette_scores(hit, mask)
        # Missing target depth is penalized rather than disappearing from the average.
        err = np.minimum(0.1, np.abs(z[valid] - d[valid]) / D)
        rows.append(
            dict(
                frame=str(f["names"][i]),
                iou=s["iou"],
                f1=s["boundary_f1_2px"],
                depth=float(err.mean()) if err.size else 0.1,
                coverage=float(overlap.sum() / max(1, valid.sum())),
            )
        )
    return rows


def aggregate(rows, weights, strain):
    a = {
        k: float(np.average([x[k] for x in rows], weights=weights))
        for k in ["iou", "f1", "depth", "coverage"]
    }
    a["strain"] = strain
    a["score"] = (
        a["iou"]
        + 0.3 * a["f1"]
        - 1.5 * a["depth"]
        - 0.035 * strain
        - 0.05 * max(0, strain - 0.45)
    )
    return a


def score(c):
    f = dict(np.load(P / "clean" / c / "fit.npz"))
    b = trimesh.load(old(c) / "full.ply", process=False)
    result = {}
    for k, path in candidates(c):
        dest = P / "fit_scores" / c / (k + ".json")
        if not dest.exists() or dest.stat().st_mtime < path.stat().st_mtime:
            m = trimesh.load(path, process=False)
            rows = observe(m, f, scale(c))
            v = aggregate(rows, f["reliability"], ratio(m, b))
            save(dest, dict(metrics=v, views=rows))
        result[k] = load(dest)["metrics"]
    save(P / "fit_scores" / c / "summary.json", result)
    print(
        c,
        [
            (k, *[round(v[t], 4) for t in ["score", "iou", "f1", "strain"]])
            for k, v in sorted(result.items(), key=lambda kv: -kv[1]["score"])[:4]
        ],
        flush=True,
    )


if __name__ == "__main__":
    for c in sys.argv[1:] or CASES:
        score(c)
