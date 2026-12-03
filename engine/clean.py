from shared import *
from scipy import ndimage as nd
import sys


def run(c):
    f = dict(np.load(raw(c)))
    D = scale(c)
    K = f["K"]
    T = f["w2c"]
    m = f["mask"].astype(bool)
    d = f["gs_depth"]
    a = f["gs_alpha"]
    N, H, W = m.shape
    valid = m & (a >= 128) & np.isfinite(d) & (d > 0)
    out = P / "clean" / c
    out.mkdir(parents=True, exist_ok=True)
    scores = []
    maps = []
    for i in range(N):
        y, x = np.where(valid[i])
        p = (
            np.stack([x, y, np.ones(len(x))], 1)
            @ np.linalg.inv(K[i]).T
            * d[i, y, x, None]
        )
        p = (p - T[i, :3, 3]) @ T[i, :3, :3]
        agree = np.zeros(len(x))
        inside = agree.copy()
        seen = agree.copy()
        for j in range(N):
            if i == j:
                continue
            v = p @ (K[j] @ T[j, :3, :3]).T + K[j] @ T[j, :3, 3]
            z = v[:, 2]
            xx, yy = np.rint(v[:, :2] / np.maximum(z[:, None], 1e-8)).astype(int).T
            ok = (z > 0) & (xx >= 0) & (yy >= 0) & (xx < W) & (yy < H)
            seen += ok
            xx = xx.clip(0, W - 1)
            yy = yy.clip(0, H - 1)
            inside += ok & m[j, yy, xx]
            agree += ok & valid[j, yy, xx] & (abs(d[j, yy, xx] - z) < 0.045 * D)
        support = np.zeros((H, W))
        support[y, x] = (0.6 * inside + 0.4 * np.minimum(2 * agree, seen)) / np.maximum(
            seen, 1
        )
        maps.append(support)
        scores.append(float(support.sum() / max(1, m[i].sum())))
    scores = np.array(scores)
    maps = np.array(maps)
    ref = max(0.35, np.percentile(scores, 70))
    reliability = np.clip((scores / ref - 0.22) / 0.62, 0.02, 1) ** 2
    masks = []
    stats = []
    for i in range(N):
        # Keep connected regions supported by other views. Trim outliers only on inconsistent frames.
        strong = maps[i] > 0.33 * ref
        mask = m[i].copy()
        if scores[i] < 0.76 * ref:
            mask &= nd.binary_dilation(strong, iterations=4)
        lab, n = nd.label(mask, np.ones((3, 3)))
        counts = np.bincount(lab[strong], minlength=n + 1)
        counts[0] = 0
        keep = counts >= max(1, 0.003 * counts.max())
        mask = keep[lab]
        # Close only tiny internal gaps. Do not fill true handle openings.
        holes = nd.binary_fill_holes(mask) & ~mask
        lab, n = nd.label(holes)
        sz = np.bincount(lab.ravel())
        mask |= holes & (sz[lab] < max(6, 0.001 * mask.sum()))
        if mask.sum() < 0.02 * m[i].sum() or not mask.any():
            mask = m[i].copy()
            reliability[i] = 0.0
        masks.append(mask)
        stats.append(
            dict(
                frame=str(f["names"][i]),
                score=round(scores[i], 3),
                weight=round(reliability[i], 3),
                area_ratio=round(float(mask.sum() / m[i].sum()), 3),
            )
        )
    f["mask"] = np.array(masks)
    f["gs_alpha"] = np.where(f["mask"], a, 0)
    f["reliability"] = reliability
    save(out / "audit.json", stats)
    np.savez_compressed(out / "fit.npz", **f)
    print(c, [(s["score"], s["weight"], s["area_ratio"]) for s in stats], flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:] or CASES:
        run(c)
