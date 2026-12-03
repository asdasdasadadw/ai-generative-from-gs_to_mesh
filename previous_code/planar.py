"""Fit a thin rectangular patch and bake a single photographed front texture."""

import argparse, sys, json, cv2, trimesh, numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from eval.evaluate import rays_for


def inputs():
    f = dict(np.load(args.fit))
    with np.load(args.photos) as med:
        names = list(med["names"].astype(str))
        imgs = [med[f"gt_{names.index(n)}"] for n in f["names"]]
    return f, imgs


def hk(K, mask, x):
    h, w = mask.shape
    sy, sx = x.shape[0] / h, x.shape[1] / w
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]) @ K


from scipy.spatial import cKDTree
from hashlib import sha256


def unit(v):
    return v / np.linalg.norm(v)


def uv(x, c):
    p = x @ c[:, :3].T + c[:, 3]
    return p[:, :2] / p[:, 2:]


def project(H, xy):
    p = xy @ H[:, :2].T + H[:, 2]
    return p[:, :2] / p[:, 2:]


def hom(C, B):
    return C @ np.vstack([B, [0, 0, 1]])


def sample(x, p, flag=cv2.INTER_LINEAR):
    return cv2.remap(x, p.astype("f")[:, None], None, flag).reshape(len(p), -1)


def rplane(X):
    # Robust PCA, keeping central observations until convergence.
    keep = np.ones(len(X), bool)
    for _ in range(8):
        o = np.mean(X[keep], 0)
        ev, A = np.linalg.eigh(np.cov(X[keep].T))
        n = A[:, 0]
        dz = abs((X - o) @ n)
        keep = dz < max(np.median(dz) * 3.2, 0.001)
    return o, A[:, 2], n, np.sqrt(ev[0] / ev[1]), keep.mean()


def features(imgs, ms, C, B):
    kp = []
    desc = []
    s = cv2.SIFT_create(contrastThreshold=0.007)
    for x, m in zip(imgs, ms):
        mask = cv2.resize(
            cv2.dilate(m.astype("uint8"), np.ones((5, 5), "uint8")),
            x.shape[1::-1],
            interpolation=0,
        )
        k, d = s.detectAndCompute(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), mask)
        kp.append(np.asarray([v.pt for v in k]))
        desc.append(d)
    matches = []
    for i, x in enumerate(imgs):
        for j in range(i):
            if min(len(kp[i]), len(kp[j])) < 8:
                continue
            ab = cv2.BFMatcher().knnMatch(desc[i], desc[j], k=2)
            ids = np.array(
                [
                    (a.queryIdx, a.trainIdx)
                    for a, b in ab
                    if a.distance < 0.77 * b.distance
                ]
            )
            if len(ids) < 6:
                continue
            p = kp[i][ids[:, 0]]
            q = kp[j][ids[:, 1]]
            _, mask = cv2.findHomography(p, q, cv2.RANSAC, 2.8)
            if mask is None:
                continue
            delta = np.linalg.norm(
                project(hom(C[j], B) @ np.linalg.inv(hom(C[i], B)), p) - q, axis=1
            )
            v = mask.ravel().astype(bool) & (delta < 18)
            if v.sum() >= 6:
                matches.append((i, j, p[v], q[v]))
    return matches


def build():
    f, imgs = inputs()
    ms = f["mask"]
    K = f["K"]
    T = f["w2c"]
    L = np.array([hk(k, m, x) for k, m, x in zip(K, ms, imgs)])
    C = L @ T[:, :3]
    lo = K @ T[:, :3]
    eye = -np.einsum("nji,nj->ni", T[:, :3, :3], T[:, :3, 3])
    X = []
    for k, t, m, d, a in zip(K, T, ms, f["gs_depth"], f["gs_alpha"]):
        ok = m.astype(bool) & (d > 0) & np.isfinite(d) & (a > 150)
        rays = rays_for(k, t, *m.shape)[ok]
        X.append(rays[:, :3] + rays[:, 3:] * d[ok, None])
    X = np.concatenate(X)
    o, u, n, ratio, inlier = rplane(X)
    if n @ (eye.mean(0) - o) < 0:
        n = -n
    v = np.cross(n, u)
    B = np.stack([u, v, o], 1)
    print("thin ratio and inlier", ratio, inlier, flush=True)
    if ratio > 0.12 or inlier < 0.65:
        raise ValueError("Not planar enough")
    matches = features(imgs, ms, C, B)

    def warp(p):
        A = Rotation.from_rotvec(u * p[0] + v * p[1]).as_matrix()
        return np.stack([A @ u, A @ v, o + p[2] * n], 1)

    def residual(p):
        b = warp(p)
        return np.hstack(
            [
                (project(hom(C[j], b) @ np.linalg.inv(hom(C[i], b)), a) - q).ravel()
                for i, j, a, q in matches
            ]
            + [p / [0.035, 0.035, 0.006]]
        )

    if len(matches) >= 3:
        opt = least_squares(
            residual,
            np.zeros(3),
            loss="soft_l1",
            f_scale=1,
            bounds=([-0.16, -0.16, -0.035], [0.16, 0.16, 0.035]),
        )
        B = warp(opt.x)
        print("feature matches", sum(len(m[-1]) for m in matches), opt.x)
    n = np.cross(B[:, 0], B[:, 1])
    # Robust orthographic mask voting across cameras, then fit straight rectangle.
    pixels = np.concatenate(
        [
            project(np.linalg.inv(hom(c, B)), np.argwhere(m)[:, ::-1])
            for c, m in zip(lo, ms)
        ]
    )
    mn, mx = np.percentile(pixels, [0.5, 99.5], axis=0)
    h = max(mx - mn) / 400
    L0 = np.array([[h, 0, mn[0] - 20 * h], [0, h, mn[1] - 20 * h], [0, 0, 1.0]])
    score = np.zeros((445, 445))
    for c, m in zip(lo, ms):
        score += cv2.warpPerspective(
            m.astype("f"), np.linalg.inv(hom(c, B) @ L0), (445, 445)
        )
    region = (score >= 0.5 * len(ms)).astype("uint8")
    cnt = max(
        cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
        key=cv2.contourArea,
    )
    region[:] = 0
    cv2.drawContours(region, [cnt], -1, 1, -1)
    xy = project(L0, np.argwhere(region)[:, ::-1])
    # Search orientation and robust edge percentiles using fit silhouette agreement only.
    rects = []
    for ang in np.arange(0, 90, 0.5):
        t = np.radians(ang)
        A = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        y = xy @ A
        for cut in [0.5, 1.5, 3.0]:
            a, b = np.percentile(y, [cut, 100 - cut], axis=0)
            inside = ((y >= a) & (y <= b)).all(1).sum()
            rects.append((inside / (len(y) + np.prod((b - a) / h) - inside), ang, cut))
    _, ang, cut = max(rects)
    t = np.radians(ang)
    A = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    a, b = np.percentile(xy @ A, [cut, 100 - cut], axis=0)
    rect = np.array([a, [b[0], a[1]], b, [a[0], b[1]]]) @ A.T
    if np.linalg.norm(rect[1] - rect[0]) < np.linalg.norm(rect[2] - rect[1]):
        rect = np.roll(rect, 1, axis=0)
    V = rect @ B[:, :2].T + B[:, 2]
    W = 768
    H = round(W * np.linalg.norm(V[1] - V[2]) / np.linalg.norm(V[1] - V[0]))
    dst = np.float32([[0, H - 1], [W - 1, H - 1], [W - 1, 0], [0, 0]])
    images = []
    ranks = []
    g = []
    for i, (x, c, e, m) in enumerate(zip(imgs, C, eye, ms)):
        p = uv(V, c)
        A = cv2.getPerspectiveTransform(p.astype("f"), dst)
        y = cv2.warpPerspective(x, A, (W, H), flags=cv2.INTER_CUBIC)
        inside = ((p >= 0) & (p < np.array(x.shape[1::-1]) - 1)).all()
        cos = max(0, n @ unit(e - V.mean(0)))
        sharp = np.mean(
            abs(cv2.Laplacian(cv2.cvtColor(y, cv2.COLOR_RGB2GRAY), cv2.CV_32F, ksize=3))
        )
        area = cv2.contourArea(p.astype("f"))
        rank = float(inside) * cos * np.sqrt(area) * np.sqrt(sharp)
        ranks.append(rank)
        images.append(y)
        g.append(np.median(y.reshape(-1, 3), axis=0))
        print(i, "rank", round(rank, 1), "cos", round(cos, 2), "sharp", round(sharp, 2))
    if not max(ranks) > 0:
        raise ValueError("No full coverage")
    j = int(np.argmax(ranks))
    raw = (
        np.array(
            Image.open(
                args.originals / (Path(str(f["names"][j])).stem + ".jpg")
            ).convert("RGB")
        )
        if args.originals
        else imgs[j]
    )
    assert (
        np.abs(
            cv2.resize(raw, imgs[j].shape[1::-1], interpolation=cv2.INTER_AREA).astype(
                float
            )
            - imgs[j]
        ).mean()
        < 2
    )
    xy = uv(V, hk(K[j], ms[j], raw) @ T[j, :3])
    A = cv2.getPerspectiveTransform(xy.astype("f"), dst)
    tex = cv2.warpPerspective(raw, A, (W, H), flags=cv2.INTER_CUBIC).astype("f")
    gain = np.clip(np.median(g, axis=0) / np.maximum(g[j], 1), 0.92, 1.08)
    tex = np.uint8(
        np.clip((tex + 0.4 * (tex - cv2.GaussianBlur(tex, (0, 0), 1.6))) * gain, 0, 255)
    )
    # Orient for display using a reader-supplied half-turn only; no geometry or colour changes.
    if max(rects)[0] < 0.82:
        raise ValueError("Not rectangular enough")
    if "--flip" in sys.argv:
        V = np.roll(V, 2, axis=0)
        tex = np.rot90(tex, 2).copy()
    pic = Image.fromarray(tex)
    pic.save(P / "texture.png")
    F = np.array([[0, 1, 2], [0, 2, 3]])
    m = trimesh.Trimesh(V, F, process=False)
    m.export(P / "flat.ply")
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=pic, roughnessFactor=1.0, metallicFactor=0.0, doubleSided=False
    )
    m.visual = trimesh.visual.TextureVisuals(
        uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]), material=mat
    )
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    m.export(P / "flat.glb")
    result = dict(
        thin_ratio=float(ratio),
        inlier=float(inlier),
        rectangularity=max(rects)[0],
        features=sum(len(m[-1]) for m in matches),
        source=str(f["names"][j]),
        ranks=ranks,
        vertices=V.tolist(),
        texture_size=[W, H],
        source_quad=xy.tolist(),
        gain=gain.tolist(),
        fit_names=f["names"].tolist(),
        flip="--flip" in sys.argv,
    )
    (P / "fit.json").write_text(json.dumps(result, indent=2))
    print("source", j, "rectangularity", max(rects)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["fit", "photos", "originals", "out"]:
        parser.add_argument("--" + k, type=Path, required=k != "originals")
    parser.add_argument("--flip", action="store_true")
    args = parser.parse_args()
    P = args.out
    P.mkdir(parents=True, exist_ok=False)
    build()
