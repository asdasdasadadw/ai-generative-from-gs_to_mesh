"""Fit-only pose search. The reported matrix maps the existing full/decimated mesh to world coordinates."""

import argparse, time, json, sys
from pathlib import Path
import numpy as np, cv2, trimesh, torch
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt
import nvdiffrast.torch as dr

P = Path(__file__).resolve().parent
R = Path(__import__("os").environ.get("ALIGN_ROOT", P.parents[1]))
P = Path(__import__("os").environ.get("ALIGN_OUT", P))
ctx = dr.RasterizeCudaContext()


def T(x, d=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(x), device="cuda", dtype=d)


def pca(x):
    e, r = np.linalg.eigh(np.cov(x.T))
    r = r[:, ::-1].copy()
    r[:, 2] *= np.linalg.det(r)
    return r


def homogeneous(A, t):
    m = np.eye(4)
    m[:3, :3] = A
    m[:3, 3] = t
    return m


def run(c):
    start = time.time()
    out = P / c
    out.mkdir(exist_ok=True, parents=True)
    f = dict(np.load(R / "data" / c / "fit.npz"))
    m = trimesh.load(R / "joint_mv/runs" / c / "four/base_aligned.ply", process=False)
    D = (
        json.loads((R / "joint_mv/runs" / c / "four/hybrid.json").read_text())["voxel"]
        / 0.01
    )
    np.random.seed(21)
    src, _ = trimesh.sample.sample_surface(m, 50000)
    origin = np.mean(src, 0)
    v = T(m.vertices - origin)
    faces = T(m.faces, torch.int32)
    size = 144
    K = []
    gt = []
    valid = []
    depth = []
    pts = []
    for k, t, mask, a, d in zip(
        *(f[j] for j in ["K", "w2c", "mask", "gs_alpha", "gs_depth"])
    ):
        y, x = np.where(mask)
        s = max(np.ptp(x), np.ptp(y)) + 2
        cx = (x.min() + x.max()) / 2
        cy = (y.min() + y.max()) / 2
        g = size / (1.65 * s)
        A = np.array(
            [
                [g, 0, (size - 1) / 2 - g * cx],
                [0, g, (size - 1) / 2 - g * cy],
                [0, 0, 1.0],
            ]
        )
        warp = lambda x: cv2.warpAffine(
            x.astype("f"), A[:2], (size, size), flags=cv2.INTER_NEAREST
        )
        ok = mask.astype(bool) & (a > 160) & np.isfinite(d) & (d > 0)
        K.append(A @ k)
        gt.append(warp(mask))
        valid.append(warp(ok))
        depth.append(warp(np.where(ok, d, 0)))
        y, x = np.where(ok)
        i = np.random.choice(len(x), 2000)
        x = x[i]
        y = y[i]
        pts.append(
            (
                (np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(k).T) * d[y, x, None]
                - t[:3, 3]
            )
            @ t[:3, :3]
        )
    pts = np.concatenate(pts)
    pts = pts[np.linalg.norm(pts - np.median(pts, axis=0), axis=1) < 0.8 * D]
    center = np.median(pts, axis=0)
    edge = T(
        np.stack(
            [
                np.clip(
                    distance_transform_edt(x == 0) + distance_transform_edt(x > 0),
                    0,
                    30,
                )
                for x in gt
            ]
        )
    )
    K, gt, valid, depth = map(T, [K, gt, valid, depth])
    cam = T(f["w2c"])
    nv = len(gt)

    def loss(A, t, grad=True):
        B = len(A)
        w = v @ A.transpose(1, 2) + t[:, None, :]
        p = (
            w[:, None] @ cam[None, :, :3, :3].transpose(-1, -2)
            + cam[None, :, None, :3, 3]
        )
        u = p @ K.transpose(1, 2)
        z = p[..., 2]
        clip = (
            torch.stack(
                [
                    2 * (u[..., 0] + 0.5 * z) / size - z,
                    2 * (u[..., 1] + 0.5 * z) / size - z,
                    (30.02*z-1.2)/29.98,
                    z,
                ],
                -1,
            )
            .reshape(B * nv, -1, 4)
            .contiguous()
        )
        rast, _ = dr.rasterize(ctx, clip, faces, resolution=(size, size), grad_db=False)
        hit = (rast[..., 3:] > 0).float()
        alpha = (dr.antialias(hit, rast, clip, faces) if grad else hit).reshape(
            B, nv, size, size
        )
        pred = dr.interpolate(z.reshape(B * nv, -1, 1).contiguous(), rast, faces)[
            0
        ].reshape(B, nv, size, size)
        overlap = hit.reshape_as(pred) * valid
        dep = (
            torch.atan((((pred - depth) / D) ** 2 + 0.000016).sqrt() / 0.09)
            * 0.09
            * overlap
        ).sum((-1, -2)) / overlap.sum((-1, -2)).clamp_min(1)
        i = (alpha * gt).sum((-1, -2))
        iou = i / ((alpha + gt).sum((-1, -2)) - i)
        dist = ((alpha - gt).square() * (1 + edge / 18)).sum((-1, -2)) / gt.sum(
            (-1, -2)
        )
        per = 1 - iou + 0.10 * dist + 1.9 * dep
        # Smooth downweight very poor observations without ignoring them.
        return torch.log1p(per).mean(1), iou.mean(1), dep.mean(1)

    def evaluate(As, ts):
        r = []
        with torch.no_grad():
            for i in range(0, len(As), 5):
                r.extend(
                    torch.stack(loss(T(As[i : i + 5]), T(ts[i : i + 5]), False), 1)
                    .cpu()
                    .tolist()
                )
        return np.array(r)

    rng = np.random.default_rng(17)
    G = Rotation.create_group("O").as_matrix()
    ori = np.concatenate(
        [
            pca(pts) @ G @ pca(src).T,
            G,
            Rotation.random(390, random_state=rng).as_matrix(),
        ]
    )
    As = [np.eye(3)]
    ts = [origin]
    lo, hi = np.percentile(pts, [3, 97], axis=0)
    target = (lo + hi) / 2
    extent = hi - lo
    for rot in ori:
        lo, hi = np.percentile((src[::8] - origin) @ rot.T, [1, 99], axis=0)
        scale = np.clip(np.dot(hi - lo, extent) / np.dot(hi - lo, hi - lo), 0.65, 1.6)
        As.append(rot * scale)
        ts.append(target - scale * (lo + hi) / 2)
        vec = np.clip(extent / (hi - lo), 0.37, 1.65)
        As.append(vec[:, None] * rot)
        ts.append(target - vec * (lo + hi) / 2)
    As = np.array(As)
    ts = np.array(ts)
    s = evaluate(As, ts)
    print(
        c,
        "initial",
        s[0],
        "coarse",
        s[np.argmin(s[:, 0])],
        time.time() - start,
        flush=True,
    )

    def refine(A, t, affine, n=85):
        A0 = T(A)
        t0 = T(t)
        p = torch.nn.Parameter(torch.zeros((len(A), 12), device="cuda"))
        opt = torch.optim.Adam([p], lr=0.025)
        best = np.full(len(A), np.inf)
        a = A.copy()
        b = t.copy()
        for i in range(n):
            opt.zero_grad()
            opt.param_groups[0]["lr"] = 0.025 * (
                0.04 + 0.96 * np.cos(np.pi * i / (2 * n)) ** 2
            )
            g = p[:, :9].reshape(-1, 3, 3)
            if not affine:
                g = (
                    g
                    - g.transpose(1, 2)
                    + p[:, 0, None, None] * torch.eye(3, device="cuda")
                )
            mat = torch.matrix_exp(g) @ A0
            tr = t0 + D * p[:, 9:] * 0.55
            val, _, _ = loss(mat, tr)
            sv = torch.linalg.svdvals(mat)
            z = sv.log()
            reg = 0.009 * (z - z.mean(1, keepdim=True)).square().sum(
                1
            ) + 0.13 * torch.relu(z.abs() - 1.2).square().sum(1)
            obj = val + reg
            idx = obj.detach().cpu().numpy() < best
            if idx.any():
                best[idx] = obj.detach().cpu().numpy()[idx]
                a[idx] = mat.detach().cpu().numpy()[idx]
                b[idx] = tr.detach().cpu().numpy()[idx]
            obj.sum().backward()
            opt.step()
        return a, b

    picks = [0]
    for j in np.argsort(s[:, 0]):
        if np.min(np.linalg.norm(As[picks] - As[j], axis=(1, 2))) > 0.45:
            picks.append(j)
        if len(picks) >= 15:
            break
    AA = [As[0]]
    tt = [ts[0]]
    for i in range(0, len(picks), 5):
        ids = picks[i : i + 5]
        a, b = refine(As[ids], ts[ids], True, 95)
        AA.extend(a)
        tt.extend(b)
        print("batch", i, time.time() - start, flush=True)
    scores = evaluate(AA, tt)
    sv = np.linalg.svd(AA, compute_uv=False)
    z = np.log(sv)
    order = np.argsort(
        scores[:, 0]
        + 0.009 * ((z - z.mean(1, keepdims=True)) ** 2).sum(1)
        + 0.13 * (np.maximum(abs(z) - 1.2, 0) ** 2).sum(1)
    )
    rows = [
        dict(
            matrix=homogeneous(AA[j], tt[j] - AA[j] @ origin).tolist(),
            loss=scores[j, 0],
            iou=scores[j, 1],
            depth=scores[j, 2],
            scales=sv[j].tolist(),
        )
        for j in order
    ]
    info = dict(
        **rows[0],
        original=scores[0].tolist(),
        seconds=time.time() - start,
        ranked=rows,
        fit_names=f["names"].tolist(),
    )
    (out / "tmp.json").write_text(json.dumps(info, indent=2))
    (out / "tmp.json").replace(out / "transform.json")
    print(c, rows[0], flush=True)


for c in sys.argv[1:]:
    run(c)
