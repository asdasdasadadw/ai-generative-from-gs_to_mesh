"""Fit a sequence of smooth cubic B-spline warps on the 12 fitting cameras only."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import nvdiffrast.torch as dr
import torch
import trimesh
from scipy.ndimage import distance_transform_edt

from replay import apply, export

a = argparse.ArgumentParser(description=__doc__)
a.add_argument("--mesh", required=True, type=Path)
a.add_argument("--proxy", required=True, type=Path)
a.add_argument("--fit", required=True, type=Path)
a.add_argument(
    "--scale", required=True, type=float, help="Object length in aligned scene units"
)
a.add_argument("--out", default="fit")
a.add_argument("--reg", type=float, default=1.0)
a.add_argument("--depth", type=float, default=1.5)
a.add_argument("--steps", type=int, default=95)
a.add_argument("--levels", type=int, nargs="+", default=[6, 11, 19, 28])
a.add_argument("--full-last", action=argparse.BooleanOptionalAction, default=True)
args = a.parse_args()
if (
    args.scale <= 0
    or args.steps < 1
    or not all(n > 0 for n in args.levels)
    or sorted(set(args.levels)) != args.levels
):
    a.error(
        "Use a positive scale, positive steps and strictly increasing positive levels"
    )
O = Path(args.out)
O.mkdir(parents=True, exist_ok=True)
start = time.time()
ctx = dr.RasterizeCudaContext()
torch.manual_seed(1234)


def T(x, d=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=d, device="cuda")


m = trimesh.load(args.mesh, process=False)
low = trimesh.load(args.proxy, process=False)
f = dict(np.load(args.fit))
H, W = f["mask"].shape[1:]
gt = T(f["mask"])
depth = T(f["gs_depth"])
valid = T(
    (f["gs_alpha"] >= 166)
    & (f["gs_depth"] > 0)
    & np.isfinite(f["gs_depth"])
    & f["mask"].astype(bool)
)
depth = torch.nan_to_num(depth)
K, C = T(f["K"]), T(f["w2c"])
dist = T(
    np.stack(
        [
            np.minimum(45, distance_transform_edt(x) + distance_transform_edt(~x))
            for x in f["mask"].astype(bool)
        ]
    )
)
D = args.scale


def render(v, faces):
    cam = v @ C[:, :3, :3].transpose(1, 2) + C[:, None, :3, 3]
    p = cam @ K.transpose(1, 2)
    z = cam[..., 2]
    clip = torch.stack(
        [
            2 * (p[..., 0] + 0.5 * z) / W - z,
            2 * (p[..., 1] + 0.5 * z) / H - z,
            (30.1*z - 6.0)/29.9,
            z,
        ],
        -1,
    ).contiguous()
    rast, _ = dr.rasterize(ctx, clip, faces, resolution=(H, W), grad_db=False)
    hit = (rast[..., 3:] > 0).float()
    alpha = dr.antialias(hit, rast, clip, faces)[..., 0].clamp(0, 1)
    pred = dr.interpolate(z[..., None].contiguous(), rast, faces)[0][..., 0]
    overlap = hit[..., 0] * valid
    err = ((pred - depth) / D).square()
    # Soft robust depth loss saturates on wrong-surface matches.
    rho = 0.080 * torch.atan((err + 0.000025).sqrt() / 0.080)
    dep = ((rho * overlap).sum((1, 2)) / overlap.sum((1, 2)).clamp_min(1)).mean()
    inter = (alpha * gt).sum((1, 2))
    union = (alpha + gt).sum((1, 2)) - inter
    iou = (inter / union).mean()
    edge = ((alpha - gt).square() * (1 + dist / 22)).sum((1, 2)) / gt.sum((1, 2))
    return 1 - iou + 0.42 * edge.mean() + args.depth * dep, iou, dep


def basis(v, o, h, shape):
    x = (v - o) / h
    k = np.floor(x).astype(int)
    t = x - k
    b = (
        np.stack(
            [
                (1 - t) ** 3,
                3 * t**3 - 6 * t**2 + 4,
                -3 * t**3 + 3 * t**2 + 3 * t + 1,
                t**3,
            ],
            2,
        )
        / 6
    )
    d = np.array(list(itertools.product(range(4), repeat=3)))
    ids = sum(
        (k[:, j, None] - 1 + d[:, j]) * int(np.prod(shape[j + 1 :])) for j in range(3)
    )
    w = np.prod([b[:, j, d[:, j]] for j in range(3)], axis=0)
    return T(ids, torch.long), T(w)


def regular(g, h):
    # Penalize deviation of the deformation gradient from a local rotation.
    r = g[:-1, :-1, :-1]
    J = (
        torch.stack([g[1:, :-1, :-1] - r, g[:-1, 1:, :-1] - r, g[:-1, :-1, 1:] - r], -1)
        / h
    )
    I = torch.eye(3, device="cuda")
    F = I + J
    strain = ((F.transpose(-1, -2) @ F - I) ** 2).sum((-1, -2))
    bend = sum(J.diff(dim=j).square().sum((-1, -2)).mean() for j in range(3))
    peak = torch.linalg.matrix_norm(J, ord="fro").amax()
    return args.reg * (
        0.20 * strain.mean()
        + 0.24 * bend
        + 0.032 * strain.square().mean()
        + 0.006 * peak.square()
    ) + 0.25 * torch.relu(peak - 0.84).square(), peak


hist = []
for level, n in enumerate(args.levels):
    proxy = m if args.full_last and level == len(args.levels) - 1 else low
    v = np.array(proxy.vertices)
    faces = T(proxy.faces, torch.int32)
    h = D / n
    o = np.min(m.vertices, 0) - 3 * h
    shape = tuple(np.ceil((np.max(m.vertices, 0) - o) / h).astype(int) + 4)
    ids, w = basis(v, o, h, shape)
    x = T(v)
    g = torch.nn.Parameter(torch.zeros((*shape, 3), device="cuda"))
    opt = torch.optim.Adam([g], lr=h * 0.053)
    best = None
    print("LEVEL", n, shape, len(v), flush=True)
    for step in range(args.steps + 1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = (
            h
            * 0.055
            * (0.035 + 0.965 * (0.5 + 0.5 * np.cos(np.pi * step / args.steps)))
        )
        disp = (g.reshape(-1, 3)[ids] * w[..., None]).sum(1)
        data, iou, dep = render(x + disp, faces)
        reg, peak = regular(g, h)
        loss = data + reg + 0.8 * (disp / D).square().sum(1).mean()
        score = float(loss.detach())
        if not np.isfinite(score):
            raise ValueError("nonfinite objective")
        if best is None or score < best[0]:
            best = (
                score,
                g.detach().clone(),
                step,
                float(iou.detach()),
                float(dep.detach()),
                float(peak.detach()),
            )
        if step % 20 == 0 or step == args.steps:
            print(
                step,
                [round(float(t.detach()), 5) for t in (loss, iou, dep, reg, peak)],
                round(time.time() - start, 1),
                flush=True,
            )
        loss.backward()
        opt.step()
    g0 = best[1].cpu().numpy().astype(float)
    np.savez(O / f"warp{n}.npz", o=o, h=h, g=g0)
    for mesh in (m, low):
        mesh.vertices = apply(np.array(mesh.vertices), o, h, g0)
    m.export(O / f"level{n}.ply")
    hist.append(
        {
            "level": n,
            "objective": best[0],
            "step": best[2],
            "fit_soft_iou": best[3],
            "depth_loss": best[4],
            "peak": best[5],
            "elapsed": time.time() - start,
        }
    )
    (O / "fit.json").write_text(
        json.dumps(
            {
                "settings": {
                    k: str(v) if isinstance(v, Path) else v
                    for k, v in vars(args).items()
                },
                "fit_frames": f["names"].tolist(),
                "history": hist,
            },
            indent=2,
        )
    )
    print(hist[-1], flush=True)
export(m, O)
