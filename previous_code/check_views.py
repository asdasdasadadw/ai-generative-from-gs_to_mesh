"""Optional input check. Suggest a genuinely observed front view for one-sided elongated objects."""

import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image


def inspect(f):
    rng = np.random.default_rng(82)
    cloud = []
    for K, T, m, a, z in zip(
        *(f[k] for k in ["K", "w2c", "mask", "gs_alpha", "gs_depth"])
    ):
        y, x = np.where(m.astype(bool) & (a > 160) & np.isfinite(z) & (z > 0))
        if not len(x):
            raise ValueError("Remove empty observations first")
        i = rng.choice(len(x), 3000)
        x = x[i]
        y = y[i]
        cloud.append(
            (
                (np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(K).T) * z[y, x, None]
                - T[:3, 3]
            )
            @ T[:3, :3]
        )
    p = np.concatenate(cloud)
    center = np.median(p, 0)
    p = p[np.linalg.norm(p - center, axis=1) < 0.85]
    if len(p) < 100:
        raise ValueError("Normalize the object to roughly one scene unit first")
    e, axes = np.linalg.eigh(np.cov(p.T))
    u = axes[:, -1]
    n = axes[:, 0]
    C = f["w2c"]
    x = -(C[:, :3, :3].transpose(0, 2, 1) @ C[:, :3, 3, None])[:, :, 0] - center
    x /= np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))
    if x.mean(0) @ n < 0:
        n *= -1
    if p.mean(0) @ u < np.percentile(p @ u, [2, 98]).mean():
        u *= -1
    r = np.cross(u, n)
    dots = x @ np.stack([n, r, -n, -r]).T
    errors = np.degrees(np.arccos(np.clip(np.max(dots, axis=0), -1, 1)))
    elongation = np.sqrt(e[-1] / max(1e-12, e[-2]))
    tilt = np.degrees(np.arccos(abs(u[-1])))
    suggest = bool(
        elongation > 1.25
        and tilt > 55
        and errors[0] < 45
        and errors[2] > 95
        and min(errors[1], errors[3]) > 45
    )
    result = dict(
        major_tilt_deg=tilt, elongation=elongation, try_upright_front=suggest, views={}
    )
    for j, k in enumerate(["front", "left", "back", "right"]):
        i = int(dots[:, j].argmax())
        T = C[i]
        K = f["K"][i]
        q = (np.stack([center, center + 0.1 * u]) @ T[:3, :3].T + T[:3, 3]) @ K.T
        dx, dy = np.diff(q[:, :2] / q[:, 2:], axis=0)[0]
        result["views"][k] = dict(
            index=i,
            frame=str(f["names"][i]),
            error_deg=float(errors[j]),
            ccw_deg=float(np.degrees(np.arctan2(dx, -dy))),
        )
    return result


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--fit", type=Path, required=True)
    a.add_argument("--rgba", type=Path)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    with np.load(args.fit, allow_pickle=False) as f:
        r = inspect(dict(f))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "views.json").write_text(json.dumps(r, indent=2))
    if args.rgba and r["try_upright_front"]:
        for k in ["front", "left", "right"]:
            v = r["views"][k]
            im = (
                Image.open(args.rgba / f"{v['index']:02d}.png")
                .convert("RGBA")
                .rotate(v["ccw_deg"], resample=Image.Resampling.BICUBIC, expand=True)
            )
            im.crop(im.getchannel("A").getbbox()).save(args.out / (k + ".png"))
    print(json.dumps(r, indent=2))
