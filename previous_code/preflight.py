"""Exploratory review suggestions from fitting data only. Does not change the frozen output."""

import argparse, json, tempfile
from pathlib import Path
import numpy as np
from check_views import inspect
from planar import rplane
from eval.evaluate import rays_for


def diagnose(f, weights):
    views = inspect(f)
    pts = []
    for k, t, m, d, a in zip(
        *(f[key] for key in ["K", "w2c", "mask", "gs_depth", "gs_alpha"])
    ):
        ok = m.astype(bool) & (d > 0) & np.isfinite(d) & (a > 150)
        rays = rays_for(k, t, *m.shape)[ok]
        pts.append(rays[:, :3] + rays[:, 3:] * d[ok, None])
    _, _, _, thin, inlier = rplane(np.concatenate(pts))
    weak = int((np.asarray(weights) < 0.25).sum())
    advice = []
    if weak:
        advice.append("check_masks")
    if views["try_upright_front"]:
        advice.append("try_upright_generation")
    if thin <= 0.12 and inlier >= 0.65:
        advice.append("check_planar_patch")
    return dict(
        actions=advice or ["standard"],
        weak_frames=weak,
        thin_ratio=float(thin),
        planar_inlier=float(inlier),
        views=views,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--clean-fit", required=True, type=Path)
    a.add_argument("--raw-fit", required=True, type=Path)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    with np.load(args.raw_fit) as f, np.load(args.clean_fit) as cleaned:
        assert np.array_equal(f["names"], cleaned["names"])
        result = diagnose(dict(f), cleaned["reliability"])
    args.out.write_text(json.dumps(result, indent=2))
    print(result["actions"])
