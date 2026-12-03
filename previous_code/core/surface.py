"""Robust coverage of multi-view depth points, including parts outside the current silhouette."""

import numpy as np, torch
from scipy.spatial import cKDTree


class Coverage:
    def __init__(self, f, ids, D):
        rng = np.random.default_rng(42)
        points = []
        self.D = D
        for i in ids:
            d = f["gs_depth"][i]
            w = f["reliability"][i]
            y, x = np.where(
                f["mask"][i] & (f["gs_alpha"][i] >= 190) & np.isfinite(d) & (d > 0)
            )
            if not len(x) or w < 0.1:
                continue
            s = rng.choice(len(x), min(len(x), round(1400 * w)), replace=False)
            x = x[s]
            y = y[s]
            q = (
                np.stack([x, y, np.ones(len(x))], 1)
                @ np.linalg.inv(f["K"][i]).T
                * d[y, x, None]
            )
            T = f["w2c"][i]
            points.append((q - T[:3, 3]) @ T[:3, :3])
        self.p = np.concatenate(points)
        self.target = torch.as_tensor(self.p, dtype=torch.float32, device="cuda")

    def loss(self, v, step):
        if step % 12 == 0:
            u = v.detach().cpu().numpy()
            _, idx = cKDTree(u).query(self.p)
            self.idx = torch.as_tensor(idx, dtype=torch.long, device="cuda")
        dist = (
            ((v[self.idx] - self.target) / self.D).square().sum(1) + 0.000016
        ).sqrt()
        return (0.13 * torch.atan(dist / 0.13)).mean()
