"""Select four distinct fit cameras for Tencent Hunyuan3D-2mv."""

from pathlib import Path
from itertools import permutations
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
CASES = "teapot doll bear ding books vase holdout7".split()
KEYS = ["front", "left", "back", "right"]
REF = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2/tree/main/assets/example_mv_images/1"


def wrap(x):
    return (x + 180) % 360 - 180


def quality(mask):
    from scipy.ndimage import binary_closing, binary_opening

    area = mask.sum()
    edge = np.r_[mask[0], mask[-1], mask[:, 0], mask[:, -1]].sum() / np.sqrt(area)
    padded = np.pad(mask, 5)
    damage = (
        binary_closing(padded, iterations=4).sum()
        - binary_opening(padded, iterations=2).sum()
    ) / area
    return 2100 * edge + 18000 * damage + 40000 * max(edge - 1, 0)


def select(w, penalty):
    # Object center is canonical origin. OpenCV world-to-camera maps +Y down.
    centers = -np.einsum("nji,nj->ni", w[:, :3, :3], w[:, :3, 3])
    x, y, z = centers.T
    az = np.degrees(np.arctan2(y, x))
    el = np.degrees(np.arctan2(z, np.hypot(x, y)))
    # Perspective derivative of projected canonical +Z at object center.
    dx, dy = (w[:, :2, 2] - w[:, :2, 3] * w[:, 2, 2:3] / w[:, 2, 3:4]).T
    roll = np.degrees(np.arctan2(-dx, -dy))
    idx = np.array(list(permutations(range(len(w)), 4)))
    gaps = (np.roll(az[idx], -1, axis=1) - az[idx]) % 360
    valid = (gaps.min(1) >= 43) & (gaps.sum(1) < 361)
    idx, gaps = idx[valid], gaps[valid]
    # Prefer evenly spaced low views with similar elevation. Break rotational
    # symmetry by proximity to fit[0], which defines canonical reference front.
    err = wrap(az[idx] - az[idx[:, :1]] - np.arange(4) * 90)
    score = ((gaps - 90) ** 2).mean(1) + 0.4 * (err**2).mean(1)
    score += 0.52 * (el[idx] ** 2).mean(1) + 0.7 * el[idx].var(1)
    score += 0.08 * wrap(az[idx[:, 0]] - az[0]) ** 2
    score += penalty[idx].sum(1) + 0.9 * penalty[idx[:, 0]]
    j = score.argmin()
    return idx[j], az, el, roll, err[j], gaps[j]
