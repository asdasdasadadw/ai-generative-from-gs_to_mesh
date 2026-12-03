from pathlib import Path
import numpy as np
from PIL import Image


def validate(data, color=True):
    with np.load(data / "fit.npz") as f:
        names = f["names"].astype(str)
        if names.shape != (12,) or len(set(names)) != 12:
            raise ValueError("Expected 12 distinct fitting views")
        m = f["mask"].astype(bool)
        a = f["gs_alpha"]
        d = f["gs_depth"]
        k = f["K"]
        t = f["w2c"]
        if m.ndim != 3 or len(m) != 12 or a.shape != m.shape or d.shape != m.shape:
            raise ValueError("Invalid mask/alpha/depth dimensions")
        if (
            not np.all((m & (a > 180) & np.isfinite(d) & (d > 0)).any((1, 2)))
            or a.max() > 255
            or a.min() < 0
        ):
            raise ValueError("Check masks, alpha (0..255) and depth")
        for key in ["gs_rgb" if "gs_rgb" in f else "rgb"] + (["rgb"] if color else []):
            if f[key].shape != m.shape + (3,):
                raise ValueError("RGB must match the fitting image dimensions")
        if (
            k.shape != (12, 3, 3)
            or t.shape != (12, 4, 4)
            or not np.isfinite(k).all()
            or not np.isfinite(t).all()
            or np.any(k[:, [0, 1], [0, 1]] <= 0)
        ):
            raise ValueError("Invalid cameras")
        r = t[:, :3, :3]
        if not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=0.002) or np.any(
            np.linalg.det(r) < 0
        ):
            raise ValueError("Expected rigid OpenCV w2c")
    for i in range(12):
        with Image.open(data / "fit_rgba" / f"{i:02d}.png") as im:
            if "A" not in im.getbands() or not im.getchannel("A").getbbox():
                raise ValueError(f"Missing alpha mask on frame {i}")
    if color:
        with np.load(data / "photos.npz") as p:
            keys = p["names"].astype(str).tolist()
            for name in names:
                rgb = p["gt_" + str(keys.index(name))]
                if rgb.ndim != 3 or rgb.shape[-1] != 3:
                    raise ValueError("Expected RGB photographs")


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser()
    a.add_argument("data", type=Path)
    a.add_argument("--geometry-only", action="store_true")
    x = a.parse_args()
    validate(x.data, not x.geometry_only)
    print("OK")
