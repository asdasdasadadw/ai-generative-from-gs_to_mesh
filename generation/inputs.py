"""Select distinct real camera directions and rotate reference images using fitting data only."""

import argparse, json, time
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.optimize import linear_sum_assignment
import fixed

TAGS = ["front", "left", "back", "right"]


def unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def write(p, a):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(a, indent=2))
    t.replace(p)


def cloud(f):
    rng = np.random.default_rng(82)
    pts = []
    for k, t, m, a, d in zip(
        *(f[key] for key in ["K", "w2c", "mask", "gs_alpha", "gs_depth"])
    ):
        y, x = np.where(m.astype(bool) & (a > 160) & np.isfinite(d) & (d > 0))
        i = rng.choice(len(x), 3000)
        x = x[i]
        y = y[i]
        pts.append(
            (
                (np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(k).T) * d[y, x, None]
                - t[:3, 3]
            )
            @ t[:3, :3]
        )
    p = np.concatenate(pts)
    center = np.median(p, axis=0)
    # Object captures are in normalized units. Trim distant clutter before estimating axes.
    good = np.linalg.norm(p - center, axis=1) < 0.85
    if good.mean() > 0.35:
        p = p[good]
    e, U = np.linalg.eigh(np.cov(p.T))
    u = U[:, -1]
    n = U[:, 0]
    C = f["w2c"]
    rays = unit(
        -(C[:, :3, :3].transpose(0, 2, 1) @ C[:, :3, 3, None])[:, :, 0] - center
    )
    if n @ rays.mean(0) < 0:
        n *= -1
    if p.mean(0) @ u < np.percentile(p @ u, [2, 98]).mean():
        u *= -1
    right = np.cross(u, n)
    targets = np.array([n, right, -n, -right])
    err = np.degrees(np.arccos(np.clip((rays @ targets.T).max(0), -1, 1)))
    tilt = np.degrees(np.arccos(abs(u[2])))
    elong = np.sqrt(e[2] / max(1e-12, e[1]))
    upright = bool(
        tilt > 55
        and elong > 1.25
        and err[0] < 45
        and err[2] > 95
        and min(err[1], err[3]) > 45
    )
    return (
        center,
        rays,
        u if upright else np.array([0.0, 0.0, 1.0]),
        targets,
        dict(
            rotate_major_axis=upright,
            tilt_deg=tilt,
            elongation=elong,
            principal_error_deg=err.tolist(),
        ),
    )


def clean_masks(f):
    # Reprojection consensus at reliable depth. Discard disconnected background and elongated islands only when the view is inconsistent.
    m = f["mask"].astype(bool)
    d = f["gs_depth"]
    ok = m & (f["gs_alpha"] >= 128) & (d > 0) & np.isfinite(d)
    K = f["K"]
    T = f["w2c"]
    N, H, W = m.shape
    maps = []
    scores = []
    for i in range(N):
        y, x = np.where(ok[i])
        p = (
            np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(K[i]).T * d[i, y, x, None]
            - T[i, :3, 3]
        ) @ T[i, :3, :3]
        inside = np.zeros(len(x))
        depth = inside.copy()
        seen = inside.copy()
        for j in range(N):
            if i == j:
                continue
            q = p @ (K[j] @ T[j, :3, :3]).T + K[j] @ T[j, :3, 3]
            z = q[:, 2]
            xx, yy = np.rint(q[:, :2] / np.maximum(z[:, None], 1e-8)).astype(int).T
            vis = (z > 0) & (xx >= 0) & (yy >= 0) & (xx < W) & (yy < H)
            seen += vis
            xx = xx.clip(0, W - 1)
            yy = yy.clip(0, H - 1)
            inside += vis & m[j, yy, xx]
            depth += vis & ok[j, yy, xx] & (abs(d[j, yy, xx] - z) < 0.045)
        s = np.zeros((H, W))
        s[y, x] = (0.6 * inside + 0.4 * np.minimum(2 * depth, seen)) / np.maximum(
            1, seen
        )
        maps.append(s)
        scores.append(s.sum() / m[i].sum())
    ref = max(0.35, np.percentile(scores, 70))
    reliability = np.clip((np.asarray(scores) / ref - 0.22) / 0.62, 0.02, 1) ** 2
    noisy = bool(min(reliability) < 0.25)
    result = []
    qualities = []
    for i, mask in enumerate(m):
        a = mask.copy()
        if noisy:
            support = maps[i] > 0.44 * ref
            a &= nd.binary_dilation(support, iterations=2)
            radius = max(1, round(0.028 * np.sqrt(a.sum())))
            er = nd.binary_erosion(a, iterations=radius)
            lab, n = nd.label(er)
            if n:
                main = lab == (1 + np.argmax(np.bincount(lab.ravel())[1:]))
                a &= nd.binary_dilation(main, iterations=radius + 2)
            if a.sum() < 0.15 * mask.sum():
                a = mask.copy()
                reliability[i] *= 0.1
        result.append(a)
        gray = cv2.cvtColor(
            f["gs_rgb"][i] if "gs_rgb" in f else f["rgb"][i], cv2.COLOR_RGB2GRAY
        )
        core = nd.binary_erosion(a, iterations=2)
        sharp = (
            float(np.mean(abs(cv2.Laplacian(gray, cv2.CV_32F)[core])))
            if core.any()
            else 0.0
        )
        y, x = np.where(a)
        fill = len(x) / ((np.ptp(x) + 1) * (np.ptp(y) + 1))
        clipped = float((a[0].any() or a[-1].any() or a[:, 0].any() or a[:, -1].any()))
        qualities.append([np.sqrt(a.sum()), sharp, fill, clipped])
    q = np.array(qualities)
    q[:, :3] /= np.maximum(q[:, :3].max(0), 1e-6)
    quality = (
        0.36 * np.sqrt(reliability)
        + 0.35 * q[:, 0]
        + 0.14 * q[:, 1]
        + 0.15 * q[:, 2]
        - 0.38 * q[:, 3]
    )
    if noisy:
        quality = (
            0.25 * np.sqrt(reliability)
            + 0.60 * q[:, 0]
            + 0.05 * q[:, 1]
            + 0.10 * q[:, 2]
            - 0.55 * q[:, 3]
        )
    return np.array(result), reliability, quality, noisy, scores


def choose(rays, up, targets, upright, quality, rel):
    # Left camera is +90 degrees around the up axis from the selected front.
    best = None
    for j in [-1] if upright else range(len(rays)):
        if j < 0:
            dirs = targets
        else:
            front = unit(rays[j] - up * (rays[j] @ up))
            left = np.cross(up, front)
            dirs = np.array([front, left, -front, -left])
        angles = np.degrees(np.arccos(np.clip(dirs @ rays.T, -1, 1)))
        cost = angles + 24 * (1 - quality[None, :])
        cost[angles > (62 if upright else 54)] = 500
        cost[:, (rel < 0.16) | (quality < 0.46)] = 500
        if j >= 0:
            cost[0, np.arange(len(rays)) != j] = 500
        row, ix = linear_sum_assignment(np.c_[cost, np.ones((4, 4)) * 78])
        keep = {}
        errors = {}
        for k, i in zip(row, ix):
            if i >= len(rays) or any(
                rays[i] @ rays[h] > np.cos(np.deg2rad(32)) for h in keep.values()
            ):
                continue
            keep[TAGS[k]] = int(i)
            errors[TAGS[k]] = float(angles[k, i])
        if "front" not in keep:
            continue
        score = (
            30 * len(keep)
            - 0.17 * sum(errors.values())
            + 110 * quality[keep["front"]]
            + 6 * sum(quality[i] for i in keep.values())
        )
        if best is None or score > best[0]:
            best = (score, keep, errors)
    if best is None:
        return {"front": int(quality.argmax())}, {"front": 90.0}
    return best[1:]


def build(data, out, include_fixed=False, force_single=False):
    start = time.perf_counter()
    f = dict(np.load(data / "fit.npz", allow_pickle=False))
    center, rays, up, targets, pose = cloud(f)
    masks, rel, q, noisy, scores = clean_masks(f)
    selected, errors = choose(rays, up, targets, pose["rotate_major_axis"], q, rel)
    reasons = []
    if noisy:
        reasons.append("cross_view_mask_conflict")
    if pose["rotate_major_axis"]:
        reasons.append("elongated_sideways_one_sided")
    if len(selected) < 4:
        reasons.append("incomplete_angular_coverage")
    if max(errors.values()) > 43:
        reasons.append("oblique_reference")
    variants = {"auto": selected}
    if force_single or reasons:
        variants["single"] = {"front": int(q.argmax()) if noisy else selected["front"]}
    fixed_angles = None
    if include_fixed:
        try:
            ix, _, _, fixed_angles, _, _ = fixed.select(
                f["w2c"], np.array([fixed.quality(m.astype(bool)) for m in f["mask"]])
            )
        except ValueError:
            # The original angular spacing rule is infeasible. Use a documented
            # nearest distinct four-camera approximation for the reference only.
            reasons.append("legacy_ring_nearest_four")
            C = f["w2c"]
            eye = -(C[:, :3, :3].transpose(0, 2, 1) @ C[:, :3, 3, None])[:, :, 0]
            az = np.degrees(np.arctan2(eye[:, 1], eye[:, 0]))
            rows, ix = linear_sum_assignment(
                fixed.wrap(az[None, :] - az[0] - 90 * np.arange(4)[:, None]) ** 2
            )
            if len(rows) != 4:
                raise ValueError(
                    "Four distinct observations required for fixed baseline"
                )
            dx, dy = (C[:, :2, 2] - C[:, :2, 3] * C[:, 2, 2:3] / C[:, 2, 3:4]).T
            fixed_angles = np.degrees(np.arctan2(-dx, -dy))
        variants["fixed"] = dict(zip(TAGS, map(int, ix)))
    plan = dict(
        axes=pose,
        up=up.tolist(),
        reasons=reasons,
        retry_single="single" in variants and len(selected) > 1,
        angles=errors,
        quality=q.tolist(),
        reliability=rel.tolist(),
        consistency=scores,
        variants={},
    )
    for mode, chosen in variants.items():
        if (out / mode / "ready").exists():
            raise FileExistsError("Existing completed output, choose a fresh folder")
        path = out / mode / "views"
        path.mkdir(parents=True, exist_ok=True)
        sheet = Image.new("RGB", (240 * len(chosen), 250), "#edf0f4")
        draw = ImageDraw.Draw(sheet)
        records = {}
        for k, (tag, i) in enumerate(chosen.items()):
            im = Image.open(data / "fit_rgba" / f"{i:02d}.png").convert("RGBA")
            if mode == "fixed":
                angle = float(fixed_angles[i]) if abs(fixed_angles[i]) >= 0.5 else 0.0
            else:
                T = f["w2c"][i]
                K = f["K"][i]
                xy = (
                    np.stack([center, center + 0.1 * up]) @ T[:3, :3].T + T[:3, 3]
                ) @ K.T
                dx, dy = np.diff(xy[:, :2] / xy[:, 2:], axis=0)[0]
                angle = float(np.degrees(np.arctan2(dx, -dy)))
                if noisy:
                    mask = cv2.resize(
                        masks[i].astype("uint8"),
                        im.size,
                        interpolation=cv2.INTER_NEAREST,
                    )
                    alpha = np.array(im.getchannel("A"))
                    alpha[~mask.astype(bool)] = 0
                    im.putalpha(Image.fromarray(alpha))
            if angle:
                im = im.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
            if mode != "fixed":
                im = im.crop(im.getchannel("A").getbbox())
            im.save(path / (tag + ".png"))
            records[tag] = dict(index=i, frame=str(f["names"][i]), roll_deg=angle)
            im = im.crop(im.getchannel("A").getbbox())
            im.thumbnail((230, 210))
            sheet.paste(im, (k * 240 + (240 - im.width) // 2, 220 - im.height), im)
            draw.text((k * 240 + 7, 225), f"{tag} {i}", fill="black")
        sheet.save(path / "overview.jpg", quality=92)
        plan["variants"][mode] = records
    plan["prepare_s"] = time.perf_counter() - start
    write(out / "plan.json", plan)
    print(out.name, plan["reasons"], variants, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--single", action="store_true")
    a = p.parse_args()
    build(a.data, a.out, a.fixed, a.single)
