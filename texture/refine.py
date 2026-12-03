"""Fit-only robust photometric refinement. Retain the same topology and unobserved mask."""

import time, json, argparse, sys, shutil
from pathlib import Path
from hashlib import sha256
import numpy as np, trimesh, cv2
from scipy import sparse
from baseline import export, smooth
from render import colors, srgb
from paths import P, inputs

cv2.setNumThreads(1)


def rgba(s):
    c = np.clip(s, 0, 255) / 255
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return np.c_[np.rint(linear * 255), np.full(len(c), 255)].astype("uint8")


def load_samples(folder, n):
    blocks = []
    photos = []
    quality = []
    groups = []
    pixels = []
    for i, p in enumerate(sorted(folder.glob("*.npz"))):
        with np.load(p) as d:
            b = d["bary"]
            idx = d["tri"]
            q = d["q"]
            rgb = d["rgb"]
            H, W = d["size"]
            y = d["iy"]
            x = d["ix"]
        blocks.append(
            sparse.csr_matrix(
                (b.ravel(), idx.ravel(), np.arange(0, 3 * len(q) + 1, 3, dtype="i")),
                shape=(len(q), n),
            )
        )
        photos.append(rgb)
        quality.append(q)
        groups.append(np.full(len(q), i, "i"))
        pixels.append((y, x, H, W))
    return (
        sparse.vstack(blocks, format="csr"),
        np.vstack(photos).astype("f"),
        np.concatenate(quality),
        np.concatenate(groups),
        pixels,
    )


def solve(A, B, rgb, q, base, observed):
    # Robust RGB residuals use shared weights for all channels. Bound each update to avoid halos.
    x = base.copy()
    mass = B.T @ q
    scale = max(1e-7, float(np.percentile(mass[mass > 0], 55)))
    support = mass / (mass + 0.10 * scale)
    for it in range(5):
        residual = rgb - B @ x
        norm = np.abs(residual).mean(1)
        robust = q / np.sqrt(1 + (norm / (25 if it < 2 else 16)) ** 2)
        update = (B.T @ (robust[:, None] * residual)) / (
            (B.T @ robust)[:, None] + 0.055 * scale
        )
        x += 0.85 * np.clip(update, -40, 40)
        x = base + np.clip(x - base, -88, 88)
    # Separate slowly varying radiance error from uncertain conflicting details.
    delta = x - base
    reliability = support.astype("f") * observed
    z = smooth(A, np.c_[delta * reliability[:, None], reliability].astype("f"), 16)
    low = z[:, :3] / np.maximum(0.02, z[:, 3:4])
    high = delta - low
    consistency = (
        B.T @ (q / (1 + np.abs(rgb - B @ x).mean(1) / 30)) / np.maximum(mass, 1e-9)
    )
    confidence = np.clip((support * consistency) ** 0.5, 0, 1) * observed
    # Avoid printing the same stroke twice when photos disagree spatially. Measure
    # local contrast on both the existing paint and a freely corrected candidate.
    stats = smooth(A, np.c_[base, base**2, x, x**2].astype("f"), 32)
    mean, second, new_mean, new_second = np.split(stats, 4, axis=1)
    spread = np.sqrt(
        np.maximum(0, np.maximum(second - mean**2, new_second - new_mean**2)).mean(1)
    )
    # Expand the contrast guard across mesh neighborhoods so misregistered ink
    # cannot be reintroduced on a nearby blank region as a second faint stroke.
    local = np.clip((spread - 8) / 19, 0, 1).astype("f")
    protected_zone = np.maximum(local, np.clip(2.5 * smooth(A, local, 100), 0, 1))
    guard = (1 - protected_zone) ** 1.8
    # Broad radiance corrections may cross a camera seam; fine corrections on
    # printed markings are suppressed. Preserve the prior's fine texture.
    broad = smooth(A, low.astype("f"), 65)
    broad = np.clip(broad, -25, 25)
    protected = (
        guard[:, None] * (low + 0.75 * confidence[:, None] * high)
        + (1 - guard[:, None]) * 0.12 * broad
    )
    protected = np.clip(protected, -32, 32)
    detail = base - smooth(A, base, 2)
    out = {
        "prior": base,
        "tone": base + (0.10 + 0.65 * guard[:, None]) * broad,
        "protected": base + 0.88 * protected,
        "crisp": base
        + 0.88 * protected
        + 0.24 * confidence[:, None] * np.clip(detail, -30, 30),
    }
    return {k: np.clip(v, 0, 255) for k, v in out.items()}, confidence


def score(B, rgb, q, groups, pixels, cols, which):
    ids = np.flatnonzero(np.isin(groups, which))
    if not len(ids):
        raise ValueError("No validation observations")
    pred = srgb(B[ids] @ (rgba(cols)[:, :3].astype("f") / 255))
    scores = []
    g = groups[ids]
    rgb = rgb[ids]
    q = q[ids]
    for i in which:
        y, x, H, W = pixels[i]
        p = pred[g == i]
        target = rgb[g == i]
        quality = q[g == i]
        ok = quality > 0.015
        if not ok.any():
            continue
        err = np.abs(p - target).mean(1)
        # Evaluate local differences across adjacent interior pixels, including printed edges.
        lut = np.full((H + 1, W + 1), -1, "i")
        lut[y[ok], x[ok]] = np.flatnonzero(ok)
        gradients = []
        strength = []
        for dy, dx in [(1, 0), (0, 1)]:
            src = np.flatnonzero(ok)
            dst = lut[y[src] + dy, x[src] + dx]
            keep = dst >= 0
            a, b = src[keep], dst[keep]
            dp = p[a] - p[b]
            dt = target[a] - target[b]
            gradients.append(np.abs(dp - dt).mean(1))
            strength.append(np.abs(dp).mean(1) - np.abs(dt).mean(1))
        if not sum(map(len, gradients)):
            continue
        scores.append(
            [
                err[ok].mean(),
                np.concatenate(gradients).mean(),
                abs(np.concatenate(strength).mean()),
            ]
        )
    if not scores:
        raise ValueError("No usable views for photometric validation")
    mae, grad, contrast = map(float, np.mean(scores, 0))
    return dict(
        mae=mae,
        gradient=grad,
        contrast_gap=contrast,
        score=mae + 0.85 * grad + 0.7 * contrast,
    )


def refine(mesh, old, observed, samples, out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    m = trimesh.load(mesh, process=False)
    n = len(m.vertices)
    base = srgb(colors(old, m)).astype("f")
    obs = np.load(observed)["observed"].astype(bool)
    A = trimesh.graph.edges_to_coo(m.edges, count=n).tocsr().astype("f")
    A = sparse.diags(1 / np.maximum(1, np.asarray(A.sum(1)).ravel())) @ A
    B, rgb, q, g, pixels = load_samples(samples, n)
    # Only the correction omits these views. The painted prior and shape have seen all fit views.
    valid = np.unique(g[q > 0.015])
    hold = valid[1::3]
    if not len(hold):
        hold = valid[:1]
    train = ~np.isin(g, hold)
    if not (q[train] > 0.015).any():
        train = np.ones(len(q), bool)
    pilot, _ = solve(A, B[train], rgb[train], q[train], base, obs)
    diagnostics = {k: score(B, rgb, q, g, pixels, v, hold) for k, v in pilot.items()}
    chosen = min(diagnostics, key=lambda k: diagnostics[k]["score"])
    if diagnostics[chosen]["score"] > 0.994 * diagnostics["prior"]["score"]:
        chosen = "prior"
    cols, confidence = solve(A, B, rgb, q, base, obs)
    export(m, rgba(cols[chosen]), out / "refinedcolor.glb")
    gray = m.copy()
    gray.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    gray.visual.vertex_colors = np.tile([177, 184, 193, 255], (n, 1))
    gray.export(out / "refined.glb")
    np.savez_compressed(
        out / "observed.npz", observed=obs, confidence=confidence.astype("f")
    )
    report = dict(
        selected=chosen,
        pilot_views=hold.tolist(),
        pilot=diagnostics,
        vertices=n,
        faces=len(m.faces),
        fraction=float(obs.mean()),
        observed=int(obs.sum()),
        extended=int((~obs).sum()),
        confidence_mean=float(confidence.mean()),
        source_ply_sha256=sha256(mesh.read_bytes()).hexdigest(),
        colored_glb_sha256=sha256((out / "refinedcolor.glb").read_bytes()).hexdigest(),
        refine_seconds=time.monotonic() - start,
        same_geometry=True,
    )
    (out / "paint.json").write_text(json.dumps(report, indent=2))
    print(
        out.name,
        chosen,
        [(k, round(v["score"], 3)) for k, v in diagnostics.items()],
        flush=True,
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        d = inputs(c)
        refine(
            d["mesh"],
            d["old"],
            d["old"].parent / "observed.npz",
            P / "samples" / c,
            P / "fixed" / c,
        )
