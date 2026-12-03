"""Repair compact unsupported dark spots on a vertex-colored GLB. Fit views only."""

import argparse, json, struct
from hashlib import sha256
from pathlib import Path
from collections import Counter
import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import spsolve


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def srgb(x):
    return 255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def encode(c):
    x = np.clip(c / 255, 0, 1)
    return np.rint(
        255 * np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    ).astype("u1")


L = np.array([0.2126, 0.7152, 0.0722])


def rgba_buffer(buf, mesh):
    n = struct.unpack_from("<I", buf, 12)[0]
    g = json.loads(buf[20 : 20 + n])
    if len(g["meshes"]) != 1 or len(g["meshes"][0]["primitives"]) != 1:
        raise ValueError("Need one primitive")
    p = g["meshes"][0]["primitives"][0]

    def field(idx, dim):
        a = g["accessors"][idx]
        v = g["bufferViews"][a["bufferView"]]
        if v.get("buffer", 0) != 0 or "sparse" in a:
            raise ValueError("Unsupported storage")
        dt = np.dtype(
            {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        )
        return np.ndarray(
            (a["count"], dim),
            dt,
            buffer=buf,
            offset=28 + n + v.get("byteOffset", 0) + a.get("byteOffset", 0),
            strides=(v.get("byteStride", dim * dt.itemsize), dt.itemsize),
        )

    i = p["attributes"]["COLOR_0"]
    a = g["accessors"][i]
    if not (a.get("normalized") and a["componentType"] == 5121 and a["type"] == "VEC4"):
        raise ValueError("Expected normalized RGBA8")
    if not np.allclose(
        field(p["attributes"]["POSITION"], 3),
        mesh.vertices[:, [0, 2, 1]] * [1, 1, -1],
        atol=1e-6,
    ) or not np.array_equal(field(p["indices"], 1).reshape(-1, 3), mesh.faces):
        raise ValueError("Mesh and GLB mismatch")
    return field(i, 4)


def build_scene(m):
    import open3d as o

    scene = o.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(
        o.core.Tensor(np.ascontiguousarray(m.vertices, dtype="f")),
        o.core.Tensor(np.ascontiguousarray(m.faces, dtype="uint32")),
    )
    return scene


def evidence(scene, xyz, normals, centers, radii, gaps, fit, scale):
    """Protect even a single corroborating photo. Require a usable view for editing."""
    import open3d as o

    count = np.zeros((len(centers), 2), int)
    if not len(centers):
        return count
    pos = xyz[centers]
    with np.load(fit) as f:
        for k, t, mask, image in zip(*(f[key] for key in ("K", "w2c", "mask", "rgb"))):
            eye = -t[:3, :3].T @ t[:3, 3]
            delta = pos - eye
            dist = np.linalg.norm(delta, axis=1)
            dirs = delta / dist[:, None]
            rays = np.c_[np.broadcast_to(eye, pos.shape), dirs].astype("f")
            hit = scene.cast_rays(o.core.Tensor(rays), nthreads=2)["t_hit"].numpy()
            pix = (pos @ t[:3, :3].T + t[:3, 3]) @ k.T
            valid = (
                (abs(hit - dist) < 0.004 * scale)
                & ((normals[centers] * dirs).sum(1) < -0.28)
                & (pix[:, 2] > 0)
            )
            gray = image @ L
            for j in np.flatnonzero(valid):
                x, y = pix[j, :2] / pix[j, 2]
                r = max(1.35, radii[j] * k[0, 0] / pix[j, 2] + 0.6)
                u, v = int(round(x)), int(round(y))
                if not (
                    0 <= u < mask.shape[1] and 0 <= v < mask.shape[0] and mask[v, u]
                ):
                    continue
                b = int(np.ceil(2.6 * r))
                s = np.s_[max(v - b, 0) : v + b + 1, max(u - b, 0) : u + b + 1]
                yy, xx = np.indices(mask[s].shape)
                d = np.hypot(xx + max(u - b, 0) - x, yy + max(v - b, 0) - y)
                core = gray[s][(d <= r) & (mask[s] > 0)]
                ring = gray[s][(d > r * 1.4) & (d <= r * 2.6) & (mask[s] > 0)]
                if len(core) < 3 or len(ring) < 9:
                    continue
                contrast = np.median(ring) - np.percentile(core, 12)
                if contrast > max(12, 0.33 * gaps[j]):
                    count[j, 1] += 1
                elif contrast < max(9, 0.19 * gaps[j]):
                    count[j, 0] += 1
    return count


def repair(mesh, src, fit, out):
    if out.resolve() == src.parent.resolve():
        raise ValueError("Use a separate output directory")
    m = trimesh.load(mesh, process=False)
    xyz = np.asarray(m.vertices)
    scale = np.max(m.extents)
    buf = bytearray(src.read_bytes())
    rgba = rgba_buffer(buf, m)
    old = rgba[:, :3].copy()
    rgb = srgb(old.astype(float) / 255)
    y = rgb @ L
    i, j = m.edges_unique.T
    graph = sparse.csr_matrix(
        (np.ones(len(i) * 2), (np.r_[i, j], np.r_[j, i])), shape=(len(y), len(y))
    )
    # Graph closing measures dark depressions without crossing disconnected surface sheets.
    g = graph + sparse.eye(len(y), format="csr")
    z = y.copy()
    for op in (np.maximum, np.minimum):
        for _ in range(9):
            z = op.reduceat(z[g.indices], g.indptr[:-1])
    ids = np.flatnonzero(z - y > 13)
    n, labels = csgraph.connected_components(graph[ids][:, ids], directed=False)
    groups = (
        np.split(ids[np.argsort(labels)], np.cumsum(np.bincount(labels))[:-1])
        if n
        else []
    )
    counts = Counter()
    candidates = []
    for a in groups:
        peak = a[np.argmax((z - y)[a])]
        if z[peak] - y[peak] < 25:
            counts["weak"] += 1
            continue
        span = np.linalg.norm(np.ptp(xyz[a], axis=0))
        if span > 0.045 * scale or len(a) > 480:
            counts["large"] += 1
            continue
        if len(a) >= 6:
            s = np.linalg.svd(xyz[a] - xyz[a].mean(0), compute_uv=False)
            if s[0] > 3.4 * s[1]:
                counts["elongated"] += 1
                continue
        ring = a
        for _ in range(3):
            ring = np.unique(g[ring].indices)
        ring = np.setdiff1d(ring, a)
        if len(ring) < 5:
            counts["open"] += 1
            continue
        gap = np.median(y[ring]) - y[peak]
        if (
            gap < 22
            or np.ptp(np.percentile(y[ring], [10, 90])) > max(38, 0.62 * gap)
            or np.mean(y[ring] < y[peak] + 0.45 * gap) > 0.12
        ):
            counts["busy"] += 1
            continue
        # A wider high-contrast neighborhood is a warning for letters, eyes and trim.
        halo = np.r_[a, ring]
        for _ in range(9):
            halo = np.unique(g[halo].indices)
        surround = y[np.setdiff1d(halo, a)]
        if np.ptp(np.percentile(surround, [4, 95])) > 72:
            counts["near_detail"] += 1
            continue
        center = int(a[np.argmin(np.linalg.norm(xyz[a] - xyz[a].mean(0), axis=1))])
        candidates.append((a, center, span, gap))
    centers = np.array([v[1] for v in candidates], int)
    support = evidence(
        build_scene(m),
        xyz,
        m.vertex_normals,
        centers,
        np.array([v[2] * 0.42 for v in candidates]),
        np.array([v[3] for v in candidates]),
        fit,
        scale,
    )
    patches = []
    lap = csgraph.laplacian(graph).tocsr()
    for (a, center, span, gap), (clear, dark) in zip(candidates, support):
        if dark:
            counts["photo_dark"] += 1
            continue
        if not clear:
            counts["no_clear_view"] += 1
            continue
        # Dirichlet interpolation fixes the surrounding colors exactly.
        h = lap[a][:, a]
        rhs = h @ rgb[a] - lap[a] @ rgb
        fill = spsolve(h, rhs)
        rgba[a, :3] = encode(0.94 * fill + 0.06 * rgb[a])
        patches.append(
            dict(
                center=center,
                n=len(a),
                span=float(span / scale),
                gap=float(gap),
                clear=int(clear),
            )
        )
    changed = np.flatnonzero((rgba[:, :3] != old).any(1))
    out.mkdir(exist_ok=True, parents=True)
    dest = out / "refinedcolor.glb"
    tmp = out / "refinedcolor.glb.tmp"
    tmp.write_bytes(buf)
    tmp.replace(dest)
    rgba[:, :3] = old
    if sha256(buf).hexdigest() != digest(src):
        raise RuntimeError("Non-RGB bytes changed")
    stats = dict(
        method_sha256=digest(Path(__file__)),
        mesh_sha256=digest(mesh),
        source_sha256=digest(src),
        fit_sha256=digest(fit),
        output_sha256=digest(dest),
        vertices=len(y),
        changed=len(changed),
        fraction=len(changed) / len(y),
        components=n,
        rejected=counts,
        edited=len(patches),
        patches=patches,
    )
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(out, len(changed), len(patches), counts, flush=True)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("mesh", "src", "fit", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    repair(**vars(p.parse_args()))
