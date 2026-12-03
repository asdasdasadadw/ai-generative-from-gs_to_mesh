"""Post-selection evaluation only. No tone fitting and no synthetic lighting."""

import json
import struct
import sys

import numpy as np
import open3d as o3d
import trimesh

from baseline import make_scene, rays_for


def colors(path, mesh):
    b = path.read_bytes()
    n = struct.unpack_from("<I", b, 12)[0]
    g = json.loads(b[20 : 20 + n])
    p = g["meshes"][0]["primitives"][0]

    def field(index, dt):
        a = g["accessors"][index]
        v = g["bufferViews"][a["bufferView"]]
        assert "byteStride" not in v
        start = 28 + n + v.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(
            b, dt, count=v["byteLength"] // np.dtype(dt).itemsize, offset=start
        )

    xyz = field(p["attributes"]["POSITION"], "<f4").reshape(-1, 3)
    assert np.allclose(xyz, mesh.vertices[:, [0, 2, 1]] * [1, 1, -1], atol=1e-6)
    faces = field(
        p["indices"],
        {5125: "<u4", 5123: "<u2"}[g["accessors"][p["indices"]]["componentType"]],
    ).reshape(-1, 3)
    assert np.array_equal(faces, mesh.faces)
    a = g["accessors"][p["attributes"]["COLOR_0"]]
    assert a["normalized"] and a["componentType"] == 5121 and a["type"] == "VEC4"
    return (
        field(p["attributes"]["COLOR_0"], "u1").reshape(-1, 4)[:, :3].astype("f") / 255
    )


def srgb(c):
    return 255 * np.where(
        c <= 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 0) ** (1 / 2.4) - 0.055
    )


def load(path, glbs):
    m = trimesh.load(path, process=False)
    return (
        make_scene(m),
        np.asarray(m.faces),
        {k: colors(v, m) for k, v in glbs.items()},
    )


def render(scene, faces, cols, rays):
    hit = scene.cast_rays(o3d.core.Tensor(rays), nthreads=3)
    ok = np.isfinite(hit["t_hit"].numpy())
    ids = hit["primitive_ids"].numpy()[ok]
    uv = hit["primitive_uvs"].numpy()[ok]
    bary = np.c_[1 - uv.sum(1), uv]
    tri = faces[ids]
    images = {}
    for k, col in cols.items():
        image = np.zeros((*ok.shape, 3), dtype="f")
        image[ok] = srgb(np.einsum("ij,ijc->ic", bary, col[tri]))
        images[k] = image
    return ok, images
