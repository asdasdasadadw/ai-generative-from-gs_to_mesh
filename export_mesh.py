"""Remove only triangles with repeated vertex indices. Preserve visible geometry and RGBA."""

from pathlib import Path
import argparse, json, hashlib, struct
import numpy as np, trimesh


def stats(m):
    counts = np.bincount(m.edges_unique_inverse)
    return dict(
        vertices=len(m.vertices),
        faces=len(m.faces),
        boundary=int((counts == 1).sum()),
        nonmanifold=int((counts > 2).sum()),
        watertight=bool(m.is_watertight),
        winding=bool(m.is_winding_consistent),
        zero_area=int((m.area_faces == 0).sum()),
    )


def export(src, out):
    if src.resolve() == out.resolve():
        raise ValueError("Choose a separate output path")
    raw = src.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + n])
    payload = bytearray(raw[28 + n :])
    if len(doc["meshes"]) != 1 or len(doc["meshes"][0]["primitives"]) != 1:
        raise ValueError("Expected one primitive")
    prim = doc["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    if "COLOR_0" not in attrs or prim.get("mode", 4) != 4:
        raise ValueError("Expected vertex-colored triangles")
    a = doc["accessors"][prim["indices"]]
    view = doc["bufferViews"][a["bufferView"]]
    if "byteStride" in view or "sparse" in a or view.get("buffer", 0) != 0:
        raise ValueError("Expected packed index buffer")
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    dtype = {5125: "<u4", 5123: "<u2"}[a["componentType"]]
    f = (
        np.frombuffer(payload, dtype, offset=start, count=a["count"])
        .reshape(-1, 3)
        .copy()
    )
    m = trimesh.load(src, force="mesh", process=False)
    before = stats(m)
    if not np.array_equal(m.faces, f):
        raise ValueError("Unexpected face ordering")
    keep = (f[:, 0] != f[:, 1]) & (f[:, 0] != f[:, 2]) & (f[:, 1] != f[:, 2])
    data = f[keep].tobytes()
    payload[start : start + len(data)] = data
    a.update(
        count=int(3 * keep.sum()), min=[int(f[keep].min())], max=[int(f[keep].max())]
    )
    head = json.dumps(doc, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    body = (
        struct.pack("<I4s", len(head), b"JSON") + head + raw[20 + n : 28 + n] + payload
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(
        raw[:8] + struct.pack("<I", len(body) + 12) + body if (~keep).any() else raw
    )
    g = trimesh.load(out, force="mesh", process=False)
    if not np.array_equal(g.faces, f[keep]) or not np.array_equal(
        m.vertices, g.vertices
    ):
        raise ValueError("Export did not preserve geometry")
    for idx in attrs.values():
        v = doc["bufferViews"][doc["accessors"][idx]["bufferView"]]
        i = v.get("byteOffset", 0)
        j = i + v["byteLength"]
        if payload[i:j] != raw[28 + n + i : 28 + n + j]:
            raise ValueError("Changed vertex attributes")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(
        before=before,
        after=stats(g),
        removed=int((~keep).sum()),
        input_sha=sha(src),
        output_sha=sha(out),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("src", type=Path)
    a.add_argument("out", type=Path)
    x = a.parse_args()
    print(json.dumps(export(x.src, x.out), indent=2))
