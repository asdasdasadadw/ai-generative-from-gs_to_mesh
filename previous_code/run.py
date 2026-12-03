"""Run the frozen geometry recipe in a fresh directory. No test views required."""

import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np, trimesh

B = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["mesh", "proxy", "fit", "photos", "baseline", "out"]:
        p.add_argument("--" + k, type=Path, required=k not in ["photos", "baseline"])
    p.add_argument("--scale", type=float, required=True)
    p.add_argument("--gpu-python", default=sys.executable)
    p.add_argument("--mesh-check-python", default=sys.executable)
    a = p.parse_args()
    if not np.isfinite(a.scale) or a.scale <= 0:
        p.error("Positive scene scale required")
    with np.load(a.fit, allow_pickle=False) as f:
        n, h, w = f["mask"].shape
        if n < 6 or len(set(f["names"])) != n:
            p.error("Need at least six distinct cameras")
        for key in ["gs_depth", "gs_alpha"]:
            if f[key].shape != (n, h, w):
                p.error("Shape mismatch: " + key)
        if a.photos and "rgb" not in f:
            p.error("fit.npz needs rgb to paint")
        if f["K"].shape != (n, 3, 3) or f["w2c"].shape != (n, 4, 4):
            p.error("Invalid camera array")
        if not np.all(
            np.any(
                (f["gs_alpha"] > 160)
                & (f["gs_depth"] > 0)
                & np.isfinite(f["gs_depth"])
                & f["mask"].astype(bool),
                axis=(1, 2),
            )
        ):
            p.error("Exclude empty views and use alpha in 0..255")
        axes = f["w2c"][:, 2, :3]
        bias = float(np.linalg.norm(axes.mean(0)))
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for k in ["core", "eval"]:
        shutil.copytree(B / k, out / k, ignore=shutil.ignore_patterns("__pycache__"))
    c = "object"
    base = out / "frozen_mv" / c
    prior = out / "joint_mv/runs" / c / "four"
    data = out / "data" / c
    for d in [base, prior, data]:
        d.mkdir(parents=True)
    for src, dst in [
        (a.mesh, base / "full.ply"),
        (a.proxy, prior / "base_aligned.ply"),
        (a.fit, data / "fit.npz"),
    ]:
        shutil.copyfile(src, dst)
    (prior / "hybrid.json").write_text(json.dumps({"voxel": a.scale / 100}))
    os.environ.update(
        FIT_PY=a.gpu_python,
        MESH_CHECK_PY=a.mesh_check_python,
        ALIGN_ROOT=str(out),
        ALIGN_OUT=str(out / "core/align"),
    )

    def run(name, *args, gpu=False):
        subprocess.run(
            [
                a.gpu_python if gpu else sys.executable,
                str(out / "core" / (name + ".py")),
                *map(str, args),
            ],
            check=True,
        )

    if a.baseline:
        shutil.copyfile(a.baseline, base / "refined.ply")
    else:
        run(
            "fit",
            "--mesh",
            a.mesh,
            "--proxy",
            a.proxy,
            "--fit",
            a.fit,
            "--scale",
            a.scale,
            "--out",
            base,
            gpu=True,
        )
    run("clean", c)
    run("align", c, gpu=True)
    for start, profile in [
        ("original", "balanced"),
        ("transform", "balanced"),
        ("transform", "surface"),
    ]:
        run("optimize", c, "--start", start, "--profile", profile, gpu=True)
    run("select_mesh", c)
    sel = out / "core/selected" / c
    shutil.copyfile(sel / "mesh.ply", out / "mesh.ply")
    shutil.copyfile(sel / "decision.json", out / "decision.json")
    m = trimesh.load(out / "mesh.ply", process=False)
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    m.export(out / "mesh.glb")
    clean = out / "core/clean" / c
    if a.photos:
        run(
            "paint",
            "--mesh",
            out / "mesh.ply",
            "--fit",
            clean / "fit.npz",
            "--photos",
            a.photos,
            "--out",
            out / "paint",
        )
    decision = json.loads((out / "decision.json").read_text())
    frames = json.loads((clean / "audit.json").read_text())
    warnings = []
    if bias > 0.55:
        warnings.append(
            "One-sided camera coverage. Inspect the unseen side and consider regenerating with upright references."
        )
    if min(v["weight"] for v in frames) < 0.25:
        warnings.append(
            "Inconsistent masks or depths. Check target identity across frames."
        )
    if decision["metrics"]["strain"] > 0.4:
        warnings.append("Large local stretch. Inspect thin parts and side views.")
    if decision["metrics"]["iou"] < 0.85:
        warnings.append(
            "Weak silhouette agreement. Check masks and the generated shape."
        )
    if not decision["watertight"]:
        warnings.append("Open or non-manifold mesh. Check before printing.")
    if decision["intersections"]:
        warnings.append("Self-intersecting faces remain.")
    (out / "review.json").write_text(
        json.dumps(dict(view_direction_bias=bias, warnings=warnings), indent=2)
    )
    print(out, warnings)


if __name__ == "__main__":
    main()
