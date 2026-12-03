"""End-to-end post-GS object reconstruction. Takes fitting data only."""

import argparse, os, sys, subprocess, time, shutil, json, hashlib
from pathlib import Path
import numpy as np

B = Path(__file__).resolve().parent


def main():
    a = argparse.ArgumentParser(description=__doc__)
    for k in ["data", "out", "source", "weights"]:
        a.add_argument("--" + k, type=Path, required=True)
    for k in ["gen-python", "gpu-python", "mesh-check-python"]:
        a.add_argument("--" + k, default=sys.executable)
    a.add_argument("--scale", type=float, default=1.0)
    a.add_argument(
        "--mode", choices=["direct", "upgrade", "exhaustive"], default="direct"
    )
    a.add_argument(
        "--previous", type=Path, help="Previous final PLY, requires --original"
    )
    a.add_argument(
        "--original",
        type=Path,
        help="Initial PLY with identical vertices/face indexing before deformation",
    )
    a.add_argument("--cache", type=Path, action="append", default=[])
    a.add_argument(
        "--allow-single",
        action="store_true",
        help="Permit the single-image control or fallback. Exhaustive study mode includes this control automatically.",
    )
    a.add_argument("--resume", action="store_true")
    a.add_argument("--geometry-only", action="store_true")
    args = a.parse_args()
    data = args.data.resolve()
    c = data.name
    out = args.out.resolve()
    if (args.previous is None) != (args.original is None):
        a.error("Supply both --previous and --original")
    if args.mode == "direct" and args.previous:
        a.error("Choose upgrade or exhaustive to use existing meshes")
    if args.scale <= 0 or not np.isfinite(args.scale):
        a.error("Invalid scale")
    if not args.geometry_only and not (data / "photos.npz").is_file():
        a.error("Provide photos.npz or use --geometry-only")
    from validate import validate

    validate(data, not args.geometry_only)
    out.mkdir(parents=True, exist_ok=args.resume)
    os.environ.update(
        ADAPT_ROOT=str(out),
        FIT_PY=args.gpu_python,
        MESH_CHECK_PY=args.mesh_check_python,
    )
    sys.path.insert(0, str(B / "engine"))
    import rank as r

    def cmd(py, script, *argv):
        subprocess.run([py, str(B / script), *map(str, argv)], check=True)

    def run(script, *argv):
        cmd(sys.executable, script, *argv)

    begin = time.time()
    d = out / "inputs" / c
    for k in ["fit.npz", "fit_rgba"]:
        r.attach(data / k, d / k)
    fingerprints = {
        str(p.resolve()): r.sha(p)
        for p in [
            *(data / "fit_rgba").glob("*.png"),
            *([args.previous, args.original] if args.previous else []),
            *([] if args.geometry_only else [data / "photos.npz"]),
        ]
    }
    config = dict(
        files=fingerprints,
        allow_single=args.allow_single,
        scale=args.scale,
        mode=args.mode,
        fit_sha=r.sha(data / "fit.npz"),
        data=str(data),
        previous=str(args.previous),
        original=str(args.original),
        weights=str(args.weights.resolve()),
        source=str(args.source.resolve()),
    )
    if (d / "config.json").exists() and r.load(d / "config.json") != config:
        raise ValueError("Changed inputs require a new output directory")
    r.save(d / "config.json", config)
    if not r.fit(c).exists():
        run("engine/clean.py", c)
        r.attach(out / "clean" / c / "fit.npz", r.fit(c))
    if not (r.gen(c) / "plan.json").exists():
        run("generation/inputs.py", data, r.gen(c), "--fixed", "--single")
    plan = r.load(r.gen(c) / "plan.json")

    def generate(v):
        options = [
            "--out",
            out / "generation",
            "--source",
            args.source.resolve(),
            "--weights",
            args.weights.resolve(),
            "--align-python",
            args.gpu_python,
        ]
        for path in args.cache:
            options += ["--cache", path.resolve()]
        cmd(
            args.gen_python,
            "generation/generate.py",
            *options,
            "--modes",
            v,
            "--data",
            data,
        )

    def fit_variant(v):
        run("engine/prepare.py", c, v)
        return r.inspect(c, v)

    def best(v, scores, maxbad):
        for k in sorted(scores, key=lambda k: -scores[k]["score"]):
            mesh = r.materialize(c, v, k, scores[k])
            bad = r.intersections(mesh)
            if bad <= maxbad:
                return (scores[k]["score"], v + "/" + k, mesh, bad)
        return None

    chosen = []
    reasons = []
    modes = []
    new_needed = True
    if args.mode != "direct":
        if args.previous:
            r.attach(args.previous, r.prev(c))
            r.attach(args.original, d / "original.ply")
        else:
            generate("fixed")
            modes.append("fixed")
            g = r.gen(c) / "fixed"
            r.attach(g / "full.ply", d / "original.ply")
            if not (r.prev(c).parent / "review.json").exists():
                prior = r.prev(c).parent
                if prior.exists():
                    prior.rename(
                        prior.with_name(
                            prior.name + ".incomplete." + str(time.time_ns())
                        )
                    )
                run(
                    "previous_code/run.py",
                    "--mesh",
                    g / "full.ply",
                    "--proxy",
                    g / "proxy.ply",
                    "--fit",
                    r.raw(c),
                    "--scale",
                    args.scale,
                    "--out",
                    r.prev(c).parent,
                    "--gpu-python",
                    args.gpu_python,
                    "--mesh-check-python",
                    args.mesh_check_python,
                )
        limit = r.intersections(r.prev(c))
        scores = fit_variant("previous")
        b = best("previous", scores, limit)
        chosen.append((scores["base"]["score"], "previous/base", r.prev(c), limit))
        if b:
            chosen.append((b[0] - 0.001, *b[1:]))
        q = scores[max(chosen, key=lambda x: x[0])[1].split("/")[1]]
        if q["metrics"]["iou"] < 0.90:
            reasons.append("silhouette")
        if q["metrics"]["f1"] < 0.78:
            reasons.append("boundary")
        if q["strain"] > 0.35:
            reasons.append("stretch")
        if plan["axes"]["rotate_major_axis"]:
            reasons.append("orientation")
        if "cross_view_mask_conflict" in plan["reasons"]:
            reasons.append("mask_conflict")
        new_needed = bool(reasons) or args.mode == "exhaustive"
    else:
        limit = 0
    if new_needed:
        for v in ["auto", "single"]:
            if v == "single" and not (args.allow_single or args.mode == "exhaustive"):
                continue
            if (
                v == "auto"
                and len(plan["variants"]["auto"]) < 2
                and not (args.allow_single or args.mode == "exhaustive")
            ):
                if chosen:
                    break
                raise RuntimeError(
                    "Insufficient distinct views. Supply more camera angles or explicitly permit --allow-single."
                )
            if v == "single" and not (
                args.mode == "exhaustive" or plan["retry_single"] or not chosen
            ):
                continue
            generate(v)
            modes.append(v)
            scores = fit_variant(v)
            b = best(v, scores, limit)
            if b:
                chosen.append((b[0] - 0.008, *b[1:]))
    if not chosen:
        raise RuntimeError(
            "No candidate passed the self-intersection check. Inspect runs/ before export."
        )
    best_score, tag, mesh, bad = max(chosen, key=lambda x: x[0])
    dest = out / "result"
    dest.mkdir(exist_ok=True)
    shutil.copyfile(mesh, dest / "mesh.ply")
    m = r.read(mesh)
    water = bool(m.is_watertight)
    m.apply_transform(r.trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    m.export(dest / "mesh.glb")
    if not args.geometry_only:
        run(
            "texture/paint.py",
            "--mesh",
            dest / "mesh.ply",
            "--fit",
            r.fit(c),
            "--photos",
            data / "photos.npz",
            "--out",
            dest / "paint",
        )
        shutil.copyfile(dest / "paint/refinedcolor.glb", dest / "color.glb")
    if not args.geometry_only:
        from export_mesh import export

        r.save(
            dest / "export.json", export(dest / "color.glb", dest / "clean_color.glb")
        )
    variant, stage = tag.split("/")
    evidence = r.inspect(c, variant)[stage]
    warnings = list(plan["reasons"])
    if evidence["metrics"]["iou"] < 0.85:
        warnings.append("weak_fit_silhouette")
    if evidence["metrics"]["f1"] < 0.65:
        warnings.append("weak_fit_boundary")
    if evidence["strain"] > 0.35:
        warnings.append("large_local_stretch")
    if not water:
        warnings.append("open_or_nonmanifold")
    if bad:
        warnings.append("self_intersections")
    with np.load(r.fit(c)) as fit:
        if np.any(fit["reliability"] < 0.25):
            warnings.append("check_target_masks")
    if not args.geometry_only:
        paint = r.load(dest / "paint/paint.json")
        if paint["observed"] / paint["vertices"] < 0.75:
            warnings.append("many_inferred_colors")
    r.save(
        dest / "review.json",
        dict(
            warnings=warnings,
            fit=evidence,
            notice="Inspect the back, thin parts, text and mask consistency. These checks use fitting views only.",
        ),
    )
    r.save(
        dest / "decision.json",
        dict(
            mode=args.mode,
            selected=tag,
            ranking=[
                dict(tag=k, adjusted_score=s, intersections=n) for s, k, p, n in chosen
            ],
            trigger=reasons,
            view_warnings=plan["reasons"],
            requested_generations=modes,
            watertight=water,
            intersections=bad,
            seconds_this_invocation=time.time() - begin,
            mesh_sha256=r.sha(mesh),
        ),
    )
    print(dest, tag)


if __name__ == "__main__":
    main()
