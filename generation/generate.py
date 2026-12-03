"""Run prepared reference plans. Exact image/seed/model cache; alignment always stays in the requested fit frame."""

import argparse, hashlib, json, os, sys, time, subprocess, shutil, traceback
from pathlib import Path
import numpy as np
from PIL import Image


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, d):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(d, indent=2))
    t.replace(p)


def read(p):
    return json.loads(p.read_text())


MODEL = "Hunyuan3D-2mv"
SUB = "hunyuan3d-dit-v2-mv"


def make_model():
    global torch
    sys.path.insert(0, str(args.source.resolve()))
    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    t = time.perf_counter()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        str(args.weights.resolve()), subfolder=SUB, use_safetensors=True, device="cuda"
    )
    torch.cuda.synchronize()
    return pipe, time.perf_counter() - t


def run(case, data, mode, plan):
    global pipe, loadtime
    d = args.out / case / mode
    views = plan["variants"][mode]
    paths = {k: d / "views" / (k + ".png") for k in views}
    hashes = {k: sha(p) for k, p in paths.items()}
    fit = data / "fit.npz"
    fid = sha(fit)
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Duplicate input images")
    if (d / "ready").exists():
        record = read(d / "info.json")
        if record["input_sha256"] != hashes or record["fit_sha256"] != fid:
            raise RuntimeError("Changed inputs, use a fresh output folder")
        return
    hit = None
    for p in [
        d / "generation.json",
        *[
            p
            for root in args.cache + [args.out]
            for p in sorted(root.glob("*/*/generation.json"))
        ],
    ]:
        if not p.exists() or not (p.parent / "generated_raw.ply").exists():
            continue
        r = read(p)
        if (
            r.get("input_sha256") == hashes
            and r.get("model") == MODEL
            and r.get("subfolder") == SUB
            and r.get("steps") == 30
            and r.get("seed") == 1234
            and r.get("octree_resolution") == 320
            and r.get("guidance_scale", 5.0) == 5.0
        ):
            hit = p.parent
            break
    if hit:
        if hit.resolve() != d.resolve():
            shutil.copyfile(hit / "generated_raw.ply", d / "generated_raw.ply")
        print("CACHE", case, mode, hit, flush=True)
    else:
        if pipe is None:
            pipe, loadtime = make_model()
        images = {k: Image.open(p).convert("RGBA") for k, p in paths.items()}
        if any(x.getchannel("A").getbbox() is None for x in images.values()):
            raise ValueError("Empty alpha")
        calls = []

        def capture(module, aa, kw):
            calls.append(
                dict(image_shape=list(kw["image"].shape), view_ids=kw["view_idxs"])
            )

        hook = pipe.conditioner.register_forward_pre_hook(capture, with_kwargs=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        try:
            mesh = pipe(
                image=images,
                num_inference_steps=30,
                guidance_scale=5.0,
                generator=torch.Generator().manual_seed(1234),
                octree_resolution=320,
                num_chunks=12000,
                output_type="trimesh",
                enable_pbar=False,
            )[0]
            torch.cuda.synchronize()
        finally:
            hook.remove()
        duration = time.perf_counter() - t
        assert (
            calls[0]["image_shape"][1] == len(images)
            and len(mesh.faces) > 0
            and np.isfinite(mesh.vertices).all()
        )
        mesh.export(d / "generated_raw.ply")
        r = dict(
            model=MODEL,
            subfolder=SUB,
            input_sha256=hashes,
            steps=30,
            seed=1234,
            octree_resolution=320,
            guidance_scale=5.0,
            inference_s=duration,
            shared_load_s=loadtime,
            faces=len(mesh.faces),
            gpu=torch.cuda.get_device_name(),
            peak_torch_gib=torch.cuda.max_memory_allocated() / 2**30,
            actual_conditioner_calls=calls,
        )
    save(d / "generation.json", r)
    if (
        hit
        and (hit / "pose.json").exists()
        and read(hit / "pose.json").get("fit_npz_sha256") == fid
        and (hit / "base_aligned.ply").exists()
    ):
        if hit.resolve() != d.resolve():
            for k in ["pose.json", "base_aligned.ply"]:
                shutil.copyfile(hit / k, d / k)
        reuse = True
    else:
        subprocess.run(
            [
                args.align_python,
                str(Path(__file__).with_name("align.py")),
                case,
                "--fit",
                str(fit),
                "--out",
                str(d),
            ],
            check=True,
        )
        reuse = False
    import trimesh

    pose = read(d / "pose.json")
    m = trimesh.load(
        d / "generated_raw.ply", force="mesh", process=False
    ).apply_transform(np.array(pose["raw_to_canonical"]))
    m.export(d / "full.ply")
    shutil.copyfile(d / "base_aligned.ply", d / "proxy.ply")
    record = dict(
        case=case,
        variant=mode,
        views=views,
        reasons=plan["reasons"],
        fit_sha256=fid,
        input_sha256=hashes,
        cache_hit=bool(hit),
        cache_source=str(hit) if hit else None,
        alignment_cached=reuse,
        prepare_s=plan["prepare_s"],
        inference_s=r["inference_s"],
        alignment_s=pose["timing_s"],
        actual_inference_s=0 if hit else r["inference_s"],
        actual_alignment_s=0 if reuse else pose["timing_s"],
        fit_iou=pose["fit_mean_iou"],
        mesh_sha256=sha(d / "full.ply"),
    )
    save(d / "info.json", record)
    (d / "ready").touch()
    print("READY", case, mode, record["fit_iou"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--plan-name", choices=["plan.json", "extra_plan.json"], default="plan.json"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--align-python", required=True)
    p.add_argument("--cache", type=Path, action="append", default=[])
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["fixed", "auto", "single"],
        default=["fixed", "auto", "single"],
    )
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument(
        "--include-extra",
        action="store_true",
        help="Run extra_plan.json single-view controls after planned cases",
    )
    args = p.parse_args()
    pipe = None
    loadtime = 0.0
    failed = []
    for mode in args.modes:
        for data in args.data:
            c = data.name
            plan = read(args.out / c / args.plan_name)
            extra = args.out / c / "extra_plan.json"
            if (
                mode == "single"
                and args.include_extra
                and mode not in plan["variants"]
                and extra.exists()
            ):
                plan = read(extra)
            if mode not in plan["variants"]:
                continue
            try:
                run(c, data, mode, plan)
            except Exception as ex:
                traceback.print_exc()
                failed.append((c, mode))
                save(args.out / c / mode / "error.json", dict(error=str(ex)))
    if failed:
        raise SystemExit(str(failed))
