"""Experimental depth-prioritized refinement, selected on fitting cameras only."""

import sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "engine"))
from rank import *


def run(mesh, fpath, D, o, gpu):
    o.mkdir(parents=True, exist_ok=True)
    start = time.time()
    cfg = dict(mesh=sha(mesh), fit=sha(fpath), scale=D)
    if (o / "config.json").exists() and load(o / "config.json") != cfg:
        raise ValueError("Use a new output for different inputs")
    save(o / "config.json", cfg)
    if not (o / "ready").exists():
        subprocess.run(
            [
                gpu,
                E / "depth_fit.py",
                "--mesh",
                mesh,
                "--fit",
                fpath,
                "--scale",
                str(D),
                "--out",
                o,
            ],
            check=True,
        )
    f = dict(np.load(fpath))
    m = read(mesh)
    bad = intersections(mesh)
    rows = []
    best = -np.inf
    for n in [0, 12, 24, 40]:
        p = o / f"level{n}.ply" if n else mesh
        g = read(p)
        b = intersections(p) if n else bad
        a = means(observe(g, f, D), f["reliability"])
        strain = distortion(g, m)
        score = (
            a["iou"]
            + 0.18 * a["f1"]
            - 12 * a["depth"]
            - 0.012 * strain
            - (0.0004 if n else 0.0)
        )
        if not n:
            base = a
        eligible = bool(
            b <= bad
            and a["iou"] >= base["iou"] - 0.004
            and a["f1"] >= base["f1"] - 0.012
            and a["depth"] <= base["depth"]
        )
        rows.append(
            dict(
                level=n,
                intersections=b,
                score=score,
                fit=a,
                strain=strain,
                eligible=eligible,
            )
        )
        if eligible and score > best:
            best = score
            winner = p
            level = n
    shutil.copyfile(winner, o / "mesh.ply")
    save(
        o / "decision.json",
        dict(
            source=sha(mesh),
            sha256=sha(o / "mesh.ply"),
            candidates=rows,
            level=level,
            seconds=time.time() - start,
        ),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ["mesh", "fit", "out"]:
        a.add_argument("--" + k, required=True, type=Path)
    a.add_argument("--scale", type=float, default=1)
    a.add_argument("--gpu-python", default=sys.executable)
    x = a.parse_args()
    run(x.mesh, x.fit, x.scale, x.out, x.gpu_python)
