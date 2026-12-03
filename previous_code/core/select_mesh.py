"""Freeze geometry without opening eval.npz. Three internal views check sensitivity to leaving them out of the warp fit."""

from score import *
import subprocess, shutil, hashlib

EXTERNAL = os.getenv("MESH_CHECK_PY", sys.executable)
PROFILES = ["original_balanced", "transform_balanced", "transform_surface"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def intersection(p):
    r = subprocess.run(
        [EXTERNAL, str(R / "eval/intersections.py"), str(p)],
        check=True,
        capture_output=True,
        text=True,
    )
    return int(r.stdout.splitlines()[-1])


def choose(c):
    out = P / "selected" / c
    if (out / "ready").exists():
        return
    assert all((P / "runs" / c / t / "ready").exists() for t in PROFILES)
    score(c)
    metrics = load(P / "fit_scores" / c / "summary.json")
    paths = dict(candidates(c))
    f = dict(np.load(P / "clean" / c / "fit.npz"))
    check = np.argsort(f["names"])[
        np.linspace(1, len(f["mask"]) - 3, 3).round().astype(int)
    ]
    base = trimesh.load(old(c) / "full.ply", process=False)
    best = {
        t: max(
            (k for k in metrics if k.startswith(t + "/")),
            key=lambda k: metrics[k]["score"],
        )
        for t in PROFILES
    }
    # Test the top two recipes with fewer cameras. Their initial alignment and mask cleanup
    # still saw all fitting cameras. This is a stability penalty, not external validation.
    rank = {"old": dict(score=metrics["old"]["score"], penalty=0)}
    for t in sorted(PROFILES, key=lambda t: -metrics[best[t]]["score"])[:2]:
        start, profile = t.split("_")
        subprocess.run(
            [
                os.environ["FIT_PY"],
                str(P / "optimize.py"),
                c,
                "--start",
                start,
                "--profile",
                profile,
                "--split",
                "--steps",
                "60",
            ],
            check=True,
        )
        key = best[t]
        p = P / "pilot" / c / (key + ".ply")
        m = trimesh.load(p, process=False)
        rows = observe(m, f, scale(c), check)
        w = f["reliability"][check]
        w = np.maximum(w, 0.001)
        v = aggregate(rows, w, ratio(m, base))
        full = load(P / "fit_scores" / c / (key + ".json"))["views"]
        ref = aggregate([full[i] for i in check], w, metrics[key]["strain"])
        penalty = 0.35 * max(0, ref["score"] - v["score"] - 0.01)
        for k in metrics:
            if k.startswith(t + "/"):
                rank[k] = dict(
                    score=metrics[k]["score"] - penalty,
                    penalty=penalty,
                    pilot_for=key,
                    internal=v,
                    reference=ref,
                )
    oldbad = intersection(paths["old"])
    rejected = {}
    for k in sorted(rank, key=lambda k: -rank[k]["score"]):
        bad = oldbad if k == "old" else intersection(paths[k])
        if bad > oldbad:
            rejected[k] = bad
            continue
        break
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(paths[k], out / "mesh.ply")
    m = trimesh.load(paths[k], process=False)
    assert np.isfinite(m.vertices).all() and np.array_equal(m.faces, base.faces)
    save(
        out / "decision.json",
        dict(
            case=c,
            selected=k,
            sha256=sha(out / "mesh.ply"),
            metrics=metrics[k],
            old=metrics["old"],
            ranking=rank,
            rejected_intersections=rejected,
            old_intersections=oldbad,
            intersections=bad,
            watertight=bool(m.is_watertight),
            vertices=len(m.vertices),
            faces=len(m.faces),
            internal_frames=f["names"][check].tolist(),
        ),
    )
    (out / "ready").touch()
    print("SELECTED", c, k, flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        choose(c)
