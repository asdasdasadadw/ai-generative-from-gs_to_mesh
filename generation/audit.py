"""Verify metadata and generated file fingerprints, without using any held-out files."""

from pathlib import Path
import argparse, hashlib, json, csv


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def audit(root, complete):
    rows = []
    for plan in sorted(root.glob("*/plan.json")):
        c = plan.parent
        meta = read(plan)
        vs = meta["variants"].copy()
        if (c / "extra_plan.json").exists():
            vs.update(read(c / "extra_plan.json")["variants"])
        for k, views in vs.items():
            d = c / k
            if "front" not in views or len(
                set(v["index"] for v in views.values())
            ) != len(views):
                raise ValueError((c, k, "bad views"))
            if not (d / "ready").exists():
                if complete:
                    raise RuntimeError((c, k, "not ready"))
                continue
            info = read(d / "info.json")
            gen = read(d / "generation.json")
            pose = read(d / "pose.json")
            assert info["views"] == views
            assert (
                info["input_sha256"]
                == gen["input_sha256"]
                == {v: sha(d / "views" / (v + ".png")) for v in views}
            )
            assert info["fit_sha256"] == pose["fit_npz_sha256"]
            assert sha(d / "full.ply") == info["mesh_sha256"]
            assert sha(d / "proxy.ply") == sha(d / "base_aligned.ply")
            assert gen["actual_conditioner_calls"][0]["image_shape"][1] == len(views)
            rows.append(
                dict(
                    case=c.name,
                    variant=k,
                    control_only=k == "fixed"
                    or (k == "single" and not meta["retry_single"]),
                    views=" ".join(views),
                    frames=" ".join(str(x["index"]) for x in views.values()),
                    reasons=" ".join(meta["reasons"]),
                    fit_iou=info["fit_iou"],
                    cache=info["cache_hit"],
                    generation_s=info["inference_s"],
                    alignment_s=info["alignment_s"],
                    actual_generation_s=info["actual_inference_s"],
                    actual_alignment_s=info["actual_alignment_s"],
                )
            )
    if rows:
        with (root / "audit.csv").open("w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    print("Checked", len(rows), "variants", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--complete", action="store_true")
    a = p.parse_args()
    audit(a.root, a.complete)
