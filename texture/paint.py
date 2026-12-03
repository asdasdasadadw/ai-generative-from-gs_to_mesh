"""Conservative photometric correction with local detail protection."""

from pathlib import Path
import argparse, subprocess, sys, json, tempfile, time
from hashlib import sha256
import numpy as np
from collect import collect
from refine import refine

HERE = Path(__file__).resolve().parent


def run(mesh, fit, photos, out, prior=None, observed=None):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    if prior is None:
        prev = out / "prior"
        subprocess.run(
            [
                sys.executable,
                str(HERE / "baseline.py"),
                "--mesh",
                str(mesh),
                "--fit",
                str(fit),
                "--photos",
                str(photos),
                "--out",
                str(prev),
            ],
            check=True,
        )
        prior = prev / "refinedcolor.glb"
        observed = prev / "observed.npz"
    if observed is None:
        raise ValueError("Existing paint requires an observed.npz mask")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        collect(mesh, fit, photos, Path(tmp))
        refine(mesh, prior, observed, Path(tmp), out)
    path = out / "paint.json"
    r = json.loads(path.read_text())
    r.update(
        seconds=time.monotonic() - start,
        fit_sha256=sha256(fit.read_bytes()).hexdigest(),
        views=np.load(fit)["names"].astype(str).tolist(),
        color_encoding="normalized uint8 linear sRGB",
        confidence="heuristic photometric agreement and support. Zero for inferred colors.",
    )
    path.write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ["mesh", "fit", "photos", "out", "prior", "observed"]:
        a.add_argument("--" + k, type=Path, required=k not in ["prior", "observed"])
    run(**vars(a.parse_args()))
