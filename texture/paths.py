import json
from pathlib import Path

P = Path(__file__).resolve().parent
A = P.parent
R = A.parent
original = "teapot doll bear books vase holdout7 ding sign".split()


def inputs(c):
    if c in original:
        data = (R / "improve/blind" if c == "sign" else R) / "data" / c
        photos = Path(
            json.loads((data / "manifest.json").read_text())["render_archives"][1]
        )
        return dict(
            mesh=R / "improve/selected" / c / "mesh.ply",
            old=R / "improve/delivery" / c / "refinedcolor.glb",
            fit=R / "improve/clean" / c / "fit.npz",
            photos=photos,
            data=data,
        )
    data = A / "external/data" / c
    prev = A / "previous" / c
    return dict(
        mesh=prev / "mesh.ply",
        old=prev / "paint/refinedcolor.glb",
        fit=prev / "core/clean/object/fit.npz",
        photos=data / "photos.npz",
        data=data,
    )
