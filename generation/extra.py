"""Write a separate single-view ablation plan without modifying route decisions."""

import argparse, json, shutil
from pathlib import Path
from PIL import Image


def add(case):
    p = json.loads((case / "plan.json").read_text())
    if "single" in p["variants"]:
        return False
    source = case / "auto/views/front.png"
    out = case / "single/views"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "front.png").exists() and source.read_bytes() != (
        out / "front.png"
    ).read_bytes():
        raise RuntimeError("Existing image differs")
    shutil.copyfile(source, out / "front.png")
    im = Image.open(source).convert("RGBA")
    im.thumbnail((230, 210))
    sheet = Image.new("RGB", (240, 250), "#edf0f4")
    sheet.paste(im, ((240 - im.width) // 2, 220 - im.height), im)
    sheet.save(out / "overview.jpg", quality=92)
    p["variants"] = {"single": {"front": p["variants"]["auto"]["front"]}}
    p["ablation_only"] = True
    (case / "extra_plan.json").write_text(json.dumps(p, indent=2))
    return True


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("cases", nargs="+", type=Path)
    for c in a.parse_args().cases:
        print(c, add(c))
