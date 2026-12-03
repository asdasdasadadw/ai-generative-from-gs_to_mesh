"""Prepare input plans and run initial mesh generation/alignment, including optional controls."""

import argparse, subprocess, sys
from pathlib import Path
from inputs import build
from extra import add

B = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    for key in ["source", "weights", "align-python", "gen-python"]:
        p.add_argument("--" + key, required=True)
    p.add_argument(
        "--fixed", action="store_true", help="Generate the old four-reference control"
    )
    p.add_argument(
        "--all-singles",
        action="store_true",
        help="Generate single-view controls even on unflagged objects",
    )
    p.add_argument("--cache", type=Path, action="append", default=[])
    p.add_argument(
        "--only",
        choices=["auto", "fixed", "single"],
        help="Limit generation to this planned variant",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Use existing plans in the output folder; use only with unchanged inputs",
    )
    a = p.parse_args()
    if len(set(d.name for d in a.data)) != len(a.data):
        p.error("Each input directory needs a unique basename")
    for data in a.data:
        out = a.out / data.name
        if not (a.resume and (out / "plan.json").exists()):
            build(data, out, include_fixed=a.fixed)
        if a.all_singles:
            add(out)
    cmd = [
        a.gen_python,
        B / "generate.py",
        "--source",
        a.source,
        "--weights",
        a.weights,
        "--align-python",
        a.align_python,
        "--out",
        a.out,
    ]
    if a.all_singles:
        cmd.append("--include-extra")
    if a.only:
        cmd.extend(["--modes", a.only])
    for x in a.cache:
        cmd.extend(["--cache", x])
    subprocess.run([*cmd, "--data", *a.data], check=True)


if __name__ == "__main__":
    main()
