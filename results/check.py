"""Recompute the six-object 2DGS table directly from the published rows."""
import csv
from pathlib import Path
from statistics import mean

def read(name, method):
    with Path(__file__).with_name(name).open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f)
                if r["case"].endswith("_gs") and r["method"] == method]
    assert len(rows) == len({r["case"] for r in rows}) == 6
    return rows

for method in ("first", "previous", "multi"):
    geom = read("几何.csv", method)
    truth = read("真实三维.csv", method)
    assert {r["case"] for r in geom} == {r["case"] for r in truth}
    mm, pct, f1 = [mean(float(r[k]) for r in truth)
                   for k in ("chamfer_mm", "chamfer_pct", "f1_1")]
    iou = mean(float(r["iou"]) for r in geom)
    print(f"{method:10s} {mm:.3f} mm  {pct:.3f}%  F1 {f1:.2%}  IoU {iou:.2%}")
