from pathlib import Path
import json, numpy as np

P = Path(__file__).resolve().parent
R = P.parent
CASES = "teapot doll bear books vase holdout7 ding".split()


def root(c):
    return P / "blind" if c == "sign" else R


def old(c):
    return R / "ding_detail" if c == "ding" else root(c) / "frozen_mv" / c


def prior(c):
    return root(c) / "joint_mv/runs" / c / "four"


def scale(c):
    return json.loads((prior(c) / "hybrid.json").read_text())["voxel"] * 100


def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def load(p):
    return json.loads(p.read_text())


def raw(c):
    return root(c) / "data" / c / "fit.npz"
