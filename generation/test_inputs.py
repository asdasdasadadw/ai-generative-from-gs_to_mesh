"""Small CPU checks. Run with python -m unittest test_inputs in this folder."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from extra import add
from inputs import TAGS, build, choose


def directions(degrees):
    a = np.radians(degrees)
    return np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=1)


def select(angles, quality=None, reliability=None):
    n = len(angles)
    return choose(
        directions(angles),
        np.array([0.0, 0.0, 1.0]),
        None,
        False,
        np.ones(n) if quality is None else np.asarray(quality),
        np.ones(n) if reliability is None else np.asarray(reliability),
    )[0]


def make_fixture(path, az):
    # Analytic sphere and a 90-degree roll on camera zero. No held-out files.
    path.mkdir()
    (path / "fit_rgba").mkdir()
    n = len(az)
    y, x = np.mgrid[-32:32, -32:32]
    a = 1 + (x * x + y * y) / 100**2
    det = 9 - a * (9 - .48**2)
    mask = det >= 0
    depth = np.where(mask, (3 - np.sqrt(det.clip(0))) / a, 0)
    rgba = np.zeros((64, 64, 4), np.uint8)
    rgba[..., :3] = np.where(mask[..., None], 125, 24)
    rgba[..., 3] = 255 * mask
    transforms = []
    for i, eye in enumerate(directions(az)):
        down = np.array([0., 0., -1.])
        right = np.cross(down, -eye)
        if i == 0:
            right, down = down, -right
        t = np.eye(4)
        t[:3, :3] = np.stack([right, down, -eye])
        t[2, 3] = 3
        transforms.append(t)
        rgba[32, 32, 0] = i
        Image.fromarray(rgba).save(path / "fit_rgba" / f"{i:02d}.png")
    np.savez(
        path / "fit.npz",
        names=[f"view{i}" for i in range(n)],
        K=np.repeat([[[100., 0., 32.], [0., 100., 32.], [0., 0., 1.]]], n, axis=0),
        w2c=transforms,
        mask=np.repeat(mask[None], n, axis=0),
        gs_alpha=np.repeat(rgba[None, :, :, 3], n, axis=0),
        gs_depth=np.repeat(depth[None], n, axis=0),
        gs_rgb=np.repeat(rgba[None, :, :, :3], n, axis=0),
    )


class TestInputs(unittest.TestCase):
    def test_distinct_ring_order(self):
        self.assertEqual(select([0, 90, 180, 270]), dict(zip(TAGS, range(4))))

    def test_one_side(self):
        chosen = select([0, 3, 90])
        self.assertEqual(len(chosen), 2)
        self.assertIn("front", chosen)
        self.assertNotIn("back", chosen)
        self.assertEqual(len(set(chosen.values())), 2)

    def test_bad_view_excluded(self):
        chosen = select([0, 90, 180, 270], reliability=[1, 1, .02, 1])
        self.assertNotIn(2, chosen.values())
        self.assertEqual(len(chosen), 3)

    def test_fallback(self):
        self.assertEqual(select([0, 2], [.12, .18]), {"front": 1})

    def test_preparation_and_extra(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "out"
            make_fixture(data, [0, 90, 180, 270])
            build(data, out, include_fixed=True)
            original = (out / "plan.json").read_bytes()
            plan = json.loads(original)
            self.assertFalse(plan["retry_single"])
            auto = plan["variants"]["auto"]
            self.assertEqual(set(auto), set(TAGS))
            self.assertAlmostEqual(abs(next(v["roll_deg"] for v in auto.values() if v["index"] == 0)), 90)
            self.assertTrue(add(out))
            self.assertEqual(original, (out / "plan.json").read_bytes())
            self.assertTrue(json.loads((out / "extra_plan.json").read_text())["ablation_only"])
            self.assertEqual((out / "single/views/front.png").read_bytes(), (out / "auto/views/front.png").read_bytes())

    def test_partial_arc_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "out"
            make_fixture(data, [0, 12, 45, 85])
            build(data, out, include_fixed=True)
            plan = json.loads((out / "plan.json").read_text())
            self.assertTrue(plan["retry_single"])
            self.assertIn("legacy_ring_nearest_four", plan["reasons"])
            self.assertNotIn("back", plan["variants"]["auto"])
            self.assertEqual(len({v["index"] for v in plan["variants"]["fixed"].values()}), 4)
            self.assertFalse(add(out))


if __name__ == "__main__":
    unittest.main()
