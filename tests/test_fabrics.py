"""Fabrics for clothes: the graphs sent to MaterialCraft. No program runs here."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from meshmind.artcraft import RECIPES, TILE_SIZE_M, fabrics  # noqa: E402
from meshmind.artcraft.materials import USUAL, build_steps  # noqa: E402


class TestFabrics(unittest.TestCase):
    def test_every_recipe_is_complete(self) -> None:
        self.assertEqual(len(fabrics.RECIPES), 13)
        self.assertEqual(set(RECIPES), set(USUAL))
        self.assertEqual(set(RECIPES), set(TILE_SIZE_M))
        self.assertTrue({"wood", "metal", "stone", "fabric"} < set(RECIPES))

    def test_steps_are_json_and_connect_the_outputs(self):
        for name in fabrics.RECIPES:
            with self.subTest(name):
                steps = json.loads(json.dumps(build_steps(name)))
                to = {s["params"]["to"] for s in steps if s["id"] == "graph.connect"}
                self.assertLessEqual({2, 4, 6, 10, 12}, to)
                self.assertEqual("emissive" in json.dumps(steps), name in ("galaxy", "magma"))

    def test_color_and_seed_change_the_graph(self):
        for name in fabrics.RECIPES:
            with self.subTest(name):
                one = json.dumps(build_steps(name))
                self.assertEqual(one, json.dumps(build_steps(name)))
                self.assertNotEqual(one, json.dumps(build_steps(name, color=[200, 30, 60])))
                if name not in ("op_art", "holo_scales"):
                    self.assertNotEqual(one, json.dumps(build_steps(name, seed=1)))

    def test_dye(self):
        class B: color = (42, 42, 46)
        tone = fabrics.dye(B, "denim")
        for c in ((150, 170, 200), (24, 34, 62)):         # black denim fades to gray, not to brown
            out = tone(c)
            self.assertLess(max(out) - min(out), 14)
        same = type("B", (), {"color": fabrics.USUAL["denim"]})
        self.assertTrue(all(abs(a - b) < 1 for a, b in zip(fabrics.dye(same, "denim")(fabrics.USUAL["denim"]), fabrics.USUAL["denim"])))

    def test_hue_turn(self):
        for color, place in (((255, 0, 0), 1.0), ((0, 255, 0), 2 / 3), ((0, 0, 255), 4 / 3)):
            self.assertAlmostEqual(fabrics.hue_turn(type("B", (), {"color": color})), place, places=5)


if __name__ == "__main__":
    unittest.main()
