"""Several sides of one character make one model."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None  # type: ignore[assignment]

from meshmind.mcp_server import MeshMindMCPServer  # noqa: E402
from meshmind.neural.views import CAMERA_DISTANCE, count_figures, split_views, view_arguments, write_rig  # noqa: E402

# Stands in for the generator: it only says what it received.
TOOL = """
import json, pathlib, sys
args = sys.argv[1:]
out = args[args.index('-o') + 1]
pathlib.Path(out).write_bytes(b'glTF' + json.dumps(args).encode())
"""


@unittest.skipIf(Image is None, "pillow is not installed")
class Case(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def sheet(self, centers, name="sheet.png", size=(900, 500), plain=None, arms=60, colors=None):
        """People side by side: head, body, two arms and two legs."""
        picture = Image.new("RGBA", size, plain or (0, 0, 0, 0))
        draw = ImageDraw.Draw(picture)
        for k, (x, y) in enumerate(centers):
            color = (colors or ["red", "blue", "green", "orange"])[k]
            draw.ellipse((x - 35, y - 180, x + 35, y - 110), fill=color)
            draw.rectangle((x - 40, y - 115, x + 40, y + 40), fill=color)
            draw.rectangle((x - arms, y - 100, x + arms, y - 80), fill=color)
            draw.rectangle((x - 40, y + 40, x - 12, y + 180), fill=color)
            draw.rectangle((x + 12, y + 40, x + 40, y + 180), fill=color)
        path = self.dir / name
        picture.save(path)
        return path


class TestSplit(Case):
    def test_front_and_back(self) -> None:
        for plain in (None, (255, 255, 255, 255)):
            sheet = self.sheet([(200, 250), (600, 250)], plain=plain)
            self.assertEqual(count_figures(sheet), 2)
            made = split_views(sheet, self.dir / "out", views=["front", "back"], name="wolf")
            self.assertEqual(made["warnings"], [])
            front, back = (Image.open(made["views"][v]) for v in ("front", "back"))
            self.assertEqual(front.size, back.size)
            middle = front.width // 2
            self.assertEqual((front.getpixel((middle, middle))[:3], back.getpixel((middle, middle))[:3]), ((255, 0, 0), (0, 0, 255)))
            self.assertEqual([count_figures(Path(p)) for p in made["views"].values()], [1, 1])

    def test_hands_that_touch(self) -> None:
        sheet = self.sheet([(200, 250), (400, 250)], arms=101)
        self.assertEqual(count_figures(sheet), 2)
        made = split_views(sheet, self.dir, views=["front", "back"])
        self.assertIn("touch", made["warnings"][0])
        self.assertEqual([count_figures(Path(p)) for p in made["views"].values()], [1, 1])

    def test_two_rows(self) -> None:
        sheet = self.sheet([(200, 200), (600, 200), (200, 700), (600, 700)], size=(800, 900))
        made = split_views(sheet, self.dir, views=["front", "right", "back", "left"])
        seen = []
        for path in made["views"].values():
            with Image.open(path) as picture:
                seen.append(picture.getpixel((picture.width // 2,) * 2)[:3])
        self.assertEqual(seen, [(255, 0, 0), (0, 0, 255), (0, 128, 0), (255, 165, 0)])

    def test_wrong_requests(self) -> None:
        sheet = self.sheet([(200, 250), (600, 250)])
        for views, text in ((["front", "back", "left"], "2 figures"), (["front", "front"], "once"), (["front", "side"], "Unknown")):
            with self.assertRaisesRegex(ValueError, text):
                split_views(sheet, self.dir, views=views)
        with self.assertRaisesRegex(ValueError, "one figure"):
            split_views(self.sheet([(200, 250)], name="one.png"), self.dir, views=["front", "back"])
        noisy = Image.effect_noise((300, 300), 90).convert("RGB")
        noisy.save(self.dir / "photo.png")
        self.assertIsNone(count_figures(self.dir / "photo.png"))
        with self.assertRaisesRegex(ValueError, "background"):
            split_views(self.dir / "photo.png", self.dir, views=["front", "back"])

    def test_one_object_is_not_taken_for_two(self) -> None:
        def draw(name, *boxes):
            picture = Image.new("RGBA", (600, 400))
            for box in boxes:
                ImageDraw.Draw(picture).rectangle(box, fill="brown")
            picture.save(self.dir / name)
            return count_figures(self.dir / name)

        self.assertEqual(draw("table.png", (50, 100, 550, 120), (60, 120, 80, 350), (520, 120, 540, 350)), 1)
        self.assertEqual(draw("wolf.png", (50, 100, 550, 220), (80, 220, 120, 380), (480, 220, 520, 380)), 1)
        self.assertEqual(draw("hair.png", (200, 50, 400, 380), (450, 50, 460, 60)), 1)
        self.assertEqual(count_figures(self.sheet([(300, 250)], name="open.png", arms=200)), 1)


class TestCamera(Case):
    def test_sides_for_trellis_cpp(self) -> None:
        sides = {"front": Path("f.png"), "right": Path("C:/a/r.png"), "back": Path("b.png"), "top": Path("t.png")}
        self.assertEqual(view_arguments(sides), ["--view", f"{Path('C:/a/r.png')}:90:0", "--view", "b.png:180:0", "--view", "t.png:0:90"])

    def test_orbit_of_pixal3d(self) -> None:
        sides = {v: self.sheet([(200, 250)], name=f"{v}.png") for v in ("front", "right", "back", "left")}
        rig = json.loads((write_rig(sides, self.dir / "rig") / "transforms.json").read_text(encoding="utf-8"))
        d = CAMERA_DISTANCE
        # Copied from assets/mv_images/example/transforms.json of Pixal3D.
        wanted = [
            [[1, 0, 0, 0], [0, 0, -1, -d], [0, 1, 0, 0], [0, 0, 0, 1]],
            [[0, 0, 1, d], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            [[-1, 0, 0, 0], [0, 0, 1, d], [0, 1, 0, 0], [0, 0, 0, 1]],
            [[0, 0, -1, -d], [-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
        ]
        self.assertEqual([f["name"] for f in rig["frames"]], ["front", "right", "back", "left"])
        for frame, matrix in zip(rig["frames"], wanted):
            for row, other in zip(frame["transform_matrix"], matrix):
                for a, b in zip(row, other):
                    self.assertAlmostEqual(a, b, places=6)
        box = Image.open(self.dir / "rig" / "front.png").getchannel("A").getbbox()
        self.assertAlmostEqual((box[3] - box[1]) / 1024, 1 / 1.1, delta=0.01)


class TestGenerate(Case):
    def server(self, *command: str, **env: str) -> MeshMindMCPServer:
        tool = self.dir / "tool.py"
        tool.write_text(TOOL, encoding="utf-8")
        values = {"MESHMIND_TRELLIS2_CMD": json.dumps([sys.executable, str(tool), *command]), "MESHMIND_TRELLIS2_COMMERCIAL": "1"}
        patch = mock.patch.dict(os.environ, {**values, **{k: v.replace("TOOL", str(tool)) for k, v in env.items()}})
        patch.start()
        self.addCleanup(patch.stop)
        return MeshMindMCPServer()

    def call(self, server: MeshMindMCPServer, **args):
        return server.call_tool("neural_generate_asset", {
            "backend_id": "trellis2", "output_path": str(self.dir / "o.glb"), "image_license_id": "own-work", **args,
        })

    def test_every_side_reaches_the_tool_and_the_record(self) -> None:
        server = self.server("{image}", "-o", "{output}", "{views}")
        backend = next(b for b in server.call_tool("neural_list_backends", {})["backends"] if b["id"] == "trellis2")
        self.assertTrue(backend["takes_views_as_configured"])
        front, back, right = (str(self.sheet([(200, 250)], name=f"{v}.png")) for v in ("f", "b", "r"))
        made = self.call(server, image_path=front, views={"back": back, "right": right})
        self.assertTrue(made["ok"], made["error"])
        self.assertEqual(made["metadata"]["views"], ["front", "right", "back"])
        args = json.loads((self.dir / "o.glb").read_bytes()[4:])
        self.assertEqual([a.rsplit(":", 2)[1:] for a in args if ".png:" in a], [["90", "0"], ["180", "0"]])
        record = json.loads(next(self.dir.glob("*.sources.json")).read_text(encoding="utf-8"))["sources"]
        self.assertEqual([(s["file"], s["view"]) for s in record[1:]], [("f.png", "front"), ("b.png", "back"), ("r.png", "right")])
        self.assertTrue(self.call(server, image_path=front)["ok"])  # one picture still works
        self.assertNotIn("--view", (self.dir / "o.glb").read_bytes().decode())

    def test_sides_are_never_dropped_in_silence(self) -> None:
        server = self.server("{image}", "-o", "{output}")
        front, back = (str(self.sheet([(200, 250)], name=f"{v}.png")) for v in ("f", "b"))
        made = self.call(server, image_path=front, views={"back": back})
        self.assertFalse(made["ok"])
        self.assertIn("one picture only", made["error"])
        with self.assertRaisesRegex(ValueError, "one picture only"):
            self.call(server, image_path=front, views={"back": back}, backend_id="triposr")
        with self.assertRaisesRegex(ValueError, "same picture"):
            self.call(server, image_path=front, views={"back": front})
        with self.assertRaisesRegex(ValueError, "image_path"):
            self.call(server, views={"back": back}, prompt="wolf")

    def test_a_sheet_does_not_become_two_bodies(self) -> None:
        server = self.server("{image}", "-o", "{output}")
        for centers, arms in (([(200, 250), (600, 250)], 60), ([(200, 250), (400, 250)], 101)):
            sheet = str(self.sheet(centers, arms=arms))
            with self.assertRaisesRegex(ValueError, "neural_split_views"):
                self.call(server, image_path=sheet)
            self.assertTrue(self.call(server, image_path=sheet, several_objects=True)["ok"])

    def test_another_command_for_several_pictures(self) -> None:
        server = self.server("{image}", "-o", "{output}", MESHMIND_TRELLIS2_VIEWS_CMD=json.dumps([sys.executable, "TOOL", "--views_dir", "{views_dir}", "-o", "{output}"]))
        front, back = (str(self.sheet([(200, 250)], name=f"{v}.png")) for v in ("f", "b"))
        self.assertTrue(self.call(server, image_path=front, views={"back": back})["ok"])
        self.assertIn("--views_dir", (self.dir / "o.glb").read_bytes().decode())

    def test_license_is_of_the_command_that_ran(self) -> None:
        from meshmind.neural import SubprocessNeuralAdapter, create_default_registry

        spec = create_default_registry().get_spec("trellis2")
        for command, free in (
            (["/opt/trellis-cli", "{image}", "{output}"], True), ([r"C:\tools\trellis-cli.exe", "{image}"], True),
            (["trellis-cli", "--model", "direct3d"], False), (["trellis-cli-old", "{image}"], False),
        ):
            adapter = SubprocessNeuralAdapter(spec, command)
            self.assertEqual(adapter.restricted_exporter() is None, free, command)
        adapter = SubprocessNeuralAdapter(spec, ["trellis-cli", "{image}"])
        self.assertEqual(adapter.restricted_exporter(["python", "inference_mv.py"]), "nvdiffrast")


if __name__ == "__main__":
    unittest.main()
