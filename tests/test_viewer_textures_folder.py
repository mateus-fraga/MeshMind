"""The page to turn a model, the textures of ArtCraft and the folders of an asset."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import re
import stat
import sys
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from meshmind import artcraft  # noqa: E402
from meshmind.artcraft.materials import RECIPES, TILE_SIZE_M, USUAL, build_steps, unlin, lin, Builder  # noqa: E402
from meshmind.mcp_server import MeshMindMCPServer  # noqa: E402
from meshmind.viewer import TEXT, join_glb, lighten, split_glb, write_viewer  # noqa: E402

# Stands for materialcraft-cli: writes what the real one writes, or fails when the graph says so.
FAKE = """#!{python}
import json, pathlib, sys, time
command, args = sys.argv[1], sys.argv[2:]
if command == "new":
    pathlib.Path(args[1]).write_text("base")
elif command == "batch":
    script = json.loads(pathlib.Path(args[0]).read_text())
    pathlib.Path(script["save"]).write_text("graph")
    print('{{"failed": null}}')
elif command == "export":
    text = pathlib.Path(args[0]).read_text()
    time.sleep(1.5 if "slow" in text else 0)
    if "broken" in text:
        sys.exit("bad node")
    out = pathlib.Path(args[1]); out.mkdir(parents=True)
    names = ["BaseColor", "Normal", "height"] if "own" in text else ["basecolor", "normal", "roughness", "metallic", "height"]
    for name in names:
        (out / (name + ".png")).write_text(" ".join(args))
elif command == "render":
    pathlib.Path(args[1]).write_text("png")
"""


class Case(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name).resolve()


class TestViewer(Case):
    def test_page_carries_everything(self) -> None:
        first, second = self.dir / "r1.glb", self.dir / "r2.glb"
        first.write_bytes(b"glTF one")
        second.write_bytes(b"glTF two")
        result = MeshMindMCPServer().call_tool("model_viewer", {
            "models": [{"path": str(first)}, {"path": str(second), "label": "</script><b>"}],
            "output_path": str(self.dir / "preview" / "a.html"), "title": "Baú <1> {{size}}",
        })
        page = Path(result["page"]).read_text(encoding="utf-8")
        data = json.loads(re.search(r'id="data">(.*?)</script>', page, re.S)[1])
        self.assertEqual([m["label"] for m in data["models"]], ["Rodada 1", "</script><b>"])
        self.assertIn("<h1>Baú &lt;1&gt; {{size}}</h1>", page)
        self.assertNotIn("{{views}}", page)
        self.assertEqual(page.count('type="text/plain" id="m'), 2)
        # It has to open with no internet.
        self.assertIsNone(re.search(r'(src|href)="?https?:', page))

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow not installed")
    def test_large_textures_are_reduced_only_in_the_page(self) -> None:
        import numpy as np
        from PIL import Image

        def picture(mode: str) -> bytes:
            noise = np.random.default_rng(1).integers(0, 255, (1500, 1500, len(mode)), dtype=np.uint8)
            out = io.BytesIO()
            Image.fromarray(noise, mode).save(out, "PNG")
            return out.getvalue()

        parts = [b"abcde", picture("RGB"), picture("RGBA")]
        content, views = b"", []
        for part in parts:
            content += b"\0" * (-len(content) % 4)
            views.append({"buffer": 0, "byteOffset": len(content), "byteLength": len(part)})
            content += part
        document = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(content)}], "bufferViews": views,
                    "images": [{"bufferView": 1, "mimeType": "image/png"}, {"bufferView": 2, "mimeType": "image/png"}]}
        glb = join_glb(document, content)
        light = lighten(glb)
        self.assertLess(len(light), len(glb) * 0.6)
        after, binary = split_glb(light)
        read = [binary[v["byteOffset"]:v["byteOffset"] + v["byteLength"]] for v in after["bufferViews"]]
        self.assertEqual(read[0], b"abcde")
        for index, mode in ((1, "RGB"), (2, "RGBA")):
            opened = Image.open(io.BytesIO(read[index]))
            self.assertEqual((opened.size, opened.mode), ((1024, 1024), mode))
            self.assertEqual(Image.MIME[opened.format], after["images"][index - 1]["mimeType"])
        self.assertEqual(lighten(b"glTF broken"), b"glTF broken")

    def test_only_glb(self) -> None:
        (self.dir / "a.glb").write_text("<html>")
        with self.assertRaisesRegex(ValueError, "Not a GLB"):
            write_viewer([("a", self.dir / "a.glb")], self.dir / "a.html")

    def test_languages_have_the_same_words(self) -> None:
        self.assertEqual(set(TEXT["pt"]), set(TEXT["en"]))
        page = (SRC_DIR / "meshmind/viewer/page.html").read_text(encoding="utf-8")
        needed = set(re.findall(r"\{\{(\w+)\}\}", page)) - {"language", "title", "data", "models", "script"}
        self.assertLessEqual(needed, set(TEXT["pt"]))


@unittest.skipIf(os.name == "nt", "the program that stands for MaterialCraft is a Unix script")
class TestTextures(Case):
    def setUp(self) -> None:
        super().setUp()
        program = self.dir / "materialcraft-cli"
        program.write_text(FAKE.format(python=sys.executable))
        program.chmod(0o755)
        environment = mock.patch.dict(os.environ, {"MESHMIND_MATERIALCRAFT_BIN": str(program), "MESHMIND_TOOLS_DIR": str(self.dir / "tools")})
        environment.start()
        self.addCleanup(environment.stop)

    def create(self, **args):
        return MeshMindMCPServer().call_tool("texture_create", {"output_dir": str(self.dir / "wood"), "wait_seconds": 20, **args})

    def graph(self, text: str) -> str:
        path = self.dir / f"{text}.sbs"
        path.write_text(text)
        return str(path)

    def test_result_is_ready_for_the_material_tool(self) -> None:
        result = self.create(material="wood", color="#7a5230", size=512)
        apply = result["material_from_textures"]
        self.assertEqual(set(apply["textures"]), {"base_color", "normal", "roughness", "metallic"})
        self.assertTrue(all(Path(p).is_file() for p in apply["textures"].values()))
        self.assertEqual((apply["license_id"], apply["tile_size_m"]), ("own-work", 0.7))
        accepted = MeshMindMCPServer()._tools["material_from_textures"][0]["inputSchema"]["properties"]
        self.assertLessEqual(set(apply), set(accepted))
        self.assertEqual(sorted(p.name for p in (self.dir / "wood").iterdir()),
                         ["preview.png", "texture.json", "wood.sbs", "wood_base_color.png", "wood_metallic.png", "wood_normal.png", "wood_roughness.png"])

    def test_slow_texture_is_followed_and_made_once(self) -> None:
        args = {"graph_path": self.graph("slow own"), "size": 256}
        self.assertEqual(self.create(**args, wait_seconds=0)["state"], "running")
        with self.assertRaisesRegex(RuntimeError, "Another texture"):
            self.create(material="metal")
        done = self.create(**args)
        self.assertEqual(done["state"], "done")
        # A graph of the user: nobody told whose it is.
        self.assertNotIn("license_id", done["material_from_textures"])
        self.assertEqual(set(done["material_from_textures"]["textures"]), {"base_color", "normal"})
        made = (self.dir / "wood/wood_base_color.png").stat().st_mtime_ns
        self.create(**args)
        self.assertEqual((self.dir / "wood/wood_base_color.png").stat().st_mtime_ns, made)

    def test_failure_is_told_and_can_be_tried_again(self) -> None:
        path = self.graph("broken")
        with self.assertRaisesRegex(RuntimeError, "bad node"):
            self.create(graph_path=path)
        Path(path).write_text("own")
        self.assertEqual(self.create(graph_path=path)["state"], "done")

    def test_process_that_died_is_not_running_forever(self) -> None:
        self.create(graph_path=self.graph("slow own"), wait_seconds=0)
        folder = self.dir / "wood"
        process = artcraft._started.pop(folder)  # as another server, started later, sees it
        while not (folder / "texture.pid").is_file():
            time.sleep(0.05)
        self.assertEqual(artcraft.read_status(folder)["state"], "running")
        process.kill()
        process.wait()
        self.assertEqual(artcraft.read_status(folder)["state"], "failed")

    def test_wrong_requests(self) -> None:
        for args, reason in (({}, "one of them"), ({"material": "wood", "color": "brown"}, "#8a5a33"), ({"material": "wood", "size": 700}, "size")):
            with self.assertRaisesRegex(ValueError, reason):
                self.create(**args)
        with mock.patch.dict(os.environ, {"MESHMIND_MATERIALCRAFT_BIN": "", "PATH": ""}), self.assertRaisesRegex(RuntimeError, "meshmind artcraft install"):
            self.create(material="wood")

    def test_install_checks_the_file(self) -> None:
        content = io.BytesIO()
        with tarfile.open(fileobj=content, mode="w:gz") as archive:
            script = f"#!{sys.executable}\n".encode()
            info = tarfile.TarInfo("mc/bin/materialcraft-cli")
            info.size, info.mode = len(script), 0o644
            archive.addfile(info, io.BytesIO(script))
        package = lambda digest: dict.fromkeys(artcraft.PACKAGES, ("mc.tar.gz", digest))  # noqa: E731
        with mock.patch("urllib.request.urlopen", lambda *a, **k: io.BytesIO(content.getvalue())):
            with mock.patch.object(artcraft, "PACKAGES", package("0" * 64)), self.assertRaisesRegex(RuntimeError, "Nothing was installed"):
                artcraft.install()
            self.assertEqual(list((self.dir / "tools").iterdir()), [])
            with mock.patch.object(artcraft, "PACKAGES", package(hashlib.sha256(content.getvalue()).hexdigest())):
                program = artcraft.install()
        self.assertTrue(program.stat().st_mode & stat.S_IXUSR)
        with mock.patch.dict(os.environ, {"MESHMIND_MATERIALCRAFT_BIN": ""}):
            self.assertEqual(artcraft.find_materialcraft(), str(program))


class TestRecipes(unittest.TestCase):
    def test_every_recipe_builds(self) -> None:
        self.assertEqual(set(RECIPES), set(USUAL))
        self.assertEqual(set(RECIPES), set(TILE_SIZE_M))
        for name in RECIPES:
            steps = build_steps(name, (120, 80, 40), 1.0, 3)
            if name not in {"op_art", "holo_scales"}:  # drawings with nothing left to chance
                self.assertNotEqual(steps, build_steps(name, (120, 80, 40), 1.0, 4))
            outputs = {s["params"]["to"] for s in steps if s["id"] == "graph.connect" and "toPort" not in s["params"]}
            self.assertLessEqual({2, 4, 6}, outputs, name)

    def test_color_asked_for_keeps_its_hue_in_the_lights(self) -> None:
        tone = Builder((176, 138, 62)).tint(USUAL["metal"])
        light = tone((122, 118, 113))
        self.assertLess(max(light), 240)
        wanted = [lin(v) / lin(u) * lin(c) for v, u, c in zip((176, 138, 62), USUAL["metal"], (122, 118, 113))]
        self.assertAlmostEqual(lin(light[2]) / lin(light[0]), wanted[2] / wanted[0], places=5)
        self.assertAlmostEqual(unlin(lin(77)), 77, places=4)


class TestAssetFolder(Case):
    def folder(self, **args):
        return MeshMindMCPServer().call_tool("asset_folder", {"path": str(self.dir / "SM_Chest"), **args})

    def test_loose_files_go_to_their_place(self) -> None:
        root = self.dir / "SM_Chest"
        self.assertEqual(sorted(p.name for p in root.iterdir()) if self.folder() else [], ["delivery", "preview", "source", "textures", "work"])
        for name in ("SM_Chest.sheet.md", "SM_Chest.sculta", "SM_Chest.blend", "SM_Chest.blend1", "r1.glb", "final.glb",
                     "final.glb.provenance.json", "raw.glb", "raw.glb.sources.json", "shape.png", "notes.xyz"):
            (root / name).write_text(name)
        (root / "preview/shape.png").write_text("older")
        self.assertEqual(len(self.folder()["loose"]), 10)
        planned = self.folder(tidy=True, dry_run=True)
        self.assertTrue((root / "r1.glb").is_file())
        result = self.folder(tidy=True)
        self.assertEqual(result["moved"], planned["moved"])
        self.assertEqual(result["moved"], {
            "SM_Chest.sculta": "source/SM_Chest.sculta", "SM_Chest.blend": "source/SM_Chest.blend", "SM_Chest.blend1": "work/SM_Chest.blend1",
            "r1.glb": "work/r1.glb", "final.glb": "delivery/final.glb", "final.glb.provenance.json": "delivery/final.glb.provenance.json",
            "raw.glb": "source/raw.glb", "raw.glb.sources.json": "source/raw.glb.sources.json", "shape.png": "preview/shape_2.png"})
        self.assertEqual((root / "preview/shape.png").read_text(), "older")
        self.assertEqual((result["loose"], result["sheet"]), (["notes.xyz"], "SM_Chest.sheet.md"))

    def test_folder_of_a_project_is_refused(self) -> None:
        (self.dir / "Assets").mkdir()
        with self.assertRaisesRegex(ValueError, "not the folder of one asset"):
            MeshMindMCPServer().call_tool("asset_folder", {"path": str(self.dir), "tidy": True})


if __name__ == "__main__":
    unittest.main()
