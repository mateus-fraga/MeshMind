"""The LODs at the size they have on the screen, and the delivery that another tool can import."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from test_character import CharacterCase  # noqa: E402
from test_pipeline import PipelineCase  # noqa: E402

from meshmind.handoff import write_handoff  # noqa: E402

BALL = """
import bmesh
def ball(name, x=0.0, size=.5, detail=5):
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=detail, radius=size)
    for v in bm.verts:
        v.co *= 1 + .12 * (1 if (abs(v.co.x * 20) % 2) < 1 else 0)
        v.co.z += size * 1.12
    bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); o.location.x = x
    bpy.context.scene.collection.objects.link(o)
    m = bpy.data.materials.new('M_' + name); m.use_nodes = True
    me.materials.append(m)
    return o
"""


class TestLodCompare(PipelineCase):
    def levels(self, ratios: list[float]) -> None:
        self.python(BALL + "ball('SM_Ball')")
        self.call("mesh_generate_lods", object_name="SM_Ball", ratios=ratios)

    def test_switches_by_size_on_the_screen(self) -> None:
        self.levels([1, 0.3, 0.02])
        made = self.call("lod_compare", output_dir=str(self.dir / "lods"), camera_distances_m=[1, 200], camera_fov_deg=50, quality_px=500)
        near, far = made["switches"]
        self.assertGreater(near["screen_height"], far["screen_height"])
        for s in (near, far):
            wanted = made["object_size_m"] / (2 * math.tan(math.radians(25)) * s["screen_height"])
            self.assertAlmostEqual(s["distance_m"], wanted, delta=wanted * 0.03)
            # A ball in its box: Unreal measures the sphere around the box.
            self.assertAlmostEqual(s["sphere_screen_size"] / s["screen_height"], made["sphere_diameter_m"] / made["object_size_m"], delta=0.05)
        self.assertEqual([d["level"] for d in made["camera_distances"]], [0, 2])
        self.assertTrue(Path(made["contact_sheet"]).is_file())
        self.assertEqual(sorted(p.name for p in (self.dir / "lods").iterdir()), ["lods.json", "lods_sheet.png"])

    def test_says_when_a_level_does_not_serve(self) -> None:
        self.levels([1, 0.2, 0.198])
        made = self.call("lod_compare", output_dir=str(self.dir), camera_distances_m=[0.5, 1], quality_px=500)
        said = " ".join(made["warnings"])
        self.assertIn("LOD2 could already come in where LOD1 does", said)
        self.assertIn("never gets far enough", said)
        self.python("bpy.data.objects.remove(bpy.data.objects['SM_Ball_LOD2']); o = bpy.data.objects['SM_Ball_LOD1']; o.data.transform(__import__('mathutils').Matrix.Scale(.3, 4))")
        made = self.call("lod_compare", output_dir=str(self.dir), quality_px=500)
        self.assertIsNone(made["switches"][0]["screen_height"])
        self.assertIn("noticed at every size", " ".join(made["warnings"]))

    def test_one_level_only(self) -> None:
        self.python(BALL + "ball('SM_Ball')")
        with self.assertRaisesRegex(RuntimeError, "mesh_generate_lods"):
            self.call("lod_compare", output_dir=str(self.dir))


class TestHandoff(CharacterCase):
    def test_character(self) -> None:
        self.fox()
        self.call("clip_create", name="Idle", loop=True, keys=[{"time": 0}, {"time": 0.5, "turns": {"Head": [10, 0, 0]}}, {"time": 1}])
        self.call("mesh_generate_lods", object_name="SK_Fox", ratios=[1, 0.4])
        out = self.dir / "SK_Fox"
        made = self.call("asset_handoff", output_dir=str(out), name="SK_Fox", category="character", language="pt", notes=["A cauda pode mudar."])
        for path in ("unity/SK_Fox.fbx", "unreal/SK_Fox_LOD0.fbx", "unreal/SK_Fox_LOD1.fbx", "gltf/SK_Fox.glb"):
            self.assertIn(path, made["files"])
            self.assertTrue((out / path).is_file(), path)
        data = json.loads((out / "SK_Fox.handoff.json").read_text(encoding="utf-8"))
        self.assertEqual([(c["name"], c["loop"]) for c in data["clips"]], [("Idle", True)])
        self.assertFalse(data["quality"]["opened_in_engine"])
        self.assertEqual(data["parts"][0]["objects"], ["SK_Fox_LOD0", "SK_Fox_LOD1"])
        text = (out / "SK_Fox.handoff.md").read_text(encoding="utf-8")
        switch = data["lods"]["switches"][0]
        for part in ("## Unity", "## Unreal", "Import LOD Level 1", f"`{switch['screen_height']}`", f"`{switch['sphere_screen_size']}`", "A cauda pode mudar.", "Ninguém abriu"):
            self.assertIn(part, text)
        self.python(
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            f"bpy.ops.import_scene.fbx(filepath={str(out / 'unreal/SK_Fox_LOD1.fbx')!r})\n"
            "assert [o.name for o in bpy.data.objects if o.type == 'MESH'] == ['SK_Fox_LOD1'], list(bpy.data.objects)\n"
            "assert any(o.type == 'ARMATURE' for o in bpy.data.objects) and not bpy.data.actions, list(bpy.data.actions)"
        )

    def test_parts_give_one_file_each(self) -> None:
        self.python(BALL + "ball('SM_Base', 0, .5, 3); ball('SM_Lid', 2, .3, 3)")
        out = self.dir / "out"
        made = self.call("asset_handoff", output_dir=str(out), name="SM_Pot", engines=["unity"])
        self.assertEqual([f for f in made["files"] if f.startswith("unity")], ["unity/SM_Base.fbx", "unity/SM_Lid.fbx"])
        self.assertFalse((out / "unreal").exists())
        text = (out / "SM_Pot.handoff.md").read_text(encoding="utf-8")
        self.assertNotIn("## Unreal", text)
        self.assertIn("`SM_Lid` (2.0, 0.0, 0.0)", text)

    def test_wrong_requests(self) -> None:
        self.python(BALL + "ball('SM_Ball', detail=3)")
        for more, said in (({"name": "a/b"}, "name takes"), ({"engines": ["godot"]}, "Unknown engine"), ({"language": "fr"}, "en or pt")):
            with self.assertRaisesRegex(ValueError, said):
                self.call("asset_handoff", **{"output_dir": str(self.dir), "name": "SM_Ball", **more})
        old = self.dir / "old.json"
        old.write_text(json.dumps({"levels": [0], "triangles_lod0": 3}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "another version"):
            self.call("asset_handoff", output_dir=str(self.dir), name="SM_Ball", lods_report=str(old))


class TestDocument(unittest.TestCase):
    def test_a_failed_or_unclear_asset_says_so_at_the_top(self) -> None:
        data = {
            "name": "SM_Box", "engines": ["unity", "unreal"], "files": [], "size_m": {"width": 1.0, "depth": 1.0, "height": 1.0}, "lowest_point_m": 0.0,
            "parts": [{"name": "SM_Box", "objects": ["SM_Box"], "triangles": {"LOD0": 12}, "materials": [], "position_m": [0, 0, 0], "blend_shapes": [],
                       "hidden_by_clothes": False, "open_surface": False}],
            "materials": [], "collision": [], "skeleton": None, "clips": [], "part_clips": [], "lods": None, "notes": [],
            "quality": {"passed": False, "issues": [{"severity": "error", "message": "Hole."}], "not_checked": ["floaters"]},
            "license": {"license": "unknown", "commercial_safe": None, "sources": [], "notes": []},
        }
        for language, failed, unclear in (("en", "Do not import yet", "Not cleared"), ("pt", "Não importe ainda", "não liberado")):
            top = write_handoff(data, language).split("\n## ")[0]
            self.assertIn(failed, top)
            self.assertIn(unclear, top)


if __name__ == "__main__":
    unittest.main()
