"""Skeleton, clothes, fur, clips and moving parts, on a small character made of tubes."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from test_pipeline import PipelineCase  # noqa: E402

from meshmind.mcp_server import MeshMindMCPServer  # noqa: E402
from meshmind.neural import character as models  # noqa: E402
from meshmind.provenance import is_commercial_safe  # noqa: E402

TUBES = '''
import bpy, bmesh
from mathutils import Vector, Matrix
def tubes(name, limbs, voxel=0.03):
    bm = bmesh.new()
    for a, b, ra, rb in limbs:
        a, b = Vector(a), Vector(b)
        for i in range(11):
            t = i / 10
            bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=ra + (rb - ra) * t, matrix=Matrix.Translation(a.lerp(b, t)))
    data = bpy.data.meshes.new(name); bm.to_mesh(data); bm.free()
    obj = bpy.data.objects.new(name, data); bpy.context.collection.objects.link(obj)
    mod = obj.modifiers.new('v', 'REMESH'); mod.mode = 'VOXEL'; mod.voxel_size = voxel
    bpy.context.view_layer.objects.active = obj; bpy.ops.object.modifier_apply(modifier='v')
    data.materials.append(bpy.data.materials.new('M_' + name[3:]))
    obj.data.uv_layers.new(name='UVMap')
    return obj
'''
BIPED = TUBES + '''
limbs = [((0,0,.95),(0,0,1.3),.15,.15), ((0,0,1.3),(0,0,1.6),.08,.12), ((0,.1,.95),(0,.7,.95),.06,.04)]
for s in (1, -1):
    limbs += [((s*.15,0,1.35),(s*.75,0,1.35),.06,.04), ((s*.1,0,.9),(s*.1,0,.08),.08,.05), ((s*.1,0,.05),(s*.1,-.15,.05),.05,.04)]
tubes('SK_Fox', limbs)
'''
TAIL = {"name": "Tail", "points": [[0, 0.12, 0.95], [0, 0.72, 0.95]], "bones": 4, "parent": "Hips"}
EAR = {"name": "Ear", "points": [[0.05, 0, 1.68], [0.05, 0, 1.76]], "parent": "Head", "mirror": True}


def bvh(frames: list[dict[str, tuple[float, float, float]]], hips: list[tuple[float, float, float]]) -> str:
    """A person in T-pose, 2 m from hips to floor in a file in centimeters, with the names of Kimodo."""
    tree = {
        "Hips": (None, (0, 0, 0)), "Chest": ("Hips", (0, 30, 0)), "Neck1": ("Chest", (0, 40, 0)), "Head": ("Neck1", (0, 20, 0)),
        "LeftArm": ("Chest", (30, 30, 0)), "LeftForeArm": ("LeftArm", (50, 0, 0)), "LeftHand": ("LeftForeArm", (50, 0, 0)),
        "RightArm": ("Chest", (-30, 30, 0)), "RightForeArm": ("RightArm", (-50, 0, 0)), "RightHand": ("RightForeArm", (-50, 0, 0)),
        "LeftLeg": ("Hips", (20, 0, 0)), "LeftShin": ("LeftLeg", (0, -100, 0)), "LeftFoot": ("LeftShin", (0, -100, 0)),
        "RightLeg": ("Hips", (-20, 0, 0)), "RightShin": ("RightLeg", (0, -100, 0)), "RightFoot": ("RightShin", (0, -100, 0)),
    }
    lines, order = ["HIERARCHY"], []

    def write(name: str, pad: str) -> None:
        order.append(name)
        parent, offset = tree[name]
        lines.append(f"{pad}{'JOINT' if parent else 'ROOT'} {name}")
        lines.append(pad + "{")
        lines.append(f"{pad} OFFSET {' '.join(map(str, offset))}")
        spin = "Zrotation Yrotation Xrotation"
        lines.append(f"{pad} CHANNELS " + (f"3 {spin}" if parent else f"6 Xposition Yposition Zposition {spin}"))
        kids = [k for k, v in tree.items() if v[0] == name]
        for kid in kids:
            write(kid, pad + " ")
        if not kids:
            lines.extend([pad + " End Site", pad + " {", pad + "  OFFSET 0 5 0", pad + " }"])
        lines.append(pad + "}")

    write("Hips", "")
    lines += ["MOTION", f"Frames: {len(frames)}", f"Frame Time: {1 / 24:.6f}"]
    for turns, place in zip(frames, hips):
        lines.append(" ".join(str(v) for v in [*place, *(x for n in order for x in turns.get(n, (0, 0, 0)))]))
    return "\n".join(lines) + "\n"


class CharacterCase(PipelineCase):
    def fox(self, **options: object) -> dict:
        self.python(BIPED)
        return self.call("rig_create", name="RIG_Fox", chains=[TAIL, EAR], **{"allow_outside": ["Ear"], **options})  # this fox has no ears

    def report(self, **options: object) -> dict:
        glb = str(self.dir / "out.glb")
        self.exported = self.call("asset_export", output_path=glb, **options)
        return self.call("rig_inspect", path=glb, humanoid=True)


class TestSkeleton(CharacterCase):
    def test_biped(self) -> None:
        self.python(BIPED)
        seen = self.call("rig_landmarks", output_dir=str(self.dir / "p"), resolution=[64, 64])
        self.assertTrue(Path(seen["contact_sheet"]).is_file())
        self.assertAlmostEqual(seen["landmarks"]["hand_l"][0], 0.78, delta=0.06)
        self.assertLess(abs(seen["landmarks"]["chest"][1]), 0.03, "the tail pulled the spine")
        self.assertEqual(set(self.objects()), {"SK_Fox"})  # the drawing leaves nothing behind
        made = self.call("rig_create", chains=[TAIL, EAR], landmarks={"head_top": [0, 0, 1.7]}, allow_outside=["Ear"])
        self.assertNotIn("head_top", " ".join(made["warnings"]))
        self.assertTrue({"Tail04", "Ear_L", "Ear_R", "UpperArm_L", "Toe_R"} <= set(made["bones"]))
        report = self.report()
        self.assertEqual((report["issues"], report["humanoid_bones_missing"], report["bones_without_weight"]), ([], [], ["Root"]))
        self.python(
            "b = next(o for o in bpy.data.objects if o.type == 'ARMATURE').data.bones\n"
            "for n in ('UpperArm', 'LowerLeg', 'Foot'):\n"
            "    l, r = b[n + '_L'].matrix_local, b[n + '_R'].matrix_local\n"
            "    assert (l.col[2].xyz - r.col[2].xyz * __import__('mathutils').Vector((-1, 1, 1))).length < 1e-3, n"
        )
        with self.assertRaisesRegex(RuntimeError, "already has a skeleton"):
            self.call("rig_create")
        self.call("rig_create", replace=True, chains=[TAIL], name="Again")
        self.assertEqual([o["name"] for o in self.objects().values() if o["type"] == "ARMATURE"], ["Again"])

    def test_wrong_requests_say_why(self) -> None:
        self.python(BIPED)
        for text, args in (
            ("Unknown landmarks", {"landmarks": {"nose": [0, 0, 1]}}),
            ("parent 'Wing'", {"chains": [{**TAIL, "parent": "Wing"}]}),
            ("two landmarks are at the same place", {"landmarks": {"knee_l": [0.1, 0, 0.5], "thigh_l": [0.1, 0, 0.5]}}),
            ("needs at least one chain", {"template": "chains"}),
            ("rigid", {"rigid": {"SK_Fox": "Nose"}}),
        ):
            with self.subTest(text), self.assertRaisesRegex(RuntimeError, text):
                self.call("rig_create", **args)

    def test_four_legs_a_bird_and_a_snake(self) -> None:
        dog = TUBES + (
            "limbs = [((0,-.4,.6),(0,.4,.6),.13,.13), ((0,-.45,.65),(0,-.7,.85),.08,.09), ((0,-.7,.85),(0,-.9,.8),.07,.04)]\n"
            "for s in (1, -1): limbs += [((s*.1,-.35,.55),(s*.1,-.35,.04),.05,.04), ((s*.1,.35,.55),(s*.1,.38,.04),.06,.04)]\n"
            "tubes('SK_Dog', limbs)"
        )
        bird = TUBES + (
            "limbs = [((0,.1,.4),(0,-.1,.6),.13,.1), ((0,-.12,.65),(0,-.15,.85),.05,.07)]\n"
            "for s in (1, -1): limbs += [((s*.06,0,.35),(s*.06,.02,.03),.035,.03), ((s*.1,0,.58),(s*.6,.05,.58),.04,.03)]\n"
            "tubes('SK_Bird', limbs, .02)"
        )
        snake = TUBES + "tubes('SK_Snake', [((0,-1,.05),(0,1,.05),.05,.03)], .02)"
        wing = {"name": "Wing", "points": [[0.1, 0, 0.58], [0.6, 0.05, 0.58]], "bones": 3, "parent": "Chest", "mirror": True}
        body = {"name": "Body", "points": [[0, -1, 0.05], [0, 1, 0.05]], "bones": 10}
        for name, code, template, chains, bone in (
            ("dog", dog, "quadruped", [], "FrontUpperLeg_L"), ("bird", bird, "bird", [wing], "Wing03_R"), ("snake", snake, "chains", [body], "Body10"),
        ):
            with self.subTest(name):
                self.blend, self.started = str(self.dir / f"{name}.blend"), False
                self.python(code)
                # The legs of this dog are straight, and the guess bends them out of the skin.
                marks = {"elbow_l": [0.1, -0.35, 0.3], "knee_l": [0.1, 0.365, 0.3], "ankle_l": [0.1, 0.375, 0.12]} if name == "dog" else {}
                made = self.call("rig_create", template=template, chains=chains, landmarks=marks)
                self.assertIn(bone, made["bones"])
                self.assertEqual([i for i in self.report()["issues"] if i["code"] != "RIG_HUMANOID"], [])
                poses = self.call("rig_pose_test", output_dir=str(self.dir / name), resolution=[32, 32], poses=["squat", "chains_side"])
                self.assertEqual("squat" in poses["skipped"], name == "snake")

    def test_poses_find_what_is_wrong(self) -> None:
        self.fox()
        good = self.call("rig_pose_test", output_dir=str(self.dir / "p"), resolution=[32, 32], poses=["rest", "elbows_bent", "fist"])
        self.assertEqual((good["warnings"], good["skipped"], len(good["images"])), ([], ["fist"], 2))
        self.python(  # half of the forearm stays behind
            "o = bpy.data.objects['SK_Fox']\n"
            "for v in o.data.vertices:\n"
            "    if v.co.x > .5 and v.index % 2:\n"
            "        for g in o.vertex_groups: g.remove([v.index])\n"
            "        o.vertex_groups['Hips'].add([v.index], 1, 'REPLACE')"
        )
        bad = self.call("rig_pose_test", output_dir=str(self.dir / "p"), resolution=[32, 32], poses=["elbows_bent"])
        self.assertIn("torn or crushed", " ".join(bad["warnings"]))

    def test_a_snout_follows_the_head(self) -> None:
        self.python(BIPED.replace("tubes('SK_Fox', limbs)", "limbs += [((0,-.1,1.58),(0,-.34,1.5),.06,.035)]\ntubes('SK_Fox', limbs, .02)"))
        made = self.call("rig_create", name="RIG_Fox")
        self.assertFalse([b for b in made["bones"] if "Snout" in b])
        self.python(
            "o = bpy.data.objects['SK_Fox']; names = {g.index: g.name for g in o.vertex_groups}; assert not any('Snout' in n for n in names.values())\n"
            "tip = [v for v in o.data.vertices if v.co.y < -.22 and v.co.z > 1.3]; assert len(tip) > 20\n"
            "low = min(sum(g.weight for g in v.groups if names[g.group] == 'Head') for v in tip); assert low > .8, low"
        )

    def test_rename(self) -> None:
        self.fox()
        listed = self.call("rig_rename_bones", names={})
        self.assertIn("Tail01", [b["name"] for b in listed["bones"]])
        self.call("rig_rename_bones", names={"UpperArm_L": "UpperArm_R", "UpperArm_R": "UpperArm_L"})  # a swap
        self.python("o = bpy.data.objects['SK_Fox']; g = o.vertex_groups['UpperArm_R'].index\nassert all(v.co.x > 0 for v in o.data.vertices for x in v.groups if x.group == g and x.weight > .6)")
        with self.assertRaisesRegex(RuntimeError, "same name"):
            self.call("rig_rename_bones", names={"Tail01": "Head"})


    def test_left_and_right_do_not_follow_a_sword(self) -> None:
        self.python(BIPED + "\ntubes('SK_Sword', [((-.8,0,1.35),(-1.9,0,1.35),.03,.02)], .02)")
        made = self.call("rig_create", chains=[EAR], landmarks={n: [0, 0, z] for n, z in (("hips", .95), ("chest", 1.2), ("neck", 1.42), ("head", 1.5), ("head_top", 1.7))}, rigid={"SK_Sword": "Hand_R"}, allow_outside=["Ear"])
        self.python(
            "b = next(o for o in bpy.data.objects if o.type == 'ARMATURE').data.bones\n"
            "for n in ('UpperLeg', 'LowerArm', 'Ear'):\n"
            "    assert abs(b[n + '_L'].head_local.x + b[n + '_R'].head_local.x) < 1e-4, (n, b[n + '_R'].head_local.x)"
        )
        self.assertEqual(made["weights"]["SK_Sword"]["method"], "rigid to Hand_R")

    def test_a_body_split_along_its_uv_seams(self) -> None:
        self.python(BIPED)
        self.call("uv_unwrap_and_pack")
        glb = str(self.dir / "seams.glb")
        self.call("asset_export", output_path=glb)
        self.blend, self.started = str(self.dir / "again.blend"), False
        self.call("scene_import_mesh", path=glb, name="SK_Fox")
        self.call("rig_create", chains=[TAIL])
        self.python(  # both sides of a seam have the same weights
            "o = bpy.data.objects['SK_Fox']; seen = {}; shared = 0\n"
            "for v in o.data.vertices:\n"
            "    w = sorted((g.group, round(g.weight, 3)) for g in v.groups); k = tuple(round(x, 5) for x in v.co)\n"
            "    shared += k in seen; assert seen.setdefault(k, w) == w\n"
            "assert shared > 50"
        )
        self.call("garment_from_body", body="SK_Fox", name="SK_Fox_Shirt", bones=["Spine", "Chest", "Shoulder", "UpperArm"], offset_m=0.02)
        self.python(
            "import bmesh, numpy as np\n"
            "bm = bmesh.new(); bm.from_mesh(bpy.data.objects['SK_Fox_Shirt'].data); left = set(bm.verts); parts = 0\n"
            "while left:\n"
            "    parts += 1; todo = [left.pop()]\n"
            "    while todo:\n"
            "        for e in todo.pop().link_edges:\n"
            "            for v in e.verts:\n"
            "                if v in left: left.remove(v); todo.append(v)\n"
            "assert parts == 1, parts"
        )


class TestClothesAndFur(CharacterCase):
    def shirt(self, **options: object) -> dict:
        args = {"body": "SK_Fox", "name": "SK_Fox_Shirt", "bones": ["Spine", "Chest", "Shoulder", "UpperArm"], "offset_m": 0.02, **options}
        return self.call("garment_from_body", **args)

    def test_outfit_from_start_to_file(self) -> None:
        self.fox()
        before = self.objects()["SK_Fox"]["triangles"]
        shirt = self.shirt(cuts=[{"axis": "x", "both_sides": True, "max": 0.4}])
        self.assertGreater(shirt["covers"]["Chest"], 0.8)
        box = self.objects()["SK_Fox_Shirt"]
        self.assertLess(box["bbox_max"][0], 0.46)
        self.assertEqual(box["materials"], ["M_Fox_Shirt"])
        split = self.call("body_hide_covered", body="SK_Fox", garments=["SK_Fox_Shirt"])
        self.assertEqual(split["visible_triangles"] + split["hidden_triangles"], before)
        self.assertGreater(split["hidden_triangles"], 50)
        for name in ("SK_Fox", "SK_Fox_Hidden"):
            self.call("mesh_generate_lods", object_name=name, ratios=[1, 0.4])
        self.python(  # the skin does not open where the two meet, in shape or in weights, at any level
            "import bmesh\n"
            "def rim(name):\n"
            "    o = bpy.data.objects[name]; bm = bmesh.new(); bm.from_mesh(o.data)\n"
            "    ids = {v.index for e in bm.edges if e.is_boundary for v in e.verts}; bm.free()\n"
            "    names = {g.index: g.name for g in o.vertex_groups}\n"
            "    return {tuple(round(x, 4) for x in o.data.vertices[i].co): sorted((names[g.group], round(g.weight, 2)) for g in o.data.vertices[i].groups if g.weight > .01) for i in ids}\n"
            "base = rim('SK_Fox_Hidden_LOD0'); assert base\n"
            "for n in ('SK_Fox_LOD0', 'SK_Fox_LOD1', 'SK_Fox_Hidden_LOD1'):\n"
            "    other = rim(n); assert set(base) <= set(other), (n, len(set(base) - set(other)), len(base))\n"
            "    assert sum(base[k] != other[k] for k in base) <= len(base) * .02, n"
        )
        report = self.report()
        self.assertEqual([i["code"] for i in report["issues"]], [])
        gate = self.call("asset_validate", glb_path=str(self.dir / "out.glb"), category="character")
        self.assertNotIn("GEO_NON_MANIFOLD", [i["code"] for i in gate["issues"]])
        parts = gate["metrics"]["triangles_by_part"]
        self.assertEqual(gate["metrics"]["total_triangles"], parts["SK_Fox"] + parts["SK_Fox_Shirt"])

    def test_hems_are_straight(self) -> None:
        self.fox()
        self.shirt(cuts=[{"axis": "z", "min": 1.0}, {"bone": "UpperArm", "at": 0.5}, {"bone": "Neck", "at": 0.3}], bones=["UpperLeg", "Hips", "Spine", "Chest", "Neck", "Shoulder", "UpperArm"])
        self.python(
            "import bmesh\n"
            "o = bpy.data.objects['SK_Fox_Shirt']; bm = bmesh.new(); bm.from_mesh(o.data)\n"
            "assert max(len(f.verts) for f in bm.faces) <= 4\n"
            "z = [v.co.z for v in bm.verts]; assert abs(min(z) - 1.0) < .012, min(z)\n"
            "low = [v.co.z for v in bm.verts if v.co.z < 1.012 and abs(v.co.x) < .3]; assert len(low) > 12, len(low)\n"
            "rig = bpy.data.objects['RIG_Fox']; b = rig.data.bones['UpperArm_L']; axis = (b.tail_local - b.head_local)\n"
            "at = [(v.co - b.head_local).dot(axis) / axis.length_squared for v in bm.verts if v.co.x > .2]\n"
            "assert abs(max(at) - .5) < .06, max(at)\n"
        )
        with self.assertRaisesRegex(RuntimeError, "Wing"):
            self.shirt(name="SK_None", cuts=[{"bone": "Wing", "at": 0.5}])

    def test_skin_beside_the_cloth_is_not_under_it(self) -> None:
        self.fox()
        self.python(TUBES + "tubes('SK_Post', [((.6,-.13,.9),(.6,-.13,1.7),.05,.05)], .02)")  # near the arm, not over it
        with self.assertRaisesRegex(RuntimeError, "hides nothing"):
            self.call("body_hide_covered", body="SK_Fox", garments=["SK_Post"], margin_faces=1)

    def test_order_of_the_steps_is_told(self) -> None:
        self.fox()
        self.shirt()
        self.call("body_hide_covered", body="SK_Fox", garments=["SK_Fox_Shirt"])
        with self.assertRaisesRegex(RuntimeError, "already cut by body_hide_covered"):
            self.shirt(name="SK_Coat")
        self.call("mesh_generate_lods", object_name="SK_Fox", ratios=[1, 0.5])
        with self.assertRaisesRegex(RuntimeError, "already has LODs"):
            self.call("body_hide_covered", body="SK_Fox", garments=["SK_Fox_Shirt"], hidden_name="SK_Other")

    def test_cloth_stays_out_of_the_skin(self) -> None:
        self.fox()
        self.shirt()
        out = self.call("rig_pose_test", output_dir=str(self.dir / "p"), resolution=[32, 32], poses=["arms_up", "twist"], body="SK_Fox")
        for pose in out["poses"]:
            self.assertLess(pose["cloth_under_skin_percent"]["SK_Fox_Shirt"], 5, pose["pose"])  # of a very coarse body
        with self.assertRaisesRegex(RuntimeError, "Nothing of the body"):
            self.shirt(name="SK_None", cuts=[{"axis": "z", "min": 5}])
        with self.assertRaisesRegex(RuntimeError, "No bone called 'Wing'"):
            self.shirt(name="SK_None", bones=["Wing"])

    def test_transfer_to_a_garment_and_a_button(self) -> None:
        self.fox()
        self.python(TUBES + (
            "tubes('SK_Scarf', [((-.12,-.02,1.42),(.12,-.02,1.42),.05,.05)], .02)\n"
            "tubes('SK_Buttons', [((.36,-.09,1.35),(.36,-.08,1.35),.02,.02), ((.5,-.09,1.35),(.5,-.08,1.35),.02,.02)], .008)"
        ))
        self.call("rig_transfer_weights", body="SK_Fox", object_names=["SK_Scarf"])
        self.call("rig_transfer_weights", body="SK_Fox", object_names=["SK_Buttons"], rigid=True)
        self.python(
            "o = bpy.data.objects['SK_Buttons']\n"
            "sets = {tuple(sorted((g.group, round(g.weight, 4)) for g in v.groups)) for v in o.data.vertices}\n"
            "assert len(sets) == 2, len(sets)"
        )
        self.assertEqual(self.report()["issues"], [])

    def test_fur(self) -> None:
        self.fox()
        made = self.call("fur_tufts", body="SK_Fox", name="SK_Fox_Fur", bones=["Tail"], spacing_m=0.05, lods=[1, 0.5])
        first, second = made["levels"]
        self.assertAlmostEqual(second["tufts"], first["tufts"] / 2, delta=1)
        self.assertGreater(self.objects()["SK_Fox_Fur_LOD0"]["bbox_min"][1], 0.0)  # only the tail
        glb = str(self.dir / "f.glb")
        self.call("asset_export", output_path=glb)
        self.assertEqual(self.call("rig_inspect", path=glb)["issues"], [])
        gate = {i["code"] for i in self.call("asset_validate", glb_path=glb, category="character")["issues"] if (i["object_name"] or "").startswith("SK_Fox_Fur")}
        self.assertFalse(gate & {"GEO_NON_MANIFOLD", "UV_COLLAPSED"}, gate)
        self.python(
            "o = bpy.data.objects['SK_Fox']; o.data.materials.append(bpy.data.materials.new('M_White'))\n"
            "for p in o.data.polygons:\n    if p.center.y > .5: p.material_index = 1"
        )
        self.call("fur_tufts", body="SK_Fox", name="SK_Tip", bones=["Tail"], spacing_m=0.05)
        self.python(  # a white tip on the skin is a white tip of fur
            "o = bpy.data.objects['SK_Tip']; assert [m.name for m in o.data.materials] == ['M_Fox', 'M_White']\n"
            "root = lambda p: min(o.data.vertices[i].co.y for i in p.vertices)\n"
            "assert min(root(p) for p in o.data.polygons if p.material_index) > .4"
        )
        few = self.call("fur_tufts", body="SK_Fox", name="SK_Few", bones=["Tail"], spacing_m=0.03, tris_max=90)
        self.assertEqual(few["levels"][0]["triangles"], 90)
        self.assertIn("kept the 10", few["warnings"][0])
        for name, mirror, sides in (("SK_Cheeks", True, 2), ("SK_Cheek", False, 1)):
            self.call("fur_tufts", body="SK_Fox", name=name, bones=["Head"], spacing_m=0.02, direction=[1, 0, 0], near=[{"center": [0.11, 0, 1.55], "radius": 0.06, "mirror": mirror}])
            box = self.objects()[name]
            self.assertEqual(sum((box["bbox_max"][0] > 0.05, box["bbox_min"][0] < -0.05)), sides)
            if mirror:  # combed outward on both sides
                self.assertAlmostEqual(box["bbox_max"][0], -box["bbox_min"][0], delta=0.03)
        self.shirt()
        self.call("fur_tufts", body="SK_Fox", name="SK_Open", bones=["Chest"], spacing_m=0.03)
        with self.assertRaisesRegex(RuntimeError, "No skin with these bones is left"):
            self.call("fur_tufts", body="SK_Fox", name="SK_Under", bones=["Chest"], avoid=["SK_Fox_Shirt"])


class TestClips(CharacterCase):
    def bone(self, clip: str, frame: int, name: str, what: str = "(pb.tail - pb.head).normalized()") -> list[float]:
        code = (
            f"o = next(o for o in bpy.data.objects if o.type == 'ARMATURE'); o.animation_data.action = bpy.data.actions['{clip}']\n"
            f"bpy.context.scene.frame_set({frame}); pb = o.pose.bones['{name}']; result = [round(x, 3) for x in {what}]"
        )
        from meshmind.blender_bridge import BlenderBridge
        from meshmind.security import ExecutionPolicy

        done = BlenderBridge(policy=ExecutionPolicy(True)).run("blender_exec_python", {"code": code, "blend_in": self.blend})
        self.assertTrue(done.ok, done.error)
        return json.loads(done.data["result"].replace("'", '"')) if isinstance(done.data["result"], str) else done.data["result"]

    def test_written_by_hand(self) -> None:
        self.fox()
        keys = [{"time": 0, "turns": {"Tail01": [0, 0, 30]}}, {"time": 0.5, "turns": {"Tail01": [0, 0, -30]}, "moves": {"Hips": [0, 0, -0.1]}}, {"time": 1}]
        made = self.call("clip_create", name="Wag", loop=True, keys=keys)
        self.assertEqual((made["frames"], made["seconds"]), (25, 1.0))
        start, middle, end = (self.bone("Wag", f, "Tail01") for f in (1, 13, 25))
        self.assertEqual(start, end)
        self.assertAlmostEqual(start[0], -0.5, places=1)
        self.assertAlmostEqual(middle[0], 0.5, places=1)
        self.assertAlmostEqual(self.bone("Wag", 13, "Hips", "pb.head")[2] - self.bone("Wag", 1, "Hips", "pb.head")[2], -0.1, places=2)
        report = self.report()
        self.assertEqual([c["name"] for c in report["clips"]], ["Wag"])
        checked = self.call("rig_inspect", path=str(self.dir / "out.glb"), looping_clips=["Wag"])
        self.assertEqual(checked["issues"], [])
        with self.assertRaisesRegex(RuntimeError, "No bone 'Wing'"):
            self.call("clip_create", name="No", keys=[{"time": 0, "turns": {"Wing": [0, 0, 1]}}, {"time": 1}])

    def test_arms_down_in_every_key(self) -> None:
        self.fox()
        keys = [{"time": 0}, {"time": 0.5, "turns": {"Tail01": [0, 0, 20]}}, {"time": 1, "turns": {"UpperArm_L": [0, 0, 0]}}]
        self.call("clip_create", name="Idle", base={"UpperArm_L": [0, 70, 0], "UpperArm_R": [0, -70, 0]}, keys=keys)
        for bone, frame, down in (("UpperArm_L", 1, True), ("UpperArm_R", 13, True), ("UpperArm_L", 25, False), ("UpperArm_R", 25, True)):
            self.assertEqual(self.bone("Idle", frame, bone)[2] < -0.8, down, (bone, frame))

    def test_the_steps_inside_a_long_walk(self) -> None:
        self.fox()
        clip = self.dir / "long.bvh"
        frames, places = [], []
        for i in range(150):  # stands, walks four cycles of one second on a curve, stands
            walking = 24 <= i < 120
            swing = 35 * math.sin(2 * math.pi * (i - 24) / 24) if walking else 0
            heading = max(0, min(i, 120) - 24)
            frames.append({"Hips": (0, heading, 0), "LeftLeg": (0, 0, swing), "RightLeg": (0, 0, -swing), "LeftArm": (-70, 0, 0), "RightArm": (70, 0, 0)})
            last = places[-1] if places else (0, 200, 0)
            step = 5 if walking else 0
            places.append((last[0] + step * math.sin(math.radians(heading)), 200, last[2] + step * math.cos(math.radians(heading))))
        clip.write_text(bvh(frames, places))
        made = self.call("clip_import", path=str(clip), name="Walk", cycle=True, in_place=True, license_id="CC0")
        start, end = made["cycle_seconds"]
        self.assertAlmostEqual(end - start, 1.0, delta=0.09)
        self.assertGreater(start, 0.8)
        self.assertLess(end, 5.2)
        self.assertEqual([i for i in self.report()["issues"] if i["code"].startswith("ANIM")], [])
        part = self.call("clip_import", path=str(clip), name="Part", start=1, end=2.5, license_id="CC0")
        self.assertAlmostEqual(part["seconds"], 1.5, delta=0.06)
        turned = self.call("clip_import", path=str(clip), name="Line", start=1, end=4, straighten=True, license_id="CC0")
        self.assertLess(abs(turned["travel_m"][0]), 0.25 * abs(turned["travel_m"][1]))
        still = self.dir / "still.bvh"
        still.write_text(bvh([{}] * 60, [(0, 200, 0)] * 60))
        with self.assertRaisesRegex(RuntimeError, "No repeated steps"):
            self.call("clip_import", path=str(still), name="Still", cycle=True)

    def test_from_another_skeleton(self) -> None:
        self.fox()
        clip = self.dir / "walk.bvh"
        steps = 12
        turns = [{"LeftArm": (90 * i / steps, 0, 0), "LeftLeg": (0, 0, -40 * math.sin(math.pi * i / steps))} for i in range(steps + 1)]
        clip.write_text(bvh(turns, [(0, 200, 100 * i / steps) for i in range(steps + 1)]))
        made = self.call("clip_import", path=str(clip), name="Walk")
        self.assertEqual((made["mapped_bones"]["UpperLeg_L"], made["mapped_bones"]["LowerLeg_L"]), ("LeftLeg", "LeftShin"))
        self.assertEqual(made["clips_in_scene"], ["Walk"])
        self.assertEqual({o["type"] for o in self.objects().values()}, {"MESH", "ARMATURE"})
        self.assertEqual(sum(o["type"] == "ARMATURE" for o in self.objects().values()), 1)
        # Out to the side, and up at the end, as in the file, whatever the arm of the character at rest.
        for got, want in ((self.bone("Walk", 1, "UpperArm_L"), (1, 0, 0)), (self.bone("Walk", steps + 1, "UpperArm_L"), (0, 0, 1))):
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, delta=0.08)
        self.assertLess(self.bone("Walk", steps // 2 + 1, "UpperLeg_L")[1], -0.5)  # the knee goes forward
        # 1 m for hips at 2 m is about half for this one, forward.
        self.assertAlmostEqual(made["travel_m"][1], -0.45, delta=0.08)
        self.assertIn("license", " ".join(made["warnings"]))
        record = self.exported_record()
        self.assertFalse(record["commercial_safe"])
        self.call("asset_export", output_path=str(self.dir / "w.glb"), source_licenses={"walk.bvh": "cc0"})
        self.assertTrue(json.loads((self.dir / "w.glb.provenance.json").read_text())["commercial_safe"])

    def exported_record(self) -> dict:
        self.report()
        return json.loads((self.dir / "out.glb.provenance.json").read_text())

    def test_license_goes_with_the_clip(self) -> None:
        self.fox()
        clip = self.dir / "nc.bvh"
        clip.write_text(bvh([{}, {"LeftArm": (20, 0, 0)}, {}], [(0, 200, 0)] * 3))
        self.call("clip_import", path=str(clip), name="Move", license_id="CC BY-NC 4.0")
        self.python(TUBES + "tubes('SK_Scarf', [((-.12,-.02,1.42),(.12,-.02,1.42),.05,.05)], .02)")
        self.call("rig_transfer_weights", body="SK_Fox", object_names=["SK_Scarf"])
        record = lambda: json.loads((self.dir / "s.glb.provenance.json").read_text())  # noqa: E731
        self.call("asset_export", output_path=str(self.dir / "s.glb"), object_names=["SK_Scarf"])
        self.assertFalse(record()["commercial_safe"])
        self.assertEqual(record()["sources"][0]["file"], "nc.bvh")
        self.call("clip_import", path=str(clip), name="Move", license_id="own-work")
        self.call("asset_export", output_path=str(self.dir / "s.glb"), object_names=["SK_Scarf"])
        self.assertTrue(record()["commercial_safe"])

    def test_clips_do_not_disturb_each_other(self) -> None:
        self.fox()
        self.call("clip_create", name="Wag", loop=True, keys=[{"time": 0, "turns": {"Tail01": [0, 0, 30]}}, {"time": 0.25}, {"time": 0.5}])
        self.call("clip_create", name="Crouch", keys=[{"time": 0, "moves": {"Hips": [0, 0, -0.4]}}, {"time": 1, "moves": {"Hips": [0, 0, -0.4]}}])
        self.assertAlmostEqual(self.bone("Wag", 5, "Hips", "pb.head")[2], 0.93, delta=0.06)
        self.assertEqual({c["name"]: c["seconds"] for c in self.report()["clips"]}, {"Wag": 0.5, "Crouch": 1.0})
        self.call("rig_rename_bones", names={"Tail01": "Rabo01"})
        for clip in ("Wag", "Crouch"):
            self.python(f"paths = {{c.data_path for l in bpy.data.actions['{clip}'].layers for s in l.strips for b in s.channelbags for c in b.fcurves}}\nassert any('Rabo01' in p for p in paths) and not any('Tail01' in p for p in paths)")
        # An FBX at 60 frames a second leaves the clips that were here as they were.
        self.python("bpy.context.scene.render.fps = 60")
        fbx = str(self.dir / "c.fbx")
        self.call("asset_export", output_path=fbx)
        self.python("bpy.context.scene.render.fps = 24")
        made = self.call("clip_import", path=fbx, name="From", source_clip="Crouch")
        self.assertAlmostEqual(made["seconds"], 0.4, delta=0.06)
        self.assertEqual({c["name"]: c["seconds"] for c in self.report()["clips"]}["Crouch"], 1.0)

    def test_same_skeleton_keeps_tail_and_fingers(self) -> None:
        self.python(BIPED)
        finger = {"name": "Index", "points": [[0.7, 0, 1.35], [0.78, 0, 1.35]], "bones": 3, "parent": "Hand_L", "mirror": True}
        self.call("rig_create", chains=[TAIL, finger])
        self.call("clip_create", name="Tail", keys=[{"time": 0}, {"time": 1, "turns": {"Tail01": [0, 0, 60], "Index02_L": [0, 40, 0]}}])
        glb = str(self.dir / "tail.glb")
        self.call("asset_export", output_path=glb)
        made = self.call("clip_import", path=glb, name="Copy")
        self.assertEqual((made["mapped_bones"]["Index02_L"], made["mapped_bones"]["Tail03"], made["follow_through"]), ("Index02_L", "Tail03", []))
        for bone in ("Tail02", "Index03_L"):
            for a, b in zip(self.bone("Copy", 25, bone), self.bone("Tail", 25, bone)):
                self.assertAlmostEqual(a, b, delta=0.03, msg=bone)

    def test_loop_in_place(self) -> None:
        self.fox()
        clip = self.dir / "run.bvh"
        turns = [{"LeftArm": (3 * i, 0, 0)} for i in range(25)]
        clip.write_text(bvh(turns, [(0, 200, 5 * i) for i in range(25)]))
        self.call("clip_import", path=str(clip), name="Run", loop=True, in_place=True, license_id="CC0")
        report = self.report()
        self.assertEqual([i for i in report["issues"] if i["code"].startswith("ANIM")], [])
        self.assertTrue(report["clips"][0]["checked_as_loop"])
        self.assertAlmostEqual(self.bone("Run", 1, "Hips", "pb.head")[1], self.bone("Run", 20, "Hips", "pb.head")[1], delta=0.02)
        self.assertTrue(self.exported_record()["commercial_safe"])
        sheet = self.call("clip_preview", clip="Run", output_dir=str(self.dir / "c"), frames=3, resolution=[32, 32])
        self.assertTrue(Path(sheet["contact_sheet"]).is_file())


class TestMovingParts(PipelineCase):
    def test_chest_and_drawer(self) -> None:
        self.box("SM_Chest", [1, 0.6, 0.5], [0, 0, 0.25])
        self.box("SM_Chest_Lid", [1, 0.6, 0.1], [0, 0, 0.55])
        self.box("SM_Chest_Drawer", [0.8, 0.5, 0.2], [0, 0, 0.2])
        lid = self.call("part_set_joint", object_name="SM_Chest_Lid", parent="SM_Chest", type="hinge", axis="x", max=100, pivot="max_y min_z", clip="Open")
        self.assertEqual(lid["joint"]["pivot"], [0.0, 0.3, 0.5])
        out = self.call("part_set_joint", object_name="SM_Chest_Drawer", parent="SM_Chest", type="slide", axis="y", min=-0.4, clip="Open")
        self.assertEqual(len(out["all_joints"]), 2)
        now = self.objects()["SM_Chest_Lid"]
        self.assertEqual((now["bbox_min"], now["bbox_max"]), ([-0.5, -0.3, 0.5], [0.5, 0.3, 0.6]))
        glb = str(self.dir / "chest.glb")
        self.call("asset_export", output_path=glb)
        report = self.call("rig_inspect", path=glb)
        self.assertEqual(report["moving_parts"], ["SM_Chest_Drawer", "SM_Chest_Lid"])
        self.assertEqual([c["name"] for c in report["clips"]], ["Open"])
        sheet = self.call("clip_preview", clip="Open", output_dir=str(self.dir / "c"), frames=2, resolution=[32, 32])
        self.assertEqual(len(sheet["images"]), 2)

    def test_lods_keep_the_movement(self) -> None:
        self.box("SM_Chest", [1, 0.6, 0.5], [0, 0, 0.25])
        self.box("SM_Chest_Lid", [1, 0.6, 0.1], [0, 0, 0.55])
        self.call("part_set_joint", object_name="SM_Chest_Lid", parent="SM_Chest", type="hinge", axis="x", min=-100, max=0, pivot="max_y min_z", clip="Open")
        turned = self.curves("SM_Chest_Lid")[0]
        self.assertEqual((turned[2], round(math.degrees(turned[-1]))), (0.0, -100))  # from closed to open
        for name in ("SM_Chest", "SM_Chest_Lid"):
            self.call("mesh_generate_lods", object_name=name, ratios=[1, 0.5])
        glb = str(self.dir / "chest.glb")
        self.call("asset_export", output_path=glb)
        moving = self.call("rig_inspect", path=glb)["moving_parts"]
        self.assertTrue(any("Lid" in name for name in moving), moving)

    def curves(self, name: str) -> list[list]:
        from meshmind.blender_bridge import BlenderBridge
        from meshmind.security import ExecutionPolicy

        code = (
            "a = bpy.data.actions['Open']\nresult = __import__('json').dumps([[c.data_path, c.array_index] + [round(k.co.y, 3) for k in c.keyframe_points]"
            f" for s in a.slots if s.name_display == '{name}' for l in a.layers for t in l.strips for c in t.channelbag(s).fcurves])"
        )
        done = BlenderBridge(policy=ExecutionPolicy(True)).run("blender_exec_python", {"code": code, "blend_in": self.blend})
        self.assertTrue(done.ok, done.error)
        found = json.loads(done.data["result"])
        return [c for c in found if len(set(c[2:])) > 1]

    def test_changing_a_joint_and_its_parent(self) -> None:
        self.box("SM_Cabinet", [1, 0.6, 1], [0, 0, 0.5])
        self.box("SM_Drawer", [0.8, 0.5, 0.2], [0, 0, 0.5])
        self.call("part_set_joint", object_name="SM_Drawer", parent="SM_Cabinet", type="hinge", axis="x", max=90, clip="Open")
        self.call("part_set_joint", object_name="SM_Drawer", parent="SM_Cabinet", type="slide", axis="y", min=-0.4, clip="Open")
        self.assertEqual(self.curves("SM_Drawer"), [["location", 1, 0.0, -0.4]])  # nothing left of the hinge
        self.call("part_set_joint", object_name="SM_Cabinet", type="hinge", axis="z", max=90, pivot="min_x max_y")
        self.assertEqual(self.curves("SM_Drawer"), [["location", 1, -0.3, -0.7]])  # the same place in the world
        self.python("bpy.data.objects['SM_Cabinet'].scale = (2, 1, 1)")
        with self.assertRaisesRegex(RuntimeError, "wrong axis"):
            self.call("part_set_joint", object_name="SM_Drawer", parent="SM_Cabinet", type="slide", axis="x", max=1)

    def test_wrong_joints_say_why(self) -> None:
        self.box("SM_A", [1, 1, 1], [0, 0, 0])
        self.box("SM_B", [1, 1, 1], [2, 0, 0])
        for text, args in (("max has to be above", {"type": "hinge"}), ("pivot is", {"type": "spin", "pivot": "left"}), ("already hangs", {"type": "spin", "parent": "SM_A"})):
            with self.subTest(text), self.assertRaisesRegex(RuntimeError, text):
                self.call("part_set_joint", object_name="SM_A", axis="x", **args)


@unittest.skipIf(os.name == "nt", "the stand-ins are shell scripts")
class TestCharacterModels(unittest.TestCase):
    """The commands sent to UniRig and Kimodo, with stand-ins: no model runs here."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        folder = self.dir / "UniRig" / "launch" / "inference"
        folder.mkdir(parents=True)
        write = 'while [ $# -gt 0 ]; do case "$1" in --output) out="$2";; --input|--source) in="$2";; esac; shift; done\necho "$0 $in" >> calls.log\n'
        for script, content in (("generate_skeleton", "FBX"), ("generate_skin", "FBX"), ("merge", "glTF")):
            (folder / f"{script}.sh").write_text(f'{write}[ -s "$in" ] && printf {content} > "$out"\nexit 0\n')
        gen = self.dir / "kimodo_gen"
        gen.write_text('#!/bin/sh\necho "$TEXT_ENCODER_DEVICE|$*" > "$(dirname "$0")/kimodo.log"\nwhile [ $# -gt 0 ]; do [ "$1" = --output ] && echo HIERARCHY > "$2.bvh"; shift; done\n')
        gen.chmod(0o755)
        patch = mock.patch.dict(os.environ, {
            "MESHMIND_GPU_LOCK": str(self.dir / "gpu.lock"), "MESHMIND_UNIRIG_CWD": str(self.dir / "UniRig"),
            "MESHMIND_KIMODO_CMD": json.dumps([str(gen)]), "MESHMIND_RAM_CHECK": "off",
        })
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("TEXT_ENCODER_DEVICE", None)
        self.server = MeshMindMCPServer()
        self.mesh = self.dir / "a.glb"
        self.mesh.write_bytes(b"glTF-mesh")

    def test_unirig_runs_the_three_steps(self) -> None:
        out = self.server.call_tool("neural_rig_mesh", {"mesh_path": str(self.mesh), "output_path": str(self.dir / "o.glb")})
        self.assertTrue(out["ok"])
        self.assertEqual((self.dir / "o.glb").read_bytes(), b"glTF")
        calls = (self.dir / "UniRig" / "calls.log").read_text().splitlines()
        self.assertEqual([Path(c.split()[0]).name for c in calls], ["generate_skeleton.sh", "generate_skin.sh", "merge.sh"])
        sources = json.loads((self.dir / "o.glb.sources.json").read_text())["sources"]
        self.assertEqual([s["kind"] for s in sources], ["neural", "external"])  # whose mesh it was is not known

    def test_a_license_does_not_get_lost_on_the_way(self) -> None:
        from meshmind.provenance import sha256_file

        record = {"asset_sha256": sha256_file(self.mesh), "license": "CC BY-NC 4.0", "commercial_safe": False, "sources": [{"kind": "texture", "file": "t.png", "license": "CC0"}]}
        (self.dir / "a.glb.provenance.json").write_text(json.dumps(record))
        self.server.call_tool("neural_rig_mesh", {"mesh_path": str(self.mesh), "output_path": str(self.dir / "o.glb")})
        sources = json.loads((self.dir / "o.glb.sources.json").read_text())["sources"]
        self.assertEqual(sources[-1], {"kind": "external", "file": "a.glb", "license": "CC BY-NC 4.0"})

    def test_a_step_that_writes_nothing_is_an_error(self) -> None:
        (self.dir / "UniRig/launch/inference/generate_skin.sh").write_text("echo CUDA out of memory; exit 0\n")
        (self.dir / "o.glb").write_bytes(b"old")
        with self.assertRaisesRegex(RuntimeError, "generate_skin.*out of memory"):
            models.rig_mesh(self.mesh, self.dir / "o.glb")
        self.assertEqual((self.dir / "o.glb").read_bytes(), b"old")

    def test_kimodo(self) -> None:
        out = self.server.call_tool("neural_make_motion", {"prompt": "A person\nwaves", "output_path": str(self.dir / "m.bvh"), "seconds": 3})
        self.assertTrue(out["ok"])
        said = (self.dir / "kimodo.log").read_text()
        self.assertTrue(said.startswith("cpu|A person waves --model kimodo-soma-rp --duration 3 "), said)
        self.assertIn("--bvh", said)
        with self.assertRaisesRegex(PermissionError, "only the SOMA"):
            models.make_motion("x", self.dir / "m.bvh", model="kimodo-smplx-rp")
        with self.assertRaisesRegex(ValueError, "Describe the movement"):
            models.make_motion("--help", self.dir / "m.bvh")

    def test_little_memory_does_not_freeze_the_computer(self) -> None:
        from meshmind import gpu

        with mock.patch.object(gpu, "free_ram_gb", return_value=6.0), mock.patch.dict(os.environ, {"MESHMIND_RAM_CHECK": ""}):
            with self.assertRaisesRegex(RuntimeError, "only 6.0 GB"):
                models.make_motion("A person waves", self.dir / "m.bvh")
        self.assertFalse((self.dir / "kimodo.log").exists())

    def test_they_wait_for_the_card(self) -> None:
        from meshmind import gpu

        with gpu.turn("TRELLIS.2"):
            out = self.server.call_tool("neural_make_motion", {"prompt": "A person waves", "output_path": str(self.dir / "m.bvh"), "wait_seconds": 0})
        self.assertEqual(out["state"], "waiting")
        self.assertFalse((self.dir / "kimodo.log").exists())

    def test_what_is_missing(self) -> None:
        with mock.patch.dict(os.environ, {"MESHMIND_UNIRIG_CWD": str(self.dir), "MESHMIND_KIMODO_CMD": ""}):
            found = {m["id"]: m for m in self.server.call_tool("neural_character_models", {})["models"]}
        self.assertIn("not the folder of UniRig", found["unirig"]["unavailable_reason"])
        self.assertIn("MESHMIND_KIMODO_CMD", found["kimodo"]["unavailable_reason"])

    def test_licenses(self) -> None:
        for name in ("NVIDIA Open Model License", "Fab Standard License", "Mixamo", "MIT"):
            self.assertTrue(is_commercial_safe(name), name)
        for name in ("CC BY-NC 4.0", "NVIDIA R&D Model License", "unknown", "SMPL-X"):
            self.assertFalse(is_commercial_safe(name), name)


class TestRebuild(CharacterCase):
    """A draft with holes and with the hands grown into the thighs, as AI models make from a picture with the arms down."""

    LANDMARKS = {
        "hips": [0, 0, 0.95], "chest": [0, 0, 1.2], "neck": [0, 0, 1.45], "head": [0, 0, 1.52], "head_top": [0, 0, 1.75],
        "shoulder_l": [0.19, 0, 1.38], "elbow_l": [0.23, 0.01, 1.1], "wrist_l": [0.235, 0, 0.86], "hand_l": [0.235, 0, 0.74],
        "thigh_l": [0.1, 0, 0.9], "knee_l": [0.11, -0.01, 0.5], "ankle_l": [0.11, 0.01, 0.09], "ball_l": [0.11, -0.09, 0.03], "toe_l": [0.11, -0.15, 0.03],
    }

    def draft(self) -> None:
        self.python(
            TUBES + "limbs = [((0,0,.95),(0,0,1.4),.13,.14), ((0,0,1.4),(0,0,1.6),.06,.11)]\n"
            "for s in (1, -1):\n"
            "    limbs += [((s*.17,0,1.38),(s*.23,.01,1.1),.05,.045), ((s*.23,.01,1.1),(s*.235,0,.74),.045,.05)]\n"
            "    limbs += [((s*.1,0,.95),(s*.11,-.01,.5),.11,.07), ((s*.11,-.01,.5),(s*.11,.01,.06),.07,.045), ((s*.11,.03,.04),(s*.11,-.14,.04),.045,.04)]\n"
            "tubes('SK_Draft', limbs)\n"
            "import bmesh\no = bpy.data.objects['SK_Draft']; bm = bmesh.new(); bm.from_mesh(o.data)\n"
            "hole = [f for f in bm.faces if abs(f.calc_center_median().x) < .03 and f.calc_center_median().y < 0 and 1.1 < f.calc_center_median().z < 1.14]\n"
            "assert hole; bmesh.ops.delete(bm, geom=hole, context='FACES'); bm.to_mesh(o.data); bm.free()"
        )

    def test_closed_apart_and_light(self) -> None:
        self.draft()
        made = self.call("mesh_rebuild", object_name="SK_Draft", landmarks=self.LANDMARKS, target_tris=5000, voxel_m=0.008)
        self.assertEqual((made["broken_edges"], made["edges_still_joined"], made["high_object"]), (0, 0, "SK_Draft_High"))
        self.assertLessEqual(made["triangles"], 5000)
        self.assertGreater(made["cubes_cut_between_parts"], 100)
        self.python(  # full inside, and not two walls
            "import bmesh\no = bpy.data.objects['SK_Draft']; bm = bmesh.new(); bm.from_mesh(o.data)\n"
            "assert bm.calc_volume(signed=True) > .05, bm.calc_volume(signed=True)"
        )
        rig = self.call("rig_create", landmarks=self.LANDMARKS, object_names=["SK_Draft"])
        self.assertGreater(rig["weights"]["SK_Draft"]["freed_from_far_bones"], 0)
        self.python(
            "o = bpy.data.objects['SK_Draft']; n = {g.index: g.name for g in o.vertex_groups}\n"
            "for v in o.data.vertices:\n"
            "    has = {n[g.group].split('_')[0] for g in v.groups if g.weight > .01}\n"
            "    assert not (has & {'Hand', 'LowerArm'} and has & {'UpperLeg', 'LowerLeg', 'Hips'}), (tuple(v.co), has)"
        )
        raised = next(p for p in self.call("rig_pose_test", output_dir=str(self.dir), object_names=["SK_Draft"], poses=["arms_up"], resolution=[64, 64], angles_deg=[270])["poses"])
        self.assertLess(raised["stretched_edges_percent"]["SK_Draft"], 8)

    def test_wrong_requests(self) -> None:
        self.draft()
        with self.assertRaisesRegex(RuntimeError, "outside the body"):
            far = {k: [v[0], v[1] + 2, v[2]] for k, v in self.LANDMARKS.items()}
            self.call("mesh_rebuild", object_name="SK_Draft", landmarks=far, voxel_m=0.012)
        with self.assertRaisesRegex(RuntimeError, "Wing"):
            self.call("mesh_rebuild", object_name="SK_Draft", landmarks=self.LANDMARKS, tufts_off_m=0.02, keep_bones=["Wing"], voxel_m=0.012)
        with self.assertRaisesRegex(RuntimeError, "million"):
            self.call("mesh_rebuild", object_name="SK_Draft", voxel_m=0.001)

    def test_a_good_body_stays_as_it_is(self) -> None:
        self.python(BIPED)
        before = self.objects()["SK_Fox"]
        made = self.call("mesh_rebuild", object_name="SK_Fox", target_tris=6000, voxel_m=0.01, chains=[TAIL])
        after = self.objects()["SK_Fox"]
        self.assertEqual(made["broken_edges"], 0)
        for side in ("bbox_min", "bbox_max"):
            for a, b in zip(before[side], after[side]):
                self.assertAlmostEqual(a, b, delta=0.02)

if __name__ == "__main__":
    unittest.main()
