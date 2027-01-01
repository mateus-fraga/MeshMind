"""A mouth that opens and eyes that blink, on a head with a muzzle and on a flat one. Nothing is cut before the user agrees."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from test_character import CharacterCase  # noqa: E402

HEAD = """
from mathutils import Matrix, Vector
def head(muzzle):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=.1)
    for v in bm.verts:
        x, y, z = v.co
        if muzzle and y < 0 and z < .03:
            near = max(0, 1 - ((x / .055) ** 2 + ((z + .025) / .05) ** 2))
            v.co.y -= .1 * near ** .5
        v.co.z += 1.65
    bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=.05, radius2=.05, depth=.3, matrix=Matrix.Translation((0, .02, 1.3)))
    me = bpy.data.meshes.new('SK_Head'); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new('SK_Head', me); bpy.context.collection.objects.link(o)
    mod = o.modifiers.new('v', 'REMESH'); mod.mode = 'VOXEL'; mod.voxel_size = .008
    bpy.context.view_layer.objects.active = o; bpy.ops.object.modifier_apply(modifier='v')
    me.materials.append(bpy.data.materials.new('M_Head'))
    uv = me.uv_layers.new(name='UVMap')
    for l in me.loops:
        c = me.vertices[l.vertex_index].co; uv.uv[l.index].vector = (.5 + c.x * 2, (c.z - 1.1) * 1.4)
    a = bpy.data.objects.new('RIG_Head', bpy.data.armatures.new('RIG_Head')); bpy.context.collection.objects.link(a)
    bpy.context.view_layer.objects.active = a; bpy.ops.object.mode_set(mode='EDIT')
    for n, h, t, p in (('Neck', 1.2, 1.5, None), ('Head', 1.55, 1.74, 'Neck')):
        e = a.data.edit_bones.new(n); e.head, e.tail = (0, .02, h), (0, .02, t); e.parent = a.data.edit_bones[p] if p else None
    bpy.ops.object.mode_set(mode='OBJECT')
    for n in ('Neck', 'Head'): o.vertex_groups.new(name=n)
    for v in me.vertices:
        w = max(0, min(1, (v.co.z - 1.5) / .06)); o.vertex_groups['Head'].add([v.index], w, 'REPLACE'); o.vertex_groups['Neck'].add([v.index], 1 - w, 'REPLACE')
    o.parent = a; o.modifiers.new('Armature', 'ARMATURE').object = a
import bmesh
head(%s)
"""
EYES = {"eye_l_inner": [0.022, -0.09, 1.69], "eye_l_outer": [0.058, -0.07, 1.69], "eye_l_top": [0.04, -0.08, 1.702], "eye_l_bottom": [0.04, -0.085, 1.678]}


class TestFace(CharacterCase):
    def points(self, muzzle: bool) -> dict:
        mouth = ({"mouth_front": [0, -0.2, 1.612], "mouth_corner_l": [0.045, -0.13, 1.612], "mouth_corner_r": [-0.045, -0.13, 1.612]} if muzzle
                 else {"mouth_front": [0, -0.1, 1.61], "mouth_corner_l": [0.032, -0.09, 1.613], "mouth_corner_r": [-0.032, -0.09, 1.613]})
        return {**mouth, **EYES}

    def face(self, muzzle: bool, **more: object) -> dict:
        self.python(HEAD % muzzle)
        return self.call("face_create", object_name="SK_Head", points=self.points(muzzle), output_dir=str(self.dir), resolution=[64, 64], **more)

    def test_nothing_is_cut_before_the_user_agrees(self) -> None:
        shown = self.face(True)
        self.assertEqual((shown["state"], shown["changed"]), ("waiting for approval", False))
        self.assertTrue(Path(shown["contact_sheet"]).is_file())
        self.python("o = bpy.data.objects['SK_Head']; assert o.data.shape_keys is None and len(bpy.data.armatures[0].bones) == 2 and len(bpy.data.objects) == 2")

    def test_muzzle_and_flat_face(self) -> None:
        for muzzle, teeth in ((True, "canine"), (False, "flat")):
            with self.subTest(muzzle=muzzle):
                self.started = False
                made = self.face(muzzle, approved=True, teeth=teeth)
                self.assertEqual((made["broken_edges"], made["teeth_outside"]), (0, 0), made["warnings"])
                self.assertLess(made["bones_against_shapes_mm"]["eyelids"], 0.1)
                self.assertTrue(all(lid["hidden_when_open"] for lid in made["eyelids"].values()))
                self.python(
                    "o = bpy.data.objects['SK_Head']; k = o.data.shape_keys.key_blocks; kind = [a.value for a in o.data.attributes['meshmind_kind'].data]\n"
                    "names = {g.index: g.name for g in o.vertex_groups}\n"
                    "low = [v for v in o.data.vertices if kind[v.index] == 4]; up = [v for v in o.data.vertices if kind[v.index] == 3]\n"
                    "assert low and up and any(x == 5 for x in kind)\n"
                    # The teeth below and the tongue go with the jaw, and the ones above stay with the head.
                    "assert all(max(v.groups, key=lambda g: g.weight).group == o.vertex_groups['Jaw'].index for v in low)\n"
                    "assert all(max(v.groups, key=lambda g: g.weight).group == o.vertex_groups['Head'].index for v in up)\n"
                    "drop = min((k['MouthOpen'].data[v.index].co - v.co).z for v in low); assert drop < -.01, drop\n"
                    "stay = max((k['MouthOpen'].data[v.index].co - v.co).length for v in up); assert stay < .004, stay\n"
                    "assert bpy.data.armatures[0].bones['Tongue'].parent.name == 'Jaw'\n"
                    "assert max(len([g for g in v.groups if g.weight > 0]) for v in o.data.vertices) <= 4"
                )

    def test_expressions_reach_every_file_and_level(self) -> None:
        made = self.face(True, approved=True, speech="15", speech_prefix="vrc.v_")
        self.assertIn("vrc.v_aa", made["blend_shapes"])
        self.call("clip_create", name="Nod", loop=True, keys=[{"time": 0}, {"time": 0.5, "turns": {"Head": [10, 0, 0]}}, {"time": 1}])
        self.call("mesh_generate_lods", object_name="SK_Head", ratios=[1, 0.4])
        self.call("asset_export", output_path=str(self.dir / "a.glb"), roundtrip_verify=False)
        self.call("asset_export", output_path=str(self.dir / "a.fbx"), format="fbx", roundtrip_verify=False)
        self.python(
            "def reach():\n"
            "    return {o.name: {k.name: round(max((a.co - b.co).length for a, b in zip(k.data, o.data.shape_keys.key_blocks[0].data)) * 1000 * o.matrix_world.to_scale().x) for k in o.data.shape_keys.key_blocks[1:]}\n"
            "            for o in bpy.data.objects if o.type == 'MESH' and o.data.shape_keys}\n"
            "before = reach()\n"
            f"for read, path, levels in ((bpy.ops.import_scene.gltf, {str(self.dir / 'a.glb')!r}, 1), (bpy.ops.import_scene.fbx, {str(self.dir / 'a.fbx')!r}, 2)):\n"
            "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "    read(filepath=path)\n"
            "    after = reach()\n"
            "    assert set(after) == {f'SK_Head_LOD{i}' for i in range(levels)}, after.keys()\n"
            f"    assert all(set(after[n]) == set({made['blend_shapes']!r}) for n in after)\n"
            "    assert all(abs(after[n][k] - before[n][k]) <= 1 for n in after for k in after[n]), (before, after)\n"
            # A clip that holds the face at zero would shut the mouth of a character who talks while walking.
            "    assert bpy.data.actions[:]\n"
            "    for a in bpy.data.actions:\n"
            "        assert not [c for l in a.layers for s in l.strips for b in s.channelbags for c in b.fcurves if 'key_blocks' in c.data_path], a.name"
        )

    def test_wrong_requests(self) -> None:
        self.python(HEAD % True)
        good = self.points(True)
        for points, said in (({k: v for k, v in good.items() if k != "mouth_front"}, "Missing points"), ({**good, "mouth_front": [0, -0.05, 1.612]}, "away from the skin|in front of the two corners")):
            with self.assertRaisesRegex(RuntimeError, said):
                self.call("face_create", object_name="SK_Head", points=points, output_dir=str(self.dir), approved=True)
        self.call("face_create", object_name="SK_Head", points=good, output_dir=str(self.dir), approved=True, moods=False, speech="none", resolution=[32, 32])
        with self.assertRaisesRegex(RuntimeError, "already has a face"):
            self.call("face_create", object_name="SK_Head", points=good, output_dir=str(self.dir), approved=True)

    def test_a_pixel_becomes_a_point_on_the_skin(self) -> None:
        self.python(HEAD % True)
        seen = self.call("face_landmarks", object_name="SK_Head", output_dir=str(self.dir), points=self.points(True), resolution=200, angles_deg=[270])
        again = self.call("face_landmarks", object_name="SK_Head", output_dir=str(self.dir), resolution=200, angles_deg=[270], center=seen["center"], size_m=seen["size_m"],
                          picks=[{"name": "eye_l_top", "angle": 270, "at": seen["pixels"]["eye_l_top"]["270"]}])
        for a, b in zip(again["points"]["eye_l_top"], EYES["eye_l_top"]):
            self.assertAlmostEqual(a, b, delta=0.02)


class TestSkeletonOutside(CharacterCase):
    def test_stops_and_names_the_points(self) -> None:
        from test_character import BIPED, TAIL

        self.python(BIPED)
        out = {"elbow_l": [0.45, -0.3, 1.35]}
        seen = self.call("rig_landmarks", output_dir=str(self.dir), landmarks=out, resolution=[64, 64])
        self.assertEqual(sorted(seen["outside_the_body_m"]), ["elbow_l", "elbow_r"])
        with self.assertRaisesRegex(RuntimeError, r"Nothing was made.*elbow_l \(2\d"):
            self.call("rig_create", landmarks=out)
        self.python("assert not bpy.data.armatures[:]")
        with self.assertRaisesRegex(RuntimeError, "Tail, point 2"):
            self.call("rig_create", chains=[{**TAIL, "points": [[0, 0.12, 0.95], [0, 0.72, 1.4]]}])
        self.call("rig_create", chains=[{**TAIL, "points": [[0, 0.12, 0.95], [0, 0.72, 1.4]]}], allow_outside=["Tail"])


if __name__ == "__main__":
    unittest.main()
