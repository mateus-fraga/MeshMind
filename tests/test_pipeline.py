"""Pipeline tests on a real Blender. They look at the result, not only at whether a file exists."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from meshmind.blender_bridge import find_blender_executable  # noqa: E402
from meshmind.gltf_check import read_glb_json  # noqa: E402
from meshmind.mcp_server import MeshMindMCPServer  # noqa: E402

HAS_BLENDER = find_blender_executable() is not None
if os.environ.get("MESHMIND_REQUIRE_BLENDER") and not HAS_BLENDER:
    raise RuntimeError("MESHMIND_REQUIRE_BLENDER is set, but no Blender was found.")


def read_png(path: str) -> tuple[int, list[tuple[int, ...]]]:
    """(width, pixels) of an 8 or 16-bit PNG without interlacing."""
    data, pos, idat = Path(path).read_bytes(), 8, b""
    while pos < len(data):
        size, kind = struct.unpack_from(">I4s", data, pos)
        chunk = data[pos + 8 : pos + 8 + size]
        if kind == b"IHDR":
            width, height, depth, color = struct.unpack_from(">IIBB", chunk)
        elif kind == b"IDAT":
            idat += chunk
        pos += size + 12
    channels = {0: 1, 2: 3, 6: 4}[color]
    step = channels * depth // 8
    raw, stride, prev, pixels = zlib.decompress(idat), width * step, bytearray(width * step), []
    for y in range(height):
        kind = raw[y * (stride + 1)]
        row = bytearray(raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)])
        for i in range(stride):
            a = row[i - step] if i >= step else 0
            b, c = prev[i], prev[i - step] if i >= step else 0
            if kind == 1:
                row[i] = (row[i] + a) & 255
            elif kind == 2:
                row[i] = (row[i] + b) & 255
            elif kind == 3:
                row[i] = (row[i] + (a + b) // 2) & 255
            elif kind == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                row[i] = (row[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        pixels += [tuple(row[x : x + step : depth // 8]) for x in range(0, stride, step)]
        prev = row
    return width, pixels


@unittest.skipUnless(HAS_BLENDER, "Blender executable not installed")
class PipelineCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.server = MeshMindMCPServer()
        self.blend = str(self.dir / "scene.blend")
        self.started = False

    def call(self, tool: str, /, **args: object) -> dict:
        """Call a tool on the test scene, in place."""
        if self.started:
            args.setdefault("blend_in", self.blend)
        spec = next(t for t in self.server.list_tools() if t["name"] == tool)
        if "blend_out" in spec["inputSchema"]["properties"]:
            args.setdefault("blend_out", self.blend)
            self.started = True
        return self.server.call_tool(tool, args)

    def objects(self) -> dict[str, dict]:
        return {o["name"]: o for o in self.call("scene_inspect")["objects"]}

    def box(self, name: str, dimensions: list[float], location: list[float]) -> None:
        self.call("mesh_create_primitive", name=name, dimensions=dimensions, location=location)

    def python(self, code: str) -> None:
        """Prepare a scene the typed tools cannot build."""
        from meshmind.blender_bridge import BlenderBridge
        from meshmind.security import ExecutionPolicy

        args = {"code": code, "blend_out": self.blend, "blend_in": self.blend if self.started else None}
        result = BlenderBridge(policy=ExecutionPolicy(True)).run("blender_exec_python", args)
        self.assertTrue(result.ok, result.error)
        self.started = True

    def table(self) -> None:
        """A top and four legs, away from the origin and lifted off the ground."""
        self.box("SM_Top", [1.1, 0.6, 0.04], [3.0, 2.0, 1.4])
        for i, (x, y) in enumerate(((2.5, 1.75), (3.5, 1.75), (2.5, 2.25), (3.5, 2.25))):
            self.box(f"SM_Leg{i}", [0.04, 0.04, 0.38], [x, y, 1.19])


class TestGeometry(PipelineCase):
    def test_table_keeps_its_layout(self) -> None:
        self.table()
        before = self.objects()
        self.call("asset_normalize_transforms")
        after = self.objects()
        shift = [a - b for a, b in zip(after["SM_Top"]["bbox_min"], before["SM_Top"]["bbox_min"])]
        for name in before:
            for axis in range(3):
                moved = after[name]["bbox_min"][axis] - before[name]["bbox_min"][axis]
                self.assertAlmostEqual(moved, shift[axis], places=4, msg=name)
            self.assertEqual(after[name]["location"], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(min(o["bbox_min"][2] for o in after.values()), 0.0, places=4)
        self.assertAlmostEqual(after["SM_Top"]["bbox_max"][2], 0.42, places=4)

    def test_parts_scope_keeps_a_pivot_per_part(self) -> None:
        self.table()
        self.call("asset_normalize_transforms", scope="parts")
        after = self.objects()
        self.assertAlmostEqual(after["SM_Top"]["location"][2], 0.38, places=4)
        self.assertAlmostEqual(after["SM_Leg0"]["location"][0], -0.5, places=4)
        self.assertAlmostEqual(after["SM_Top"]["bbox_max"][2], 0.42, places=4)

    def test_box_dimensions(self) -> None:
        self.box("SM_Door", [0.9, 0.04, 2.1], [0, 0, 0])
        door = self.objects()["SM_Door"]
        size = [b - a for a, b in zip(door["bbox_min"], door["bbox_max"])]
        for got, want in zip(size, (0.9, 0.04, 2.1)):
            self.assertAlmostEqual(got, want, places=4)

    def test_shared_meshes_from_glb_are_normalized(self) -> None:
        """Sculta and most exporters store four equal legs as one mesh with four nodes."""
        pos = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
        tri = [0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3]
        blob = b"".join(struct.pack("<3f", *p) for p in pos) + struct.pack(f"<{len(tri)}H", *tri)
        doc = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [2]}],
            "nodes": [
                {"name": "A", "mesh": 0},
                {"name": "B", "mesh": 0, "translation": [5, 0, 0], "rotation": [0, 0.7071068, 0, 0.7071068]},
                {"name": "Group", "children": [0, 1], "translation": [0, 4, 0]},
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "buffers": [{"byteLength": len(blob)}],
            "bufferViews": [
                {"buffer": 0, "byteLength": 96},
                {"buffer": 0, "byteOffset": 96, "byteLength": len(tri) * 2},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 1]},
                {"bufferView": 1, "componentType": 5123, "count": len(tri), "type": "SCALAR"},
            ],
        }
        text = json.dumps(doc).encode()
        text += b" " * (-len(text) % 4)
        glb = self.dir / "legs.glb"
        glb.write_bytes(
            struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(blob))
            + struct.pack("<II", len(text), 0x4E4F534A) + text
            + struct.pack("<II", len(blob), 0x004E4942) + blob
        )
        self.call("scene_import_mesh", path=str(glb))
        raw = self.call("asset_validate")
        self.assertIn("TRANSFORM_UNAPPLIED_ROTATION", {i["code"] for i in raw["issues"]})

        result = self.call("asset_normalize_transforms")
        after = self.objects()
        self.assertEqual(sorted(result["normalized_objects"]), ["A", "B"])
        self.assertEqual(set(after), {"A", "B"})  # the empty group node is gone
        self.assertAlmostEqual(after["A"]["bbox_min"][2], 0.0, places=4)
        self.assertAlmostEqual(after["B"]["bbox_min"][0] - after["A"]["bbox_max"][0], 4.0, places=4)
        self.assertEqual(after["B"]["rotation_euler"], [0.0, 0.0, 0.0])

    def test_boolean_by_name(self) -> None:
        self.box("SM_Wall", [2, 0.2, 2], [0, 0, 1])
        self.box("SM_Cutter", [1, 1, 1], [0, 0, 1])
        with self.assertRaisesRegex(RuntimeError, "not found"):
            self.call("mesh_apply_modifier", object_name="SM_Wall", modifier_type="BOOLEAN", settings={"object": "SM_Nope"})
        with self.assertRaisesRegex(RuntimeError, "Unknown setting 'widht'"):
            self.call("mesh_apply_modifier", object_name="SM_Wall", modifier_type="BEVEL", settings={"widht": 1})
        before = self.objects()["SM_Wall"]["world_area_m2"]
        result = self.call(
            "mesh_apply_modifier", object_name="SM_Wall", modifier_type="BOOLEAN",
            settings={"object": "SM_Cutter", "operation": "DIFFERENCE"},
        )
        self.assertEqual(result["removed_objects"], ["SM_Cutter"])
        # Two 1x1 openings removed, four 1x0.2 sides added.
        self.assertAlmostEqual(self.objects()["SM_Wall"]["world_area_m2"], before - 2 + 0.8, places=3)


class TestGateIsHonest(PipelineCase):
    def test_missing_blend_and_empty_scene(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Blend file not found"):
            self.server.call_tool("asset_validate", {"blend_in": str(self.dir / "typo.blend")})
        with self.assertRaisesRegex(ValueError, "needs blend_in"):
            self.server.call_tool("asset_validate", {})
        self.call("scene_reset")
        report = self.call("asset_validate")
        self.assertFalse(report["passed"])
        self.assertEqual([i["code"] for i in report["issues"]], ["MESH_MISSING"])
        with self.assertRaisesRegex(RuntimeError, "no mesh to export"):
            self.call("asset_export", output_path=str(self.dir / "empty.glb"))

    def test_edit_without_blend_out_warns(self) -> None:
        self.box("SM_Box", [1, 1, 1], [0, 0, 0])
        data = self.server.call_tool("mesh_repair", {"blend_in": self.blend})
        self.assertIn("Nothing was saved", data["warnings"][0])

    def test_external_mesh_is_not_cleared_for_commercial_use(self) -> None:
        obj = self.dir / "from_web.obj"
        obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n")
        self.call("scene_import_mesh", path=str(obj))
        for license_id, safe in ((None, False), ("CC0-1.0", True)):
            extra = {"license_id": license_id} if license_id else {}
            out = self.call("asset_export", output_path=str(self.dir / "a.glb"), roundtrip_verify=False, **extra)
            record = json.loads(Path(out["provenance_path"]).read_text())
            self.assertEqual(record["commercial_safe"], safe)
            self.assertEqual(record["sources"], [{"file": "from_web.obj", "kind": "external"}])
            self.assertFalse(any("free for commercial" in n for n in record["notes"]))


class TestLodThatStops(PipelineCase):
    def test_it_is_said(self) -> None:
        self.python(
            "import bmesh\nm = bpy.data.meshes.new('m'); bm = bmesh.new()\n"
            "for i in range(150):\n"
            "    v = [bm.verts.new((i + x, y, z)) for x, y, z in ((0, 0, 0), (.5, 0, 0), (0, .5, 0), (0, 0, .5))]\n"
            "    for a, b, c in ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)): bm.faces.new((v[a], v[b], v[c]))\n"
            "bm.to_mesh(m); o = bpy.data.objects.new('SK_Torn', m); bpy.context.scene.collection.objects.link(o)\n"
            "o.data.uv_layers.new(name='UVMap')"
        )
        made = self.call("mesh_generate_lods", object_name="SK_Torn", ratios=[1, 0.25, 0.05])
        stopped = [x for x in made["lods"][1:] if x["triangles"] > 600 * x["ratio"] * 1.15 + 20]
        self.assertTrue(stopped, made["lods"])
        self.assertEqual(len([w for w in made["warnings"] if "stopped at" in w]), len(stopped))


class TestAttachedAndMixedMeshes(PipelineCase):
    """Cases that a review of 0.3.0 broke before the release."""

    def test_socket_follows_the_part(self) -> None:
        self.box("SM_A", [2, 2, 2], [5, 0, 0])
        self.python(
            "a = bpy.data.objects['SM_A']; e = bpy.data.objects.new('Socket', None)\n"
            "bpy.context.collection.objects.link(e); e.parent = a; e.location = (2, 0, 0)"
        )
        self.call("asset_normalize_transforms")
        self.assertEqual(self.objects()["Socket"]["location"], [2.0, 0.0, 1.0])

    def test_boolean_keeps_the_origin_of_both_meshes(self) -> None:
        obj = self.dir / "web.obj"
        obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n")
        self.box("SM_A", [1, 1, 1], [0, 0, 0])
        self.call("scene_import_mesh", path=str(obj), name="SM_Web")
        self.call("mesh_apply_modifier", object_name="SM_A", modifier_type="BOOLEAN", settings={"object": "SM_Web", "operation": "UNION"})
        self.assertEqual(self.objects()["SM_A"]["sources"], [{"file": "web.obj", "kind": "external"}])

    def test_rigged_glb_with_collision_round_trips(self) -> None:
        self.box("SK_A", [1, 1, 1], [0, 0, 0])
        self.box("UCX_SK_A", [1, 1, 1], [0, 0, 0])
        self.python(
            "arm = bpy.data.objects.new('Rig', bpy.data.armatures.new('Rig')); bpy.context.collection.objects.link(arm)\n"
            "bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode='EDIT')\n"
            "b = arm.data.edit_bones.new('root'); b.tail = (0, 0, 1); bpy.ops.object.mode_set(mode='OBJECT')\n"
            "o = bpy.data.objects['SK_A']; o.parent = arm; o.modifiers.new('A', 'ARMATURE').object = arm\n"
            "o.vertex_groups.new(name='root').add(range(len(o.data.vertices)), 1.0, 'ADD')"
        )
        out = self.call("asset_export", output_path=str(self.dir / "r.glb"))
        self.assertEqual(out["roundtrip"]["mesh_count"], 2)

    def test_lods_of_a_character_keep_four_bones_per_vertex(self) -> None:
        self.box("SK_A", [1, 1, 1], [0, 0, 0])
        self.python(
            "arm = bpy.data.objects.new('Rig', bpy.data.armatures.new('Rig')); bpy.context.collection.objects.link(arm)\n"
            "o = bpy.data.objects['SK_A']; bpy.context.view_layer.objects.active = o\n"
            "s = o.modifiers.new('s', 'SUBSURF'); s.subdivision_type = 'SIMPLE'; s.levels = 4; bpy.ops.object.modifier_apply(modifier='s')\n"
            "bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode='EDIT')\n"
            "for i in range(12):\n"
            "    b = arm.data.edit_bones.new(f'b{i}'); b.head = (0, 0, i); b.tail = (0, 0, i + 1)\n"
            "    b.parent = arm.data.edit_bones[f'b{i - 1}'] if i else None\n"
            "bpy.ops.object.mode_set(mode='OBJECT')\n"
            "o.parent = arm; o.modifiers.new('A', 'ARMATURE').object = arm\n"
            "groups = [o.vertex_groups.new(name=f'b{i}') for i in range(12)]\n"
            "for v in o.data.vertices:\n"
            "    for n in range(4): groups[(v.index * 5 + n * 3) % 12].add([v.index], 0.25, 'ADD')\n"
            "mask = o.vertex_groups.new(name='Mask'); mask.add(range(len(o.data.vertices)), 0.3, 'ADD')"
        )
        self.call("mesh_generate_lods", object_name="SK_A", ratios=[1, 0.3])
        self.python(
            "o = bpy.data.objects['SK_A_LOD1']; mask = o.vertex_groups['Mask'].index\n"
            "for v in o.data.vertices:\n"
            "    bones = [g.weight for g in v.groups if g.group != mask and g.weight > 0]\n"
            "    assert len(bones) <= 4 and abs(sum(bones) - 1) < 1e-4, bones\n"
            "    assert abs(next(g.weight for g in v.groups if g.group == mask) - 0.3) < 1e-3"
        )
        glb = str(self.dir / "lods.glb")
        self.call("asset_export", output_path=glb, lods="all")
        report = self.call("rig_inspect", path=glb)
        self.assertEqual((report["bones"], report["issues"]), (12, []))
        self.assertEqual(report["skinned_meshes"]["SK_A_LOD1"]["max_influences"], 4)

    def test_gate_compares_the_file_with_the_scene(self) -> None:
        self.box("SM_A", [1, 1, 1], [0, 0, 0])
        self.python("bpy.data.objects['SM_A'].modifiers.new('s', 'SUBSURF').levels = 3")
        glb = str(self.dir / "a.glb")
        self.call("asset_export", output_path=glb)
        codes = {i["code"] for i in self.call("asset_validate", glb_path=glb)["issues"]}
        self.assertIn("GLTF_SCENE_MISMATCH", codes)

    def test_one_asset_of_a_scene(self) -> None:
        for name, x in (("SM_Door", 0), ("UCX_SM_Door_01", 0), ("SM_Frame", 2)):
            self.box(name, [1, 1, 1], [x, 0, 0])
        self.call("mesh_generate_lods", object_name="SM_Door", ratios=[1, 0.9])
        glb = str(self.dir / "door.glb")
        out = self.call("asset_export", output_path=glb, object_names=["SM_Door"])
        self.assertEqual(out["exported_meshes"], ["SM_Door_LOD0", "UCX_SM_Door_01"])
        report = self.call("asset_validate", glb_path=glb, object_names=["SM_Door"])
        self.assertNotIn("GLTF_SCENE_MISMATCH", {i["code"] for i in report["issues"]})

    def test_existing_texture_survives_a_new_layout(self) -> None:
        """Left half red, right half blue: every face keeps its color after unwrap and bake."""
        self.box("SM_A", [1, 1, 1], [0, 0, 0])
        self.python(
            "import numpy as np\n"
            "img = bpy.data.images.new('T_A', 64, 64); px = np.ones((64, 64, 4), np.float32); px[..., 1] = 0\n"
            "px[:, 32:, 0] = 0; px[:, :32, 2] = 0; img.pixels.foreach_set(px.ravel()); img.pack()\n"
            "o = bpy.data.objects['SM_A']; m = bpy.data.materials.new('M_A'); o.data.materials.append(m)\n"
            "t = m.node_tree.nodes.new('ShaderNodeTexImage'); t.image = img\n"
            "m.node_tree.links.new(t.outputs[0], next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED').inputs['Base Color'])\n"
            "uv = o.data.uv_layers.active\n"
            "for p in o.data.polygons:\n"
            "    u = 0.25 if p.index % 2 else 0.75\n"
            "    for i, c in zip(p.loop_indices, ((-1, -1), (1, -1), (1, 1), (-1, 1))): uv.uv[i].vector = (u + c[0] * .1, .5 + c[1] * .1)"
        )
        unwrapped = self.call("uv_unwrap_and_pack", texture_resolution=64, gutter_px=4)
        self.assertIn("already has textures", unwrapped["warnings"][0])
        baked = self.call("bake_pbr_maps", low_object="SM_A", output_dir=str(self.dir), resolution=64, samples=1)
        self.python(
            "o = bpy.data.objects['SM_A']; uv = o.data.uv_layers.active; img = next(n.image for n in o.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE' and n.image.name.endswith('_BC.png'))\n"
            "assert [x.name for x in o.data.uv_layers] == ['UVMap'], list(o.data.uv_layers)\n"
            "for p in o.data.polygons:\n"
            "    c = sum((uv.uv[i].vector for i in p.loop_indices), uv.uv[0].vector * 0) / 4\n"
            "    x, y = int(c.x * 64), int(c.y * 64); px = img.pixels[(y * 64 + x) * 4 : (y * 64 + x) * 4 + 3]\n"
            "    assert (px[0] > px[2]) == bool(p.index % 2), (p.index, px)"
        )
        self.assertEqual(baked["warnings"], [])

    def test_closed_part_is_baked_alone(self) -> None:
        self.box("SM_Drawer", [0.5, 0.5, 0.5], [0, 0, 0])
        self.box("SM_Case", [0.52, 0.52, 0.52], [0, 0, 0])
        self.call("uv_unwrap_and_pack")
        args = {"low_object": "SM_Drawer", "output_dir": str(self.dir), "resolution": 32, "samples": 1, "blend_out": str(self.dir / "x.blend")}
        self.assertIn("almost black", self.call("bake_pbr_maps", **args)["warnings"][0])
        self.assertEqual(self.call("bake_pbr_maps", isolate=True, **args)["warnings"], [])


class TestTextures(PipelineCase):
    def test_two_material_table_from_parts_to_glb(self) -> None:
        wood, metal = (0.8, 0.4, 0.2), (0.5, 0.5, 0.6)
        self.table()
        self.call("material_assign_pbr", object_name="SM_Top", material_name="M_Wood", base_color=list(wood), metallic=0.0, roughness=0.6)
        for i in range(4):
            self.call("material_assign_pbr", object_name=f"SM_Leg{i}", material_name="M_Metal", base_color=list(metal), metallic=1.0, roughness=0.3)
        self.call("asset_normalize_transforms")
        joined = self.call("mesh_join", name="SM_Table")
        self.assertEqual(sorted(joined["materials"]), ["M_Metal", "M_Wood"])
        self.call("uv_unwrap_and_pack", texture_resolution=128, gutter_px=4)
        baked = self.call("bake_pbr_maps", low_object="SM_Table", output_dir=str(self.dir / "tex"), resolution=128, samples=2)
        self.assertEqual(baked["material_name"], "M_Table")

        def srgb(x: float) -> float:
            return 255 * (12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055)

        _, color = read_png(baked["baked_maps"]["base_color"])
        _, orm = read_png(baked["baked_maps"]["orm"])
        for want, metallic, roughness in ((wood, 0, 0.6), (metal, 255, 0.3)):
            target = [srgb(c) for c in want]
            hits = [i for i, p in enumerate(color) if all(abs(p[k] - target[k]) < 6 for k in range(3))]
            self.assertGreater(len(hits), 100, f"base color {want} not found in the bake")
            self.assertAlmostEqual(sum(orm[i][2] for i in hits) / len(hits), metallic, delta=8)
            self.assertAlmostEqual(sum(orm[i][1] for i in hits) / len(hits) / 255, roughness, delta=0.03)

        lods = self.call("mesh_generate_lods", object_name="SM_Table")["lods"]
        self.assertEqual([x["name"] for x in lods], ["SM_Table_LOD0", "SM_Table_LOD1", "SM_Table_LOD2"])
        scene = self.objects()
        self.assertEqual({tuple(o["materials"]) for o in scene.values()}, {("M_Table",)})

        glb = self.dir / "SM_Table.glb"
        out = self.call("asset_export", output_path=str(glb))
        self.assertEqual(out["exported_meshes"], ["SM_Table_LOD0"])
        doc = read_glb_json(glb)[2]
        self.assertEqual(len(doc["images"]), 3)
        material = doc["materials"][0]
        self.assertIn("occlusionTexture", material)
        self.assertIn("normalTexture", material)
        self.assertIn("metallicRoughnessTexture", material["pbrMetallicRoughness"])

        report = self.call("asset_validate", category="prop_small", glb_path=str(glb))
        self.assertEqual([i for i in report["issues"] if i["severity"] == "error"], [])
        self.assertEqual(report["metrics"]["total_triangles"], 60)
        self.assertIn("LOD2", report["metrics"]["triangles_per_lod"])

        # The old name still finds the object after the rename.
        self.call("material_assign_pbr", object_name="SM_Table", material_name="M_Table", roughness=0.5)

        # Unwrapping now would give each level a layout of its own.
        with self.assertRaisesRegex(RuntimeError, "already has LODs"):
            self.call("uv_unwrap_and_pack")

        views = self.call("render_preview_views", output_dir=str(self.dir / "p"), resolution=[48, 48], samples=1)
        self.assertEqual(read_png(views["contact_sheet"])[0], 96)

    def stripes(self) -> str:
        """8x8 PNG with the top half red and the bottom half blue: the grain runs along U."""
        rows = b"".join(b"\0" + (b"\xff\0\0" if y < 4 else b"\0\0\xff") * 8 for y in range(8))
        chunks = [(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)), (b"IDAT", zlib.compress(rows)), (b"IEND", b"")]
        path = self.dir / "stripes.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"".join(
            struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d)) for k, d in chunks))
        return str(path)

    def test_tiling_textures_reach_the_glb(self) -> None:
        self.box("SM_Board", [1.0, 0.2, 0.05], [0, 0, 0])
        made = self.call(
            "material_from_textures", object_name="SM_Board", material_name="M_Wood", tile_size_m=0.1,
            textures={"base_color": self.stripes()}, license_id="CC0-1.0", source_url="https://example.com/wood",
        )
        self.assertEqual((made["pieces"], made["warnings"]), (1, []))
        with self.assertRaisesRegex(RuntimeError, "offset_m"):
            self.call("material_from_textures", object_name="SM_Board", textures={"base_color": self.stripes()}, offset_m=[1])
        self.assertEqual(self.call("uv_unwrap_and_pack", texture_resolution=128, gutter_px=4)["warnings"], [])
        baked = self.call("bake_pbr_maps", low_object="SM_Board", output_dir=str(self.dir), resolution=128, samples=1)
        self.assertEqual(self.objects()["SM_Board"]["uv_maps"], ["UVMap"])
        _, pixels = read_png(baked["baked_maps"]["base_color"])
        red = sum(p[0] > 200 and p[2] < 60 for p in pixels)
        blue = sum(p[2] > 200 and p[0] < 60 for p in pixels)
        self.assertGreater(min(red, blue), 500)
        self.assertAlmostEqual(red / blue, 1, delta=0.35)
        out = self.call("asset_export", output_path=str(self.dir / "b.glb"))
        record = json.loads(Path(out["provenance_path"]).read_text())
        self.assertTrue(record["commercial_safe"])
        self.assertEqual(record["sources"][0]["url"], "https://example.com/wood")

    def test_grain_follows_the_longest_side(self) -> None:
        self.box("SM_Post", [0.1, 0.1, 1.0], [0, 0, 0])
        self.call("material_from_textures", object_name="SM_Post", textures={"base_color": self.stripes()})
        self.python(
            "m = bpy.data.objects['SM_Post'].data\n"
            "for p in m.polygons:\n"
            "    if abs(p.normal.z) > 0.5: continue\n"
            "    us = [m.uv_layers['UVMap_Tile'].uv[i].vector.x for i in p.loop_indices]\n"
            "    assert abs(max(us) - min(us) - 1.0) < 1e-4, us"
        )

    def test_license_of_the_mesh_does_not_clear_the_texture(self) -> None:
        self.box("SM_Board", [1, 1, 1], [0, 0, 0])
        self.call("material_from_textures", object_name="SM_Board", textures={"base_color": self.stripes()})
        out = self.call("asset_export", output_path=str(self.dir / "b.glb"), license_id="CC0-1.0")
        self.assertFalse(json.loads(Path(out["provenance_path"]).read_text())["commercial_safe"])

    def test_shared_material_of_another_object_is_not_replaced(self) -> None:
        for name, x in (("SM_A", 0), ("SM_B", 3)):
            self.box(name, [1, 1, 1], [x, 0, 0])
            self.call("material_assign_pbr", object_name=name, material_name="M_A", base_color=[1, 0, 0])
        self.call("uv_unwrap_and_pack")
        baked = self.call("bake_pbr_maps", low_object="SM_A", output_dir=str(self.dir), resolution=32, samples=1)
        self.assertEqual(baked["material_name"], "M_A_Baked")
        self.assertEqual(self.objects()["SM_B"]["materials"], ["M_A"])

    def test_neural_pixel_match_and_delight_bake(self) -> None:
        self.box("SM_Statue", [1, 1, 1], [0, 0, 0])
        self.call("uv_unwrap_and_pack", texture_resolution=64, gutter_px=2)
        proj_tex = str(self.dir / "T_SM_Statue_Proj.png")
        pm = self.call(
            "neural_pixel_match",
            object_name="SM_Statue",
            reference_image=self.stripes(),
            output_path=proj_tex,
            view="front",
            resolution=64,
            license_id="CC0-1.0",
        )
        self.assertGreater(pm["matched_texels"], 50)
        self.assertTrue(Path(proj_tex).is_file())
        baked = self.call(
            "bake_pbr_maps",
            low_object="SM_Statue",
            output_dir=str(self.dir),
            resolution=64,
            samples=1,
            delight_albedo=True,
            delight_strength=0.6,
        )
        self.assertTrue(baked["delighted"])
        _, pixels = read_png(baked["baked_maps"]["base_color"])
        colored = sum((p[0] > 150 and p[2] < 100) or (p[2] > 150 and p[0] < 100) for p in pixels)
        self.assertGreater(colored, 40)
        out = self.call("asset_export", output_path=str(self.dir / "statue.glb"))
        self.assertTrue(json.loads(Path(out["provenance_path"]).read_text())["commercial_safe"])


if __name__ == "__main__":
    unittest.main()
