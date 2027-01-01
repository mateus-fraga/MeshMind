"""Skeleton, weights and clips of a GLB, on files built here byte by byte."""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from meshmind.mcp_server import MeshMindMCPServer  # noqa: E402
from meshmind.quality_gate import validate_scene_report  # noqa: E402
from meshmind.blender_worker.bone_roles import REQUIRED, role, roles  # noqa: E402
from meshmind.rig_check import inspect_rig  # noqa: E402

HUMAN = ["Hips", "Spine", "Head"] + [f"{b}_{s}" for s in "LR" for b in ("UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot")]


def turn(degrees: float) -> tuple:
    half = math.radians(degrees) / 2
    return (0.0, 0.0, math.sin(half), math.cos(half))


class Glb:
    """A strip of vertices with a skin, or loose parts without one."""

    def __init__(self, bones: list[str]) -> None:
        self.data = b""
        self.doc: dict = {
            "asset": {"version": "2.0"}, "accessors": [], "bufferViews": [], "animations": [],
            "nodes": [{"name": b, "children": []} for b in bones],
        }
        self.doc["nodes"][0]["children"] = list(range(1, len(bones)))
        self.bones = len(bones)

    def add(self, rows: list[tuple], kind: str, letter: str = "f", **extra: object) -> int:
        code = {"f": 5126, "B": 5121, "H": 5123}[letter]
        self.data += b"\0" * (-len(self.data) % 4)
        raw = b"".join(struct.pack(f"<{len(r)}{letter}", *r) for r in rows)
        self.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)})
        self.data += raw
        self.doc["accessors"].append(
            {"bufferView": len(self.doc["bufferViews"]) - 1, "componentType": code, "count": len(rows), "type": kind, **extra}
        )
        return len(self.doc["accessors"]) - 1

    def skin(self, vertices: list[list[tuple[int, float]]], name: str = "SK_Test") -> Glb:
        attributes = {"POSITION": self.add([(i, 0, 0) for i in range(len(vertices))], "VEC3", min=[0, 0, 0], max=[9, 1, 1])}
        for n in range((max(len(v) for v in vertices) + 3) // 4 or 1):
            four = [(v[n * 4:n * 4 + 4] + [(0, 0.0)] * 4)[:4] for v in vertices]
            attributes[f"JOINTS_{n}"] = self.add([tuple(b for b, _ in v) for v in four], "VEC4", "H")
            attributes[f"WEIGHTS_{n}"] = self.add([tuple(w for _, w in v) for v in four], "VEC4")
        self.doc["meshes"] = [{"primitives": [{"attributes": attributes}]}]
        self.doc["skins"] = [{"joints": list(range(self.bones))}]
        self.doc["nodes"].append({"name": name, "mesh": 0, "skin": 0})
        return self

    def clip(self, name: str, node: int, path: str, values: list[tuple]) -> Glb:
        time = self.add([(float(i),) for i in range(len(values))], "SCALAR")
        out = self.add(values, f"VEC{len(values[0])}")
        self.doc["animations"].append({
            "name": name, "samplers": [{"input": time, "output": out}],
            "channels": [{"sampler": 0, "target": {"node": node, "path": path}}],
        })
        return self

    def write(self, folder: Path) -> Path:
        self.data += b"\0" * (-len(self.data) % 4)
        self.doc["buffers"] = [{"byteLength": len(self.data)}]
        text = json.dumps(self.doc).encode()
        text += b" " * (-len(text) % 4)
        path = folder / "x.glb"
        path.write_bytes(
            struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(self.data))
            + struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(self.data), 0x004E4942) + self.data
        )
        return path


class TestRigCheck(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def inspect(self, glb: Glb, **options: object) -> tuple[dict, list[str]]:
        report = inspect_rig(glb.write(self.dir), **options)  # type: ignore[arg-type]
        return report, sorted(i["code"] for i in report["issues"])

    def test_clean_character(self) -> None:
        glb = Glb(HUMAN).skin([[(i, 1.0)] for i in range(len(HUMAN))]).clip("Walk", 3, "rotation", [turn(0), turn(40), turn(0)])
        report, codes = self.inspect(glb, humanoid=True)
        self.assertEqual((codes, report["passed"], report["bones"]), ([], True, 15))
        self.assertTrue(report["clips"][0]["checked_as_loop"])
        self.assertIn("deformation in extreme poses", report["not_checked"])

    def test_weights(self) -> None:
        cases = {
            "RIG_WEIGHT_MISSING": [[(0, 1.0)], []],
            "RIG_WEIGHT_SUM": [[(0, 0.6), (1, 0.2)]],
            "RIG_WEIGHT_NEGATIVE": [[(0, 1.2), (1, -0.2)]],
            "RIG_WEIGHT_REPEATED": [[(1, 0.5), (1, 0.5)]],
            "RIG_INFLUENCES": [[(i, 0.2) for i in range(5)]],
        }
        for code, vertices in cases.items():
            with self.subTest(code):
                report, codes = self.inspect(Glb([f"Bone{c}" for c in "abcde"]).skin(vertices))
                self.assertEqual(codes, [code])
                self.assertEqual(report["passed"], code in ("RIG_INFLUENCES", "RIG_WEIGHT_REPEATED"))

    def test_skeleton(self) -> None:
        glb = Glb(["Root", "Ear_L", "Ear_L", "Ear_R"]).skin([[(0, 1.0)]])
        glb.doc["nodes"][0]["children"] = [1, 2]
        glb.doc["nodes"][1]["scale"] = [1, 1, 2]
        report, codes = self.inspect(glb)
        self.assertEqual(codes, ["RIG_BONE_NAME", "RIG_JOINT_SCALE", "RIG_ROOTS", "RIG_SIDES"])
        self.assertEqual(report["bones_without_weight"], ["Ear_L", "Ear_L", "Ear_R"])

    def test_numbers_added_by_an_exporter_are_not_another_bone(self) -> None:
        names = ["Root", "arm_joint_L__4_", "arm_joint_L__3_", "arm_joint_R", "arm_joint_R__2_"]
        self.assertEqual(self.inspect(Glb(names).skin([[(0, 1.0)]]))[1], [])

    def test_humanoid_names(self) -> None:
        parts = {
            "mixamo": ["mixamorig:Hips", "mixamorig:Spine1", "mixamorig:Head"]
            + [f"mixamorig:{s}{b}" for s in ("Left", "Right") for b in ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot")],
            "unreal": ["pelvis", "spine_01", "head"]
            + [f"{b}_{s}" for s in "lr" for b in ("upperarm", "lowerarm", "hand", "thigh", "calf", "foot")],
            "rigify": ["DEF-hips", "DEF-spine.001", "DEF-head"]
            + [f"DEF-{b}.{s}" for s in "LR" for b in ("upper_arm", "forearm", "hand", "thigh", "shin", "foot")],
        }
        for origin, names in parts.items():
            with self.subTest(origin):
                self.assertEqual(REQUIRED - {role(n) for n in names}, set())
        # LeftLeg is a shin for Mixamo, and a thigh beside a LeftShin.
        soma = roles({"Hips": None, "LeftLeg": "Hips", "LeftShin": "LeftLeg"})
        self.assertEqual((soma["LeftLeg"], soma["LeftShin"]), ("left_upper_leg", "left_lower_leg"))
        self.assertEqual(roles({"Hips": None, "LeftUpLeg": "Hips", "LeftLeg": "LeftUpLeg"})["LeftLeg"], "left_lower_leg")
        report, codes = self.inspect(Glb(HUMAN[:-1]).skin([[(0, 1.0)]]), humanoid=True)
        self.assertIn("RIG_HUMANOID", codes)
        self.assertEqual(report["humanoid_bones_missing"], ["right_foot"])

    def test_loops(self) -> None:
        def glb() -> Glb:
            made = Glb(["Root", "Hips"]).skin([[(1, 1.0)]])
            return made.clip("Walk", 1, "rotation", [turn(0), turn(30)]).clip("Jump", 1, "rotation", [turn(0), turn(30)])

        report, codes = self.inspect(glb())
        self.assertEqual(codes, ["ANIM_LOOP_GAP"])
        self.assertIn("Hips 30 degrees", report["issues"][0]["message"])
        self.assertEqual(self.inspect(glb(), looping_clips=[])[1], [])
        self.assertEqual(self.inspect(glb(), looping_clips=["Walk", "Jump"])[1], ["ANIM_LOOP_GAP"] * 2)
        report, codes = self.inspect(glb(), looping_clips=["Runn"])
        self.assertEqual((codes, report["passed"]), (["ANIM_MISSING"], False))
        # q and -q are the same turn; a root that advances is root motion.
        same = Glb(["Root", "Hips"]).skin([[(1, 1.0)]]).clip("Walk", 1, "rotation", [turn(20), tuple(-v for v in turn(20))])
        self.assertEqual(self.inspect(same)[1], [])
        ahead = Glb(["Root", "Hips"]).skin([[(1, 1.0)]]).clip("Walk", 0, "translation", [(0, 0, 0), (0, 0, 2)])
        self.assertEqual(self.inspect(ahead)[1], [])

    def test_parts_that_move_without_a_skeleton(self) -> None:
        glb = Glb(["SM_Door", "SM_Handle"]).clip("Open", 0, "rotation", [turn(0), turn(90)])
        report, codes = self.inspect(glb)
        self.assertEqual((report["has_skeleton"], report["moving_parts"], codes), (False, ["SM_Door"], []))

    def test_what_cannot_be_read_is_named(self) -> None:
        glb = Glb(["Root"]).skin([[(0, 1.0)]])
        glb.doc["bufferViews"][2]["extensions"] = {"EXT_meshopt_compression": {}}
        report, _ = self.inspect(glb)
        self.assertIn("weights of SK_Test (compressed buffer)", report["not_checked"])

    def test_the_tool(self) -> None:
        path = Glb(["Root"]).skin([[]]).write(self.dir)
        answer = MeshMindMCPServer().call_tool("rig_inspect", {"path": str(path)})
        self.assertIn("RIG_WEIGHT_MISSING", json.dumps(answer))


class TestAgreedBudget(unittest.TestCase):
    def gate(self, **options: object):  # noqa: ANN201
        parts = {"SK_Fox_Head": 20000, "SK_Fox_Coat": 15000, "SK_Fox_Head_LOD1": 9000}
        scene = {"objects": [{"name": n, "type": "MESH", "triangles": t, "materials": ["M_Fox"]} for n, t in parts.items()]}
        report = validate_scene_report(scene, **{"category": "character", **options})
        return report, {i.code: i for i in report.issues if i.layer == "budget"}

    def test_a_character_only_has_a_suggestion(self) -> None:
        report, issues = self.gate()
        self.assertEqual(issues["BUDGET_TRIS_EXCEEDED"].severity, "warning")
        self.assertEqual(report.metrics["budget_source"], "suggested by the profile")
        self.assertEqual(self.gate(category="hero_prop")[1]["BUDGET_TRIS_EXCEEDED"].severity, "error")

    def test_what_was_agreed_counts(self) -> None:
        self.assertNotIn("BUDGET_TRIS_EXCEEDED", self.gate(tris_max=40000)[1])
        report, issues = self.gate(tris_max=34000, part_limits={"SK_Fox_Head": 18000, "SK_Fox_Coat": 15000, "SK_Fox_Tail": 900})
        self.assertEqual(issues["BUDGET_TRIS_EXCEEDED"].severity, "error")
        self.assertEqual((issues["PART_TRIS_EXCEEDED"].object_name, issues["PART_MISSING"].object_name), ("SK_Fox_Head", "SK_Fox_Tail"))
        self.assertEqual(report.metrics["budget_source"], "agreed")


class TestManyPieces(unittest.TestCase):
    def test_fur_is_not_taken_apart(self) -> None:
        try:
            import trimesh
        except ImportError:
            self.skipTest("trimesh is not installed")
        from meshmind.geometry_qa import detect_floaters

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fur.glb"
            boxes = [trimesh.creation.box((0.1, 0.1, 0.1), trimesh.transformations.translation_matrix((i, 0, 0))) for i in range(210)]
            trimesh.util.concatenate(boxes).export(path)
            report = detect_floaters(path)
        self.assertEqual(report.component_count, 210)
        self.assertIn("210 loose pieces", report.error)

    def test_limits_only_of_what_was_asked(self) -> None:
        from meshmind.mcp_server import MeshMindMCPServer

        limits = {"SK_Fox": 9000, "SK_Coat": 5000}
        self.assertEqual(MeshMindMCPServer._limits_of({"object_names": ["SK_Fox_LOD0"], "part_limits": limits}), {"SK_Fox": 9000})
        self.assertEqual(MeshMindMCPServer._limits_of({"part_limits": limits}), limits)

if __name__ == "__main__":
    unittest.main()
