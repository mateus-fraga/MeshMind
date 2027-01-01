from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / ".agents" / "hooks" / "meshmind_hooks.py"
MCP = "mcp__meshmind__"


class TestHooks(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        (self.dir / ".meshmind-skills").mkdir()

    def hook(self, event: str, **data: object) -> dict:
        data = {"session_id": "s1", "cwd": str(self.dir), **data}
        done = subprocess.run(
            [sys.executable, str(SCRIPT), event], input=json.dumps(data), capture_output=True, text=True,
            env={**os.environ, "CLAUDE_PROJECT_DIR": str(self.dir)}, check=True,
        )
        self.assertEqual(done.stderr, "")
        return json.loads(done.stdout or "{}")

    def decision(self, tool: str, **args: object) -> str | None:
        answer = self.hook("guard", tool_name=tool, tool_input=args)
        return answer.get("hookSpecificOutput", {}).get("permissionDecision")

    def track(self, tool: str, args: dict, result: dict) -> dict:
        content = [{"type": "text", "text": json.dumps(result)}]
        return self.hook("track", tool_name=MCP + tool, tool_input=args, tool_response=content)

    def test_guard(self) -> None:
        self.assertEqual(self.decision(MCP + "blender_exec_python", code="1"), "ask")
        self.assertEqual(self.decision(MCP + "neural_generate_asset", backend_id="hunyuan3d", output_path="x.glb"), "ask")
        self.assertEqual(self.decision(MCP + "neural_generate_asset", backend_id="pixal3d", accept_restricted_license=True, output_path="x.glb"), "ask")
        self.assertIsNone(self.decision(MCP + "neural_generate_asset", backend_id="pixal3d", output_path="x.glb"))
        self.assertEqual(self.decision("Write", file_path="a/SM_X.glb"), "deny")
        self.assertEqual(self.decision("Edit", file_path="SM_X.glb.provenance.json"), "ask")
        self.assertEqual(self.decision("Bash", command="cd x && blender -b f.blend --python fix.py"), "ask")
        self.assertEqual(self.decision("Bash", command='"/opt/b 5/blender" --enable-autoexec f.blend'), "ask")
        self.assertEqual(self.decision("Bash", command="timeout 9 blender -b -P x.py"), "ask")
        self.assertEqual(self.decision("Bash", command="A=1 xvfb-run -a blender -b -P x.py"), "ask")
        harmless = (
            "blender --version", "grep blender --python notes.md", "ls", "echo 'unclosed",
            'git commit -m "fix; blender --python x"', "grep -rE 'a|blender --python x' docs",
            "cat > README.md <<'EOF'\nblender --python x.py\nEOF\nls",
        )
        for command in harmless:
            self.assertIsNone(self.decision("Bash", command=command), command)
        self.assertIsNone(self.decision("Write", file_path="table.sculta"))
        self.assertIsNone(self.decision(MCP + "scene_inspect"))

    def test_a_model_outside_the_line_asks(self) -> None:
        for command in ("python scripts/inference_partcrafter.py --image x", "cd U && uv run python -m kimodo.scripts.generate 'walk'",
                        ".venv/bin/python /opt/TRELLIS.2/app.py", "ollama run llama3", "kimodo_gen 'a man walks'", "rembg i a.png b.png",
                        "bash launch/inference/generate_skeleton.sh --input a.glb", "conda run -n k kimodo_gen x",
                        "timeout 60 python kimodo.py", "bash -c 'python run_kimodo.py'"):
            self.assertEqual(self.decision("Bash", command=command), "deny", command)
        for command in ("python -m meshmind gpu run --name Kimodo -- kimodo_gen x", "pip install unirig", "ollama list",
                        "python -m pip install kimodo", "git clone https://github.com/VAST-AI-Research/UniRig",
                        "python report.py --title kimodo", "python inference.py --help",
                        "python -m pytest tests/test_trellis.py", "bash install.sh", "timeout 5 ls"):
            self.assertIsNone(self.decision("Bash", command=command), command)

    def test_waiting_for_the_card_is_not_a_result(self) -> None:
        note = self.track("neural_generate_asset", {}, {"ok": False, "state": "waiting"})["hookSpecificOutput"]["additionalContext"]
        self.assertIn("same arguments", note)

    def test_exported_asset_without_gate_comes_back_once(self) -> None:
        (self.dir / "a.glb").write_bytes(b"x")
        self.track("asset_export", {"output_path": "a.glb", "blend_in": "a.blend"}, {"exported_path": "a.glb"})
        self.assertEqual(self.hook("finish", session_id="other"), {})
        first = self.hook("finish")
        self.assertEqual(first["decision"], "block")
        self.assertIn("never validated", first["reason"])
        self.assertEqual(self.hook("finish"), {})  # never a loop

    def test_gate_result_is_followed(self) -> None:
        (self.dir / "a.glb").write_bytes(b"x")
        export = lambda: self.track("asset_export", {}, {"exported_path": "a.glb"})  # noqa: E731
        gate = lambda ok, codes: self.track(  # noqa: E731
            "asset_validate", {"glb_path": "a.glb"},
            {"passed": ok, "issues": [{"code": c, "severity": "error"} for c in codes], "metrics": {"checks_not_run": ["uv_overlap"]}},
        )
        export()
        note = gate(True, [])["hookSpecificOutput"]["additionalContext"]
        self.assertIn("uv_overlap", note)
        self.assertEqual(self.hook("finish"), {})
        export()
        gate(False, ["GEO_NGONS"])
        self.assertIn("GEO_NGONS", self.hook("finish")["reason"])

    def test_raising_the_agreed_triangles_asks(self) -> None:
        gate = lambda **a: self.track("asset_validate", {"glb_path": "a.glb", **a}, {"passed": False, "issues": []})  # noqa: E731
        again = lambda **a: self.decision(MCP + "asset_validate", glb_path="a.glb", **a)  # noqa: E731
        self.assertIsNone(again(tris_max=9000))
        gate(tris_max=9000, part_limits={"SK_Head": 3000})
        self.assertIsNone(again(tris_max=9000, part_limits={"SK_Head": 2000, "SK_Tail": 500}))
        self.assertEqual(again(tris_max=12000), "ask")
        self.assertEqual(again(part_limits={"SK_Head": 3500}), "ask")
        self.assertEqual(again(), "deny")  # leaving the limit out is another way to raise it
        self.assertIsNone(self.decision(MCP + "asset_validate", glb_path="other.glb", tris_max=12000))
        self.assertEqual(self.hook("finish"), {})

    def test_suggested_budget_becomes_a_question(self) -> None:
        metrics = {"budget_source": "suggested by the profile", "budget_tris_max": 30000, "total_tris": 41000}
        answer = self.track("asset_validate", {"glb_path": "a.glb"}, {"passed": True, "issues": [], "metrics": metrics})
        self.assertIn("41000", answer["hookSpecificOutput"]["additionalContext"])

    def test_bad_skeleton_comes_back(self) -> None:
        (self.dir / "a.glb").write_bytes(b"x")
        bad = {"passed": False, "issues": [{"code": "RIG_WEIGHT_MISSING", "severity": "error"}], "not_checked": ["poses"]}
        self.assertIn("poses", self.track("rig_inspect", {"path": "a.glb"}, bad)["hookSpecificOutput"]["additionalContext"])
        self.track("rig_inspect", {"path": "a.glb"}, {"passed": True})
        self.assertEqual(self.hook("finish"), {})
        self.track("rig_inspect", {"path": "a.glb"}, bad)
        self.assertIn("RIG_WEIGHT_MISSING", self.hook("finish")["reason"])
        # A good skeleton does not stand in for the gate.
        self.track("asset_export", {}, {"exported_path": "a.glb"})
        self.track("rig_inspect", {"path": "a.glb"}, {"passed": True})
        self.assertIn("never validated", self.hook("finish")["reason"])

    def test_fbx_of_a_character_needs_a_glb_to_check(self) -> None:
        note = lambda f: self.track("asset_export", {}, {"exported_path": f})["hookSpecificOutput"]["additionalContext"]  # noqa: E731
        self.assertIn("rig_inspect", note("d/SK_Fox.fbx"))
        self.assertNotIn("rig_inspect", note("d/SM_Door.fbx"))

    def test_paths_follow_the_server_not_the_shell(self) -> None:
        (self.dir / "sub").mkdir()
        (self.dir / "a.glb").write_bytes(b"x")
        self.track("asset_export", {}, {"exported_path": "a.glb"})
        self.hook(
            "track", cwd=str(self.dir / "sub"), tool_name=MCP + "asset_validate", tool_input={"glb_path": "a.glb"},
            tool_response=json.dumps({"passed": True, "issues": []}),
        )
        self.assertEqual(self.hook("finish"), {})

    def test_fbx_is_covered_by_the_gate_on_its_blend(self) -> None:
        (self.dir / "a.fbx").write_bytes(b"x")
        self.track("asset_export", {"blend_in": "a.blend"}, {"exported_path": "a.fbx"})
        self.track("asset_validate", {"blend_in": "a.blend"}, {"passed": True, "issues": []})
        self.assertEqual(self.hook("finish"), {})

    def test_preview_asks_to_show_the_user(self) -> None:
        note = self.track("sculta_preview", {}, {"preview": "r1.png"})
        self.assertIn("wait for approval", note["hookSpecificOutput"]["additionalContext"])

    def test_error_text_and_garbage_do_not_break(self) -> None:
        self.assertEqual(self.hook("track", tool_name=MCP + "asset_export", tool_response="RuntimeError: x"), {})
        (self.dir / ".meshmind-skills/hooks-state.json").write_text("[broken")
        self.assertEqual(self.hook("finish"), {})


if __name__ == "__main__":
    unittest.main()
