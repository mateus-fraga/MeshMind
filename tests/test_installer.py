"""The installer must never lose the user's work. Runs on Linux, macOS and Windows, stdlib only."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("install_skills", ROOT / "scripts" / "install_skills.py")
installer = importlib.util.module_from_spec(spec)
sys.modules["install_skills"] = installer
spec.loader.exec_module(installer)

SKILL = ".claude/skills/meshmind-unity"


class InstallerCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve() / "game"
        self.dir.mkdir()

    def run_it(self, *args: str, code: int = 0) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            got = installer.main([str(self.dir), *args])
        self.assertEqual(got, code, out.getvalue())
        return out.getvalue()

    def write(self, rel: str, text: str) -> Path:
        path = self.dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        return path

    def files(self) -> dict[str, bytes]:
        return {p.relative_to(self.dir).as_posix(): p.read_bytes() for p in self.dir.rglob("*") if p.is_file()}

    def previous(self) -> list[str]:
        folder = self.dir / ".meshmind-skills" / "previous"
        return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


class TestKeepsUserWork(InstallerCase):
    def test_remove_gives_the_project_back(self) -> None:
        self.write("CLAUDE.md", "# My game\r\n\r\nRules.\r\n")
        self.write(".claude/settings.json", '{\n  "hooks": {\n    "Stop": [\n      {\n        "hooks": []\n      }\n    ]\n  }\n}\n')
        self.write(".mcp.json", '{\n  "mcpServers": {\n    "other": {\n      "command": "x"\n    }\n  }\n}\n')
        self.write(".claude/skills/mine/SKILL.md", "mine")
        before = self.files()
        self.run_it("--para", "todos")
        self.assertIn(b"\r\n", (self.dir / "CLAUDE.md").read_bytes())
        self.assertNotIn(b"game\n", (self.dir / "CLAUDE.md").read_bytes())
        self.assertIn("other", json.loads((self.dir / ".mcp.json").read_text())["mcpServers"])
        self.run_it("--remover")
        self.assertEqual(self.files(), before)

    def test_same_name_skill_of_the_user_stays(self) -> None:
        mine = self.write(f"{SKILL}/SKILL.md", "MY SKILL")
        self.assertIn("MANTIDO", self.run_it("--para", "claude"))
        self.assertEqual(mine.read_text(), "MY SKILL")
        self.run_it("--remover")
        self.assertEqual(mine.read_text(), "MY SKILL")
        self.run_it("--para", "claude", "--forcar")
        self.assertNotEqual(mine.read_text(), "MY SKILL")
        self.assertEqual(len(self.previous()), 1)

    def test_edited_skill_is_kept_on_update_and_on_remove(self) -> None:
        self.run_it("--para", "claude")
        skill = self.dir / SKILL / "SKILL.md"
        skill.write_text("edited 1")
        self.run_it()
        self.assertNotEqual(skill.read_text(), "edited 1")
        skill.write_text("edited 2")
        self.run_it("--remover")
        self.assertFalse(skill.exists())
        saved = {p.read_text() for p in (self.dir / ".meshmind-skills/previous").rglob("SKILL.md")}
        self.assertEqual(saved, {"edited 1", "edited 2"})

    def test_python_cache_is_not_an_edit(self) -> None:
        self.run_it("--para", "claude")
        self.write(f"{SKILL}/scripts/__pycache__/x.pyc", "cache")
        self.run_it("--conferir")
        self.run_it()
        self.assertEqual(self.previous(), [])

    def test_user_mcp_server_with_our_name_stays(self) -> None:
        path = self.write(".mcp.json", '{"mcpServers": {"meshmind": {"command": "mine"}}}')
        self.run_it("--para", "claude")
        self.run_it("--remover")
        self.assertEqual(json.loads(path.read_text())["mcpServers"]["meshmind"], {"command": "mine"})

    def test_user_command_inside_our_hook_group_stays(self) -> None:
        self.run_it("--para", "claude")
        path = self.dir / ".claude/settings.json"
        data = json.loads(path.read_text())
        data["hooks"]["Stop"][0]["hooks"].append({"type": "command", "command": "my-lint.sh"})
        path.write_text(json.dumps(data))
        for option in ((), ("--remover",)):
            self.run_it(*option)
            self.assertIn("my-lint.sh", path.read_text())
        self.assertNotIn("meshmind", path.read_text())

    def test_env_added_to_the_server_stays_on_update(self) -> None:
        self.run_it("--para", "claude")
        path = self.dir / ".mcp.json"
        data = json.loads(path.read_text())
        data["mcpServers"]["meshmind"]["env"] = {"BLENDER_BIN": "/b"}
        path.write_text(json.dumps(data, indent="\t"))
        with mock.patch.object(installer, "mcp_entry", return_value={"command": "new", "args": []}):
            self.run_it()
        self.assertEqual(json.loads(path.read_text())["mcpServers"]["meshmind"], {"command": "new", "args": [], "env": {"BLENDER_BIN": "/b"}})
        self.assertIn("\n\t", path.read_text())

    def test_unexpected_shapes_stop_before_any_change(self) -> None:
        cases = {
            ".claude/settings.json": '{"hooks": {"Stop": null}}',
            ".mcp.json": '{"mcpServers": ["x"]}',
            "CLAUDE.md": f"{installer.END_MARK}\n{installer.BEGIN_MARK}\n",
            ".claude/rules": "a file",
        }
        for rel, text in cases.items():
            path = self.write(rel, text)
            before = self.files()
            self.run_it("--para", "claude", code=2)
            self.assertEqual(self.files(), before, rel)
            path.unlink()

    @unittest.skipIf(os.name == "nt", "links need a privilege on Windows")
    def test_claude_skills_linked_to_agents_skills(self) -> None:
        (self.dir / ".agents/skills").mkdir(parents=True)
        (self.dir / ".claude").mkdir()
        (self.dir / ".claude/skills").symlink_to("../.agents/skills")
        self.run_it("--para", "claude,opencode")
        self.run_it("--para", "opencode")
        self.assertTrue((self.dir / ".agents/skills/meshmind-unity/SKILL.md").is_file())
        self.run_it("--para", "claude")
        self.run_it("--remover")
        self.assertTrue((self.dir / ".claude/skills").is_symlink())
        self.assertFalse((self.dir / "CLAUDE.md").exists())

    @unittest.skipIf(os.name == "nt", "links need a privilege on Windows")
    def test_links_are_not_followed(self) -> None:
        outside = self.dir.parent / "shared"
        outside.mkdir()
        (outside / "SKILL.md").write_text("shared")
        (self.dir / ".claude/skills").mkdir(parents=True)
        (self.dir / SKILL).symlink_to(outside)
        self.run_it("--para", "claude")
        self.run_it("--remover")
        self.assertEqual((outside / "SKILL.md").read_text(), "shared")
        self.assertTrue((self.dir / SKILL).is_symlink())


class TestStateFile(InstallerCase):
    def test_changing_agent_leaves_no_orphan(self) -> None:
        self.run_it("--para", "claude")
        self.run_it("--para", "agy")
        self.assertFalse((self.dir / ".claude").exists())
        self.assertFalse((self.dir / "CLAUDE.md").exists())
        self.assertFalse((self.dir / ".mcp.json").exists())
        self.assertTrue((self.dir / ".agents/skills/meshmind-unity/SKILL.md").is_file())
        self.run_it("--remover")
        self.assertEqual(self.files(), {})

    def test_update_from_0_2_0_takes_out_the_old_rules(self) -> None:
        rule = self.write(".claude/rules/error-analysis.md", "old rule")
        edited = self.write(".claude/rules/games-pc-standards.md", "edited by the user")
        self.write(".meshmind-skills/install.json", json.dumps({
            "version": "0.2.0", "agents": ["claude"], "include_rules": True,
            "installed_paths": [".claude/rules/error-analysis.md", ".claude/rules/games-pc-standards.md"],
            "instruction_files": ["CLAUDE.md"],
            "hashes": {
                ".claude/rules/error-analysis.md": installer.dir_digest(rule),
                ".claude/rules/games-pc-standards.md": "0" * 64,
            },
        }))
        self.run_it()
        self.assertEqual(sorted(p.name for p in (self.dir / ".claude/rules").iterdir()), ["3d-assets.md", "characters.md"])
        self.assertFalse(edited.exists())
        self.assertEqual(len(self.previous()), 1)

    def test_update_takes_out_the_old_skill_names(self) -> None:
        old = self.write(".claude/skills/unity-asset-export/SKILL.md", "old skill").parent
        edited = self.write(".claude/skills/blender-pipeline-games-pc/SKILL.md", "edited by the user").parent
        own = self.write(".claude/skills/rigging-qa-blender/SKILL.md", "made by the user")
        self.write(".meshmind-skills/install.json", json.dumps({
            "version": "0.2.0", "agents": ["claude"], "include_rules": True,
            "installed_paths": [".claude/skills/unity-asset-export", ".claude/skills/blender-pipeline-games-pc"],
            "instruction_files": ["CLAUDE.md"],
            "hashes": {
                ".claude/skills/unity-asset-export": installer.dir_digest(old),
                ".claude/skills/blender-pipeline-games-pc": "0" * 64,
            },
        }))
        self.run_it()
        names = {p.name for p in (self.dir / ".claude/skills").iterdir()}
        self.assertEqual(names, {p.name for p in installer.list_source_skills()} | {"rigging-qa-blender"})
        self.assertFalse(edited.exists())
        self.assertEqual(own.read_text(), "made by the user")
        self.assertEqual(len(self.previous()), 1)

    def test_update_of_a_windows_0_2_0(self) -> None:
        self.run_it("--para", "claude", "--sem-hooks", "--sem-mcp", "--sem-agentes")
        state = self.dir / ".meshmind-skills/install.json"
        data = json.loads(state.read_text())
        data["hashes"] = {k.replace("/", "\\"): v for k, v in data["hashes"].items()}
        data["installed_paths"] = list(data["hashes"])
        state.write_text(json.dumps(data))
        self.assertNotIn("MANTIDO", self.run_it())
        self.assertTrue((self.dir / SKILL / "SKILL.md").is_file())

    def test_state_file_cannot_point_outside(self) -> None:
        victim = self.dir.parent / "victim"
        victim.mkdir()
        self.write("src/code.py", "code")
        paths = ["../victim", str(victim), "src", ".claude/skills/../../src", ".claude/skills"]
        self.write(".claude/skills/mine/SKILL.md", "mine")
        self.write(".meshmind-skills/install.json", json.dumps({
            "version": "0.2.0", "agents": ["claude"], "installed_paths": paths,
            "hashes": dict.fromkeys(paths, "0"), "instruction_files": ["../victim.md"],
        }))
        self.run_it("--remover")
        self.assertTrue(victim.is_dir())
        self.assertTrue((self.dir / "src/code.py").is_file())
        self.assertTrue((self.dir / ".claude/skills/mine/SKILL.md").is_file())

    def test_broken_state_warns_and_goes_on(self) -> None:
        self.run_it("--para", "claude")
        self.write(".meshmind-skills/install.json", "{ broken")
        self.assertIn("AVISO", self.run_it("--para", "claude"))
        self.run_it("--conferir")

    def test_unreadable_user_file_stops_before_any_change(self) -> None:
        (self.dir / "CLAUDE.md").write_bytes("ação".encode("latin-1"))
        before = self.files()
        self.assertIn("UTF-8", self.run_it("--para", "claude", code=2))
        self.assertEqual(self.files(), before)
        (self.dir / "CLAUDE.md").unlink()
        self.write(".claude/settings.json", "{ // comment\n}")
        before = self.files()
        self.run_it("--para", "claude", code=2)
        self.assertEqual(self.files(), before)

    def test_check_finds_changes(self) -> None:
        self.run_it("--conferir", code=1)
        self.run_it("--para", "todos")
        self.run_it("--conferir")
        skill = self.dir / SKILL / "SKILL.md"
        good = skill.read_bytes()
        skill.write_text("x")
        self.assertIn("foi alterado", self.run_it("--conferir", code=1))
        skill.write_bytes(good)
        (self.dir / ".mcp.json").unlink()
        self.assertIn("servidor MCP sumiu", self.run_it("--conferir", code=1))


class TestChoices(InstallerCase):
    def test_simulation_changes_nothing(self) -> None:
        self.write("CLAUDE.md", "x\n")
        before = self.files()
        self.run_it("--para", "todos", "--simular")
        self.assertEqual(self.files(), before)

    def test_choices_are_remembered(self) -> None:
        self.run_it("--para", "claude", "--sem-hooks", "--sem-mcp", "--sem-agentes")
        self.run_it()
        for rel in (".mcp.json", ".claude/settings.json", ".claude/agents", ".claude/hooks"):
            self.assertFalse((self.dir / rel).exists(), rel)
        self.run_it("--com-hooks")
        self.assertIn("meshmind_hooks.py", (self.dir / ".claude/settings.json").read_text())

    def test_installing_twice_does_not_duplicate(self) -> None:
        self.run_it("--para", "todos")
        first = {k: v for k, v in self.files().items() if not k.endswith("install.json")}
        self.run_it("--para", "todos")
        self.assertEqual({k: v for k, v in self.files().items() if not k.endswith("install.json")}, first)

    def test_each_agent_gets_its_format(self) -> None:
        self.run_it("--para", "todos")
        read = lambda rel: (self.dir / rel).read_text(encoding="utf-8")  # noqa: E731
        self.assertTrue(read(".claude/rules/3d-assets.md").startswith('---\npaths:\n  - "**/*.sculta"'))
        self.assertIn("trigger: glob", read(".agents/rules/3d-assets.md"))
        self.assertIn("tools: Read", read(".claude/agents/asset-reviewer.md"))
        self.assertIn("edit: deny", read(".opencode/agents/asset-reviewer.md"))
        self.assertNotIn("edit: deny", read(".opencode/agents/asset-shaper.md"))
        self.assertIn("mode: subagent", read(".opencode/agents/asset-finisher.md"))
        self.assertIn("subagent: true", read(".agents/agents/asset-finisher.md"))
        self.assertEqual(json.loads(read("opencode.json"))["mcp"]["meshmind"]["type"], "local")
        self.assertEqual(json.loads(read(".agents/plugins/meshmind/plugin.json"))["name"], "meshmind")
        self.assertIn("meshmind", json.loads(read(".agents/plugins/meshmind/mcp_config.json"))["mcpServers"])

    def test_nothing_global_is_installed(self) -> None:
        with (
            mock.patch.object(installer, "is_clone", return_value=False),
            mock.patch.object(installer.subprocess, "run", side_effect=AssertionError("ran a command")),
        ):
            self.assertIn("não têm efeito", self.run_it("--para", "claude", "--with-gltf-validator"))
        command = json.loads((self.dir / ".mcp.json").read_text())["mcpServers"]["meshmind"]
        self.assertIn(f"@v{installer.VERSION}", " ".join(command["args"]))

    def test_home_and_missing_folder_are_refused(self) -> None:
        with mock.patch.object(installer.pathlib.Path, "home", return_value=self.dir):
            self.run_it("--para", "claude", code=2)
        self.dir.rmdir()
        self.run_it("--para", "claude", code=2)


if __name__ == "__main__":
    unittest.main()
