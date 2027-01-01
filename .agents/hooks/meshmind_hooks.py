#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Hooks for Claude Code. The installer turns them on; nobody needs to call them by hand.

  meshmind_hooks.py guard    before a tool: arbitrary Python, unsafe Blender calls, asset files edited as text
  meshmind_hooks.py track    after a MeshMind tool: remembers what was exported and what passed the gate
  meshmind_hooks.py finish   end of the answer: an exported asset that never passed the gate comes back once

They are reminders, not a security barrier: if something fails in here, the work goes on.
Turn them off with the installer option --sem-hooks.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from pathlib import Path

PREFIX = "mcp__meshmind__"
KEEP_SESSIONS = 20
MODELS = re.compile(
    r"kimodo|unirig|skintokens|partcrafter|trellis|triposr|triposg|pixal3d|hunyuan|stable-fast-3d|sf3d|comfyui|rembg|inference\w*\.py", re.I
)
LIMITS = "limits"  # key of the state: the limits each file was checked with
BAD_RIG = "failed the skeleton check: "


def project(event: dict) -> Path:
    return Path(os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or ".")


def load(event: dict) -> tuple[Path, dict]:
    path = project(event) / ".meshmind-skills" / "hooks-state.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return path, data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return path, {}


def save(path: Path, data: dict) -> None:
    if path.parent.is_dir():
        kept = dict(list(data.items())[-KEEP_SESSIONS:])
        path.write_text(json.dumps(kept, indent=1), encoding="utf-8")


def full(event: dict, path: str) -> str:
    """The MCP server runs from the project folder, wherever the shell of the agent is now."""
    return str((project(event) / path).resolve())


def payload(response: object) -> dict:
    """The JSON a MeshMind tool returned, whether it arrives as text, blocks or an object."""
    if isinstance(response, str):
        try:
            return payload(json.loads(response))
        except ValueError:
            return {}
    if isinstance(response, list):
        return next((p for p in (payload(b.get("text")) for b in response if isinstance(b, dict)) if p), {})
    if isinstance(response, dict):
        return payload(response["content"]) if "content" in response else response
    return {}


def ask(decision: str, reason: str) -> dict:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": decision,
            "permissionDecisionReason": reason,
        }
    }


def calls(command: str) -> list[list[str]]:
    """Each program that a shell command runs, as a list of words."""
    # The body of a heredoc is text for a file, not a command.
    command = re.sub(r"<<-?\s*(['\"]?)(\w+)\1(.*?)\n.*?\n\s*\2(?=\n|$)", r"\3", command, flags=re.S)
    parts: list[list[str]] = [[]]
    try:
        lexer = shlex.shlex(command.replace("\\\n", " "), posix=os.name != "nt", punctuation_chars=";&|()\n")
        lexer.whitespace, lexer.commenters = " \t\r", ""
        for word in lexer:
            if set(word) <= set(";&|()\n"):
                parts.append([])
            else:
                parts[-1].append(word)
    except ValueError:  # unclosed quote: not worth guessing
        return []
    found = []
    for words in parts:
        # Step over VAR=value, wrappers such as xvfb-run, and their options.
        while words and re.match(r"\w+=|-|&$|\d+[smh]?$|(sudo|env|time|nohup|nice|timeout|xvfb-run)$", words[0]):
            words = words[1:]
        if words[:2] in (["conda", "run"], ["mamba", "run"], ["micromamba", "run"]):
            words = words[2:]
            while words and words[0].startswith("-"):
                words = words[2 if words[0] in ("-n", "-p", "--name", "--prefix") else 1:]
        if len(words) > 2 and program(words) in ("bash", "sh") and re.fullmatch(r"-\w*c", words[1]):
            found += calls(words[2].strip("\"'"))
            continue
        if words:
            found.append(words)
    return found


def program(words: list[str]) -> str:
    return re.split(r"[\\/]", words[0].strip("\"'"))[-1].lower().removesuffix(".exe")


def opens_a_model(words: list[str]) -> bool:
    """A model started by hand, without the turn on the video card that the MeshMind tools wait for."""
    name, rest = program(words), words[1:]
    if name == "ollama":
        return rest[:1] == ["run"]
    if name in ("bash", "sh"):
        return bool(rest) and bool(re.search(r"generate_(skeleton|skin)\.sh$", rest[0]))
    if not re.match(r"python|uv$|uvx$|kimodo|unirig|rembg", name) or {"meshmind", "pip", "pytest", "unittest", "--help", "-h"} & set(rest):
        return False
    script = next((w for w in rest if w.endswith(".py")), "")
    module = rest[rest.index("-m") + 1] if "-m" in rest[:-1] else ""
    return bool(MODELS.search(name) or MODELS.search(script) or MODELS.search(module))


def asked_limits(args: dict) -> dict:
    """The triangles agreed with the user, as passed to the gate: the total and one per part."""
    limits = {"total": args.get("tris_max"), **(args.get("part_limits") or {})}
    return {k: v for k, v in limits.items() if isinstance(v, (int, float))}


def checked_file(event: dict, args: dict) -> str:
    return full(event, str(args.get("glb_path") or args.get("blend_in") or ""))


def guard(event: dict) -> dict | None:
    tool, args = event.get("tool_name", ""), event.get("tool_input") or {}
    if tool == PREFIX + "asset_validate":
        session = load(event)[1].get(str(event.get("session_id", "")), {})
        before = session.get(LIMITS, {}).get(checked_file(event, args), {})
        raised = [f"{k} from {before[k]} to {v}" for k, v in asked_limits(args).items() if v > before.get(k, v)]
        if raised:
            return ask("ask", f"This raises the triangles agreed for the asset: {', '.join(raised)}. Did the user agree?")
        left_out = sorted(set(before) - set(asked_limits(args)))
        if left_out:
            return ask("deny", f"The triangles agreed for this asset are missing ({', '.join(f'{k}: {before[k]}' for k in left_out)}). Pass them again in tris_max and part_limits.")
    if tool == PREFIX + "blender_exec_python":
        return ask("ask", "This runs arbitrary Python inside Blender, outside the typed MeshMind tools.")
    if tool == PREFIX + "neural_generate_asset":
        backend = str(args.get("backend_id", "")).strip().lower()
        if args.get("accept_restricted_license") or backend in {"sf3d", "hunyuan3d"}:
            return ask(
                "ask",
                f"Backend '{backend or 'restricted'}' is not commercially cleared by default "
                "(revenue or territory limits) and marks the exported asset commercial_safe=false.",
            )
    if tool in ("Write", "Edit"):
        name = str(args.get("file_path", "")).lower()
        if name.endswith((".blend", ".glb", ".fbx")):
            return ask("deny", "This is a binary asset and breaks when edited as text. Change it with the MeshMind tools.")
        if name.endswith(".provenance.json"):
            return ask(
                "ask",
                "This record states the origin and license of the asset. Editing it by hand can make a false "
                "claim: export again with license_id instead.",
            )
    if tool in ("Bash", "PowerShell"):
        for call in calls(str(args.get("command", ""))):
            if opens_a_model(call):
                return ask(
                    "deny",
                    "This opens an AI model without looking whether another one has the video card. Two at once run out "
                    "of memory and can freeze the computer. Call gpu_status and put its run_prefix before this command: "
                    "it waits for the other to end. Run it in the background, since it can take long.",
                )
            if program(call) != "blender":
                continue
            if {"--enable-autoexec", "-y"} & set(call):
                return ask("ask", "This lets scripts stored inside the .blend run. Only do it for a file you trust.")
            if {"--python", "-P", "--python-expr"} & set(call):
                return ask(
                    "ask",
                    "This runs a Blender script outside MeshMind, so the Quality Gate and the provenance record "
                    "will not cover its result. Is there a MeshMind tool for this step?",
                )
    return None


def track(event: dict) -> dict | None:
    tool = event.get("tool_name", "").removeprefix(PREFIX)
    args, result = event.get("tool_input") or {}, payload(event.get("tool_response"))
    note = None
    if tool == "sculta_preview" and result.get("preview"):
        note = (
            f"Open {result['preview']} and look at it. Then show it to the user with the measures and "
            "the page of model_viewer, and wait for "
            "approval of the shape before UV and bake, unless they asked to go straight to the end."
        )
    elif tool == "rig_create" and result.get("armature"):
        note = "Skeleton made. Now run rig_pose_test and open the sheet: a joint in the wrong place only shows when it bends."
    elif tool == "garment_from_body" and result.get("piece"):
        note = "Garment made. Run rig_pose_test with body to see if the skin comes through it when it bends."
    elif tool == "clip_import" and result.get("clip"):
        note = "Clip passed to the character. Look at it with clip_preview, and check that mapped_bones is right."
    elif tool in ("rig_landmarks", "rig_pose_test", "clip_preview") and result.get("images"):
        note = f"Open {result.get('contact_sheet') or result['images'][0]} and look at it before going on."
    elif tool.startswith("neural_") and result.get("state") == "waiting":
        note = (
            "Another AI model has the video card. Do work that needs no model, and call again with the same arguments. "
            "Do not start this or any other model by another way."
        )
    elif tool == "neural_generate_asset" and result.get("ok"):
        note = (
            "Raw neural mesh generated. Never deliver it as-is: run mesh_repair, mesh_retopo, "
            "uv_unwrap_and_pack, bake_pbr_maps, asset_export and asset_validate."
        )
    elif tool == "render_preview_views" and result.get("images"):
        note = f"Open {result.get('contact_sheet') or result['images'][0]} and look at it before describing it."
    elif tool in ("asset_export", "asset_validate", "rig_inspect"):
        path, data = load(event)
        pending = data.setdefault(str(event.get("session_id", "")), {})
        if tool == "asset_export" and result.get("exported_path"):
            blend = full(event, args["blend_in"]) if args.get("blend_in") else None
            pending[full(event, result["exported_path"])] = {"blend": blend, "why": "was never validated"}
            note = "Exported. Now run asset_validate with this file (glb_path) and the category of the asset."
            name = re.split(r"[\\/]", str(result["exported_path"]))[-1].lower()
            if name.startswith("sk_") and name.endswith(".fbx"):
                note += (
                    " The skeleton of an FBX cannot be read: export the same scene as GLB to a work folder and run "
                    "rig_inspect on it."
                )
        elif tool == "rig_inspect" and "passed" in result:
            glb = full(event, str(args.get("path", "")))
            codes = sorted({i["code"] for i in result.get("issues", []) if i.get("severity") == "error"})
            if not result["passed"] and glb not in pending:
                pending[glb] = {"blend": None, "why": BAD_RIG + ", ".join(codes)}
            elif result["passed"] and pending.get(glb, {}).get("why", "").startswith(BAD_RIG):
                del pending[glb]
            if result.get("not_checked"):
                note = f"Not checked: {', '.join(result['not_checked'])}. Say so when you report the result."
        elif tool == "asset_validate" and "passed" in result:
            glb = full(event, args["glb_path"]) if args.get("glb_path") else None
            blend = full(event, args["blend_in"]) if args.get("blend_in") else None
            codes = sorted({i["code"] for i in result.get("issues", []) if i.get("severity") == "error"})
            limits = asked_limits(args)
            if limits:
                pending.setdefault(LIMITS, {}).setdefault(checked_file(event, args), {}).update(limits)
            for asset, info in list(pending.items()):
                if asset == LIMITS:
                    continue
                # The gate has no FBX reader: for FBX the scene it came from counts.
                if asset == glb or (asset.lower().endswith(".fbx") and info["blend"] == blend):
                    if result["passed"]:
                        del pending[asset]
                    else:
                        info["why"] = "failed the Quality Gate: " + ", ".join(codes)
            metrics, notes = result.get("metrics") or {}, []
            if metrics.get("checks_not_run"):
                notes.append(f"Not checked: {', '.join(metrics['checks_not_run'])}. Say so when you report the result.")
            if metrics.get("budget_source") == "suggested by the profile":
                notes.append(
                    f"The {metrics.get('budget_tris_max')} triangles are only a suggestion. If the user has not chosen "
                    f"a number yet, show the {metrics.get('total_tris')} measured, say what more or fewer would change, "
                    "and pass the answer in tris_max."
                )
            note = " ".join(notes) or None
        save(path, data)
    if note is None:
        return None
    return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": note}}


def finish(event: dict) -> dict | None:
    if event.get("stop_hook_active"):
        return None
    path, data = load(event)
    pending = data.get(str(event.get("session_id", "")), {})
    late = {a: i for a, i in pending.items() if a != LIMITS and not i.get("reminded") and Path(a).is_file()}
    if not late:
        return None
    for info in late.values():
        info["reminded"] = True
    save(path, data)
    lines = "\n".join(f"- {asset} {info['why']}" for asset, info in late.items())
    return {
        "decision": "block",
        "reason": f"Exported assets without an approved Quality Gate:\n{lines}\n"
        "Validate or fix them. If you cannot, tell the user plainly what is wrong and stop.",
    }


def main() -> int:
    try:
        event = json.loads(sys.stdin.buffer.read().decode("utf-8") or "{}")
        answer = {"guard": guard, "track": track, "finish": finish}[sys.argv[1]](event)
        if answer:
            print(json.dumps(answer))
    except Exception as exc:  # a reminder must never stop the work
        print(f"meshmind hook: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
