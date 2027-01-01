"""CLI entrypoint for MeshMind (`meshmind serve`, `meshmind profiles`, `meshmind check`, etc.)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from meshmind import __version__, gpu
from meshmind.artcraft import find_materialcraft
from meshmind.artcraft import install as install_materialcraft
from meshmind.blender_bridge import find_blender_executable
from meshmind.gltf_check import find_gltf_validator, inspect_glb
from meshmind.mcp_server import MeshMindMCPServer
from meshmind.neural import available_perceptual_backends, create_default_registry
from meshmind.neural.background import rembg_command
from meshmind.profiles import list_profiles, load_profile
from meshmind.sculta_bridge import find_sculta_command
from meshmind.security import DEFAULT_TOKEN_FILE, ExecutionPolicy, write_token_file


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meshmind",
        description="MeshMind — automated 3D asset generation and games_pc quality pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the MeshMind MCP server over stdio.")
    serve.add_argument(
        "--allow-exec-python",
        action="store_true",
        help="Opt-in: enable blender_exec_python tool (disabled by default).",
    )

    sub.add_parser("profiles", help="List available target profiles.")

    show_profile = sub.add_parser("profile", help="Print a profile JSON definition.")
    show_profile.add_argument("name", nargs="?", default="games_pc")

    sub.add_parser("doctor", help="Check local environment (Python, Blender worker).")

    inspect = sub.add_parser("inspect-glb", help="Inspect a GLB 2.0 file.")
    inspect.add_argument("path", type=Path)

    artcraft = sub.add_parser("artcraft", help="Textures with MaterialCraft, from ArtCraft (free).")
    artcraft.add_argument("action", choices=["install", "status"], help="install downloads it to ~/.meshmind/tools.")

    card = sub.add_parser("gpu", help="One AI model on the video card at a time.")
    card_actions = card.add_subparsers(dest="action", required=True)
    card_actions.add_parser("status", help="Which model has the card.")
    card_run = card_actions.add_parser("run", help="Wait for the card, and then run a model: gpu run --name Kimodo -- COMMAND")
    card_run.add_argument("--name", required=True)
    card_run.add_argument("--wait", type=float, default=float("inf"), metavar="SECONDS", help="Give up after this long (default: never).")
    card_run.add_argument("argv", nargs=argparse.REMAINDER)

    init_token = sub.add_parser(
        "init-token", help="Generate a 0600 local MCP authentication token file."
    )
    init_token.add_argument("--path", type=Path, default=DEFAULT_TOKEN_FILE)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        policy = ExecutionPolicy.from_env()
        policy.allow_exec_python = policy.allow_exec_python or bool(args.allow_exec_python)
        server = MeshMindMCPServer(policy=policy)
        server.serve_stdio()
        return 0

    if args.command == "profiles":
        print(json.dumps({"profiles": list_profiles()}, indent=2))
        return 0

    if args.command == "profile":
        print(json.dumps(load_profile(args.name).raw, indent=2))
        return 0

    if args.command == "artcraft":
        try:
            program = str(install_materialcraft()) if args.action == "install" else find_materialcraft()
        except (OSError, RuntimeError) as exc:
            print(f"Not installed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({"materialcraft_cli": program}, indent=2))
        return 0

    if args.command == "gpu":
        if args.action == "status":
            print(json.dumps(gpu.status(), indent=2))
            return 0
        command = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
        if not command:
            parser.error("gpu run needs a command after --")
        try:
            return gpu.run(args.name, command, args.wait)
        except gpu.GpuBusy as exc:
            print(exc, file=sys.stderr)
            return gpu.BUSY_EXIT_CODE
        except OSError as exc:
            print(f"Could not start {command[0]}: {exc}", file=sys.stderr)
            return 1

    if args.command == "doctor":
        blender_bin = find_blender_executable()
        validator = find_gltf_validator()
        registry = create_default_registry()
        neural_summary = [
            {
                "id": b["id"],
                "available": b["available"],
                "commercial_safe": b["license"]["commercial_safe"],
                "commercial_safe_as_configured": b["commercial_safe_as_configured"],
                "requires_opt_in": b["license"]["requires_opt_in"],
                "env_var": b["env_var"],
            }
            for b in registry.list_backends()
        ]
        status = {
            "meshmind_version": __version__,
            "python_version": sys.version.split()[0],
            "blender_available": blender_bin is not None,
            "blender_bin": blender_bin,
            "sculta_command": find_sculta_command(),
            "gltf_validator": validator[-1] if validator else None,
            "profiles": list_profiles(),
            "neural_backends": neural_summary,
            "gpu": gpu.status(),
            "perceptual_backends": available_perceptual_backends(),
            "optional_tools": {
                "rembg": rembg_command(),
                "materialcraft_cli": find_materialcraft(),
            },
        }
        print(json.dumps(status, indent=2))
        return 0

    if args.command == "inspect-glb":
        print(json.dumps(inspect_glb(args.path).to_dict(), indent=2))
        return 0

    if args.command == "init-token":
        path, _ = write_token_file(args.path)
        print(json.dumps({"token_file": str(path), "mode": "0600"}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
