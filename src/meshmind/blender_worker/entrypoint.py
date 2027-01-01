"""Entrypoint invoked by Blender 5.2 LTS headless subprocess.

Usage:
  blender --background --factory-startup --python entrypoint.py \
    --python-exit-code 1 -- --request req.json --response resp.json
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

# Only this folder goes on the path. The one above may be the site-packages of the MCP server,
# with a numpy built for another Python than the one inside Blender.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from ops_character import OPERATIONS as CHARACTER_OPERATIONS  # noqa: E402
from ops_face import OPERATIONS as FACE_OPERATIONS  # noqa: E402
from ops_games_pc import OPERATIONS as ASSET_OPERATIONS  # noqa: E402
from ops_lods import OPERATIONS as LOD_OPERATIONS  # noqa: E402

OPERATIONS = {**ASSET_OPERATIONS, **CHARACTER_OPERATIONS, **FACE_OPERATIONS, **LOD_OPERATIONS}


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="MeshMind Blender Worker")
    parser.add_argument("--request", required=True, help="Path to JSON request file")
    parser.add_argument("--response", required=True, help="Path to JSON response file")
    return parser.parse_args(argv)


def main() -> int:
    args = _parse_args()
    req_path = Path(args.request)
    resp_path = Path(args.response)
    request = json.loads(req_path.read_text(encoding="utf-8"))
    command = str(request.get("command", ""))
    params = dict(request.get("params", {}))

    if command not in OPERATIONS:
        payload = {"ok": False, "command": command, "error": f"Unknown command: {command}"}
        resp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 1

    try:
        data = OPERATIONS[command](params)
        payload = {"ok": True, "command": command, "data": data}
        resp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0
    except Exception as exc:
        payload = {
            "ok": False,
            "command": command,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        resp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
