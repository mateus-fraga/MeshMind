"""Tiling textures made with MaterialCraft, the material program of ArtCraft (MIT or Apache-2.0).

The program is not part of MeshMind: `meshmind artcraft install` downloads it, after the user agrees.
A texture takes minutes, more than an MCP client waits for one answer, so it is made by a separate
process (`python -m meshmind.artcraft <folder>`), and asking again for the same texture follows it.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from meshmind.artcraft import fabrics
from meshmind.artcraft.materials import RECIPES, TILE_SIZE_M, USUAL

RECIPES.update(fabrics.RECIPES)
TILE_SIZE_M.update(fabrics.TILE_SIZE_M)
USUAL.update(fabrics.USUAL)

VERSION = "0.5.0"
URL = f"https://github.com/storytold/materialcraft/releases/download/v{VERSION}/"
# (system, processor) -> file of the release that has the command line, and its SHA-256.
PACKAGES = {
    ("linux", "x86_64"): ("materialcraft-0.5.0-linux-x86_64.tar.gz", "f7a3edc749fb650e0504d7256019d9f54fb9f626b420f29c94b8f8225ff03f39"),
    ("linux", "arm64"): ("materialcraft-0.5.0-linux-aarch64.tar.gz", "a6daeec6a49d4b31d91c974101f95a0f7531962b55bf3b9b89a0db6100a60faf"),
    ("darwin", "x86_64"): ("materialcraft-cli-0.5.0-macos-universal.zip", "8eb943f46ea2b32de7a54a8579f54fce3b4257cb09fc3c99fb34d786a9b75d0c"),
    ("darwin", "arm64"): ("materialcraft-cli-0.5.0-macos-universal.zip", "8eb943f46ea2b32de7a54a8579f54fce3b4257cb09fc3c99fb34d786a9b75d0c"),
    ("windows", "x86_64"): ("materialcraft-0.5.0-windows-x64-portable.zip", "57731c74da871ee9909d0fb6f05f9333884ce11ef4c42d69cf750d0f4439f167"),
    ("windows", "arm64"): ("materialcraft-0.5.0-windows-arm64-portable.zip", "f3dad5f39c19f0823f6188844a209e04212214a9b11962d5a3f13f98b3b735b2"),
}
PROGRAM = "materialcraft-cli.exe" if os.name == "nt" else "materialcraft-cli"
STATUS_FILE = "texture.json"
# Names that a graph gives to its outputs -> names of material_from_textures.
OUTPUTS = {
    "basecolor": "base_color", "base_color": "base_color", "albedo": "base_color", "diffuse": "base_color",
    "normal": "normal", "roughness": "roughness", "metallic": "metallic", "metalness": "metallic",
}


def tools_folder() -> Path:
    chosen = os.environ.get("MESHMIND_TOOLS_DIR", "").strip()
    return Path(chosen).expanduser() if chosen else Path.home() / ".meshmind" / "tools"


def find_materialcraft() -> str | None:
    chosen = os.environ.get("MESHMIND_MATERIALCRAFT_BIN", "").strip()
    if chosen and Path(chosen).is_file():
        return chosen
    installed = tools_folder() / f"materialcraft-{VERSION}"
    found = next((p for p in installed.rglob(PROGRAM) if p.is_file()), None) if installed.is_dir() else None
    return str(found) if found else shutil.which("materialcraft-cli")


def install() -> Path:
    """Download the program to the folder of the user, checking the file against a known hash."""
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    package = PACKAGES.get((platform.system().lower(), machine))
    if package is None:
        raise RuntimeError(f"No MaterialCraft package for this system: see {URL.replace('download', 'tag').rstrip('/')}")
    name, expected = package
    tools = tools_folder()
    tools.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tools) as work:
        archive = Path(work) / name
        with urllib.request.urlopen(URL + name, timeout=120) as answer, archive.open("wb") as out:
            shutil.copyfileobj(answer, out)
        with archive.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise RuntimeError(f"{name} is not the expected file (SHA-256 does not match). Nothing was installed.")
        unpacked = Path(work) / "unpacked"
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as zipped:
                zipped.extractall(unpacked)
        else:
            shutil.unpack_archive(archive, unpacked, filter="data")
        program = next((p for p in unpacked.rglob(PROGRAM) if p.is_file()), None)
        if program is None:
            raise RuntimeError(f"{PROGRAM} is not in {name}.")
        program.chmod(0o755)  # a zip does not keep it
        subprocess.run([str(program), "--version"], stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True)
        target = tools / f"materialcraft-{VERSION}"
        shutil.rmtree(target, ignore_errors=True)
        shutil.move(unpacked, target)
        return target / program.relative_to(unpacked)


def _color(value: str | None) -> list[int] | None:
    if not value:
        return None
    text = value.strip().lstrip("#")
    if len(text) != 6 or any(c not in "0123456789abcdefABCDEF" for c in text):
        raise ValueError(f"color has to be like #8a5a33, not '{value}'.")
    return [int(text[i:i + 2], 16) for i in (0, 2, 4)]


def create_texture(args: dict[str, Any]) -> dict[str, Any]:
    """Start the texture, or say how the one already started is going."""
    folder = Path(args["output_dir"]).expanduser().resolve()
    material, graph = args.get("material"), args.get("graph_path")
    if bool(material) == bool(graph):
        raise ValueError(f"Pass material ({', '.join(RECIPES)}) or graph_path, one of them.")
    if material and material not in RECIPES:
        raise ValueError(f"Unknown material '{material}'. Available: {', '.join(RECIPES)}.")
    if graph and not Path(graph).is_file():
        raise FileNotFoundError(f"Graph not found: {graph}")
    size = int(args.get("size", 1024))
    if size not in (256, 512, 1024, 2048):
        raise ValueError("size has to be 256, 512, 1024 or 2048.")
    order = {
        "material": material, "color": _color(args.get("color")), "wear": min(1.0, max(0.0, float(args.get("wear", 0.5)))),
        "seed": int(args.get("seed", 0)) % 20, "size": size,
        "graph_path": str(Path(graph).resolve()) if graph else None,
        "graph_sha256": hashlib.sha256(Path(graph).read_bytes()).hexdigest() if graph else None,
        "graph_inputs": args.get("graph_inputs") or {}, "tile_size_m": args.get("tile_size_m"),
    }
    status = read_status(folder)
    if status and status["order"] != order:
        if status["state"] == "running":
            raise RuntimeError(f"Another texture is being made in {folder}: wait for it, or use another folder.")
        status = None
    if status is None or status["state"] == "failed":
        program = find_materialcraft()
        if program is None:
            raise RuntimeError(
                "MaterialCraft, from ArtCraft, is not installed. It is free (MIT or Apache-2.0), a download of about 90 MB. "
                f'Ask the user, and then run: "{sys.executable}" -m meshmind artcraft install'
            )
        folder.mkdir(parents=True, exist_ok=True)
        write_status(folder, {"state": "running", "order": order, "program": program, "started": time.time()})
        with (folder / "texture.log").open("wb") as log:
            _started[folder] = subprocess.Popen(
                [sys.executable, "-m", "meshmind.artcraft", str(folder)],
                env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH")]))},
                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                # It goes on when the conversation, and the server with it, ends.
                **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}),
            )
    until = time.monotonic() + min(600.0, max(0.0, float(args.get("wait_seconds", 45))))
    while (status := read_status(folder)) and status["state"] == "running" and time.monotonic() < until:
        time.sleep(0.5)
    if folder in _started and (status is None or status["state"] != "running"):
        # The answer is written a moment before the process ends.
        _started.pop(folder).wait()
    if status is None:
        raise RuntimeError(f"{folder / STATUS_FILE} was removed while the texture was being made.")
    seconds = round(status.get("finished", time.time()) - status["started"])
    if status["state"] == "running":
        return {
            "state": "running", "seconds": seconds, "output_dir": str(folder),
            "next": "Call texture_create again with the same arguments to follow it. At 1024 it takes some minutes.",
        }
    if status["state"] == "failed":
        raise RuntimeError(f"MaterialCraft failed: {status['error']}")
    return {
        "state": "done", "seconds": seconds, "output_dir": str(folder), "preview": status["preview"],
        "graph": status["graph"], "material_from_textures": status["material_from_textures"],
        "warnings": status["warnings"],
        **({"emissive": status["emissive"]} if status.get("emissive") else {}),
    }


_started: dict[Path, subprocess.Popen] = {}


def _alive(folder: Path) -> bool:
    if folder in _started:
        return _started[folder].poll() is None
    # Started by an earlier server.
    try:
        pid = int((folder / "texture.pid").read_text())
    except (OSError, ValueError):
        return False
    if os.name == "nt":
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
        return str(pid) in listed.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def read_status(folder: Path) -> dict[str, Any] | None:
    try:
        status = json.loads((folder / STATUS_FILE).read_text(encoding="utf-8"))
        if status["state"] == "running" and not _alive(folder):
            # Read again: it may have finished between the two.
            status = json.loads((folder / STATUS_FILE).read_text(encoding="utf-8"))
            if status["state"] == "running":
                log = (folder / "texture.log").read_text(encoding="utf-8", errors="replace").strip()
                status.update(state="failed", error=log[-600:] or "the process was stopped", finished=time.time())
        if status["state"] == "done" and not all(Path(p).is_file() for p in status["material_from_textures"]["textures"].values()):
            return None  # someone deleted the maps
        return status
    except (OSError, ValueError, KeyError):
        return None


def write_status(folder: Path, status: dict[str, Any]) -> None:
    part = folder / (STATUS_FILE + ".part")
    part.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    os.replace(part, folder / STATUS_FILE)


def _run(program: str, *args: str | Path) -> str:
    done = subprocess.run(
        [program, *map(str, args)], stdin=subprocess.DEVNULL, capture_output=True, text=True,
        encoding="utf-8", errors="replace", check=False,
    )
    if done.returncode != 0 or (args[0] == "batch" and '"failed": null' not in done.stdout):
        raise RuntimeError(f"{args[0]}: {(done.stderr or done.stdout).strip()[-600:]}")
    return done.stdout


def make(folder: Path) -> None:
    """The work of the separate process."""
    (folder / "texture.pid").write_text(str(os.getpid()))
    from meshmind.artcraft.materials import build_steps

    status = json.loads((folder / STATUS_FILE).read_text(encoding="utf-8"))
    order, program = status["order"], status["program"]
    try:
        with tempfile.TemporaryDirectory() as work_name:
            work = Path(work_name)
            settings: list[str] = []
            if order["graph_path"]:
                graph = Path(order["graph_path"])
                for key, value in order["graph_inputs"].items():
                    settings += ["--set", f"{key}={json.dumps(value)}"]
            else:
                graph = folder / f"{order['material']}.sbs"
                _run(program, "new", "pbr", work / "base.sbs", "--size", "1024", "--name", order["material"])
                steps = build_steps(order["material"], order["color"], order["wear"], order["seed"])
                script = work / "batch.json"
                script.write_text(json.dumps({"open": str(work / "base.sbs"), "steps": steps, "save": str(graph)}))
                _run(program, "batch", script)
                if (folder / "resources").is_dir() and not any((folder / "resources").iterdir()):
                    (folder / "resources").rmdir()
            _run(program, "export", graph, work / "maps", "--size", str(order["size"]), "--depth", "8",
                 "--pattern", "$(identifier)", *settings)
            textures = {}
            for path in sorted((work / "maps").glob("*.png")):
                key = OUTPUTS.get(path.stem.lower())
                if key and key not in textures:
                    # Two materials of one asset need different names in its record.
                    textures[key] = str(folder / f"{folder.name}_{key}.png")
                    shutil.move(path, textures[key])
            glow = work / "maps" / "emissive.png"
            if order["material"] in fabrics.RECIPES and glow.is_file():
                shutil.move(glow, folder / f"{folder.name}_emissive.png")
            if "base_color" not in textures:
                raise RuntimeError("the graph has no output named basecolor")
            _run(program, "render", graph, folder / "preview.png", "--scene", "sphere", "--size", "512x512", *settings)
        warnings = []
        if order["graph_path"]:
            warnings.append("Check with the user who made the graph before saying own-work, and which normal it writes.")
        if (folder / f"{folder.name}_emissive.png").is_file():
            status["emissive"] = str(folder / f"{folder.name}_emissive.png")
            warnings.append("It glows: the bake does not carry emissive. Connect that map in the engine, with the UV of the tile.")
        status.update(
            state="done", finished=time.time(), graph=str(graph), preview=str(folder / "preview.png"), warnings=warnings,
            material_from_textures={
                "textures": textures,
                "tile_size_m": order["tile_size_m"] or TILE_SIZE_M.get(order["material"], 1.0),
                "normal_convention": "opengl",
                # The length of the cloth runs up the image.
                **({"texture_direction": fabrics.TEXTURE_DIRECTION} if order["material"] in fabrics.RECIPES else {}),
                **({} if order["graph_path"] else {"license_id": "own-work"}),
            },
        )
    except (OSError, RuntimeError, ValueError) as exc:
        status.update(state="failed", error=str(exc), finished=time.time())
    write_status(folder, status)
    (folder / "texture.log").unlink(missing_ok=True)
    (folder / "texture.pid").unlink(missing_ok=True)
