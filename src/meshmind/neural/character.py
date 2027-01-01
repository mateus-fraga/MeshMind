"""Models that make a skeleton (UniRig) or a movement (Kimodo), run as separate programs.

Both allow commercial use. MeshMind brings neither: the user installs them, and says where they are.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from meshmind import gpu
from meshmind.neural.subprocess_adapter import _read_timeout, _stop, parse_command_template

UNIRIG_STEPS = (
    ("generate_skeleton.sh", ("--input", "{input}", "--output", "{folder}/skeleton.fbx", "--seed", "{seed}")),
    ("generate_skin.sh", ("--input", "{folder}/skeleton.fbx", "--output", "{folder}/skin.fbx", "--seed", "{seed}")),
    ("merge.sh", ("--source", "{folder}/skin.fbx", "--target", "{input}", "--output", "{output}")),
)
# Llama 3 8B, two bytes for each number.
TEXT_RAM_GB = 16
CATALOG = {
    "unirig": {
        "for": "skeleton and weights of people, animals and objects",
        "license": "MIT",
        "commercial_use": True,
        "note": "Runs as a separate program: part of its code is GPL-3.0, which does not reach the result. Trained with "
        "Articulation-XL (CC BY 4.0), whose models have licenses of their own.",
        "vram_gb": 8,
        "homepage": "https://github.com/VAST-AI-Research/UniRig",
        "setup": "MESHMIND_UNIRIG_CWD (its folder) and MESHMIND_UNIRIG_PYTHON (the python of its environment)",
    },
    "kimodo": {
        "for": "movement of a human skeleton from words",
        "license": "NVIDIA Open Model License",
        "commercial_use": True,
        "note": "Only the SOMA models: the SMPL-X one is not for commercial use. The words are read by Meta Llama 3, whose "
        "license asks for a separate agreement above 700 million users a month.",
        "vram_gb": 3,
        "ram_gb": TEXT_RAM_GB,
        "homepage": "https://github.com/nv-tlabs/kimodo",
        "setup": "MESHMIND_KIMODO_CMD (its kimodo_gen command)",
    },
}


def _folder(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser() if value else None


def _unirig_problem() -> str | None:
    folder = _folder("MESHMIND_UNIRIG_CWD")
    if folder is None:
        return "UniRig is not configured: set MESHMIND_UNIRIG_CWD to its folder and MESHMIND_UNIRIG_PYTHON to its python."
    if not (folder / "launch" / "inference" / "generate_skeleton.sh").is_file():
        return f"MESHMIND_UNIRIG_CWD is not the folder of UniRig: {folder}"
    python = _folder("MESHMIND_UNIRIG_PYTHON")
    if python is not None and not python.is_file():
        return f"MESHMIND_UNIRIG_PYTHON not found: {python}"
    if shutil.which("bash") is None:
        return "UniRig runs with bash, which was not found. On Windows, install Git for Windows or use WSL2."
    return None


def _kimodo_command() -> tuple[list[str], str | None]:
    raw = os.environ.get("MESHMIND_KIMODO_CMD", "")
    try:
        command = parse_command_template(raw)
    except ValueError as exc:
        return [], f"MESHMIND_KIMODO_CMD could not be read: {exc}"
    if not command:
        return [], 'Kimodo is not configured: set MESHMIND_KIMODO_CMD, such as ["/path/.venv/bin/kimodo_gen"].'
    if shutil.which(command[0]) is None and not Path(command[0]).is_file():
        return [], f"Command of Kimodo not found: {command[0]}"
    return command, None


def list_models() -> list[dict[str, Any]]:
    problems = {"unirig": _unirig_problem(), "kimodo": _kimodo_command()[1]}
    return [{"id": k, **v, "available": problems[k] is None, "unavailable_reason": problems[k]} for k, v in CATALOG.items()]


def _call(name: str, argv: list[str], cwd: Path | None, env: dict[str, str], until: float) -> str:
    try:
        process = subprocess.Popen(
            argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", start_new_session=os.name != "nt", **gpu.popen_options(),
        )
    except OSError as exc:
        raise RuntimeError(f"Failed to start {name}: {exc}") from exc
    gpu.started(process)
    try:
        said, _ = process.communicate(timeout=max(1.0, until - time.monotonic()))
    except subprocess.TimeoutExpired:
        _stop(process)
        raise RuntimeError(
            f"{name} did not finish in time. The first run also downloads the weights: raise MESHMIND_NEURAL_TIMEOUT (seconds)."
        ) from None
    except BaseException:
        _stop(process)
        raise
    if process.returncode != 0:
        raise RuntimeError(f"{name} exited with code {process.returncode}: {said.strip()[-800:]}")
    return said


def _ready(path: Path, name: str, said: str, magic: bytes | None = None) -> None:
    # The scripts of UniRig end with 0 even when a step failed.
    if not path.is_file() or not path.stat().st_size:
        raise RuntimeError(f"{name} ended without writing {path.name}. It said: {said.strip()[-800:]}")
    if magic is not None:
        with path.open("rb") as handle:
            if handle.read(len(magic)) != magic:
                raise RuntimeError(f"{name} wrote a file that is not what it should be: {path.name}")


def rig_mesh(mesh: Path, output: Path, *, seed: int = 12345, wait_seconds: float = 45) -> dict[str, Any]:
    """Skeleton and weights for a mesh, with UniRig. The file that was at `output` is kept if it fails."""
    problem = _unirig_problem()
    if problem:
        raise RuntimeError(problem)
    if not mesh.is_file():
        raise FileNotFoundError(f"Mesh not found: {mesh}")
    if mesh.suffix.lower() not in {".glb", ".fbx", ".obj"} or output.suffix.lower() != ".glb":
        raise ValueError("UniRig takes a .glb, .fbx or .obj, and output_path has to end in .glb.")
    home, python, env = _folder("MESHMIND_UNIRIG_CWD"), _folder("MESHMIND_UNIRIG_PYTHON"), os.environ.copy()
    if python is not None:
        env["PATH"] = os.pathsep.join([str(python.parent.resolve()), env.get("PATH", "")])
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=".meshmind_", dir=output.parent, ignore_cleanup_errors=True) as name:
        folder = Path(name)
        # A name of its own: UniRig keeps what it read of a file in a folder with the name of the file. And with
        # no spaces, because its scripts do not quote the paths.
        copy = folder / f"mesh{mesh.suffix.lower()}"
        shutil.copyfile(mesh, copy)
        if re.search(r"[^\w./\\:~-]", str(folder), re.ASCII):
            raise ValueError(f"The scripts of UniRig fail with spaces or accents in a path. Use another output folder: {output.parent}")
        words = {"input": copy.as_posix(), "folder": folder.as_posix(), "output": (folder / "rigged.glb").as_posix(), "seed": str(seed)}
        with gpu.turn("UniRig", wait_seconds):
            until = time.monotonic() + _read_timeout()
            for script, options in UNIRIG_STEPS:
                argv = ["bash", f"launch/inference/{script}", *(o.format(**words) for o in options)]
                said = _call(f"UniRig ({script})", argv, home, env, until)
                _ready(Path(argv[argv.index("--output") + 1]), f"UniRig ({script})", said)
        _ready(folder / "rigged.glb", "UniRig", "", b"glTF")
        os.replace(folder / "rigged.glb", output)
    return {"output_path": str(output), "license": "MIT", "seed": seed, "seconds": round(time.monotonic() - began, 1)}


def make_motion(
    prompt: str, output: Path, *, seconds: float = 5.0, seed: int = 0, model: str = "kimodo-soma-rp", wait_seconds: float = 45
) -> dict[str, Any]:
    """A movement in words, as a BVH, with Kimodo."""
    command, problem = _kimodo_command()
    if problem:
        raise RuntimeError(problem)
    prompt = " ".join(prompt.split())
    if not prompt or prompt.startswith("-"):
        raise ValueError("Describe the movement in one sentence, in English: 'A person walks forward slowly'.")
    if "soma" not in model.lower():
        raise PermissionError(f"Model '{model}' refused: only the SOMA models of Kimodo write a BVH and allow commercial use.")
    if not 1 <= seconds <= 30:
        raise ValueError("seconds has to be from 1 to 30.")
    if output.suffix.lower() != ".bvh":
        raise ValueError("output_path has to end in .bvh.")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("TEXT_ENCODER_DEVICE", "cpu")  # under 3 GB on the card, instead of about 17
    if env["TEXT_ENCODER_DEVICE"] == "cpu":
        free = gpu.free_ram_gb()
        if free is not None and free < TEXT_RAM_GB and os.environ.get("MESHMIND_RAM_CHECK", "").lower() not in {"0", "off", "false"}:
            raise RuntimeError(
                f"Kimodo reads the words with a model of about {TEXT_RAM_GB} GB, kept in the memory of the computer, and only {free} GB "
                "are free: it could freeze. Close other programs and call again."
            )
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=".meshmind_", dir=output.parent, ignore_cleanup_errors=True) as name:
        stem = Path(name) / "motion"
        argv = [
            *command, prompt, "--model", model, "--duration", f"{seconds:g}", "--num_samples", "1", "--seed", str(seed),
            "--output", str(stem), "--bvh", "--bvh_standard_tpose",
        ]
        with gpu.turn("Kimodo", wait_seconds):
            said = _call("Kimodo", argv, _folder("MESHMIND_KIMODO_CWD"), env, time.monotonic() + _read_timeout())
        made = stem.with_suffix(".bvh")
        _ready(made, "Kimodo", said, b"HIERARCHY")
        os.replace(made, output)
    return {
        "output_path": str(output), "license": "NVIDIA Open Model License", "model": model, "prompt": prompt, "seed": seed,
        "seconds": round(time.monotonic() - began, 1),
    }
