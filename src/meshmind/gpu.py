"""One AI model on the video card at a time.

Two models together do not fit in 8 GB: the second fails, or both crawl through the system memory.
The turn is a lock file of the user account, so it also holds between conversations and agents.
The system frees it when the process that has it ends, even by a crash.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

BUSY_EXIT_CODE = 75
# Programs that are on the card only when a model is loaded.
AI_PROGRAMS = re.compile(r"ollama|llama|lm.?studio|koboldcpp|vllm|comfyui|^python", re.IGNORECASE)
MODEL_MB = 512
POLL_SECONDS = 2.0
_held: list[int] = []


class GpuBusy(RuntimeError):
    """Another model has the card."""


def lock_path() -> Path:
    return Path(os.environ.get("MESHMIND_GPU_LOCK") or Path.home() / ".meshmind" / "gpu.lock").expanduser()


def _note(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_note(path: Path, **data: Any) -> None:
    path.with_suffix(".json").write_text(json.dumps(data), encoding="utf-8")


def _take(path: Path) -> int | None:
    """The open lock file, or None when somebody else has it."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as exc:
        raise RuntimeError(f"The queue of the video card cannot be written in {path}: {exc}. Choose another place in MESHMIND_GPU_LOCK.") from exc
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(handle)
        return None
    if os.name == "nt" and _seconds(_note(path)) < 12 * 3600 and _running(_note(path).get("pid")):
        # Here a model does not inherit the lock: it may have outlived the server that started it.
        os.close(handle)
        return None
    return handle


def _running(pid: object) -> bool:
    if not isinstance(pid, int):
        return False
    listed = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"], stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False
    )
    return str(pid) in listed.stdout


def _smi(*query: str) -> list[list[str]]:
    program = shutil.which("nvidia-smi")
    if program is None:
        return []
    try:
        done = subprocess.run(
            [program, *query, "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [[c.strip() for c in line.split(",")] for line in done.stdout.splitlines() if line.strip()] if done.returncode == 0 else []


def cards() -> list[dict[str, Any]]:
    rows = _smi("--query-gpu=name,memory.total,memory.free")
    return [
        {"name": r[0], "total_gb": round(int(r[1]) / 1024, 1), "free_gb": round(int(r[2]) / 1024, 1)}
        for r in rows if len(r) == 3 and r[1].isdigit() and r[2].isdigit()
    ]


def other_models() -> list[dict[str, Any]]:
    """AI programs on the card that MeshMind did not start. Windows does not say how much they use."""
    found = []
    for row in _smi("--query-compute-apps=pid,process_name,used_memory"):
        if len(row) < 3:
            continue
        name, used = re.split(r"[\\/]", ",".join(row[1:-1]))[-1], row[-1]
        if AI_PROGRAMS.search(name) and (not used.isdigit() or int(used) >= MODEL_MB):
            found.append({"pid": row[0], "program": name, "used_gb": round(int(used) / 1024, 1) if used.isdigit() else None})
    return found


def _seconds(note: dict[str, Any]) -> float:
    began = note.get("started")
    return max(0.0, time.time() - began) if isinstance(began, (int, float)) else 0.0


def _describe(note: dict[str, Any]) -> str:
    return f"'{note.get('model', 'another model')}', for {_seconds(note) / 60:.0f} min"


@contextmanager
def turn(model: str, wait_seconds: float = 0, tell: Callable[[str], None] | None = None) -> Iterator[None]:
    """Wait for the card, have it for one model, and give it back. GpuBusy when the wait was not enough.

    Nothing is closed by force. `tell` hears once why it is waiting.
    """
    until = time.monotonic() + wait_seconds
    while True:
        one = _one_turn(model)
        try:
            one.__enter__()
            break
        except GpuBusy as exc:
            if tell is not None:
                tell(str(exc))
                tell = None
            left = until - time.monotonic()
            if left <= 0:
                raise
            time.sleep(min(POLL_SECONDS, left))
    try:
        yield
    finally:
        one.__exit__(None, None, None)


@contextmanager
def _one_turn(model: str) -> Iterator[None]:
    path = lock_path()
    handle = _take(path)
    if handle is None:
        raise GpuBusy(
            f"The video card is in use by {_describe(_note(path))}. One AI model runs at a time, so that they do not "
            "run out of memory or freeze the computer. Wait for it to end. Do not start another one by another way."
        )
    try:
        _write_note(path, model=model, started=time.time())
        others = other_models() if os.environ.get("MESHMIND_GPU_CHECK", "").lower() not in {"0", "off", "false"} else []
        if others:
            listed = ", ".join(f"{o['program']} (process {o['pid']})" for o in others)
            raise GpuBusy(
                f"There is another AI model open on the video card: {listed}. Wait for it to end or, if it is idle, ask the user to close it. "
                "Do not close it yourself."
            )
        _held.append(handle)
        try:
            yield
        finally:
            _held.remove(handle)
    finally:
        path.with_suffix(".json").unlink(missing_ok=True)
        # Closed, not unlocked: a model that is still running keeps its copy, and the card stays taken.
        os.close(handle)


def popen_options() -> dict[str, Any]:
    """The model keeps the lock open too, so that the card stays taken if the server dies first."""
    return {} if os.name == "nt" else {"pass_fds": tuple(_held)}


def started(process: subprocess.Popen) -> None:
    if _held:
        path = lock_path()
        _write_note(path, **{**_note(path), "pid": process.pid})


def low_memory(needed_gb: int | None) -> str | None:
    card = max(cards(), key=lambda c: c["free_gb"], default=None)
    if card is None or not needed_gb or card["free_gb"] >= min(needed_gb, card["total_gb"] * 0.75):
        return None
    return (
        f"{card['name']} has {card['free_gb']} of {card['total_gb']} GB free, and this model asks for about "
        f"{needed_gb} GB. Close the engine, the browser and other programs that use the card if it fails."
    )


def free_ram_gb() -> float | None:
    """Memory of the computer that is free. None where it cannot be read."""
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in ("total", "free", "page", "page_free", "virtual", "virtual_free", "more")
            ]

        answer = Status(size=ctypes.sizeof(Status))
        done = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(answer))
        return round(answer.free / 1024**3, 1) if done else None
    try:
        match = re.search(r"MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text())
    except OSError:
        return None
    return round(int(match[1]) / 1024**2, 1) if match else None


def status() -> dict[str, Any]:
    path = lock_path()
    try:
        handle = _take(path)
    except RuntimeError as exc:
        return {"free_for_a_model": False, "error": str(exc), "running": None, "other_models": other_models(), "cards": cards(), "free_ram_gb": free_ram_gb()}
    if handle is not None:
        os.close(handle)
    note = _note(path) if handle is None else {}
    others = other_models()
    return {
        "free_for_a_model": handle is not None and not others,
        "running": {"model": note.get("model", "unknown"), "seconds": round(_seconds(note))}
        if handle is None else None,
        "other_models": others,
        "cards": cards(),
        "free_ram_gb": free_ram_gb(),
    }


def run(model: str, command: list[str], wait_seconds: float = math.inf) -> int:
    """A model that MeshMind does not know how to call, in the same line as the others."""
    with turn(model, wait_seconds, tell=lambda why: print(f"Waiting. {why}", file=sys.stderr, flush=True)):
        process = subprocess.Popen(command, **popen_options())
        started(process)
        return process.wait()
