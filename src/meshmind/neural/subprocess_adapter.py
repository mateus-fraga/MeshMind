"""Isolated subprocess adapter for external Phase 2 neural 3D generators.

Never uses `shell=True`, never bundles model weights, and never imports `bpy`.
External tools are configured by the user through each backend's `MESHMIND_*_CMD`
environment variable (either a JSON argv array or a command string parsed with `shlex`),
and `MESHMIND_*_CWD` when the tool has to run inside its own folder.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from meshmind import gpu
from meshmind.neural.background import cut_out, is_cut_out, rembg_command
from meshmind.neural.pictures import open_rgba
from meshmind.neural.views import view_arguments, write_rig
from meshmind.neural.base import BackendSpec, NeuralAdapter, NeuralRequest, NeuralResult
from meshmind.provenance import sha256_file

DEFAULT_NEURAL_TIMEOUT_SECONDS = 600
PLACEHOLDER = re.compile(r"\{(image|prompt|seed|output|output_dir|bg_remover|backend|views_dir)\}")
# Script of a tool changed to use only parts free for commercial use -> the file that proves it.
COMMERCIAL_VERSIONS = {
    "generate_commercial.py": "commercial_guard.py",  # maksonlee/TRELLIS.2
    "generate.py": "shims/nvdiffrast/torch.py",  # 4lbi3/3DGen-consumer-trellis2-triposg-pixal3d
}
# Program of trellis.cpp: MIT, with no Python, no nvdiffrast and no RMBG inside.
TRELLIS_CPP = "trellis-cli"
# Names that generators give to the whole asset when they also write each part.
WHOLE_ASSET_NAMES = ("object", "mesh", "model", "output")


def parse_command_template(raw: str, *, windows: bool = os.name == "nt") -> list[str]:
    """Parse a command template from JSON argv array or shell-style string (no shell exec)."""
    text = raw.strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
            raise ValueError("JSON command template must be a list of strings.")
        return [x for x in data if x]
    if windows:
        # The usual rules, except that the backslashes of C:\\tools\\run.exe are not escapes.
        words = shlex.shlex(text, posix=True)
        words.whitespace_split, words.escape, words.commenters = True, "", ""
        return list(words)
    return shlex.split(text)


def render_command(template: list[str], request: NeuralRequest) -> list[str]:
    """Substitute known request placeholders literally into individual argv elements.

    One pass only: a prompt that contains `{output}` stays as it was written. Optional flag pairs
    such as `["--seed", "{seed}"]` or `["--seed={seed}"]` are omitted cleanly when the
    corresponding request field is `None`.
    """
    values: dict[str, str | None] = {
        "image": str(request.image_path) if request.image_path is not None else None,
        "prompt": request.prompt,
        "seed": str(request.seed) if request.seed is not None else None,
        "output": str(request.output_path),
        "output_dir": str(request.output_path.parent),
        "bg_remover": request.background_remover,
        "backend": request.backend_id,
        "views_dir": str(request.extra["views_dir"]) if request.extra.get("views_dir") else None,
    }
    argv: list[str] = []
    for token in template:
        if token == "{views}":
            argv += view_arguments(request.views)
            continue
        if any(values[name] is None for name in PLACEHOLDER.findall(token)):
            # Drop the flag that came just before a bare `{optional}`.
            if PLACEHOLDER.fullmatch(token) and argv and re.fullmatch(r"--?[A-Za-z][\w-]*", argv[-1]):
                argv.pop()
            continue
        argv.append(PLACEHOLDER.sub(lambda match: values[match[1]] or "", token))
    return argv


def _read_timeout() -> float:
    try:
        seconds = float(os.environ.get("MESHMIND_NEURAL_TIMEOUT", ""))
    except ValueError:
        return DEFAULT_NEURAL_TIMEOUT_SECONDS
    return seconds if seconds > 0 else DEFAULT_NEURAL_TIMEOUT_SECONDS


def _stop(process: subprocess.Popen[str]) -> None:
    """End the tool and what it started: a wrapper that dies alone leaves the model on the GPU."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdin=subprocess.DEVNULL, capture_output=True, check=False,
        )
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


class SubprocessNeuralAdapter(NeuralAdapter):
    """Generic CLI subprocess adapter driven by a backend's environment variable."""

    def __init__(
        self,
        spec: BackendSpec,
        command_template: list[str] | str | None = None,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        self.spec = spec
        self._problem: str | None = None
        if command_template is None:
            command_template = os.environ.get(spec.env_var, "")
        if isinstance(command_template, str):
            try:
                self._template = parse_command_template(command_template)
            except ValueError as exc:
                # A typo in one variable must not take the whole server down.
                self._template = []
                self._problem = f"{spec.env_var} could not be read: {exc}"
        else:
            self._template = list(command_template)
        # Some tools read several pictures with another script.
        several = os.environ.get(spec.env_var.removesuffix("_CMD") + "_VIEWS_CMD", "")
        try:
            self._views_template = parse_command_template(several) or self._template
        except ValueError as exc:
            self._views_template = self._template
            self._problem = f"{spec.env_var.removesuffix('_CMD')}_VIEWS_CMD could not be read: {exc}"
        self.timeout_seconds = timeout_seconds if timeout_seconds is not None else _read_timeout()
        folder = os.environ.get(spec.env_var.removesuffix("_CMD") + "_CWD", "").strip()
        self._cwd = Path(folder).expanduser() if folder else None

    @property
    def command_template(self) -> list[str]:
        return list(self._template)

    def is_available(self) -> bool:
        return self.unavailable_reason() is None

    def unavailable_reason(self) -> str | None:
        if self._problem:
            return self._problem
        if not self._template:
            return (
                f"Backend '{self.spec.id}' is not configured. "
                f"Set {self.spec.env_var} to the local CLI command."
            )
        if self._cwd is not None and not self._cwd.is_dir():
            return f"Folder of backend '{self.spec.id}' not found: {self._cwd}"
        if self._program(self._template) is None:
            return f"Executable '{self._template[0]}' for backend '{self.spec.id}' was not found."
        return None

    def takes_views(self) -> bool:
        """Whether the command, as configured, passes on more than one picture."""
        return any(token == "{views}" or "{views_dir}" in token for token in self._views_template)

    def _program(self, template: list[str]) -> str | None:
        """Where the executable is. `.venv/bin/python` counts from the folder of the tool."""
        program = Path(template[0])
        if "/" in template[0] or os.sep in template[0]:
            found = (self._cwd or Path.cwd()) / program
            return str(found) if found.is_file() else None
        return shutil.which(template[0]) or (str(program.resolve()) if program.is_file() else None)

    def _build_env(self, request: NeuralRequest) -> dict[str, str]:
        env = os.environ.copy()
        env["MESHMIND_NEURAL_BACKEND"] = self.spec.id
        env["MESHMIND_NEURAL_OUTPUT"] = str(request.output_path)
        env["MESHMIND_NEURAL_BG_REMOVER"] = request.background_remover
        env["MESHMIND_NEURAL_PIXEL_MATCH"] = "1" if request.pixel_match else "0"
        env["MESHMIND_NEURAL_PROP_SHEET"] = "1" if request.prop_sheet else "0"
        if request.image_path is not None:
            env["MESHMIND_NEURAL_IMAGE"] = str(request.image_path)
        if request.prompt is not None:
            env["MESHMIND_NEURAL_PROMPT"] = request.prompt
        if request.seed is not None:
            env["MESHMIND_NEURAL_SEED"] = str(request.seed)
        return env

    def commercial_version(self, template: list[str] | None = None) -> bool:
        """Whether the command is a version of the tool made without the non-commercial parts.

        A name in the command proves nothing: the file that replaces nvdiffrast has to be there.
        For any other version, whoever configures it declares it with MESHMIND_*_COMMERCIAL=1.
        """
        if os.environ.get(self.spec.env_var.removesuffix("_CMD") + "_COMMERCIAL", "").strip() == "1":
            return True
        template = self._template if template is None else template
        if template and re.split(r"[\\/]", template[0])[-1].removesuffix(".exe") == TRELLIS_CPP:
            # Direct3D-V3, which it also runs, has weights under a license that we did not check.
            return not any("direct3d" in token for token in template)
        for position, token in enumerate(template):
            script = Path(token)
            if script.name not in COMMERCIAL_VERSIONS or "rmbg2" in template[position:]:
                continue
            script = (self._cwd or Path.cwd()) / script
            if script.is_file() and (script.parent / COMMERCIAL_VERSIONS[script.name]).is_file():
                return True
        return False

    def restricted_exporter(self, template: list[str] | None = None) -> str | None:
        """The non-commercial library that this command uses to write the GLB."""
        return None if self.commercial_version(template) else self.spec.restricted_exporter

    def _restricted_remover(self, template: list[str] | None = None) -> str | None:
        """The non-commercial remover that this command runs on a picture that is not cut out."""
        spec = self.spec
        template = self._template if template is None else template
        if self.commercial_version(template):
            return None
        if spec.background_remover_flag is not None and spec.background_remover_flag not in template:
            return None
        if spec.background_remover_off_flag in template:
            return None
        return spec.restricted_background_remover

    def _prepare_background(self, request: NeuralRequest, folder: Path, template: list[str]) -> tuple[Path | None, str, list[str], str | None]:
        """(picture to use, remover that really ran, warnings, error)."""
        picture, wanted = request.image_path, request.background_remover
        if picture is None:
            return None, "none", [], None
        cut = is_cut_out(picture)
        if cut:
            # As RGBA: the generators look only at that mode, and would cut a palette or gray PNG again.
            ready = folder / "cutout.png"
            open_rgba(picture).save(ready)
            return ready, "none (already cut out)", [], None
        warnings = []
        if wanted != "none" and rembg_command():
            output = folder / "cutout.png"
            error = cut_out(picture, output, wanted, timeout=self.timeout_seconds)
            if error is None:
                return output, wanted, [], None
            warnings.append(error)
        if wanted != "none" and any("{bg_remover}" in token for token in template):
            return picture, f"{wanted} (by the configured command)", warnings, None
        restricted = self._restricted_remover(template)
        if restricted is None:
            warnings.append("The picture has no transparent background: the backend decides what to do with it.")
            return picture, "chosen by the backend", warnings, None
        if request.accept_restricted_license:
            warnings.append(f"The background is removed with {restricted}, which is not for commercial use.")
            return picture, restricted, warnings, None
        unread = " (this one could not be read, or pillow is not installed)" if cut is None else ""
        return picture, restricted, warnings, (
            f"Backend '{self.spec.id}' would remove the background with {restricted}, which is not for "
            f"commercial use. Pass a picture with a transparent background{unread}, install rembg "
            "(pip install \"rembg[cpu,cli]\"), or, for a non-commercial asset, accept_restricted_license."
        )

    def _find_mesh(self, expected: Path) -> tuple[Path | None, str]:
        """The file the tool wrote: where it was told to, or anywhere in the folder it received."""
        if expected.is_file() and expected.stat().st_size:
            return expected, ""
        meshes = [p for p in expected.parent.rglob("*") if p.is_file() and p.suffix.lower() == expected.suffix.lower()]
        whole = [p for p in meshes if p.stem.lower() in WHOLE_ASSET_NAMES]
        if len(meshes) == 1 or len(whole) == 1:
            return (meshes if len(meshes) == 1 else whole)[0], ""
        names = sorted(str(p.relative_to(expected.parent)) for p in expected.parent.rglob("*") if p.is_file())
        return None, f"did not write a {expected.suffix} file. Files found: {', '.join(names[:10]) or 'none'}."

    def generate(self, request: NeuralRequest) -> NeuralResult:
        def failed(message: str, warnings: list[str] | None = None) -> NeuralResult:
            return NeuralResult(
                ok=False, backend_id=self.spec.id, license_id=self.spec.license.license_id,
                commercial_safe=False, seed=request.seed, warnings=warnings or [], error=message,
            )

        reason = self.unavailable_reason()
        if reason is not None:
            return failed(reason)
        final = request.output_path.resolve()
        if final.suffix.lower() != ".glb":
            # An OBJ leaves its colors in other files, which would be lost.
            return failed(f"output_path has to end in .glb, not '{final.suffix}'.")
        template = self._views_template if request.views else self._template
        if request.views and not self.takes_views():
            return failed(
                f"Backend '{self.spec.id}', as configured, reads one picture only, and would ignore the other sides. "
                "Configure a command with {views} or {views_dir} (docs/neural.md), or pass only image_path."
            )
        if self._program(template) is None:
            return failed(f"Executable '{template[0]}' for backend '{self.spec.id}' was not found.")
        final.parent.mkdir(parents=True, exist_ok=True)
        # The tool writes in a folder of its own. A file left by an earlier run is not a result, and
        # a run that fails does not destroy the mesh that was there.
        with tempfile.TemporaryDirectory(prefix=".meshmind_", dir=final.parent, ignore_cleanup_errors=True) as name:
            folder = Path(name) / "out"
            folder.mkdir()
            exporter = self.restricted_exporter(template)
            if exporter and not request.accept_restricted_license:
                return failed(
                    f"Backend '{self.spec.id}', as configured, writes the GLB with {exporter}, which is not for "
                    "commercial use. Configure one of the versions without it (docs/neural.md), or, for a "
                    "non-commercial asset, pass accept_restricted_license."
                )
            picture, remover, warnings, error = self._prepare_background(request, Path(name), template)
            sides: dict[str, Path] = {}
            for view, path in request.views.items():
                if error is not None:
                    break
                # The remover of the worst picture is the one that goes to the record.
                room = Path(name) / view
                room.mkdir()
                ready, used, more, error = self._prepare_background(replace(request, image_path=path), room, template)
                sides[view] = (ready or path).resolve()
                warnings += [f"{view}: {text}" for text in more]
                if used == self._restricted_remover(template) or not remover or remover.startswith("none"):
                    remover = used
            if exporter:
                warnings.append(f"The GLB is written with {exporter}, which is not for commercial use.")
            if error is not None:
                return failed(error, warnings)
            picture = picture.resolve() if picture is not None else None
            extra = dict(request.extra)
            if any("{views_dir}" in token for token in template) and picture is not None:
                extra["views_dir"] = write_rig({"front": picture, **sides}, Path(name) / "views").resolve()
            inner = replace(request, output_path=folder / final.name, image_path=picture, views=sides, extra=extra)
            started = time.monotonic()
            argv = [str(self._program(template)), *render_command(template, inner)[1:]]
            try:
                process = subprocess.Popen(
                    argv, env=self._build_env(inner), cwd=self._cwd,
                    # The input of the server carries the MCP messages: a child must not read it.
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, encoding="utf-8", errors="replace", start_new_session=os.name != "nt",
                    **gpu.popen_options(),
                )
                gpu.started(process)
            except OSError as exc:
                return failed(f"Failed to launch backend '{self.spec.id}': {exc}", warnings)
            try:
                stdout, stderr = process.communicate(timeout=self.timeout_seconds)
            except subprocess.TimeoutExpired:
                _stop(process)
                return failed(
                    f"Backend '{self.spec.id}' timed out after {self.timeout_seconds:g}s. "
                    "The first run also downloads the weights: raise MESHMIND_NEURAL_TIMEOUT (seconds).", warnings,
                )
            except BaseException:
                _stop(process)
                raise
            if process.returncode != 0:
                snippet = (stderr or stdout or "").strip()[-800:]
                return failed(f"Backend '{self.spec.id}' exited with code {process.returncode}: {snippet}", warnings)
            mesh, problem = self._find_mesh(inner.output_path)
            if mesh is None:
                return failed(f"Backend '{self.spec.id}' exited cleanly but {problem}", warnings)
            with mesh.open("rb") as handle:
                if handle.read(4) != b"glTF":
                    return failed(f"Backend '{self.spec.id}' wrote a file that is not a GLB: {mesh.name}", warnings)
            os.replace(mesh, final)

        restricted = [part for part in (remover if remover == self._restricted_remover(template) else None, exporter) if part]
        metadata: dict[str, Any] = {
            "background_remover": remover,
            "exporter": exporter,
            "output_sha256": sha256_file(final),
            "output_bytes": final.stat().st_size,
            "seconds": round(time.monotonic() - started, 1),
            "pixel_match": request.pixel_match,
            "views": ["front", *request.views] if request.views else [],
            "prop_sheet": request.prop_sheet,
        }
        return NeuralResult(
            ok=True,
            backend_id=self.spec.id,
            output_path=str(request.output_path),
            license_id=f"{self.spec.license.license_id} with {' and '.join(restricted)} (non-commercial)" if restricted else self.spec.license.license_id,
            commercial_safe=self.spec.license.commercial_safe and not restricted,
            seed=request.seed,
            warnings=warnings,
            metadata=metadata,
        )
