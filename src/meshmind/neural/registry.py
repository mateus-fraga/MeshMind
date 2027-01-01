"""Registry of Phase 2 neural backends with commercial-safety and opt-in enforcement."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from meshmind.neural.base import (
    BackendLicenseInfo,
    BackendSpec,
    NeuralAdapter,
    NeuralRequest,
    NeuralResult,
    validate_background_remover,
)
from meshmind import gpu
from meshmind.neural.views import check_views, count_figures
from meshmind.neural.subprocess_adapter import SubprocessNeuralAdapter

BUILTIN_BACKENDS: tuple[BackendSpec, ...] = (
    BackendSpec(
        id="pixal3d",
        name="Pixal3D",
        description="Image-to-3D mesh + PBR GLB, close to the pixels of the picture.",
        modalities=("image",),
        output_format="glb",
        vram_gb=18,
        hardware="NVIDIA GPU on Linux, less memory with --low_vram (official); ports for AMD ROCm and Apple Silicon",
        license=BackendLicenseInfo(
            license_id="MIT",
            commercial_safe=True,
            default_enabled=True,
            requires_opt_in=False,
            restrictions=(
                "Without a transparent background in the picture, it runs BRIA RMBG-2.0 (CC BY-NC 4.0). "
                "Its GLB export uses nvdiffrast, whose own license limits it to non-commercial use. "
                "The code and the weights are MIT since May 2026, but the model card on Hugging Face is marked as not available in the EU."
            ),
        ),
        homepage="https://github.com/TencentARC/Pixal3D",
        restricted_background_remover="briaai/RMBG-2.0",
        restricted_exporter="nvdiffrast",
        env_var="MESHMIND_PIXAL3D_CMD",
        supports_views=True,
        supports_pixel_match=True,
        supports_prop_sheets=True,
        recommended=True,
    ),
    BackendSpec(
        id="trellis2",
        name="TRELLIS.2",
        description="4B image-to-3D mesh + full PBR GLB. The official repository has no command line: use trellis.cpp, which also reads several sides of one object, or another version in docs/neural.md.",
        modalities=("image",),
        output_format="glb",
        vram_gb=24,
        hardware="NVIDIA GPU, >= 24 GB VRAM (official); less with the versions in docs/neural.md",
        license=BackendLicenseInfo(
            license_id="MIT",
            commercial_safe=True,
            default_enabled=True,
            requires_opt_in=False,
            restrictions=(
                "Without a transparent background in the picture, it runs BRIA RMBG-2.0 (CC BY-NC 4.0). "
                "Its GLB export uses nvdiffrast, whose own license limits it to non-commercial use. "
                "Versions without both exist, free for commercial use: docs/neural.md. "
                "The DINOv3 encoder has terms of its own."
            ),
        ),
        homepage="https://github.com/microsoft/TRELLIS.2",
        restricted_background_remover="briaai/RMBG-2.0",
        restricted_exporter="nvdiffrast",
        env_var="MESHMIND_TRELLIS2_CMD",
        supports_views=True,
        supports_pixel_match=True,
        supports_prop_sheets=False,
        recommended=True,
    ),
    BackendSpec(
        id="partcrafter",
        name="PartCrafter",
        description="Image-to-3D generating segmented part meshes for editable assets.",
        modalities=("image",),
        output_format="glb",
        vram_gb=8,
        hardware="NVIDIA GPU (>= 8 GB VRAM)",
        license=BackendLicenseInfo(
            license_id="MIT",
            commercial_safe=True,
            default_enabled=True,
            requires_opt_in=False,
            restrictions="Its --rmbg option runs BRIA RMBG-1.4, which is not for commercial use.",
        ),
        homepage="https://github.com/wgsxm/PartCrafter",
        restricted_background_remover="briaai/RMBG-1.4",
        background_remover_flag="--rmbg",
        env_var="MESHMIND_PARTCRAFTER_CMD",
        supports_pixel_match=False,
        supports_prop_sheets=True,
    ),
    BackendSpec(
        id="triposr",
        name="TripoSR",
        description="Fast image-to-3D mesh with baked color/texture for rapid prototyping.",
        modalities=("image",),
        output_format="glb",
        vram_gb=6,
        hardware="NVIDIA GPU (~6 GB VRAM)",
        license=BackendLicenseInfo(
            license_id="MIT",
            commercial_safe=True,
            default_enabled=True,
            requires_opt_in=False,
            restrictions=(
                "Without a transparent background in the picture, it runs the default model of rembg, "
                "which in recent versions is BRIA RMBG-2.0 (CC BY-NC 4.0)."
            ),
        ),
        homepage="https://github.com/VAST-AI-Research/TripoSR",
        restricted_background_remover="the default of rembg (briaai/RMBG-2.0)",
        background_remover_off_flag="--no-remove-bg",
        env_var="MESHMIND_TRIPOSR_CMD",
        supports_pixel_match=True,
        supports_prop_sheets=False,
    ),
    BackendSpec(
        id="sf3d",
        name="Stable Fast 3D (SF3D)",
        description="Opt-in low-poly image-to-3D with UV and delit albedo.",
        modalities=("image",),
        output_format="glb",
        vram_gb=7,
        hardware="NVIDIA GPU (~7 GB VRAM)",
        license=BackendLicenseInfo(
            license_id="Stability-Community",
            commercial_safe=False,
            default_enabled=False,
            requires_opt_in=True,
            restrictions="Commercial use allowed under $1M/year revenue; requires explicit opt-in.",
        ),
        homepage="https://github.com/Stability-AI/stable-fast-3d",
        env_var="MESHMIND_SF3D_CMD",
        supports_pixel_match=False,
        supports_prop_sheets=False,
    ),
    BackendSpec(
        id="hunyuan3d",
        name="Hunyuan3D 2.0 / 2.1",
        description="Opt-in image/text-to-3D with PBR GLB output.",
        modalities=("image", "text"),
        output_format="glb",
        vram_gb=16,
        hardware="NVIDIA GPU (~16-29 GB VRAM, or ~6 GB with mmgp)",
        license=BackendLicenseInfo(
            license_id="Tencent-Hunyuan-Community",
            commercial_safe=False,
            default_enabled=False,
            requires_opt_in=True,
            restrictions=(
                "Excludes EU, UK and South Korea and caps at 1M MAU; requires explicit opt-in."
            ),
        ),
        homepage="https://github.com/tencent-hunyuan/hunyuan3d-2.1",
        env_var="MESHMIND_HUNYUAN3D_CMD",
        supports_pixel_match=False,
        supports_prop_sheets=False,
    ),
)


class NeuralRegistry:
    """Tracks known neural backend specs and locally registered adapter plugins."""

    def __init__(self, specs: tuple[BackendSpec, ...] = BUILTIN_BACKENDS) -> None:
        self._specs: dict[str, BackendSpec] = {spec.id: spec for spec in specs}
        self._adapters: dict[str, NeuralAdapter] = {}

    def register_spec(self, spec: BackendSpec) -> None:
        self._specs[spec.id] = spec

    def register_adapter(self, adapter: NeuralAdapter) -> None:
        self._specs[adapter.spec.id] = adapter.spec
        self._adapters[adapter.spec.id] = adapter

    def get_spec(self, backend_id: str) -> BackendSpec:
        key = backend_id.strip().lower()
        if key not in self._specs:
            known = ", ".join(sorted(self._specs))
            raise KeyError(f"Unknown neural backend '{backend_id}'. Known backends: {known}.")
        return self._specs[key]

    def list_backends(
        self,
        *,
        include_opt_in: bool = True,
        commercial_only: bool = False,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for spec in self._specs.values():
            if not include_opt_in and spec.license.requires_opt_in:
                continue
            if commercial_only and not spec.license.commercial_safe:
                continue
            adapter = self._adapters.get(spec.id)
            env_configured = bool(os.environ.get(spec.env_var, "").strip())
            available = adapter.is_available() if adapter is not None else False
            reason = (
                adapter.unavailable_reason()
                if adapter is not None
                else (
                    f"Command env {spec.env_var} was set after the server started: restart it."
                    if env_configured
                    else f"No local adapter plugin installed. Set {spec.env_var} when configured."
                )
            )
            as_configured = takes_views = None
            if available:
                takes_views = spec.supports_views and getattr(adapter, "takes_views", lambda: False)()
                exporter = getattr(adapter, "restricted_exporter", lambda: None)()
                as_configured = spec.license.commercial_safe and exporter is None
            if commercial_only and as_configured is False:
                continue
            entry = spec.to_dict()
            # The same generator can be installed with or without its non-commercial parts.
            entry["commercial_safe_as_configured"] = as_configured
            entry["takes_views_as_configured"] = takes_views
            entry["available"] = available
            entry["unavailable_reason"] = None if available else reason
            items.append(entry)
        return items

    def generate(self, request: NeuralRequest, *, wait_seconds: float = 0) -> NeuralResult:
        spec = self.get_spec(request.backend_id)
        bg_remover = validate_background_remover(request.background_remover)

        if spec.license.requires_opt_in and not request.accept_restricted_license:
            raise PermissionError(
                f"Backend '{spec.id}' uses restricted license '{spec.license.license_id}'. "
                f"{spec.license.restrictions or ''} "
                "Re-run with accept_restricted_license=True to opt in explicitly."
            )

        has_image = request.image_path is not None
        has_prompt = bool(request.prompt and request.prompt.strip())
        if "image" in spec.modalities and "text" not in spec.modalities and not has_image:
            raise ValueError(f"Backend '{spec.id}' requires image_path.")
        if not has_image and not has_prompt:
            raise ValueError(f"Backend '{spec.id}' requires image_path or prompt.")
        if has_image and not Path(request.image_path).is_file():  # type: ignore[arg-type]
            raise FileNotFoundError(f"Input image not found: {request.image_path}")

        views = dict(request.views)
        if views:
            if not has_image:
                raise ValueError("views are the other sides of image_path: pass the front there.")
            front = Path(request.image_path)  # type: ignore[arg-type]
            views = {view: path for view, path in check_views({**views, "front": front}).items() if view != "front"}
            if not spec.supports_views:
                raise ValueError(f"Backend '{spec.id}' reads one picture only. Use one with supports_views.")
        if has_image and not (request.several_objects or request.prop_sheet):
            for view, path in {"front": request.image_path, **views}.items():
                figures = count_figures(Path(path))  # type: ignore[arg-type]
                if figures is not None and figures > 1:
                    raise ValueError(
                        f"The {view} picture shows {figures} figures, and the model would come out with {figures} bodies. Sides of one "
                        "character? Cut them with neural_split_views and pass views. Different objects? "
                        "neural_slice_prop_sheet. Meant to be one asset, like a pair of boots? several_objects."
                    )

        warnings: list[str] = []
        if spec.license.restrictions:
            warnings.append(f"License notice ({spec.license.license_id}): {spec.license.restrictions}")
        if request.pixel_match and not spec.supports_pixel_match:
            warnings.append(f"Backend '{spec.id}' does not natively support pixel_match.")
        if request.prop_sheet and not spec.supports_prop_sheets:
            warnings.append(f"Backend '{spec.id}' does not natively support prop_sheet.")

        adapter = self._adapters.get(spec.id)
        if adapter is None or not adapter.is_available():
            reason = (
                adapter.unavailable_reason()
                if adapter is not None
                else (
                    f"Backend '{spec.id}' has no local adapter plugin installed. "
                    f"Configure {spec.env_var} or register a NeuralAdapter."
                )
            )
            return NeuralResult(
                ok=False,
                backend_id=spec.id,
                license_id=spec.license.license_id,
                commercial_safe=spec.license.commercial_safe,
                seed=request.seed,
                warnings=warnings,
                error=reason,
                metadata={"background_remover": bg_remover},
            )

        normalized_request = replace(
            request, backend_id=spec.id, background_remover=bg_remover, views=views, extra=dict(request.extra),
        )
        try:
            with gpu.turn(spec.name, wait_seconds):
                low = gpu.low_memory(spec.vram_gb)
                if low:
                    warnings.append(low)
                result = adapter.generate(normalized_request)
        except gpu.GpuBusy as exc:
            return NeuralResult(
                ok=False, backend_id=spec.id, license_id=spec.license.license_id, commercial_safe=False,
                seed=request.seed, warnings=warnings, error=str(exc), metadata={"gpu_busy": True},
            )
        if warnings:
            result.warnings = [*warnings, *result.warnings]
        return result


def create_default_registry() -> NeuralRegistry:
    """Create a NeuralRegistry populated with the built-in Phase 2 backend catalog.

    Any backend with its `MESHMIND_*_CMD` environment variable set is automatically
    bound to a `SubprocessNeuralAdapter` (no weights bundled in MeshMind).
    """
    registry = NeuralRegistry(BUILTIN_BACKENDS)
    for spec in BUILTIN_BACKENDS:
        if os.environ.get(spec.env_var, "").strip():
            registry.register_adapter(SubprocessNeuralAdapter(spec))
    return registry
