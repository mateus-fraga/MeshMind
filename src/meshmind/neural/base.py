"""Core types, license policy and adapter protocol for MeshMind Phase 2 neural backends.

No model weights or copyleft code are bundled in MeshMind. External neural generators
are plugged in via the `NeuralAdapter` interface and always feed into the unified
Blender repair / retopology / UV / bake / Quality Gate pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Background removal MUST remain commercially safe (MIT).
ALLOWED_BG_REMOVERS: frozenset[str] = frozenset({"birefnet-lite", "rembg", "none"})
BLOCKED_BG_REMOVERS: frozenset[str] = frozenset(
    {"bria-rmbg", "bria-rmbg-2.0", "bria_rmbg_2", "rmbg-2.0", "rmbg2", "bria-rmbg-1.4", "rmbg-1.4"}
)


def validate_background_remover(name: str) -> str:
    """Validate that the requested background remover is allowed for commercial use."""
    normalized = name.strip().lower()
    if normalized in BLOCKED_BG_REMOVERS:
        raise ValueError(
            f"Background remover '{name}' is blocked because it uses a non-commercial license "
            "(CC BY-NC 4.0). Use 'birefnet-lite' (MIT), 'rembg' (MIT), or 'none'."
        )
    if normalized not in ALLOWED_BG_REMOVERS:
        allowed = ", ".join(sorted(ALLOWED_BG_REMOVERS))
        raise ValueError(f"Unknown background remover '{name}'. Allowed values: {allowed}.")
    return normalized


@dataclass(frozen=True)
class BackendLicenseInfo:
    """Licensing metadata used for opt-in gating and `.provenance.json`."""

    license_id: str
    commercial_safe: bool
    default_enabled: bool
    requires_opt_in: bool
    restrictions: str | None = None
    background_remover_policy: str = "birefnet-lite or rembg (MIT) only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "license_id": self.license_id,
            "commercial_safe": self.commercial_safe,
            "default_enabled": self.default_enabled,
            "requires_opt_in": self.requires_opt_in,
            "restrictions": self.restrictions,
            "background_remover_policy": self.background_remover_policy,
        }


@dataclass(frozen=True)
class BackendSpec:
    """Static descriptor for a neural 3D generation backend (no weights bundled)."""

    id: str
    name: str
    description: str
    modalities: tuple[str, ...]
    output_format: str
    vram_gb: int | None
    hardware: str
    license: BackendLicenseInfo
    homepage: str
    env_var: str
    supports_pixel_match: bool = False
    supports_prop_sheets: bool = False
    recommended: bool = False
    # Remover that the tool runs by itself on a picture without transparency, when it is not free.
    restricted_background_remover: str | None = None
    # None: always. Otherwise, only when this option is in the command.
    background_remover_flag: str | None = None
    # The option that turns it off.
    background_remover_off_flag: str | None = None
    # Library not for commercial use that the official tool runs to write the GLB.
    restricted_exporter: str | None = None
    # Whether a version of the tool reads several sides of the same object.
    supports_views: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "modalities": list(self.modalities),
            "output_format": self.output_format,
            "vram_gb": self.vram_gb,
            "hardware": self.hardware,
            "license": self.license.to_dict(),
            "homepage": self.homepage,
            "env_var": self.env_var,
            "supports_pixel_match": self.supports_pixel_match,
            "supports_prop_sheets": self.supports_prop_sheets,
            "supports_views": self.supports_views,
            "recommended": self.recommended,
            "restricted_background_remover": self.restricted_background_remover,
            "restricted_exporter": self.restricted_exporter,
        }


@dataclass
class NeuralRequest:
    """Normalized request passed to a neural backend adapter."""

    backend_id: str
    output_path: Path
    image_path: Path | None = None
    prompt: str | None = None
    seed: int | None = None
    background_remover: str = "birefnet-lite"
    pixel_match: bool = False
    prop_sheet: bool = False
    accept_restricted_license: bool = False
    # Other sides of the object of image_path: {"back": Path, "left": Path}. See neural/views.py.
    views: dict[str, Path] = field(default_factory=dict)
    # What looks like several figures is one asset, like a pair of boots.
    several_objects: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class NeuralResult:
    """Structured result returned by a neural backend adapter."""

    ok: bool
    backend_id: str
    output_path: str | None = None
    license_id: str = "unknown"
    commercial_safe: bool = False
    seed: int | None = None
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "backend_id": self.backend_id,
            "output_path": self.output_path,
            "license_id": self.license_id,
            "commercial_safe": self.commercial_safe,
            "seed": self.seed,
            "warnings": list(self.warnings),
            "error": self.error,
            "metadata": dict(self.metadata),
        }


class NeuralAdapter(ABC):
    """Plugin interface for external neural 3D generators."""

    spec: BackendSpec

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the external backend executable/service is ready locally."""

    def unavailable_reason(self) -> str | None:
        if self.is_available():
            return None
        return (
            f"Backend '{self.spec.id}' is not configured locally. "
            f"Set {self.spec.env_var} or register an adapter plugin."
        )

    @abstractmethod
    def generate(self, request: NeuralRequest) -> NeuralResult:
        """Generate a raw 3D mesh into `request.output_path`."""
