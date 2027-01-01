"""MeshMind Phase 2 neural adapter interfaces and commercial-safe registry."""

from meshmind.neural.base import (
    ALLOWED_BG_REMOVERS,
    BLOCKED_BG_REMOVERS,
    BackendLicenseInfo,
    BackendSpec,
    NeuralAdapter,
    NeuralRequest,
    NeuralResult,
    validate_background_remover,
)
from meshmind.neural.perceptual import (
    available_perceptual_backends,
    check_image_similarity,
    compute_chamfer_distance,
)
from meshmind.neural.prop_sheet import PropCell, slice_prop_sheet
from meshmind.neural.registry import BUILTIN_BACKENDS, NeuralRegistry, create_default_registry
from meshmind.neural.subprocess_adapter import SubprocessNeuralAdapter
from meshmind.neural.views import VIEWS, split_views

__all__ = [
    "ALLOWED_BG_REMOVERS",
    "BLOCKED_BG_REMOVERS",
    "BUILTIN_BACKENDS",
    "BackendLicenseInfo",
    "BackendSpec",
    "NeuralAdapter",
    "NeuralRegistry",
    "NeuralRequest",
    "NeuralResult",
    "PropCell",
    "SubprocessNeuralAdapter",
    "VIEWS",
    "available_perceptual_backends",
    "check_image_similarity",
    "compute_chamfer_distance",
    "create_default_registry",
    "slice_prop_sheet",
    "split_views",
    "validate_background_remover",
]
