"""Provenance sidecar generator (`.provenance.json`) for commercial traceability."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from meshmind import __version__

COMMERCIAL_SAFE_LICENSES = {
    "apache-2.0",
    "mit",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc0-1.0",
    "isc",
    "procedural-blender",
    "own-work",
    "nvidia-open-model",
}


# With these, the asset can be sold as long as the author is named.
CREDIT_LICENSES = {"cc-by-4.0", "cc-by-3.0"}
# Free inside a game that is sold; the file alone may not be passed on.
NO_RESALE_LICENSES = {"fab-standard", "mixamo"}
LICENSE_ALIASES = {
    "nvidia open model license": "nvidia-open-model",
    "fab standard license": "fab-standard",
    "fab standard": "fab-standard",
    "cc0": "cc0-1.0",
    "public domain": "cc0-1.0",
    "domínio público": "cc0-1.0",
    "own work": "own-work",
    "mit license": "mit",
    "apache 2.0": "apache-2.0",
    "apache license 2.0": "apache-2.0",
    "cc by 4.0": "cc-by-4.0",
    "cc-by": "cc-by-4.0",
}


def normalize_license(license_id: str) -> str:
    text = " ".join(license_id.strip().lower().split())
    return LICENSE_ALIASES.get(text, text)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ProvenanceRecord:
    asset_file: str
    asset_sha256: str
    profile: str
    category: str
    backend: str
    backend_version: str
    license: str
    commercial_safe: bool
    meshmind_version: str = __version__
    seed: int | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    upstream_generator: str | None = None
    upstream_version: str | None = None
    upstream_script_sha256: str | None = None
    sources: list[dict[str, str]] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_commercial_safe(license_id: str, explicit_override: bool | None = None) -> bool:
    if explicit_override is not None:
        return bool(explicit_override)
    return normalize_license(license_id) in COMMERCIAL_SAFE_LICENSES | CREDIT_LICENSES | NO_RESALE_LICENSES


def build_provenance(
    asset_path: Path,
    *,
    profile: str = "games_pc",
    category: str = "prop_medium",
    backend: str = "procedural_blender",
    backend_version: str = "blender-5.2-lts",
    license_id: str = "procedural-blender",
    commercial_safe: bool | None = None,
    sources: list[dict[str, str]] | None = None,
    seed: int | None = None,
    parameters: dict[str, Any] | None = None,
    upstream_generator: str | None = None,
    upstream_version: str | None = None,
    upstream_script_sha256: str | None = None,
    notes: list[str] | None = None,
) -> ProvenanceRecord:
    path = Path(asset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Asset file not found for provenance hashing: {path}")
    safe = is_commercial_safe(license_id, commercial_safe)
    default_notes = list(notes or [])
    if not is_commercial_safe(license_id):
        default_notes.append(
            f"License '{license_id}' is not known to allow commercial use. "
            "Export again with license_id once the license of every source is confirmed."
        )
    elif safe and backend == "procedural_blender" and not sources and not default_notes:
        default_notes.append(
            "Generated procedurally via isolated Blender subprocess; "
            "output 3D asset is free for commercial use."
        )
    return ProvenanceRecord(
        asset_file=path.name,
        asset_sha256=sha256_file(path),
        profile=profile,
        category=category,
        backend=backend,
        backend_version=backend_version,
        license=license_id,
        commercial_safe=safe,
        seed=seed,
        parameters=dict(parameters or {}),
        upstream_generator=upstream_generator,
        upstream_version=upstream_version,
        upstream_script_sha256=upstream_script_sha256,
        sources=list(sources or []),
        notes=default_notes,
    )


def write_provenance(record: ProvenanceRecord, sidecar_path: Path | None = None) -> Path:
    """Write `<asset>.provenance.json` next to the exported asset (or at `sidecar_path`)."""
    target = sidecar_path or Path(f"{record.asset_file}.provenance.json")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record.to_dict(), indent=2) + "\n", encoding="utf-8")
    return target


def write_provenance_for_asset(asset_path: Path, **kwargs: Any) -> Path:
    path = Path(asset_path)
    record = build_provenance(path, **kwargs)
    sidecar = path.with_suffix(path.suffix + ".provenance.json")
    return write_provenance(record, sidecar_path=sidecar)
