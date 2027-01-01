"""Automated Quality Gate for MeshMind profiles (`games_pc` baseline)."""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import Any

from meshmind.geometry_qa import COLLISION_PREFIXES, evaluate_advanced_geometry_issues
from meshmind.gltf_check import GltfFormatError, inspect_glb
from meshmind.profiles import Profile, load_profile
from meshmind.rig_check import inspect_rig
from meshmind.schemas import QualityReport, ValidationIssue

BLENDER_NUMERIC_SUFFIX_RE = re.compile(r"\.\d{3}$")
LOD_SUFFIX_RE = re.compile(r"_LOD(\d+)$")
HIGH_POLY_RE = re.compile(r"_(high|hp)$", re.IGNORECASE)
UV_TOLERANCE = 0.001
# How many triangles a character has is a choice of the game. The profile only suggests.
OPEN_BUDGETS = {"character", "boss"}


def validate_name(name: str, profile: Profile, *, kind: str = "static_mesh") -> list[ValidationIssue]:
    rules = profile.naming
    issues: list[ValidationIssue] = []
    max_len = int(rules.get("max_length", 63))
    if len(name) > max_len:
        issues.append(
            ValidationIssue(
                code="NAME_TOO_LONG",
                layer="naming",
                severity="error",
                object_name=name,
                message=f"Name '{name}' exceeds {max_len} chars ({len(name)}).",
            )
        )
    if rules.get("ascii_only", True) and not name.isascii():
        issues.append(
            ValidationIssue(
                code="NAME_NON_ASCII",
                layer="naming",
                severity="error",
                object_name=name,
                message=f"Name '{name}' must contain only ASCII characters.",
            )
        )
    if rules.get("forbid_spaces", True) and " " in name:
        issues.append(
            ValidationIssue(
                code="NAME_HAS_SPACE",
                layer="naming",
                severity="error",
                object_name=name,
                message=f"Name '{name}' must not contain spaces.",
            )
        )
    if rules.get("forbid_blender_suffix", True) and BLENDER_NUMERIC_SUFFIX_RE.search(name):
        issues.append(
            ValidationIssue(
                code="NAME_BLENDER_SUFFIX",
                layer="naming",
                severity="error",
                object_name=name,
                message=f"Name '{name}' has a Blender duplicate suffix (e.g. .001).",
            )
        )
    prefix = rules.get("prefixes", {}).get(kind)
    if prefix and not name.startswith(prefix):
        issues.append(
            ValidationIssue(
                code="NAME_MISSING_PREFIX",
                layer="naming",
                severity="warning",
                object_name=name,
                message=f"Name '{name}' should start with prefix '{prefix}' for {kind}.",
            )
        )
    return issues


def _validate_uv_bounds(obj: dict[str, Any], profile: Profile) -> list[ValidationIssue]:
    low, high = obj.get("uv_min"), obj.get("uv_max")
    if low is None or high is None:
        return []
    if obj.get("open_surface") == "fur":
        return []  # each tuft takes one color of the skin, and may repeat it
    if obj.get("uv_area", 1.0) <= 1e-9:
        return [
            ValidationIssue(
                code="UV_COLLAPSED",
                layer="uv",
                severity="error",
                object_name=str(obj.get("name")),
                message=f"The UVs of '{obj.get('name')}' have no area: run uv_unwrap_and_pack.",
            )
        ]
    lower = float(profile.uv.get("bounds_min", 0.0)) - UV_TOLERANCE
    upper = float(profile.uv.get("bounds_max", 1.0)) + UV_TOLERANCE
    if min(low) >= lower and max(high) <= upper:
        return []
    return [
        ValidationIssue(
            code="UV_OUT_OF_BOUNDS",
            layer="uv",
            severity="error",
            object_name=str(obj.get("name")),
            message=f"Object '{obj.get('name')}' has UVs outside 0-1 (min {low}, max {high}).",
        )
    ]


def _compare_with_file(meshes: list[dict[str, Any]], in_file: dict[str, int]) -> list[ValidationIssue]:
    """The scene and the file must hold the same asset, or the checks above are about another one."""
    in_file = {k: v for k, v in in_file.items() if not k.startswith(COLLISION_PREFIXES)}
    if not meshes or not in_file:
        return []
    scene = {str(o.get("name")): int(o.get("triangles", 0)) for o in meshes}
    expected = {k: v for k, v in scene.items() if k in in_file or not LOD_SUFFIX_RE.search(k) or k.endswith("_LOD0")}
    if expected == in_file:
        return []
    differ = sorted(k for k in {*expected, *in_file} if expected.get(k) != in_file.get(k))
    detail = ", ".join(f"{k}: {expected.get(k, 'absent')} in the scene, {in_file.get(k, 'absent')} in the file" for k in differ[:4])
    return [
        ValidationIssue(
            code="GLTF_SCENE_MISMATCH",
            layer="format",
            severity="error",
            message=(
                f"The GLB does not match the .blend in triangles ({detail}). Export again; if it "
                "stays, apply the modifiers, or pass object_names to validate part of the scene."
            ),
        )
    ]


def _validate_textures(obj: dict[str, Any], allowed: tuple[int, ...]) -> list[ValidationIssue]:
    images_by_material = obj.get("material_images")
    if images_by_material is None:
        return []
    name = str(obj.get("name"))
    issues = []
    flat = sorted(m for m, images in images_by_material.items() if not images)
    if flat or not images_by_material:
        issues.append(
            ValidationIssue(
                code="TEXTURE_MISSING",
                layer="pbr",
                severity="warning",
                object_name=name,
                message=(
                    f"Object '{name}' has no texture on: {', '.join(flat) or 'any material'}. "
                    "Fine for a flat-color style; otherwise run bake_pbr_maps."
                ),
            )
        )
    # The inside of a mouth made by face_create reads four flat colors from a tiny picture.
    sizes = {max(i["size"]) for images in images_by_material.values() for i in images if "_Mouth_BC" not in i["name"]}
    wrong = sorted(s for s in sizes if s not in allowed)
    if wrong:
        issues.append(
            ValidationIssue(
                code="TEXTURE_RESOLUTION",
                layer="pbr",
                severity="warning",
                object_name=name,
                message=f"Object '{name}' uses {wrong} px textures; this category expects {list(allowed)}.",
            )
        )
    return issues


def _texel_density(meshes: list[dict[str, Any]]) -> dict[str, float] | None:
    result = {}
    for obj in meshes:
        sizes = [max(i["size"]) for v in (obj.get("material_images") or {}).values() for i in v]
        if sizes and obj.get("uv_area") and not LOD_SUFFIX_RE.search(str(obj["name"]).replace("_LOD0", "")):
            result[str(obj["name"])] = round(
                estimate_texel_density_px_per_cm(obj["uv_area"], obj["world_area_m2"], max(sizes)), 2
            )
    return result or None


def validate_scene_report(
    scene_data: dict[str, Any],
    *,
    profile: Profile | None = None,
    category: str = "prop_medium",
    asset_name: str | None = None,
    glb_path: Path | None = None,
    mesh_path: Path | None = None,
    reference_mesh_path: Path | None = None,
    max_hausdorff_m: float = 0.02,
    pre_material_hash: dict[str, str] | None = None,
    strict_warnings: bool = False,
    tris_max: int | None = None,
    part_limits: dict[str, int] | None = None,
) -> QualityReport:
    """Validate Blender `scene_inspect` data (plus optional GLB file) against a profile."""
    active_profile = profile or load_profile("games_pc")
    budget = active_profile.get_budget(category)
    geo_rules = active_profile.geometry
    issues: list[ValidationIssue] = []

    meshes = [o for o in scene_data.get("objects", []) if o.get("type") == "MESH"]
    colliders = [o for o in meshes if str(o.get("name", "")).startswith(COLLISION_PREFIXES)]
    # High-poly bake sources stay in the .blend and are never exported.
    meshes = [
        o
        for o in meshes
        if o not in colliders and not HIGH_POLY_RE.search(str(o.get("name", "")))
    ]
    lod_tris: dict[int, int] = {}
    unique_materials: set[str] = set()
    checks_not_run: list[str] = ["uv_overlap"]

    if not meshes:
        issues.append(
            ValidationIssue(
                code="MESH_MISSING",
                layer="geometry",
                severity="error",
                message="The scene has no mesh to validate.",
            )
        )

    scale_tol = float(geo_rules.get("scale_tolerance", 0.001))
    rot_tol = float(geo_rules.get("rotation_tolerance_rad", 0.001))
    required_uv = str(active_profile.uv.get("required_map_name", "UVMap"))

    for obj in meshes:
        name = str(obj.get("name", "Unnamed"))
        kind = "skeletal_mesh" if name.startswith("SK_") else "static_mesh"
        issues.extend(validate_name(name, active_profile, kind=kind))

        lod_match = LOD_SUFFIX_RE.search(name)
        lod = int(lod_match.group(1)) if lod_match else 0
        if not obj.get("hidden_by_clothes"):  # the skin under the outfit is off in the game
            lod_tris[lod] = lod_tris.get(lod, 0) + int(obj.get("triangles", 0))
        for mat_name in obj.get("materials", []):
            if str(mat_name) not in unique_materials:
                unique_materials.add(str(mat_name))
                issues.extend(validate_name(str(mat_name), active_profile, kind="material"))
        if lod == 0:
            issues.extend(_validate_uv_bounds(obj, active_profile))
            issues.extend(_validate_textures(obj, budget.texture_resolutions))

        if not geo_rules.get("allow_ngons", False) and int(obj.get("ngons", 0)) > 0:
            issues.append(
                ValidationIssue(
                    code="GEO_NGONS",
                    layer="geometry",
                    severity="error",
                    object_name=name,
                    message=f"Object '{name}' has {obj['ngons']} n-gon(s).",
                )
            )
        if not geo_rules.get("allow_non_manifold", False) and int(obj.get("non_manifold_edges", 0)) > 0:
            issues.append(
                ValidationIssue(
                    code="GEO_NON_MANIFOLD",
                    layer="geometry",
                    # Decimation opens thin parts; a far level only needs to look right.
                    severity="error" if lod == 0 else "warning",
                    object_name=name,
                    message=f"Object '{name}' has {obj['non_manifold_edges']} non-manifold edge(s).",
                )
            )
        if not geo_rules.get("allow_zero_area_faces", False) and int(obj.get("zero_area_faces", 0)) > 0:
            issues.append(
                ValidationIssue(
                    code="GEO_ZERO_AREA",
                    layer="geometry",
                    severity="error",
                    object_name=name,
                    message=f"Object '{name}' has {obj['zero_area_faces']} zero-area face(s).",
                )
            )

        scale = obj.get("scale", [1.0, 1.0, 1.0])
        if geo_rules.get("require_applied_scale", True):
            if any(abs(float(s) - 1.0) > scale_tol for s in scale):
                issues.append(
                    ValidationIssue(
                        code="TRANSFORM_UNAPPLIED_SCALE",
                        layer="geometry",
                        severity="error",
                        object_name=name,
                        message=f"Object '{name}' has unapplied scale {scale}.",
                    )
                )

        rot = obj.get("rotation_euler", [0.0, 0.0, 0.0])
        if geo_rules.get("require_applied_rotation", True):
            if any(abs(float(r)) > rot_tol for r in rot):
                issues.append(
                    ValidationIssue(
                        code="TRANSFORM_UNAPPLIED_ROTATION",
                        layer="geometry",
                        severity="error",
                        object_name=name,
                        message=f"Object '{name}' has unapplied rotation {rot} (rad).",
                    )
                )

        uv_maps = list(obj.get("uv_maps", []))
        if not uv_maps:
            issues.append(
                ValidationIssue(
                    code="UV_MISSING",
                    layer="uv",
                    severity="error",
                    object_name=name,
                    message=f"Object '{name}' has no UV maps.",
                )
            )
        elif required_uv not in uv_maps:
            issues.append(
                ValidationIssue(
                    code="UV_NAME_NONSTANDARD",
                    layer="uv",
                    severity="warning",
                    object_name=name,
                    message=f"Object '{name}' lacks '{required_uv}' (found: {uv_maps}).",
                )
            )

        if pre_material_hash and name in pre_material_hash:
            current_hash = obj.get("geometry_hash")
            if current_hash and current_hash != pre_material_hash[name]:
                issues.append(
                    ValidationIssue(
                        code="GEO_HASH_CHANGED",
                        layer="geometry",
                        severity="error",
                        object_name=name,
                        message=f"Object '{name}' geometry hash changed during material/bake stage.",
                    )
                )

    # Only one level is drawn at a time, so the budget applies to LOD0, not to the sum.
    total_tris = lod_tris.get(0, 0)
    limit = budget.tris_max if tris_max is None else tris_max
    suggested = tris_max is None and category in OPEN_BUDGETS
    if total_tris > limit:
        issues.append(
            ValidationIssue(
                code="BUDGET_TRIS_EXCEEDED",
                layer="budget",
                severity="warning" if suggested else "error",
                message=(
                    f"Total triangles ({total_tris}) are above the {limit} suggested for '{category}'. "
                    "Agree on a limit with the user and pass it in tris_max."
                    if suggested
                    else f"Total triangles ({total_tris}) exceed the "
                    + (f"'{category}' budget (max {limit})." if tris_max is None else f"limit agreed for this asset ({limit}).")
                ),
            )
        )
    elif meshes and total_tris < budget.tris_min:
        issues.append(
            ValidationIssue(
                code="BUDGET_TRIS_LOW",
                layer="budget",
                severity="warning",
                message=(
                    f"Total triangles ({total_tris}) are below typical '{category}' range "
                    f"(min {budget.tris_min})."
                ),
            )
        )

    counted = {LOD_SUFFIX_RE.sub("", str(o["name"])): int(o.get("triangles", 0)) for o in meshes if not re.search(r"_LOD[1-9]\d*$", str(o["name"]))}
    for part, most in (part_limits or {}).items():
        if part not in counted:
            issues.append(ValidationIssue(code="PART_MISSING", layer="budget", severity="error", object_name=part, message=f"Part '{part}' has a limit, but is not in the scene."))
        elif counted[part] > most:
            issues.append(ValidationIssue(code="PART_TRIS_EXCEEDED", layer="budget", severity="warning", object_name=part, message=f"Part '{part}' has {counted[part]} triangles, above the {most} agreed for it."))

    if len(unique_materials) > budget.max_materials:
        issues.append(
            ValidationIssue(
                code="BUDGET_MATERIALS_EXCEEDED",
                layer="pbr",
                # Each piece of an outfit has its own.
                severity="warning" if category in OPEN_BUDGETS else "error",
                message=(
                    f"Material count ({len(unique_materials)}) exceeds '{category}' budget "
                    f"(max {budget.max_materials})."
                ),
            )
        )

    metrics: dict[str, Any] = {
        "mesh_count": len(meshes),
        "total_triangles": total_tris,
        "triangles_per_lod": {f"LOD{k}": v for k, v in sorted(lod_tris.items())},
        "collision_mesh_count": len(colliders),
        "material_count": len(unique_materials),
        "budget_tris_min": budget.tris_min,
        "budget_tris_max": limit,
        "budget_source": "suggested by the profile" if suggested else "profile" if tris_max is None else "agreed",
        "triangles_by_part": counted,
        "budget_max_materials": budget.max_materials,
    }

    if glb_path is not None:
        try:
            glb = inspect_glb(Path(glb_path))
            metrics["glb"] = glb.to_dict()
            if not glb.validator_available:
                checks_not_run.append("gltf_validator")
            issues.extend(_compare_with_file(meshes, glb.triangles_by_node))
            rig = inspect_rig(Path(glb_path))
            if rig["has_skeleton"] or rig["clips"]:
                issues.extend(ValidationIssue(**i) for i in rig["issues"])
                metrics["rig"] = {k: rig[k] for k in ("bones", "skinned_meshes", "moving_parts", "clips")}
                checks_not_run.extend(rig["not_checked"])
            has_images = any(imgs for o in meshes for imgs in (o.get("material_images") or {}).values())
            if has_images and glb.image_count == 0:
                issues.append(
                    ValidationIssue(
                        code="GLTF_TEXTURES_MISSING",
                        layer="pbr",
                        severity="error",
                        message="The .blend has textures, but the GLB carries no image.",
                    )
                )
            if glb.validator_available and glb.validator_errors > 0:
                issues.append(
                    ValidationIssue(
                        code="GLTF_VALIDATOR_ERRORS",
                        layer="format",
                        severity="error",
                        message=f"glTF-Validator reported {glb.validator_errors} error(s).",
                    )
                )
            if glb.extensions_required:
                issues.append(
                    ValidationIssue(
                        code="GLTF_EXTENSIONS_REQUIRED",
                        layer="format",
                        severity="warning",
                        message=f"GLB requires extensions: {', '.join(glb.extensions_required)}.",
                    )
                )
        except (OSError, GltfFormatError, ValueError, LookupError, TypeError, struct.error) as exc:
            issues.append(
                ValidationIssue(
                    code="GLTF_INVALID",
                    layer="format",
                    severity="error",
                    message=f"GLB inspection failed: {exc}",
                )
            )
    else:
        checks_not_run.append("glb_file")
        if any(o.get("type") == "ARMATURE" for o in scene_data.get("objects", [])):
            checks_not_run.append("rig")

    if mesh_path is not None or glb_path is not None:
        target_mesh = Path(mesh_path) if mesh_path is not None else Path(glb_path)  # type: ignore[arg-type]
        adv_issues, adv_metrics = evaluate_advanced_geometry_issues(
            mesh_path=target_mesh,
            reference_mesh_path=Path(reference_mesh_path) if reference_mesh_path else None,
            max_hausdorff_m=max_hausdorff_m,
            allow_floaters=bool(geo_rules.get("allow_floaters", False)),
        )
        issues.extend(adv_issues)
        metrics.update(adv_metrics)
        floaters = adv_metrics.get("floaters", {})
        if not floaters.get("available") or floaters.get("error"):
            checks_not_run.append("floaters")
    else:
        checks_not_run.append("floaters")

    density = _texel_density(meshes)
    if density is None:
        checks_not_run.append("texel_density")
    else:
        metrics["texel_density_px_per_cm"] = density
        lowest = float(active_profile.uv.get("texel_density_px_per_cm", {}).get("background", 0.0))
        for name, value in density.items():
            if value < lowest:
                issues.append(
                    ValidationIssue(
                        code="TEXEL_DENSITY_LOW",
                        layer="uv",
                        severity="warning",
                        object_name=name,
                        message=(
                            f"'{name}' has {value} px/cm, below the {lowest} of a background object. "
                            "Use a larger texture, or remove faces that are never seen."
                        ),
                    )
                )
    # Named, so that "passed" is never read as "everything was checked".
    metrics["checks_not_run"] = checks_not_run

    has_error = any(i.severity == "error" for i in issues)
    has_warning = any(i.severity == "warning" for i in issues)
    passed = (not has_error) and (not strict_warnings or not has_warning)

    return QualityReport(
        asset_name=asset_name or (meshes[0]["name"] if meshes else "empty_scene"),
        profile=active_profile.name,
        category=category,
        passed=passed,
        issues=issues,
        metrics=metrics,
    )


def estimate_texel_density_px_per_cm(
    uv_area: float,
    world_area_m2: float,
    texture_resolution: int,
) -> float:
    """Estimate texel density in px/cm given UV area ratio and surface area in m^2."""
    if uv_area <= 0.0 or world_area_m2 <= 0.0 or texture_resolution <= 0:
        return 0.0
    world_area_cm2 = world_area_m2 * 10_000.0
    texels = uv_area * (texture_resolution * texture_resolution)
    return math.sqrt(texels / world_area_cm2)
