"""Skeleton, weights and clips of an exported GLB, read without Blender.

It measures what a file can prove. How the body looks when it bends still needs poses and eyes.
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import Any

from meshmind.blender_worker.bone_roles import REQUIRED
from meshmind.blender_worker.bone_roles import roles as _roles
from meshmind.blender_worker.bone_roles import side as _side
from meshmind.gltf_check import read_glb_json
from meshmind.schemas import ValidationIssue

COMPONENTS = {5120: ("b", 127), 5121: ("B", 255), 5122: ("h", 32767), 5123: ("H", 65535), 5125: ("I", 1), 5126: ("f", 1)}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
MAX_INFLUENCES = 4
LOOP_NAME = re.compile(r"idle|walk|run|jog|sprint|swim|crawl|loop|cycle", re.IGNORECASE)
LOOP_GAP_DEGREES = 2.0
LOOP_GAP_M = 0.01


class _Glb:
    def __init__(self, path: Path) -> None:
        _, _, self.doc = read_glb_json(path)
        data = Path(path).read_bytes()
        start = 20 + struct.unpack_from("<I", data, 12)[0]
        size = struct.unpack_from("<I", data, start)[0] if len(data) >= start + 8 else 0
        self.binary = data[start + 8:start + 8 + size]

    def rows(self, index: int) -> list[tuple]:
        accessor = self.doc["accessors"][index]
        if "sparse" in accessor or "bufferView" not in accessor:
            raise ValueError("sparse accessor")
        letter, top = COMPONENTS[accessor["componentType"]]
        width = WIDTHS[accessor["type"]]
        view = self.doc["bufferViews"][accessor["bufferView"]]
        if "extensions" in view:
            raise ValueError("compressed buffer")
        row = struct.Struct(f"<{width}{letter}")
        stride = view.get("byteStride", row.size)
        offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        rows = [row.unpack_from(self.binary, offset + stride * i) for i in range(accessor["count"])]
        if accessor.get("normalized"):
            return [tuple(v / top for v in r) for r in rows]
        return rows


def _issue(code: str, severity: str, message: str, name: str | None = None, layer: str = "rig") -> ValidationIssue:
    return ValidationIssue(code=code, layer=layer, severity=severity, message=message, object_name=name)  # type: ignore[arg-type]


def _names(items: list[str], limit: int = 6) -> str:
    return ", ".join(items[:limit]) + (f" and {len(items) - limit} more" if len(items) > limit else "")


def _check_weights(glb: _Glb, name: str, mesh: dict, joints: list[int], used: set[int]) -> tuple[dict, list[ValidationIssue]]:
    vertices = missing = wrong_sum = negative = repeated = over = 0
    most = 0
    for primitive in mesh.get("primitives", []):
        attributes = primitive.get("attributes", {})
        sets = [n for n in range(8) if f"JOINTS_{n}" in attributes and f"WEIGHTS_{n}" in attributes]
        if not sets:
            count = glb.doc["accessors"][attributes["POSITION"]]["count"]
            vertices += count
            missing += count
            continue
        columns = [(glb.rows(attributes[f"JOINTS_{n}"]), glb.rows(attributes[f"WEIGHTS_{n}"])) for n in sets]
        for i in range(len(columns[0][0])):
            pairs = [p for bones, weights in columns for p in zip(bones[i], weights[i]) if p[1]]
            vertices += 1
            most = max(most, len(pairs))
            over += len(pairs) > MAX_INFLUENCES
            negative += any(w < 0 for _, w in pairs)
            repeated += len({b for b, _ in pairs}) < len(pairs)
            used.update(joints[b] for b, _ in pairs if b < len(joints))
            total = sum(w for _, w in pairs)
            if total <= 1e-6:
                missing += 1
            elif abs(total - 1.0) > 0.005:
                wrong_sum += 1
    issues = []
    for count, code, severity, text in (
        (missing, "RIG_WEIGHT_MISSING", "error", "without weight: they stay behind when the body moves"),
        (negative, "RIG_WEIGHT_NEGATIVE", "error", "with a negative weight"),
        (wrong_sum, "RIG_WEIGHT_SUM", "error", "whose weights do not add up to 1: normalize them"),
        (over, "RIG_INFLUENCES", "warning", f"moved by more than {MAX_INFLUENCES} bones: the engine drops the extra ones"),
        (repeated, "RIG_WEIGHT_REPEATED", "warning", "that name the same bone twice"),
    ):
        if count:
            issues.append(_issue(code, severity, f"'{name}' has {count} of {vertices} vertices {text}.", name))
    return {"vertices": vertices, "max_influences": most, "blend_shapes": len(mesh.get("primitives", [{}])[0].get("targets", []))}, issues


def _angle(a: tuple, b: tuple) -> float:
    dot = abs(sum(x * y for x, y in zip(a, b)))
    size = math.sqrt(sum(x * x for x in a) * sum(x * x for x in b)) or 1.0
    return math.degrees(2 * math.acos(min(1.0, dot / size)))


def _check_clips(
    glb: _Glb, joints: set[int], roots: set[int], looping: list[str] | None, humanoid: bool
) -> tuple[list[dict], set[int], list[ValidationIssue]]:
    nodes, clips, moved, issues, seen = glb.doc.get("nodes", []), [], set(), [], set()
    for index, clip in enumerate(glb.doc.get("animations", [])):
        name = clip.get("name") or ""
        if not name or name in seen:
            issues.append(_issue("ANIM_NAME", "warning", f"Clip {index} has {'the name of another clip' if name else 'no name'}: the engine cannot tell them apart.", name or None, "animation"))
        seen.add(name)
        loops = name in looping if looping is not None else bool(LOOP_NAME.search(name))
        duration, gaps, scaled = 0.0, [], []
        for channel in clip.get("channels", []):
            target, sampler = channel["target"], clip["samplers"][channel["sampler"]]
            node, path = target.get("node"), target.get("path")
            if node is None:
                continue
            moved.add(node)
            times = glb.rows(sampler["input"])
            duration = max(duration, times[-1][0] - times[0][0])
            if path == "weights":
                continue
            values = glb.rows(sampler["output"])
            if sampler.get("interpolation") == "CUBICSPLINE":
                values = values[1::3]  # tangent, value, tangent
            bone = nodes[node].get("name", f"node_{node}")
            if path == "scale" and node in joints and any(abs(v - 1) > 0.01 for row in values for v in row):
                scaled.append(bone)
            if not loops or path == "scale":
                continue
            if path == "rotation":
                gap = _angle(values[0], values[-1])
                if gap > LOOP_GAP_DEGREES:
                    gaps.append(f"{bone} {gap:.0f} degrees")
            elif node not in roots and math.dist(values[0], values[-1]) > LOOP_GAP_M:
                gaps.append(f"{bone} {math.dist(values[0], values[-1]) * 100:.0f} cm")
        if gaps:
            issues.append(_issue("ANIM_LOOP_GAP", "warning", f"Clip '{name}' should loop, but its last frame differs from the first: {_names(gaps, 4)}.", name, "animation"))
        if scaled and humanoid:
            issues.append(_issue("ANIM_SCALE", "warning", f"Clip '{name}' scales bones ({_names(sorted(set(scaled)), 4)}), which a Humanoid ignores.", name, "animation"))
        clips.append({"name": name, "seconds": round(duration, 3), "channels": len(clip.get("channels", [])), "checked_as_loop": loops})
    return clips, moved, issues


def inspect_rig(path: Path, *, humanoid: bool = False, looping_clips: list[str] | None = None) -> dict[str, Any]:
    """Skeletons, weights, moving parts and clips of a GLB, with what is wrong in them."""
    glb = _Glb(Path(path))
    nodes = glb.doc.get("nodes", [])
    label = [n.get("name", f"node_{i}") for i, n in enumerate(nodes)]
    parent = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    skins = glb.doc.get("skins", [])
    joints = {j for skin in skins for j in skin["joints"]}
    roots = {j for j in joints if parent.get(j) not in joints}
    issues: list[ValidationIssue] = []
    unread: list[str] = []
    meshes, used = {}, set()
    for i, node in enumerate(nodes):
        if "skin" not in node or "mesh" not in node:
            continue
        try:
            meshes[label[i]], found = _check_weights(glb, label[i], glb.doc["meshes"][node["mesh"]], skins[node["skin"]]["joints"], used)
            issues += found
        except (ValueError, KeyError, struct.error) as exc:
            unread.append(f"weights of {label[i]} ({exc})")

    names = [label[j] for j in sorted(joints)]
    if len(roots) > 1:
        issues.append(_issue("RIG_ROOTS", "warning", f"The skeleton has {len(roots)} roots ({_names([label[j] for j in sorted(roots)])}): engines expect one."))
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        issues.append(_issue("RIG_BONE_NAME", "warning", f"Bones with the same name: {_names(repeated)}."))
    sided: dict[str, dict[str, int]] = {}
    for name in names:
        side, rest = _side(name)
        if side:
            # Exporters add numbers of their own to the names, so the bones of a chain are only counted.
            count = sided.setdefault(rest, {"left": 0, "right": 0})
            count[side] += 1
    alone = sorted(f"{k} ({v['left']} left, {v['right']} right)" for k, v in sided.items() if v["left"] != v["right"])
    if alone:
        issues.append(_issue("RIG_SIDES", "warning", f"Bones without the same bone on the other side: {_names(alone)}."))
    scaled = sorted(label[j] for j in joints if any(abs(s - 1) > 0.001 for s in nodes[j].get("scale", [1, 1, 1])))
    if scaled:
        issues.append(_issue("RIG_JOINT_SCALE", "warning", f"Bones with a scale other than 1: {_names(scaled)}. Apply the scale before binding."))
    missing = []
    if humanoid:
        missing = sorted(REQUIRED - set(_roles({label[j]: label[parent[j]] if parent.get(j) in joints else None for j in joints}).values()))
        if missing:
            issues.append(_issue("RIG_HUMANOID", "warning", f"Humanoid bones not recognized by name: {_names(missing, 15)}. Rename them, or map them by hand in Unity."))

    clips, moved = [], set()
    try:
        clips, moved, found = _check_clips(glb, joints, roots, looping_clips, humanoid)
        issues += found
    except (ValueError, KeyError, struct.error) as exc:
        unread.append(f"clips ({exc})")
    unknown = sorted(set(looping_clips or []) - {c["name"] for c in clips})
    if unknown:
        issues.append(_issue("ANIM_MISSING", "error", f"Clips asked for that are not in the file: {_names(unknown)}.", layer="animation"))
    not_checked = ["deformation in extreme poses"] if meshes else []
    if len(meshes) > 1:
        not_checked.append("one mesh crossing another, such as clothes and body")
    return {
        "path": str(path),
        "has_skeleton": bool(joints),
        "bones": len(joints),
        "bones_without_weight": sorted(label[j] for j in joints - used) if used else [],
        "humanoid_bones_missing": missing,
        "skinned_meshes": meshes,
        "moving_parts": sorted(label[n] for n in moved - joints),
        "clips": clips,
        "issues": [i.to_dict() for i in issues],
        "passed": not any(i.severity == "error" for i in issues),
        "not_checked": not_checked + unread,
    }
