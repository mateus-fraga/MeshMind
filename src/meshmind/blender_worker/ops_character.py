"""Skeleton, weights, poses, clothes, fur, clips and moving parts, with no AI and no outside code.

Axes: Z up, the character looks to -Y, its left side is +X. Points are in world meters.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import bmesh  # type: ignore[import-not-found]
import bpy  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]
from mathutils import Matrix, Quaternion, Vector  # type: ignore[import-not-found]
from mathutils.bvhtree import BVHTree  # type: ignore[import-not-found]
from mathutils.kdtree import KDTree  # type: ignore[import-not-found]

import bone_roles  # type: ignore[import-not-found]
import solid as cubes  # type: ignore[import-not-found]
from ops_games_pc import (  # type: ignore[import-not-found]
    _asset_name,
    _contact_sheet,
    _ensure_single_selection,
    _get_mesh_objects,
    _get_object,
    _get_sources,
    HIDDEN_PROP,
    OPEN_PROP,
    _is_helper,
    _load_or_reset_blend,
    _lod_level,
    _make_single_user,
    _render_views,
    _save_blend,
    _set_sources,
    _world_vertices,
)

MAX_BONES = 4
TEMPLATES = ("biped", "quadruped", "bird", "chains")
SNOUT = "MeshMind_Snout"  # only while the weights are made
JOINT_PROP = "meshmind_joint"
GARMENT_PROP = "meshmind_garment"
PART_LAYER = "meshmind_part"  # bone that each vertex of a rebuilt body belongs to
PART_PROP = "meshmind_parts"
KIND_LAYER = "meshmind_kind"  # of a face: 0 is skin, the rest is inside the mouth or an eyelid

# ---------------------------------------------------------------- landmarks

SPINE = ("hips", "chest", "neck", "head", "head_top")
LEG = ("thigh_l", "knee_l", "ankle_l", "ball_l", "toe_l")
ARM = ("shoulder_l", "elbow_l", "wrist_l", "hand_l")
NEEDED = {"biped": SPINE + ARM + LEG, "quadruped": SPINE + ARM + LEG, "bird": SPINE + LEG, "chains": ()}


def _character_meshes(names: list[str] | None) -> list[Any]:
    meshes = [o for o in _get_mesh_objects(names) if not _is_helper(o.name)]
    if not meshes:
        raise ValueError("The scene has no mesh for this.")
    if any(_lod_level(o.name) for o in _get_mesh_objects() if _asset_name(o.name) in {_asset_name(m.name) for m in meshes}):
        raise ValueError("The mesh already has LODs. Make them last: rig and dress LOD0 first, and generate the LODs again.")
    return meshes


def _guess_landmarks(points: Any, template: str, cx: float) -> dict[str, list[float]]:
    """A first guess from the outline. It is a start to be corrected by whoever looks at the picture."""
    low, high = points.min(axis=0), points.max(axis=0)
    size = high - low

    def at(fx: float, y: float, fz: float) -> list[float]:
        return [round(cx + fx, 4), round(y, 4), round(float(low[2] + size[2] * fz), 4)]

    def middle(mask: Any, fallback: Any) -> Any:
        chosen = points[mask]
        return (chosen.min(axis=0) + chosen.max(axis=0)) / 2 if len(chosen) else np.array(fallback)

    left = points[:, 0] - cx
    rel = (points[:, 2] - low[2]) / size[2]
    if template == "quadruped":
        front, back = float(low[1]), float(high[1])
        length = back - front
        body = np.abs(left) < size[0] * 0.5
        foot_front = middle((rel < 0.08) & (left > 0) & (points[:, 1] < front + length * 0.55), [cx + size[0] * 0.25, front + length * 0.3, low[2]])
        foot_back = middle((rel < 0.08) & (left > 0) & (points[:, 1] >= front + length * 0.55), [cx + size[0] * 0.25, back - length * 0.25, low[2]])
        trunk = middle(body & (rel > 0.35) & (rel < 0.8), [cx, front + length * 0.5, low[2] + size[2] * 0.6])
        fx, fy = float(foot_front[0] - cx), float(foot_front[1])
        hx, hy = float(foot_back[0] - cx), float(foot_back[1])
        top = float((trunk[2] - low[2]) / size[2])
        tip = points[points[:, 1] < front + length * 0.04]
        snout = float((np.median(tip[:, 2]) - low[2]) / size[2]) if len(tip) else 0.8
        return {
            "hips": at(0, hy - length * 0.03, top + 0.06), "chest": at(0, fy + length * 0.06, top + 0.06),
            "neck": at(0, fy - length * 0.06, top + 0.12), "head": at(0, front + length * 0.18, (snout + 0.86) / 2),
            "head_top": at(0, front + length * 0.03, snout),
            "shoulder_l": at(fx * 0.8, fy, top), "elbow_l": at(fx, fy + length * 0.03, top * 0.62),
            "wrist_l": at(fx, fy + length * 0.01, top * 0.28), "hand_l": at(fx, fy - length * 0.01, 0.02),
            "thigh_l": at(hx * 0.8, hy - length * 0.03, top), "knee_l": at(hx, hy - length * 0.05, top * 0.62),
            "ankle_l": at(hx, hy + length * 0.04, top * 0.36), "ball_l": at(hx, hy + length * 0.01, 0.06), "toe_l": at(hx, hy - length * 0.02, 0.015),
        }
    foot = middle((rel < 0.05) & (left > size[0] * 0.01), [cx + size[0] * 0.1, (low[1] + high[1]) / 2, low[2]])
    fx, fy = float(foot[0] - cx), float(foot[1])

    def depth(fz: float, near: float, reach: float, fallback: float) -> float:
        """The middle of the body, front to back, at a height: the median, so that a tail does not pull it."""
        ring = points[(np.abs(rel - fz) < 0.02) & (np.abs(left - near) < reach)]
        return float(np.median(ring[:, 1])) if len(ring) > 8 else fallback

    torso = size[2] * 0.12
    chest = depth(0.68, 0, torso, fy)
    neck = depth(0.82, 0, torso, chest)
    sole = points[(rel < 0.05) & (left > 0)]
    toe_y = float(sole[:, 1].min()) if len(sole) else fy - size[2] * 0.08
    heel_y = float(sole[:, 1].max()) if len(sole) else fy + size[2] * 0.05
    ankle_y = depth(0.09, fx, size[2] * 0.06, heel_y + (toe_y - heel_y) * 0.25)
    floor = 0.015
    out = {
        "hips": at(0, chest, 0.53), "chest": at(0, chest, 0.68), "neck": at(0, neck, 0.8), "head": at(0, neck, 0.85),
        "head_top": at(0, neck, 0.98),
        "thigh_l": at(fx * 0.9, chest, 0.5), "knee_l": at(fx, depth(0.28, fx, size[2] * 0.08, chest) - size[2] * 0.008, 0.28),
        "ankle_l": at(fx, ankle_y, 0.06), "ball_l": at(fx, heel_y + (toe_y - heel_y) * 0.7, floor), "toe_l": at(fx, toe_y, floor),
    }
    if template == "biped":
        side = (left > fx * 1.8) & (rel > 0.3)
        tip = points[side][np.argmax(left[side])] if side.any() else points[np.argmax(left)]
        shoulder = np.array(at(max(fx * 1.25, size[2] * 0.09), chest, 0.76))
        for name, share in (("shoulder_l", 0.0), ("elbow_l", 0.45), ("wrist_l", 0.84), ("hand_l", 1.0)):
            point = shoulder + (tip - shoulder) * share
            ring = points[side & (np.abs(left - (point[0] - cx)) < size[2] * 0.015)]
            if 0 < share < 1 and len(ring) > 8:
                point = np.array([point[0], np.median(ring[:, 1]), np.median(ring[:, 2])])
            out[name] = [round(float(v), 4) for v in point]
        out["elbow_l"][1] = round(out["elbow_l"][1] + size[2] * 0.008, 4)  # a slight bend, so that IK knows the side
    return out


def _all_landmarks(params: dict[str, Any], template: str, points: Any) -> tuple[dict[str, Vector], list[str]]:
    given = {str(k).lower(): v for k, v in (params.get("landmarks") or {}).items()}
    known = set(NEEDED[template]) | {n[:-2] + "_r" for n in NEEDED[template] if n.endswith("_l")}
    wrong = sorted(set(given) - known)
    if wrong:
        raise ValueError(f"Unknown landmarks for '{template}': {', '.join(wrong)}. Known: {', '.join(sorted(known))}.")
    center = _center(points, given)
    guess = _guess_landmarks(points, template, center) if template != "chains" else {}
    marks, guessed = {}, []
    for name in NEEDED[template]:
        if name in given:
            marks[name] = Vector(given[name])
        elif name.endswith("_l") and name[:-2] + "_r" in given:
            point = Vector(given[name[:-2] + "_r"])
            marks[name] = Vector((2 * center - point.x, point.y, point.z))
        else:
            marks[name] = Vector(guess[name])
            guessed.append(name)
    for name in [n for n in marks if n.endswith("_l")]:
        other = name[:-2] + "_r"
        point = marks[name]
        marks[other] = Vector(given[other]) if other in given else Vector((2 * center - point.x, point.y, point.z))
    return marks, guessed


def _bones_of(template: str, m: dict[str, Vector]) -> list[tuple[str, str | None, Vector, Vector]]:
    """(name, parent, head, tail), parents first."""
    if template == "chains":
        return []
    middle = m["hips"].lerp(m["chest"], 0.5)
    bones = [
        ("Hips", "Root", m["hips"], middle), ("Spine", "Hips", middle, m["chest"]),
        ("Chest", "Spine", m["chest"], m["neck"]), ("Neck", "Chest", m["neck"], m["head"]),
        ("Head", "Neck", m["head"], m["head_top"]),
    ]
    for low, tag in (("l", "L"), ("r", "R")):
        get = lambda name: m[f"{name}_{low}"]  # noqa: E731, B023
        if template != "bird":
            arm = ("FrontUpperLeg", "FrontLowerLeg", "FrontFoot") if template == "quadruped" else ("UpperArm", "LowerArm", "Hand")
            inner = m["neck"].lerp(get("shoulder"), 0.25)
            bones += [
                (f"Shoulder_{tag}", "Chest", inner, get("shoulder")),
                (f"{arm[0]}_{tag}", f"Shoulder_{tag}", get("shoulder"), get("elbow")),
                (f"{arm[1]}_{tag}", f"{arm[0]}_{tag}", get("elbow"), get("wrist")),
                (f"{arm[2]}_{tag}", f"{arm[1]}_{tag}", get("wrist"), get("hand")),
            ]
        bones += [
            (f"UpperLeg_{tag}", "Hips", get("thigh"), get("knee")),
            (f"LowerLeg_{tag}", f"UpperLeg_{tag}", get("knee"), get("ankle")),
            (f"Foot_{tag}", f"LowerLeg_{tag}", get("ankle"), get("ball")),
            (f"Toe_{tag}", f"Foot_{tag}", get("ball"), get("toe")),
        ]
    return bones


def _along(points: list[Vector], count: int) -> list[Vector]:
    """count + 1 points at equal distances over a line of points."""
    steps = [0.0]
    for a, b in zip(points, points[1:]):
        steps.append(steps[-1] + (b - a).length)
    if steps[-1] < 1e-6:
        raise ValueError("A chain needs two points apart from each other.")
    out = []
    for i in range(count + 1):
        want, k = steps[-1] * i / count, 1
        while k < len(steps) - 1 and steps[k] < want:
            k += 1
        span = steps[k] - steps[k - 1]
        out.append(points[k - 1].lerp(points[k], (want - steps[k - 1]) / span if span else 0.0))
    return out


def _chain_bones(chains: list[dict[str, Any]], center: float) -> list[tuple[str, str | None, Vector, Vector]]:
    bones = []
    for chain in chains:
        name, points = str(chain["name"]), [Vector(p) for p in chain["points"]]
        count = int(chain.get("bones", max(1, len(points) - 1)))
        if not 1 <= count <= 64:
            raise ValueError(f"Chain '{name}': bones has to be from 1 to 64.")
        parent = str(chain.get("parent", "Root"))
        sides = [("_L", 1), ("_R", -1)] if chain.get("mirror") else [("", 1)]
        for tag, flip in sides:
            line = [Vector((center + (p.x - center) * flip, p.y, p.z)) for p in points]
            line = _along(line, count)
            before = re.sub(r"_L$", tag, parent) if tag else parent
            for i in range(count):
                bone = f"{name}{i + 1:02d}{tag}" if count > 1 else f"{name}{tag}"
                bones.append((bone, before, line[i], line[i + 1]))
                before = bone
    return bones


def _points_outside(points: dict[str, Any], meshes: list[Any], tall: float, chains: list[dict[str, Any]]) -> dict[str, float]:
    """Points of the skeleton that are in the air, and how far from the skin, in meters."""
    corners, trees = [], []
    for obj in meshes:
        world = _world_vertices(obj)
        obj.data.calc_loop_triangles()
        index = np.empty(len(obj.data.loop_triangles) * 3, dtype=np.int64)
        obj.data.loop_triangles.foreach_get("vertices", index)
        corners.append(world[index.reshape(-1, 3)])
        trees.append(BVHTree.FromPolygons([Vector(p) for p in world], index.reshape(-1, 3).tolist(), epsilon=0.0))
    triangles = np.concatenate(corners)
    tips = {"head_top", "hand_l", "hand_r", "toe_l", "toe_r"} | {f"{c['name']}, point {len(c['points'])}" for c in chains}
    spin = math.pi * (3 - math.sqrt(5))
    ways = [Vector((math.cos(i * spin) * math.sqrt(1 - z * z), math.sin(i * spin) * math.sqrt(1 - z * z), z)) for i in range(64) for z in [1 - (i + 0.5) / 32]]
    out = {}
    for name, point in points.items():
        gap = min(tree.find_nearest(Vector(point))[3] for tree in trees)
        # On the skin is fine, and a tip may pass it a little: it only gives the direction of the last bone.
        if gap < tall * (0.025 if name in tips else 0.012):
            continue
        a, b, c = (triangles[:, i] - np.array(point, dtype=float) for i in range(3))
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        over = np.einsum("ij,ij->i", a, np.cross(b, c))
        under = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb
        turns = abs(float(2 * np.arctan2(over, under).sum() / (4 * math.pi)))
        # Two tests, because a draft may have holes, or a second wall inside that confuses the first one.
        free = sum(all(tree.ray_cast(Vector(point), way)[0] is None for tree in trees) for way in ways) / len(ways)
        if turns < 0.5 and free > 0.12:
            out[name] = round(gap, 4)
    return out


def _stop_outside(params: dict[str, Any], marks: dict[str, Vector], chains: list[dict[str, Any]], meshes: list[Any], tall: float) -> None:
    spots = dict(marks)
    for chain in chains:
        spots.update({f"{chain['name']}, point {i + 1}": Vector(p) for i, p in enumerate(chain["points"])})
    allowed = set(params.get("allow_outside") or [])
    found = {k: v for k, v in _points_outside(spots, meshes, tall, chains).items() if k not in allowed and k.split(",")[0] not in allowed}
    if found:
        far = ", ".join(f"{k} ({v * 100:.1f} cm)" for k, v in sorted(found.items(), key=lambda x: -x[1]))
        raise ValueError(
            f"Nothing was made: these points of the skeleton are outside the body: {far}. Show the picture of rig_landmarks to the user, "
            "correct them, and call again. Only for a part that really has no mesh there, and after the user agrees, name it in allow_outside."
        )


def op_rig_landmarks(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    template = _template(params)
    meshes = _character_meshes(params.get("object_names"))
    points = np.concatenate([_world_vertices(o) for o in meshes])
    marks, guessed = _all_landmarks(params, template, points)
    size = float(np.ptp(points[:, 2]))
    dots = []
    spots = {**marks, **{f"{c['name']}, point {i + 1}": Vector(p) for c in params.get("chains") or [] for i, p in enumerate(c["points"])}}
    outside = _points_outside(spots, meshes, size, params.get("chains") or [])
    dots += [(spots[name], size * 0.022, (1.0, 0.0, 1.0)) for name in outside]
    for name, point in marks.items():
        color = (0.1, 0.4, 1.0) if name.endswith("_l") else (1.0, 0.25, 0.1) if name.endswith("_r") else (0.1, 0.9, 0.2)
        dots.append((point, size * 0.012, color))
    lines = [(head, tail) for _, _, head, tail in _bones_of(template, marks) + _chain_bones(params.get("chains") or [], _center(points, params.get("landmarks")))]
    images = _draw_skeleton(params, meshes, dots, lines, size)
    return {
        "template": template,
        "landmarks": {k: [round(float(x), 4) for x in v] for k, v in marks.items() if not k.endswith("_r") or k in (params.get("landmarks") or {})},
        "guessed": guessed,
        "outside_the_body_m": outside,
        **images,
        "next": "Open the picture. Points in outside_the_body_m have a large pink dot, and rig_create stops while there is one. "
        "Correct the points that are out of place and call again with landmarks. "
        "Show it to the user, and only then call rig_create with the same landmarks.",
    }


def _center(points: Any, given: dict[str, Any] | None = None) -> float:
    """The x of the plane between left and right. The box is no guide: a sword in one hand moves it."""
    spine = [float(p[0]) for name, p in (given or {}).items() if str(name).lower() in SPINE]
    if spine:
        return float(np.median(spine))
    box, middle = float(points[:, 0].min() + points[:, 0].max()) / 2, float(np.median(points[:, 0]))
    return box if abs(box - middle) < float(np.ptp(points[:, 0])) * 0.02 else middle


def _middle_of(body: Any, armature: Any) -> float:
    hips = _role_bones(armature).get("hips")
    return float((armature.matrix_world @ hips[0].head_local).x) if hips else _center(_world_vertices(body))


def _template(params: dict[str, Any]) -> str:
    template = str(params.get("template", "biped")).lower()
    if template not in TEMPLATES:
        raise ValueError(f"Unknown template '{template}'. Available: {', '.join(TEMPLATES)}.")
    return template


def _flat(name: str, color: tuple[float, float, float], alpha: float = 1.0) -> Any:
    mat = bpy.data.materials.new(name)
    tree = mat.node_tree
    tree.nodes.clear()
    out, glow = tree.nodes.new("ShaderNodeOutputMaterial"), tree.nodes.new("ShaderNodeEmission")
    glow.inputs["Color"].default_value = (*color, 1.0)
    if alpha >= 1.0:
        tree.links.new(glow.outputs[0], out.inputs[0])
        return mat
    clear, mix, shade = tree.nodes.new("ShaderNodeBsdfTransparent"), tree.nodes.new("ShaderNodeMixShader"), tree.nodes.new("ShaderNodeBsdfDiffuse")
    shade.inputs["Color"].default_value = (*color, 1.0)
    mix.inputs[0].default_value = alpha
    tree.links.new(clear.outputs[0], mix.inputs[1])
    tree.links.new(shade.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs[0])
    return mat


def _draw_skeleton(params: dict[str, Any], meshes: list[Any], dots: list, lines: list, size: float) -> dict[str, Any]:
    """The body see-through, with the bones and points inside. Nothing of it stays in the file."""
    extra, slots, materials = [], [], {}
    ghost = _flat("MeshMind_Ghost", (0.6, 0.6, 0.62), 0.28)
    for obj in meshes:
        old = list(obj.data.materials)
        slots.append((obj, old))
        if not old:
            obj.data.materials.append(ghost)
        for i in range(len(old)):
            obj.data.materials[i] = ghost
    def add(bm: Any, color: tuple[float, float, float]) -> None:
        data = bpy.data.meshes.new("MeshMind_Mark")
        bm.to_mesh(data)
        bm.free()
        if color not in materials:
            materials[color] = _flat("MeshMind_Mark", color)
        data.materials.append(materials[color])
        obj = bpy.data.objects.new("MeshMind_Mark", data)
        bpy.context.collection.objects.link(obj)
        extra.append(obj)

    for point, radius, color in dots:
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius, matrix=Matrix.Translation(point))
        add(bm, color)
    for head, tail in lines:
        bm, length = bmesh.new(), (tail - head).length
        turn = (tail - head).to_track_quat("Z", "Y").to_matrix().to_4x4()
        place = Matrix.Translation(head.lerp(tail, 0.5)) @ turn
        bmesh.ops.create_cone(bm, segments=6, radius1=size * 0.008, radius2=size * 0.002, depth=length, matrix=place)
        add(bm, (1.0, 0.85, 0.1))
    try:
        result = _render_views({
            **params, "object_names": [o.name for o in meshes] + [o.name for o in extra], "mode": "lit",
            "angles_deg": params.get("angles_deg", [270, 0]), "resolution": params.get("resolution", [640, 640]),
            "elevation": 0.0, "name": "skeleton",
        })
        return {"images": result["images"], "contact_sheet": result["contact_sheet"]}
    finally:
        for obj in extra:
            bpy.data.objects.remove(obj)
        for obj, old in slots:
            for i, mat in enumerate(old):
                obj.data.materials[i] = mat
            if not old:
                obj.data.materials.clear()


# ---------------------------------------------------------------- weights

def _bone_groups(obj: Any, armature: Any) -> dict[int, str]:
    deform = {b.name for b in armature.data.bones if b.use_deform}
    return {g.index: g.name for g in obj.vertex_groups if g.name in deform}


def _read_weights(obj: Any, names: list[str]) -> Any:
    column = {name: i for i, name in enumerate(names)}
    groups = {g.index: column[g.name] for g in obj.vertex_groups if g.name in column}
    out = np.zeros((len(obj.data.vertices), len(names)), dtype=np.float64)
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group in groups:
                out[v.index, groups[g.group]] = g.weight
    return out


def _limit(weights: Any, count: int = MAX_BONES) -> Any:
    if weights.shape[1] > count:
        drop = np.argsort(weights, axis=1)[:, :-count]
        np.put_along_axis(weights, drop, 0.0, axis=1)
    weights[weights < 1e-4] = 0.0
    total = weights.sum(axis=1, keepdims=True)
    return np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)


def _write_weights(obj: Any, names: list[str], weights: Any) -> None:
    for name in names:
        old = obj.vertex_groups.get(name)
        if old is not None:
            obj.vertex_groups.remove(old)
    for i, name in enumerate(names):
        used = np.nonzero(weights[:, i])[0]
        if len(used):
            group = obj.vertex_groups.new(name=name)
            for v in used:
                group.add([int(v)], float(weights[v, i]), "REPLACE")


def _edges(obj: Any) -> Any:
    out = np.empty(len(obj.data.edges) * 2, dtype=np.int64)
    obj.data.edges.foreach_get("vertices", out)
    return out.reshape(-1, 2)


def _islands(count: int, edges: Any) -> Any:
    """The loose part each vertex belongs to."""
    label = np.arange(count)
    while True:
        low = np.minimum(label[edges[:, 0]], label[edges[:, 1]])
        before = label.copy()
        np.minimum.at(label, edges[:, 0], low)
        np.minimum.at(label, edges[:, 1], low)
        label = label[label]
        if (label == before).all():
            return label


def _spread(weights: Any, known: Any, edges: Any, points: Any, passes: int = 400) -> Any:
    """Fill the vertices that are not known from their neighbors, smoothly; loose ones from the nearest."""
    weights = weights.copy()
    weights[~known] = 0.0
    if not known.any():
        return weights
    done = known.copy()
    while not done.all():  # a first value, ring by ring
        gain, hits = np.zeros_like(weights), np.zeros(len(weights))
        for a, b in ((0, 1), (1, 0)):
            ok = done[edges[:, b]] & ~done[edges[:, a]]
            np.add.at(gain, edges[ok, a], weights[edges[ok, b]])
            np.add.at(hits, edges[ok, a], 1)
        new = hits > 0
        if not new.any():
            tree = KDTree(int(done.sum()))
            for i in np.nonzero(done)[0]:
                tree.insert(points[i], int(i))
            tree.balance()
            for i in np.nonzero(~done)[0]:
                weights[i] = weights[tree.find(points[i])[1]]
            break
        weights[new] = gain[new] / hits[new, None]
        done |= new
    degree = np.maximum(np.bincount(edges.ravel(), minlength=len(weights)), 1)[:, None]
    free = ~known
    for _ in range(passes if free.any() else 0):
        around = np.zeros_like(weights)
        np.add.at(around, edges[:, 0], weights[edges[:, 1]])
        np.add.at(around, edges[:, 1], weights[edges[:, 0]])
        moved = (around / degree)[free]
        change = float(np.abs(moved - weights[free]).max())
        weights[free] = moved
        if change < 1e-4:
            break
    return weights


def _bind(obj: Any, armature: Any) -> None:
    world = obj.matrix_world.copy()
    for mod in [m for m in obj.modifiers if m.type == "ARMATURE"]:
        obj.modifiers.remove(mod)
    obj.parent = armature
    obj.matrix_parent_inverse = armature.matrix_world.inverted()
    obj.matrix_world = world
    obj.modifiers.new("Armature", "ARMATURE").object = armature


def _near_bones(points: Any, armature: Any, names: list[str]) -> Any:
    """Weights by distance to each bone, for a mesh that the automatic ones refuse."""
    out = np.zeros((len(points), len(names)))
    for i, name in enumerate(names):
        bone = armature.data.bones[name]
        a = np.array(armature.matrix_world @ bone.head_local)
        b = np.array(armature.matrix_world @ bone.tail_local)
        line = b - a
        share = np.clip(((points - a) @ line) / max(float(line @ line), 1e-12), 0, 1)
        gap = np.linalg.norm(points - (a + share[:, None] * line), axis=1)
        out[:, i] = 1.0 / np.maximum(gap, 1e-4) ** 4
    return out


def _tiny(obj: Any) -> float:
    return max(obj.dimensions) * 1e-5


def _automatic_weights(obj: Any, armature: Any) -> dict[str, Any]:
    """Weights on a copy with the UV seams closed, or the two sides of a seam would move apart."""
    points = _world_vertices(obj)
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        count = len(bm.verts)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=_tiny(obj))
        if len(bm.verts) == count:
            return _weigh(obj, armature)
        data = bpy.data.meshes.new("MeshMind_Closed")
        bm.to_mesh(data)
    finally:
        bm.free()
    closed = bpy.data.objects.new("MeshMind_Closed", data)
    bpy.context.collection.objects.link(closed)
    closed.matrix_world = obj.matrix_world
    bpy.context.view_layer.update()
    report = _weigh(closed, armature)
    names = [b.name for b in armature.data.bones if b.use_deform]
    weights, spots = _read_weights(closed, names), _world_vertices(closed)
    tree = KDTree(len(spots))
    for i, spot in enumerate(spots):
        tree.insert(spot, i)
    tree.balance()
    _make_single_user(obj)
    _write_weights(obj, names, weights[[tree.find(p)[1] for p in points]])
    _bind(obj, armature)
    bpy.data.objects.remove(closed)
    return {**report, "vertices": len(points)}


def _weigh(obj: Any, armature: Any) -> dict[str, Any]:
    names = [b.name for b in armature.data.bones if b.use_deform]
    _make_single_user(obj)
    for group in [g for g in obj.vertex_groups if g.name in set(names)]:
        obj.vertex_groups.remove(group)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    armature.select_set(True)
    bpy.context.view_layer.objects.active = armature
    for mod in [m for m in obj.modifiers if m.type == "ARMATURE"]:
        obj.modifiers.remove(mod)
    bpy.ops.object.parent_set(type="ARMATURE_AUTO", keep_transform=True)
    points = _world_vertices(obj)
    weights = _read_weights(obj, names)
    known = weights.sum(axis=1) > 1e-3
    method = "heat"
    if known.mean() < 0.5:
        # Open or crossed parts, common in meshes from outside.
        weights, method = _near_bones(points, armature, names), "distance"
        known = np.ones(len(points), dtype=bool)
    weights = _limit(_spread(weights, known, _edges(obj), points))
    _write_weights(obj, names, weights)
    _bind(obj, armature)
    return {"method": method, "vertices": len(points), "filled_from_neighbors": int((~known).sum())}


def _snout_of(points: Any, bones: list[tuple]) -> tuple[Vector, Vector] | None:
    """The line of a long snout, or None. The bone of an upright head goes up, so the jaw is nearer to the neck."""
    head = next((b for b in bones if b[0] == "Head"), None)
    if head is None or not any(b[0] == "Neck" for b in bones):
        return None
    _, _, low, high = head
    size = (high - low).length
    if abs((high - low).normalized().z) < 0.7:
        return None
    here = points[(np.abs(points[:, 0] - low.x) < size * 0.6) & (points[:, 2] > low.z - size * 0.4) & (points[:, 2] < high.z)]
    if not len(here) or low.y - here[:, 1].min() < size * 0.7:  # a nose is not a snout
        return None
    front = float(here[:, 1].min())
    tip = here[here[:, 1] < front + size * 0.15].mean(axis=0)
    return Vector((low.x, low.y - (low.y - front) * 0.2, max(low.z, float(tip[2])))), Vector((low.x, front + (low.y - front) * 0.08, float(tip[2])))


def _give_to_head(armature: Any, meshes: list[Any]) -> None:
    """The snout was only there for the weights: they go to the head, and the bone goes away."""
    for obj in meshes:
        if obj.vertex_groups.get(SNOUT) is None:
            continue
        names = [b.name for b in armature.data.bones if b.use_deform]
        weights = _read_weights(obj, names)
        weights[:, names.index("Head")] += weights[:, names.index(SNOUT)]
        weights[:, names.index(SNOUT)] = 0.0
        _write_weights(obj, names, weights)
        if (left := obj.vertex_groups.get(SNOUT)) is not None:
            obj.vertex_groups.remove(left)
    _ensure_single_selection(armature)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        armature.data.edit_bones.remove(armature.data.edit_bones[SNOUT])
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")


def _moves_bones(action: Any) -> bool:
    return any(c.data_path.startswith("pose.") for layer in action.layers for strip in layer.strips for bag in strip.channelbags for c in bag.fcurves)


def _tree_distance(names: list[str], parent_of: dict[str, str | None]) -> Any:
    """Steps between bones in the skeleton. The shoulder counts as the chest."""
    def line(name: str | None) -> list[str]:
        out = []
        while name and name != "Root":
            if not name.startswith("Shoulder"):
                out.append(name)
            name = parent_of.get(name)
        return [*out, "Root"]

    lines = [line(n) for n in names]
    steps = np.zeros((len(names), len(names)), dtype=int)
    for i, a in enumerate(lines):
        for j, b in enumerate(lines):
            steps[i, j] = min(a.index(x) + b.index(x) for x in a if x in b)
    return steps


def op_mesh_rebuild(params: dict[str, Any]) -> dict[str, Any]:
    """A closed body from a torn one: holes filled, parts that only touch set apart, thin tufts taken off."""
    _load_or_reset_blend(params.get("blend_in"))
    obj = _get_object(str(params["object_name"]))
    if _is_helper(obj.name) or _lod_level(obj.name):
        raise ValueError(f"'{obj.name}' is a helper or a LOD: pass the body itself.")
    if obj.find_armature() is not None:
        raise ValueError(f"'{obj.name}' has a skeleton. Rebuild the body first, and make the skeleton after.")
    name, template = obj.name, _template(params)
    if bpy.data.objects.get(f"{name}_High"):
        raise ValueError(f"'{name}_High' already exists: this body was rebuilt. Start from the file before it.")
    points = _world_vertices(obj)
    low, high = points.min(axis=0), points.max(axis=0)
    tall = float(high[2] - low[2])
    chains = params.get("chains") or []
    center = _center(points, params.get("landmarks"))
    marks, guessed = _all_landmarks(params, template, points)
    bones = [b for b in _bones_of(template, marks) + _chain_bones(chains, center) if not b[0].startswith("Shoulder")]
    if not bones:
        raise ValueError("The template 'chains' needs at least one chain.")
    _stop_outside(params, marks, chains, [obj], tall)
    size = float(params.get("voxel_m") or max(high - low) / 340)
    margin = 8 * size
    shape = np.ceil((high - low + 2 * margin) / size).astype(int) + 1
    if int(np.prod(shape)) > cubes.MAX_CELLS:
        raise ValueError(f"voxel_m {size:.4f} makes {int(np.prod(shape)) / 1e6:.0f} million cubes: use a larger one.")
    start = low - margin
    obj.data.calc_loop_triangles()
    corners = np.empty(len(obj.data.loop_triangles) * 3, dtype=np.int64)
    obj.data.loop_triangles.foreach_get("vertices", corners)
    shell = cubes.rasterize(points[corners.reshape(-1, 3)], start, size, shape)

    names = [b[0] for b in bones]
    lines = [(np.array(b[2]), np.array(b[3])) for b in bones]
    chained = {b[0] for b in _chain_bones(chains, center)}
    limbs = [n in chained or not re.match(r"Hips|Spine|Chest|Neck|Head", n) for n in names]
    # Hands, feet and tips may be thinner than a cube: only the rest has to be inside.
    sure = [line for n, line in zip(names, lines) if not re.match(r"Hand|Foot|Toe|Head|FrontFoot", n) and (n not in chained or template == "chains")]
    inner = np.array([a + (b - a) * t for a, b in sure for t in (0.1, 0.3, 0.5, 0.7, 0.9)])
    cells = np.clip(((inner - start) / size).astype(int), 0, shape - 1)
    body, hole, share = cubes.fill(shell, cells, 9)
    warnings = []
    if share < 0.7:
        raise ValueError(
            f"Only {share:.0%} of the skeleton is inside the body after closing holes of {hole * size * 100:.0f} cm. Open the picture of "
            "rig_landmarks: points outside the body? Correct them. Points right? The mesh has larger holes: close them first."
        )
    if share < 0.9 and not params.get("allow_outside"):
        held = np.array([body[tuple(c)] for c in cells]).reshape(len(sure), -1).mean(axis=1)
        loose = [n for n, h in zip([n for n, line in zip(names, lines) if any(line is s for s in sure)], held) if h < 0.7]
        raise ValueError(
            f"Nothing was made: {1 - share:.0%} of the skeleton runs outside the body, at {', '.join(loose) or 'several bones'}. Show the picture of "
            "rig_landmarks to the user and correct the points at both ends of these bones. If the points are right, that part is flat or open: close it first."
        )

    thick = cubes.thickness(lines, body, start, size, tall * 0.008, tall * 0.16)
    for i, n in enumerate(names):
        # From its middle, a fist or a foot is thinner than it is: the gaps between the fingers are near.
        if re.match(r"Hand|Foot|Toe|FrontFoot", n) and (before := next(b[1] for b in bones if b[0] == n)) in names:
            thick[i] = max(thick[i], thick[names.index(before)] * 1.2)
    spots = np.argwhere(body)
    belongs, share_of = cubes.label(spots * size + start + size / 2, lines, thick, limbs)
    which = np.full(tuple(shape), -1, dtype=np.int16)
    core = share_of < 0.45
    which[tuple(spots[core].T)] = belongs[core]
    which = cubes.grow(body, which)
    grown = which[tuple(spots.T)]
    belongs = np.where(grown >= 0, grown, belongs)
    which[tuple(spots.T)] = belongs
    parents = {b[0]: b[1] for b in _bones_of(template, marks) + _chain_bones(chains, center)}
    apart = _tree_distance(names, parents) >= 3
    cuts = apart.copy()
    for i, a in enumerate(names):  # an arm that hangs beside the ribs is loose from there up to the armpit
        for k, b in enumerate(names):
            if (a.startswith("UpperArm") and b == "Spine") or (a.startswith("LowerArm") and b == "Chest"):
                cuts[i, k] = cuts[k, i] = True
    gap = cubes.part(body, which, cuts) if params.get("separate", True) else np.zeros_like(body)
    body &= ~gap

    off = float(params.get("tufts_off_m") or 0)
    if off > 0:
        fine = body & False
        ends = [i for i, n in enumerate(names) if re.match(r"Hand|Foot|Toe|FrontFoot", n) or n in set(params.get("keep_bones") or [])]
        unknown = set(params.get("keep_bones") or []) - set(names)
        if unknown:
            raise ValueError(f"keep_bones: no bone called {', '.join(sorted(unknown))}. Bones: {', '.join(names)}.")
        stays = np.isin(belongs, ends) | (share_of < 0.7)  # the core of a limb thinner than the tufts
        where = spots * size + start + size / 2
        if "head" in marks and template == "biped":  # the face
            head, top = np.array(marks["head"]), np.array(marks["head_top"])
            long = float(np.linalg.norm(top - head))
            up = (where[:, 2] - head[2]) / max(long, 1e-6)
            stays |= (where[:, 1] < head[1] - long * 0.3) & (up > -0.5) & (up < 0.75) & (np.abs(where[:, 0] - head[0]) < long * 0.55)
        for ball in params.get("keep") or []:
            for flip in (1, -1) if ball.get("mirror", True) else (1,):
                middle = np.array([center + (float(ball["center"][0]) - center) * flip, *map(float, ball["center"][1:])])
                stays |= np.linalg.norm(where - middle, axis=1) < float(ball["radius"])
        fine[tuple(spots.T)] = stays
        body = (cubes.opened(body, off / size) | (body & fine)) & ~gap
    # One body: crumbs go away, and so do the hollows inside.
    seed = np.zeros_like(body)
    inside = cells[body[tuple(cells.T)]]
    if not len(inside):
        raise ValueError("Nothing was left of the body: tufts_off_m is larger than the body is thick.")
    seed[tuple(inside.T)] = True
    whole = int(body.sum())
    body = ~cubes.outside(cubes.flood(body, seed))
    lost = 1 - int(body.sum()) / max(whole, 1)
    if lost > 0.02:
        warnings.append(f"{lost:.0%} of the body was loose and went away. A hand, an ear or the tail may be missing: look at it.")

    field = np.where(body, cubes.near(~body, 4) - 0.5, 0.5 - cubes.near(body, 4)).astype(np.float32)
    field = cubes.smooth(field, 1.1)
    if gap.any():  # smoothing would close the cut again
        keep_open = (cubes.near(gap, 2) <= 2) & ~body
        field[keep_open] = np.minimum(field[keep_open], -0.4)
    verts, faces = cubes.surface(field)
    data = bpy.data.meshes.new(f"{name}_Body")
    data.from_pydata((verts * size + start + size / 2).tolist(), [], faces.tolist())
    data.polygons.foreach_set("use_smooth", [True] * len(data.polygons))
    data.update()
    obj.name = f"{name}_High"
    new = bpy.data.objects.new(name, data)
    for collection in obj.users_collection:
        collection.objects.link(new)
    target = int(params.get("target_tris", 15000))
    if len(data.polygons) > target:
        mod = new.modifiers.new("MeshMind_Decimate", "DECIMATE")
        mod.ratio = target / len(data.polygons)
        _ensure_single_selection(new)
        bpy.ops.object.modifier_apply(modifier=mod.name)
    data = new.data
    bm = bmesh.new()
    try:
        bm.from_mesh(data)
        # Reducing leaves a few triangles without area, and exporters drop them.
        bmesh.ops.dissolve_degenerate(bm, dist=size * 0.02, edges=bm.edges[:])
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
        bm.to_mesh(data)
        broken = sum(len(e.link_faces) != 2 for e in bm.edges)
    finally:
        bm.free()
    mine = _world_vertices(new)
    normals = np.array([v.normal for v in data.vertices])
    owner, _ = cubes.label(mine, lines, thick, limbs)
    for deep in (2.5, 1.5, 0.7):  # the cube under each vertex knows its bone
        under = np.clip(((mine - normals * size * deep - start) / size).astype(int), 0, shape - 1)
        found = which[tuple(under.T)]
        owner = np.where(found >= 0, found, owner)
    joined = 0
    if params.get("separate", True):
        owner, joined = cubes.settle(owner, _edges(new), apart)
    if joined > len(data.edges) * 0.002:  # a few are left at the end of every cut
        warnings.append(
            f"Parts far apart in the skeleton are still joined at {joined} edges: they will pull each other. Look at it with "
            "rig_pose_test, arms_up. Where the body crosses itself, correct the landmarks of that limb."
        )
    layer = data.attributes.new(PART_LAYER, "INT", "POINT")
    layer.data.foreach_set("value", owner.astype(np.int32))
    new[PART_PROP] = json.dumps(names)
    _set_sources(new, _get_sources(obj))
    if broken:
        warnings.append(f"{broken} edges are still open or shared: run mesh_repair.")
    _save_blend(params.get("blend_out"))
    return {
        "object_name": new.name, "high_object": obj.name, "triangles": len(data.polygons), "broken_edges": broken,
        "voxel_m": round(size, 5), "holes_closed_up_to_m": round(hole * size, 4), "cubes_cut_between_parts": int(gap.sum()), "edges_still_joined": joined,
        "guessed": guessed, "warnings": warnings,
        "next": f"Look at it from all sides in clay. Then uv_unwrap_and_pack, bake_pbr_maps with high_object {obj.name}, "
                "and rig_create with the same landmarks and chains.",
    }


def _keep_parts_apart(obj: Any, armature: Any) -> int:
    """In a rebuilt body, a hand beside the thigh does not pull it: the weights of bones far away in the skeleton go."""
    layer = obj.data.attributes.get(PART_LAYER)
    if layer is None or PART_PROP not in obj:
        return 0
    parts = json.loads(obj[PART_PROP])
    names = [b.name for b in armature.data.bones if b.use_deform]
    parents = {b.name: b.parent.name if b.parent else None for b in armature.data.bones}
    known = [p if p in names else None for p in parts]
    every = sorted({p for p in known if p} | set(names))
    steps = _tree_distance(every, parents)
    owner = np.empty(len(obj.data.vertices), dtype=np.int32)
    layer.data.foreach_get("value", owner)
    weights, changed = _read_weights(obj, names), 0
    columns = [every.index(n) for n in names]
    for i, bone in enumerate(known):
        rows = np.nonzero(owner == i)[0]
        if bone is None or not len(rows):
            continue
        far = steps[every.index(bone), columns] >= 3
        taken = weights[rows][:, far].sum(axis=1)
        changed += int((taken > 0.01).sum())
        mine = weights[rows]
        mine[:, far] = 0
        mine[mine.sum(axis=1) < 1e-3, names.index(bone)] = 1.0
        weights[rows] = mine
    if changed:
        _write_weights(obj, names, _limit(weights))
    return changed


def op_rig_create(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    template = _template(params)
    chains = params.get("chains") or []
    if template == "chains" and not chains:
        raise ValueError("The template 'chains' needs at least one chain.")
    meshes = _character_meshes(params.get("object_names"))
    for obj in meshes:
        if (obj.matrix_world.to_scale() - Vector((1, 1, 1))).length > 1e-3 or obj.matrix_world.to_quaternion().angle > 1e-3:
            raise ValueError(f"'{obj.name}' has a rotation or scale that was not applied: run asset_normalize_transforms first.")
        if obj.find_armature() is not None and not params.get("replace"):
            raise ValueError(f"'{obj.name}' already has a skeleton. Pass replace: true to make another one.")
    name = str(params.get("name") or "RIG_" + re.sub(r"^(SK|SM)_", "", _asset_name(meshes[0].name)))
    points = np.concatenate([_world_vertices(o) for o in meshes])
    marks, guessed = _all_landmarks(params, template, points)
    rigids = set(params.get("rigid") or {})
    _stop_outside(params, marks, chains, [o for o in meshes if o.name not in rigids] or meshes, float(np.ptp(points[:, 2])))
    bones = _bones_of(template, marks) + _chain_bones(chains, _center(points, params.get("landmarks")))
    snout = _snout_of(points, bones)
    if snout:
        bones.append((SNOUT, "Head", *snout))
    seen = {"Root"}
    for bone, parent, head, tail in bones:
        if bone in seen:
            raise ValueError(f"Two bones would be called '{bone}'.")
        if parent not in seen:
            raise ValueError(f"The parent '{parent}' of '{bone}' does not exist. Chains come after their parent.")
        if (tail - head).length < 1e-4:
            raise ValueError(f"The bone '{bone}' has no length: two landmarks are at the same place.")
        seen.add(bone)
    rigid = {str(k): str(v) for k, v in (params.get("rigid") or {}).items()}
    for part, bone in rigid.items():
        if _get_object(part) not in meshes or bone not in seen:
            raise ValueError(f"rigid: '{part}' has to be one of the meshes, and '{bone}' one of the bones.")

    dropped: list[str] = []
    for obj in meshes:
        old = obj.find_armature()
        if old is not None:
            world = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = world
            if not any(o.find_armature() is old for o in _get_mesh_objects() if o not in meshes):
                bpy.data.objects.remove(old)
                if not any(o.type == "ARMATURE" for o in bpy.data.objects):
                    dropped = sorted(a.name for a in bpy.data.actions if any(s.target_id_type == "OBJECT" and _moves_bones(a) for s in a.slots))
                    for clip in dropped:
                        bpy.data.actions.remove(bpy.data.actions[clip])
    data = bpy.data.armatures.new(name)
    armature = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(armature)
    _ensure_single_selection(armature)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        root = data.edit_bones.new("Root")
        root.head, root.tail = (0, 0, 0), (0, max(0.05, float(np.ptp(points[:, 2])) * 0.08), 0)
        root.use_deform = False
        for bone, parent, head, tail in bones:
            edit = data.edit_bones.new(bone)
            edit.head, edit.tail = head, tail
            edit.parent = data.edit_bones[parent]
            edit.use_connect = parent != "Root" and (edit.parent.tail - head).length < 1e-5
            # The same rule on both sides gives mirrored rolls.
            flat = abs((tail - head).normalized().z) > 0.7
            edit.align_roll(Vector((0, -1, 0)) if flat else Vector((0, 0, 1)))
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    armature.show_in_front = True

    report = {}
    for obj in meshes:
        if obj.name in rigid:
            names = [b.name for b in data.bones if b.use_deform]
            weights = np.zeros((len(obj.data.vertices), len(names)))
            weights[:, names.index(rigid[obj.name])] = 1.0
            _write_weights(obj, names, weights)
            _bind(obj, armature)
            report[obj.name] = {"method": f"rigid to {rigid[obj.name]}", "vertices": len(weights), "filled_from_neighbors": 0}
        else:
            report[obj.name] = _automatic_weights(obj, armature)
    if snout:
        _give_to_head(armature, meshes)
    for obj in meshes:
        if obj.name not in rigid and (freed := _keep_parts_apart(obj, armature)):
            report[obj.name]["freed_from_far_bones"] = freed
    _save_blend(params.get("blend_out"))
    warnings = []
    if dropped:
        warnings.append(f"The clips of the old skeleton do not fit the new one and were removed: {', '.join(dropped)}.")
    if guessed:
        warnings.append(f"Landmarks guessed from the outline: {', '.join(guessed)}. Look at rig_pose_test before going on.")
    far = [n for n, r in report.items() if r["method"] == "distance"]
    if far:
        warnings.append(f"The automatic weights refused {', '.join(far)}; the distance to each bone was used. Expect worse joints.")
    return {"armature": armature.name, "bones": [b.name for b in data.bones], "weights": report, "warnings": warnings}


def op_rig_rename_bones(params: dict[str, Any]) -> dict[str, Any]:
    """Names of a skeleton from outside, such as bone_12, to the ones the rest of the work uses."""
    _load_or_reset_blend(params.get("blend_in"))
    armature = _armature(params)
    names = {str(k): str(v) for k, v in params["names"].items()}
    missing = [n for n in names if n not in armature.data.bones]
    if missing:
        raise ValueError(f"Bones not found: {', '.join(missing)}. The skeleton has: {', '.join(b.name for b in armature.data.bones)}")
    kept = {b.name for b in armature.data.bones} - set(names)
    if len(set(names.values())) < len(names) or kept & set(names.values()):
        raise ValueError("Two bones would have the same name.")
    data = armature.animation_data
    playing = (data.action, data.action_slot) if data and data.action else None
    if playing:
        data.action = None  # Blender would rename in this clip, and only in this one
    for i, old in enumerate(names):
        armature.data.bones[old].name = f"__meshmind_{i}"
    for i, new in enumerate(names.values()):
        armature.data.bones[f"__meshmind_{i}"].name = new  # the weights follow
    for action in bpy.data.actions:
        for curve in [c for layer in action.layers for strip in layer.strips for bag in strip.channelbags for c in bag.fcurves]:
            found = re.match(r'pose\.bones\["(.+?)"\]', curve.data_path)
            if found and found[1] in names:
                curve.data_path = f'pose.bones["{names[found[1]]}"]' + curve.data_path[found.end():]
    if playing:
        data.action, data.action_slot = playing
    _save_blend(params.get("blend_out"))
    return {"armature": armature.name, "bones": [
        {"name": b.name, "parent": b.parent.name if b.parent else None, "head": [round(x, 3) for x in armature.matrix_world @ b.head_local]}
        for b in armature.data.bones
    ]}


def _armature(params: dict[str, Any]) -> Any:
    if params.get("armature"):
        found = bpy.data.objects.get(str(params["armature"]))
        if found is None or found.type != "ARMATURE":
            raise ValueError(f"Skeleton '{params['armature']}' not found.")
        return found
    rigs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(rigs) != 1:
        raise ValueError(f"The scene has {len(rigs)} skeletons: pass armature." if rigs else "The scene has no skeleton: run rig_create first.")
    return rigs[0]


# ---------------------------------------------------------------- clothes

def _surface(obj: Any) -> tuple[BVHTree, Any, list]:
    points = _world_vertices(obj)
    faces = [tuple(p.vertices) for p in obj.data.polygons]
    return BVHTree.FromPolygons([Vector(p) for p in points], faces, epsilon=1e-7), points, faces


def _weights_at(tree: BVHTree, points: Any, faces: list, weights: Any, where: Vector) -> tuple[Any, Vector, Vector, float] | None:
    place, normal, face, gap = tree.find_nearest(where)
    if place is None:
        return None
    corners = faces[face]
    # Inverse distance over the corners: smooth, and the same for a triangle, a quad or an ngon.
    away = np.linalg.norm(points[list(corners)] - np.array(place), axis=1)
    share = 1.0 / np.maximum(away, 1e-7)
    share /= share.sum()
    return share @ weights[list(corners)], place, normal, gap


def op_rig_transfer_weights(params: dict[str, Any]) -> dict[str, Any]:
    """Clothes and accessories follow the body they were made on."""
    _load_or_reset_blend(params.get("blend_in"))
    body = _get_object(str(params["body"]))
    armature = body.find_armature()
    if armature is None:
        raise ValueError(f"'{body.name}' has no skeleton: run rig_create on it first.")
    names = [b.name for b in armature.data.bones if b.use_deform]
    source = _read_weights(body, names)
    tree, points, faces = _surface(body)
    size = float(np.linalg.norm(np.ptp(points, axis=0)))
    reach = float(params.get("max_distance_m") or size * 0.05)
    limit = math.cos(math.radians(float(params.get("max_angle_deg", 35))))
    rigid = bool(params.get("rigid", False))
    out = {}
    for name in params["object_names"]:
        obj = _get_object(name)
        if obj is body or obj.type != "MESH":
            raise ValueError(f"'{name}' is not a mesh other than the body.")
        _make_single_user(obj)
        mine, edges = _world_vertices(obj), _edges(obj)
        turn = obj.matrix_world.to_3x3().inverted_safe().transposed()
        weights, known = np.zeros((len(mine), len(names))), np.zeros(len(mine), dtype=bool)
        for v in obj.data.vertices:
            hit = _weights_at(tree, points, faces, source, Vector(mine[v.index]))
            if hit is None:
                continue
            weights[v.index] = hit[0]
            faces_same_way = abs((turn @ v.normal).normalized().dot(hit[2])) >= limit
            known[v.index] = hit[3] <= reach and faces_same_way
        if rigid:
            for part in np.unique(label := _islands(len(mine), edges)):
                inside = label == part
                weights[inside] = weights[inside].mean(axis=0)
        else:
            if not known.any():
                known[:] = True
            weights = _spread(weights, known, edges, mine)
        _write_weights(obj, names, _limit(weights))
        _bind(obj, armature)
        out[obj.name] = {"vertices": len(mine), "copied": int(known.sum()), "filled_from_neighbors": 0 if rigid else int((~known).sum())}
    _save_blend(params.get("blend_out"))
    return {"armature": armature.name, "objects": out, "warnings": []}


def _bone_family(armature: Any, wanted: list[str]) -> set[str]:
    """`UpperArm` means both sides; `Tail` means the whole chain."""
    found = set()
    for want in wanted:
        hits = {b.name for b in armature.data.bones if b.name == want or re.fullmatch(re.escape(want) + r"\d*(_[LR])?", b.name)}
        if not hits:
            raise ValueError(f"No bone called '{want}'. The skeleton has: {', '.join(b.name for b in armature.data.bones)}")
        found |= hits
    return found


def _face_share(obj: Any, armature: Any, bones: set[str]) -> Any:
    names = sorted(bones)
    vertex = _read_weights(obj, names).sum(axis=1)
    return np.array([vertex[list(p.vertices)].mean() for p in obj.data.polygons])


def _smooth(points: Any, edges: Any, passes: int, fixed: Any | None = None) -> Any:
    degree = np.maximum(np.bincount(edges.ravel(), minlength=len(points)), 1)[:, None]
    for _ in range(passes):
        around = np.zeros_like(points)
        np.add.at(around, edges[:, 0], points[edges[:, 1]])
        np.add.at(around, edges[:, 1], points[edges[:, 0]])
        moved = points + (around / degree - points) * 0.5
        if fixed is not None:
            moved[fixed] = points[fixed]
        points = moved
    return points


def _push_out(points: Any, tree: BVHTree, gap: float) -> tuple[Any, int]:
    """Move the points that are inside the surface, or too close, to `gap` outside of it."""
    out, moved = points.copy(), 0
    for i, p in enumerate(points):
        place, normal, _, _ = tree.find_nearest(Vector(p))
        if place is not None and (Vector(p) - place).dot(normal) < gap:
            out[i] = np.array(place + normal * gap)
            moved += 1
    return out, moved


def _bone_field(bm: Any, obj: Any, bones: set[str], smooth: int = 0) -> Any:
    """For each vertex, how much it belongs to these bones, less a half: zero is the line between in and out."""
    bm.verts.index_update()
    layer = bm.verts.layers.deform.active
    if layer is None:
        return np.full(len(bm.verts), -0.5)
    chosen = {g.index for g in obj.vertex_groups if g.name in bones}
    out = np.zeros(len(bm.verts))
    for v in bm.verts:
        weights = v[layer]
        total = sum(weights.values())
        out[v.index] = (sum(w for g, w in weights.items() if g in chosen) / total if total else 0.0) - 0.5
    if smooth and len(bm.edges):
        edges = np.array([[e.verts[0].index, e.verts[1].index] for e in bm.edges])
        out = _smooth(out[:, None], edges, smooth)[:, 0]
    return out


def _cut_fields(bm: Any, obj: Any, armature: Any, cut: dict[str, Any], center: float) -> list[Any]:
    """Above zero stays. Each is measured on the vertices as they are when it is asked for."""
    bm.verts.index_update()
    spots = lambda: np.array([obj.matrix_world @ v.co for v in bm.verts])  # noqa: E731

    if cut.get("bone"):
        at = float(cut.get("at", 0.5))

        def across(name: str) -> Any:
            bone = armature.data.bones[name]
            head, tail = armature.matrix_world @ bone.head_local, armature.matrix_world @ bone.tail_local
            along = np.array((tail - head).normalized())
            left = at * (tail - head).length - (spots() - np.array(head)) @ along
            limb = _bone_field(bm, obj, {name, *(b.name for b in bone.children_recursive)})
            return np.where(limb > 0, left, np.abs(left) + 0.01)  # the plane only cuts this limb

        fields = [lambda n=n: across(n) for n in sorted(_bone_family(armature, [str(cut["bone"])]))]
    else:
        axis = "xyz".index(str(cut["axis"]).lower())
        sides = [(1, center), (-1, center)] if cut.get("both_sides") else [(1, 0.0)]
        fields = []
        for side, zero in sides:
            if cut.get("max") is not None:
                fields.append(lambda side=side, zero=zero: float(cut["max"]) - side * (spots()[:, axis] - zero))
        if cut.get("min") is not None:
            if cut.get("both_sides"):
                fields.append(lambda: np.abs(spots()[:, axis] - center) - float(cut["min"]))
            else:
                fields.append(lambda: spots()[:, axis] - float(cut["min"]))
        if not fields:
            raise ValueError("A cut needs min or max with axis, or a bone with at.")
    return fields


def _clip(bm: Any, field: Any) -> None:
    """Cut the mesh along the line where the field is zero, through the faces, and keep what is above.

    Taking whole faces out instead would leave a hem like a torn edge.
    """
    bm.verts.index_update()
    values = field() if callable(field) else field
    if not len(values):
        return
    scale = max(float(np.abs(values).max()), 1e-9)
    layer = bm.verts.layers.float.new("meshmind_clip")
    for v in bm.verts:
        v[layer] = float(values[v.index]) / scale
    for e in list(bm.edges):
        a, b = e.verts
        if a[layer] * b[layer] >= 0:
            continue
        share = a[layer] / (a[layer] - b[layer])
        if share < 0.15 or share > 0.85:
            near, far, part = (a, b, share) if share < 0.5 else (b, a, 1 - share)
            near.co = near.co.lerp(far.co, part)  # moved to the line, instead of a sliver of a face
            near[layer] = 0.0
    for e in list(bm.edges):
        a, b = e.verts
        if a[layer] * b[layer] < 0:
            _, made = bmesh.utils.edge_split(e, a, a[layer] / (a[layer] - b[layer]))
            made[layer] = 0.0
    line = [v for v in bm.verts if abs(v[layer]) < 1e-7]
    if line:
        bmesh.ops.connect_verts(bm, verts=line)
    out = [f for f in bm.faces if min(v[layer] for v in f.verts) < -1e-7]
    bmesh.ops.delete(bm, geom=out, context="FACES")
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bm.verts.layers.float.remove(layer)


def op_garment_from_body(params: dict[str, Any]) -> dict[str, Any]:
    """A garment cut from the body, pushed outward and given an edge. It keeps the weights of the skin."""
    _load_or_reset_blend(params.get("blend_in"))
    body = _get_object(str(params["body"]))
    armature = body.find_armature()
    if armature is None:
        raise ValueError(f"'{body.name}' has no skeleton: the garment copies its weights. Run rig_create first.")
    if body.get(OPEN_PROP) == "border":
        raise ValueError(f"'{body.name}' was already cut by body_hide_covered. Make the clothes from the file of before that step.")
    name = str(params["name"])
    if name in bpy.data.objects:
        raise ValueError(f"'{name}' already exists.")
    offset, thick = float(params.get("offset_m", 0.008)), float(params.get("thickness_m", 0.003))
    if not 0 < offset <= 0.5 or not 0 <= thick <= 0.1:
        raise ValueError("offset_m has to be from 0 to 0.5, and thickness_m from 0 to 0.1.")
    bones = _bone_family(armature, list(params["bones"]))

    obj = body.copy()
    obj.data = body.data.copy()
    obj.name = name
    obj.data.name = name
    for prop in (JOINT_PROP, GARMENT_PROP):
        if prop in obj:
            del obj[prop]
    for collection in body.users_collection:
        collection.objects.link(obj)
    if obj.data.shape_keys:
        obj.shape_key_clear()
    if "custom_normal" in obj.data.attributes:
        obj.data.attributes.remove(obj.data.attributes["custom_normal"])  # those of the skin
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        # A body from a file is split along its UV seams: closed here, or each piece of cloth would go its own way.
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=_tiny(body))
        _clip(bm, _bone_field(bm, obj, bones, smooth=8))
        for cut in params.get("cuts") or []:
            for field in _cut_fields(bm, obj, armature, cut, _middle_of(body, armature)):
                _clip(bm, field)
        if len(bm.faces) < 4:
            raise ValueError("Nothing of the body is left with these bones and cuts.")
        # Teeth, eyes and crumbs of the cut are not cloth.
        bm.verts.index_update()
        links = np.array([[e.verts[0].index, e.verts[1].index] for e in bm.edges])
        label = _islands(len(bm.verts), links)
        count = np.bincount(label)
        small = {int(i) for i in np.nonzero(count)[0] if count[i] < count.max() * 0.15}
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if int(label[v.index]) in small], context="VERTS")
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    tree, _, _ = _surface(body)
    points, edges = _world_vertices(obj), _edges(obj)
    uses = np.zeros(len(edges), dtype=int)
    index = {tuple(sorted(e)): i for i, e in enumerate(edges.tolist())}
    for p in obj.data.polygons:
        ring = list(p.vertices)
        for a, b in zip(ring, ring[1:] + ring[:1]):
            uses[index[tuple(sorted((a, b)))]] += 1
    rim = edges[uses == 1]
    inner = np.ones(len(points), dtype=bool)
    if len(rim):
        inner[np.unique(rim)] = False
        points = _smooth(points, rim, 3, fixed=inner)
    turn = obj.matrix_world.to_3x3().inverted_safe().transposed()
    obj.data.update()
    normals = np.array([(turn @ v.normal).normalized() for v in obj.data.vertices])
    points = points + normals * (offset + thick)
    # The hem stays where it was asked for: smoothed with the rest, it would creep up.
    points = _smooth(points, edges, int(params.get("loosen", 10)), fixed=~inner)
    points, _ = _push_out(points, tree, offset + thick)
    inverse = np.array(obj.matrix_world.inverted())
    local = points @ inverse[:3, :3].T + inverse[:3, 3]
    obj.data.vertices.foreach_set("co", local.ravel())
    obj.data.update()
    names = [b.name for b in armature.data.bones if b.use_deform]
    _write_weights(obj, names, _limit(_read_weights(obj, names)))
    if thick:
        shell = obj.modifiers.new("Edge", "SOLIDIFY")
        shell.thickness, shell.offset, shell.use_even_offset = thick, -1.0, True
        # Only the edge: the inside is never seen, and would double the triangles.
        shell.use_rim_only = not params.get("inside", False)
        while obj.modifiers.find("Edge") > 0:
            _ensure_single_selection(obj)
            bpy.ops.object.modifier_move_up(modifier="Edge")
        _ensure_single_selection(obj)
        bpy.ops.object.modifier_apply(modifier="Edge")
    obj.data.materials.clear()
    material = bpy.data.materials.new(str(params.get("material_name") or "M_" + re.sub(r"^(SK|SM)_", "", name)))
    shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (*(params.get("color") or [0.5, 0.45, 0.4]), 1.0)
    shader.inputs["Roughness"].default_value = 0.85
    obj.data.materials.append(material)
    _set_sources(obj, _get_sources(body))

    covered = _covered(body, [obj], offset + thick + float(params.get("loose_m", 0.06)))
    regions = {}
    for bone in sorted(bones):
        mine = _face_share(body, armature, {bone}) >= 0.5
        if mine.any():
            regions[bone] = round(float(covered[mine].mean()), 2)
    info = {"piece": name, "layer": int(params.get("layer", 1)), "skeleton": armature.name, "covers": regions}
    obj[GARMENT_PROP] = json.dumps(info)
    obj[OPEN_PROP] = "garment"
    _save_blend(params.get("blend_out"))
    return {**info, "triangles": sum(len(p.vertices) - 2 for p in obj.data.polygons), "warnings": []}


def _covered(body: Any, garments: list[Any], reach: float) -> Any:
    """Which faces of the body have cloth right in front of them."""
    trees = [_surface(g)[0] for g in garments]
    turn = body.matrix_world.to_3x3().inverted_safe().transposed()
    out = np.zeros(len(body.data.polygons), dtype=bool)
    for p in body.data.polygons:
        start, way = body.matrix_world @ p.center, (turn @ p.normal).normalized()
        out[p.index] = any(_over(t, start + way * 1e-5, way, reach) for t in trees)
    return out


def _over(tree: BVHTree, start: Vector, way: Vector, reach: float) -> bool:
    """The first cloth in front is seen from inside. From outside, it is the sleeve of an arm hanging near."""
    place, normal, _, gap = tree.ray_cast(start, way, reach)
    if place is None or normal.dot(way) > 0:
        return place is not None
    # Cloth with an inside of its own: its other face comes right after.
    after, normal, _, _ = tree.ray_cast(place + way * 1e-5, way, reach * 0.15)
    return after is not None and normal.dot(way) > 0


def op_body_hide_covered(params: dict[str, Any]) -> dict[str, Any]:
    """Cut the skin (or fur) that an outfit hides into an object of its own, that the game turns off."""
    _load_or_reset_blend(params.get("blend_in"))
    body = _get_object(str(params["body"]))
    garments = [_get_object(n) for n in params["garments"]]
    name = str(params.get("hidden_name") or f"{_asset_name(body.name)}_Hidden")
    if name in bpy.data.objects:
        raise ValueError(f"'{name}' already exists.")
    _character_meshes([body.name])  # refuses LODs, which would keep the whole skin
    _make_single_user(body)
    hidden = _covered(body, garments, float(params.get("reach_m", 0.08)))
    around: list[list[int]] = [[] for _ in body.data.vertices]
    for p in body.data.polygons:
        for v in p.vertices:
            around[v].append(p.index)
    for _ in range(max(1, int(params.get("margin_faces", 2)))):
        # Faces near the hem stay: they show when the arm goes up.
        edge = {v for p in body.data.polygons if not hidden[p.index] for v in p.vertices}
        for v in edge:
            hidden[around[v]] = False
    if not hidden.any() or hidden.all():
        raise ValueError("The outfit hides nothing of this mesh. For loose clothes or a large body, raise reach_m." if not hidden.any() else "The outfit hides the whole mesh.")
    normals = [tuple(n.vector) for n in body.data.corner_normals]
    other = body.copy()
    other.data = body.data.copy()
    other.name = other.data.name = name
    other[HIDDEN_PROP] = True
    body[OPEN_PROP] = other[OPEN_PROP] = "border"
    for collection in body.users_collection:
        collection.objects.link(other)
    for obj, drop in ((body, hidden), (other, ~hidden)):
        # Both sides keep the shading they had together, or a line would show where they meet.
        loops = [i for p in body.data.polygons if not drop[p.index] for i in p.loop_indices] if obj is body else [
            i for p in obj.data.polygons if not drop[p.index] for i in p.loop_indices]
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if drop[f.index]], context="FACES")
            bm.to_mesh(obj.data)
        finally:
            bm.free()
        obj.data.normals_split_custom_set([normals[i] for i in loops])
        obj.data.update()
    count = lambda o: sum(len(p.vertices) - 2 for p in o.data.polygons)  # noqa: E731
    result = {"visible": body.name, "hidden": other.name, "visible_triangles": count(body), "hidden_triangles": count(other)}
    _save_blend(params.get("blend_out"))
    return {**result, "warnings": []}


# ---------------------------------------------------------------- fur

def op_fur_tufts(params: dict[str, Any]) -> dict[str, Any]:
    """Solid tufts that follow the body, colored by the texture under their root."""
    _load_or_reset_blend(params.get("blend_in"))
    body = _get_object(str(params["body"]))
    armature = body.find_armature()
    if armature is None:
        raise ValueError(f"'{body.name}' has no skeleton: the tufts copy its weights. Run rig_create first.")
    name = str(params["name"])
    if name in bpy.data.objects or f"{name}_LOD0" in bpy.data.objects:
        raise ValueError(f"'{name}' already exists.")
    length, spacing = float(params.get("length_m", 0.05)), float(params.get("spacing_m", 0.02))
    width = float(params.get("width_m") or spacing * 0.9)
    if min(length, spacing, width) <= 0:
        raise ValueError("length_m, spacing_m and width_m have to be above zero.")
    lift = math.radians(float(params.get("lift_deg", 30)))
    limit = int(params.get("tris_max", 5000))
    if limit < 9:
        raise ValueError("tris_max has to be at least 9, one tuft.")
    rng = np.random.default_rng(int(params.get("seed", 0)))
    wanted = _bone_family(armature, list(params["bones"]))
    if any(bone_roles.role(b) == "head" for b in wanted):
        wanted |= {"Jaw"} & {b.name for b in armature.data.bones}  # the chin left the head when it got a jaw
    share = _face_share(body, armature, wanted)
    if (kinds := body.data.attributes.get(KIND_LAYER)) is not None:  # no fur inside the mouth, nor on an eyelid
        share[[any(kinds.data[v].value for v in p.vertices) for p in body.data.polygons]] = 0.0
    near = params.get("near") or []
    middle = _middle_of(body, armature)
    if near:
        spots = np.array([body.matrix_world @ p.center for p in body.data.polygons])
        inside = np.zeros(len(share), dtype=bool)
        for ball in near:
            for side in (1, -1) if ball.get("mirror", True) else (1,):
                x, y, z = (float(v) for v in ball["center"])
                inside |= np.linalg.norm(spots - [middle + (x - middle) * side, y, z], axis=1) <= float(ball["radius"])
        share[~inside] = 0.0
    if params.get("avoid"):
        share[_covered(body, [_get_object(n) for n in params["avoid"]], 0.08)] = 0.0
    mesh = body.data
    mesh.calc_loop_triangles()
    tris = [t for t in mesh.loop_triangles if share[t.polygon_index] >= 0.5]
    if not tris:
        raise ValueError("No skin with these bones is left to put fur on.")
    points = _world_vertices(body)
    corner = np.array([t.vertices for t in tris])
    a, b, c = points[corner[:, 0]], points[corner[:, 1]], points[corner[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1) / 2
    tries = min(400_000, int(area.sum() / spacing**2 * 12) + 50)
    pick = rng.choice(len(tris), tries, p=area / area.sum())
    u, v = rng.random(tries), rng.random(tries)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    roots = a[pick] + (b - a)[pick] * u[:, None] + (c - a)[pick] * v[:, None]
    grid: dict[tuple, list[int]] = {}
    chosen: list[int] = []
    for i, p in enumerate(roots):  # no two closer than the spacing
        cell = tuple((p // spacing).astype(int))
        near = (j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) for j in grid.get((cell[0] + dx, cell[1] + dy, cell[2] + dz), ()))
        if all(np.linalg.norm(roots[j] - p) >= spacing for j in near):
            grid.setdefault(cell, []).append(i)
            chosen.append(i)

    names = [bone.name for bone in armature.data.bones if bone.use_deform]
    weights = _read_weights(body, names)
    layer = mesh.uv_layers.active
    heads = {n: np.array(armature.matrix_world.to_3x3() @ (armature.data.bones[n].tail_local - armature.data.bones[n].head_local)) for n in names}
    way = params.get("direction")
    levels = [float(x) for x in params.get("lods") or [1.0]]
    if any(not 0 < x <= 1 for x in levels) or sorted(levels, reverse=True) != levels:
        raise ValueError("lods goes from more to less, each above 0 and up to 1: [1, 0.5, 0.25].")
    rings, tuft_tris = ((0.0, 1.0), (0.45, 0.8)), 3 * 2 + 3
    warnings = []
    if len(chosen) * tuft_tris > limit:
        warnings.append(f"{len(chosen)} tufts would be {len(chosen) * tuft_tris} triangles: kept the {limit // tuft_tris} that fit in tris_max. Raise spacing_m for an even result.")
        chosen = chosen[: limit // tuft_tris]
    made, soft = [], []
    for level, part in enumerate(levels):
        some = chosen[: max(1, round(len(chosen) * part))]
        grow = min(2.0, 1 / math.sqrt(part))  # fewer and larger, so that the outline holds
        verts, faces, uvs, bind, under = [], [], [], [], []
        for i in some:
            t = tris[pick[i]]
            normal = cross[pick[i]] / max(np.linalg.norm(cross[pick[i]]), 1e-12)
            mix = np.array([1 - u[i] - v[i], u[i], v[i]])
            weight = mix @ weights[list(t.vertices)]
            flow = np.array(way, dtype=float) * ([-1, 1, 1] if roots[i][0] < middle else [1, 1, 1]) if way else sum(w * heads[n] / max(np.linalg.norm(heads[n]), 1e-9) for w, n in zip(weight, names) if w)
            flow = flow - normal * float(flow @ normal)
            if np.linalg.norm(flow) < 1e-6:
                flow = np.cross(normal, [1.0, 0.0, 0.0])
            flow = flow / max(np.linalg.norm(flow), 1e-9)
            side = np.cross(normal, flow)
            wild = np.random.default_rng(int(i) + 7919 * int(params.get("seed", 0)))
            turn = wild.normal(0, 0.22)
            flow = flow * math.cos(turn) + side * math.sin(turn)
            side = np.cross(normal, flow)
            long, wide = length * wild.uniform(0.75, 1.2) * grow, width * wild.uniform(0.8, 1.15) * grow / 2
            base, first = roots[i] - normal * wide * 0.5, len(verts)
            up = lambda s: flow * math.cos(lift) * long * s + normal * math.sin(lift) * long * s * (1 - 0.45 * s)  # noqa: E731, B023
            for s, w in rings:
                verts += [base + up(s) + side * wide * w, base + up(s) - side * wide * w, base + up(s) + normal * wide * 0.7 * w]
            verts.append(base + up(1.0))
            f = first
            faces += [(f, f + 2, f + 5, f + 3), (f + 2, f + 1, f + 4, f + 5), (f + 1, f, f + 3, f + 4), (f + 3, f + 5, f + 6), (f + 5, f + 4, f + 6), (f + 4, f + 3, f + 6)]
            if layer is not None:
                at = sum(m * np.array(layer.uv[k].vector) for m, k in zip(mix, t.loops))
                uvs += [at] * 21  # the corners of three quads and three triangles
            bind.append(weight)
            under.append(normal)
        data = bpy.data.meshes.new(name)
        data.from_pydata([tuple(x) for x in verts], [], faces)
        data.validate()
        if layer is not None:
            own = data.uv_layers.new(name=layer.name)
            own.uv.foreach_set("vector", np.array(uvs, dtype=np.float32).ravel())
        data.polygons.foreach_set("use_smooth", [True] * len(data.polygons))
        soft.append(np.array(under))
        if mesh.materials:
            of_each = [int(params["material_index"]) if params.get("material_index") is not None else mesh.polygons[tris[pick[i]].polygon_index].material_index for i in some]
            used = sorted({min(max(m, 0), len(mesh.materials) - 1) for m in of_each})
            for m in used:
                data.materials.append(mesh.materials[m])
            slots = [used.index(min(max(m, 0), len(mesh.materials) - 1)) for m in of_each]
            data.polygons.foreach_set("material_index", np.repeat(slots, 6).astype(np.int32))
        obj = bpy.data.objects.new(f"{name}_LOD{level}" if len(levels) > 1 else name, data)
        bpy.context.collection.objects.link(obj)
        # Outward faces, whatever the turn of the skin under them.
        bm = bmesh.new()
        try:
            bm.from_mesh(data)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(data)
        finally:
            bm.free()
        # Lit mostly as the skin under it: with only its own faces, each tuft reads as a scale.
        own_normals = np.array([v.normal for v in data.vertices])
        mixed = np.repeat(soft[-1], 7, axis=0) * 0.75 + own_normals * 0.25
        data.normals_split_custom_set_from_vertices([tuple(n / max(np.linalg.norm(n), 1e-9)) for n in mixed])
        _write_weights(obj, names, _limit(np.repeat(np.array(bind), 7, axis=0)))
        _bind(obj, armature)
        _set_sources(obj, _get_sources(body))
        obj[OPEN_PROP] = "fur"
        made.append({"name": obj.name, "tufts": len(some), "triangles": len(some) * tuft_tris})
    _save_blend(params.get("blend_out"))
    return {"levels": made, "warnings": warnings}


# ---------------------------------------------------------------- poses and clips

def _role_bones(armature: Any) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for name, role in bone_roles.roles({b.name: b.parent.name if b.parent else None for b in armature.data.bones}).items():
        out.setdefault(role, []).append(armature.data.bones[name])
    return out


def _role_of(armature: Any, name: str) -> str:
    return next((role for role, bones in _role_bones(armature).items() if any(b.name == name for b in bones)), "")


def _find_bones(armature: Any, name: str) -> list[str]:
    if name in armature.data.bones:
        return [name]
    return [b.name for b in _role_bones(armature).get(name.lower(), [])]


def _reset_pose(armature: Any) -> None:
    armature.data.pose_position = "POSE"
    for bone in armature.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)


def _turn(armature: Any, name: str, axis: Vector, degrees: float) -> None:
    """Turn a bone about a world axis at its head, children along."""
    bpy.context.view_layer.update()
    bone = armature.pose.bones[name]
    way = (armature.matrix_world.to_3x3().inverted() @ axis).normalized()
    head = bone.matrix.translation.copy()
    spin = Matrix.Translation(head) @ Matrix.Rotation(math.radians(degrees), 4, way) @ Matrix.Translation(-head)
    bone.matrix = spin @ bone.matrix
    bpy.context.view_layer.update()


X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
# (bone or role, axis, degrees). For `sides`, both, with the turns about Y and Z mirrored.
POSES: dict[str, dict[str, list]] = {
    "rest": {},
    "arms_up": {"sides": [("shoulder", Y, -15), ("upper_arm", Y, -100)]},
    "arms_crossed": {"sides": [("upper_arm", Z, -60), ("lower_arm", Z, -70)]},
    "elbows_bent": {"sides": [("lower_arm", "bend", 120)]},
    "squat": {"sides": [("upper_leg", X, -95), ("lower_leg", X, 115), ("foot", X, -20)], "one": [("spine", X, 20)]},
    "stride": {"left": [("upper_leg", X, -45), ("lower_leg", X, 20)], "right": [("upper_leg", X, 35), ("lower_leg", X, 25)]},
    "twist": {"one": [("spine", Z, 45), ("head", Z, 60)]},
}


def _apply_pose(armature: Any, name: str) -> bool:
    """False when the skeleton has none of the bones of the pose."""
    _reset_pose(armature)
    if name == "rest":
        return True
    if name in {"chains_up", "chains_side"}:
        chains = [b.name for b in armature.data.bones if re.search(r"\d\d(_[LR])?$", b.name) and not bone_roles.role(b.name)]
        chains = [n for n in chains if not bone_roles.FINGERS.search(n.lower())]
        for bone in chains:
            _turn(armature, bone, X if name == "chains_up" else Z, 25)
        return bool(chains)
    if name == "fist":
        fingers = [b.name for b in armature.data.bones if bone_roles.FINGERS.search(b.name.lower())]
        for bone in fingers:
            part = armature.data.bones[bone]
            along = (armature.matrix_world.to_3x3() @ (part.tail_local - part.head_local)).normalized()
            _turn(armature, bone, along.cross(-Z), 60)
        return bool(fingers)
    plan, any_bone = POSES[name], False
    moves = [("", *m) for m in plan.get("one", [])]
    moves += [(side + "_", *m) for side in ("left", "right") for m in plan.get("sides", []) + plan.get(side, [])]
    for prefix, role, axis, degrees in moves:
        bones = _role_bones(armature).get(prefix + role, [])
        for bone in bones:
            any_bone = True
            if axis == "bend":
                along = (armature.matrix_world.to_3x3() @ (bone.tail_local - bone.head_local)).normalized()
                _turn(armature, bone.name, along.cross(-Y), degrees)
                continue
            mirrored = axis is not X and prefix == "right_"
            _turn(armature, bone.name, axis, (-degrees if mirrored else degrees) / (len(bones) if not prefix else 1))
    return any_bone


def _posed(obj: Any) -> Any:
    ready = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ready.to_mesh()
    try:
        out = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", out)
    finally:
        ready.to_mesh_clear()
    world = np.array(obj.matrix_world)
    return out.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]


def _skin_under(points: Any, body_points: Any, faces: list) -> Any:
    """The face of the skin that each point of the cloth lies over, at rest."""
    tree = BVHTree.FromPolygons([Vector(p) for p in body_points], faces, epsilon=0.0)
    return np.array([tree.find_nearest(Vector(p))[2] for p in points])


def _sunk(points: Any, body_points: Any, faces: list, under: Any, depth: float) -> Any:
    """Cloth behind the skin it lies over. Compared with its own skin: an arm against the chest is not a fault."""
    used = np.unique(under)
    place, normal = np.zeros((len(faces), 3)), np.zeros((len(faces), 3))
    for i in used:
        ring = body_points[list(faces[i])]
        place[i] = ring.mean(axis=0)
        way = np.cross(ring[1] - ring[0], ring[2] - ring[0]) if len(ring) == 3 else np.cross(ring[2] - ring[0], ring[3] - ring[1])
        normal[i] = way / max(np.linalg.norm(way), 1e-12)
    return ((points - place[under]) * normal[under]).sum(axis=1) < -depth


def op_rig_pose_test(params: dict[str, Any]) -> dict[str, Any]:
    """Bend the character, measure what went wrong and render it. The file is not changed."""
    _load_or_reset_blend(params.get("blend_in"))
    armature = _armature(params)
    meshes = [o for o in _get_mesh_objects(params.get("object_names")) if o.find_armature() is armature and _lod_level(o.name) == 0 and not _is_helper(o.name)]
    if not meshes:
        raise ValueError(f"No mesh follows '{armature.name}'.")
    known = [*POSES, "fist", "chains_up", "chains_side"]
    wanted = list(params.get("poses") or known)
    wrong = [p for p in wanted if p not in known]
    if wrong:
        raise ValueError(f"Unknown poses: {', '.join(wrong)}. Available: {', '.join(known)}.")
    if armature.animation_data:
        armature.animation_data_clear()
    body = _get_object(params["body"]) if params.get("body") else None
    if body is not None and body not in meshes:
        meshes.append(body)
    garments = [o for o in meshes if body is not None and o is not body and (GARMENT_PROP in o or o.name in (params.get("garments") or []))]
    if params.get("body") and not garments:
        garments = [o for o in meshes if o is not body]
    _apply_pose(armature, "rest")
    bpy.context.view_layer.update()
    rest = {o.name: _posed(o) for o in meshes}
    size = max(float(np.ptp(np.concatenate(list(rest.values())), axis=0).max()), 1e-6)
    # The skin that an outfit hides was cut from the body, and still says where the skin is.
    skin = [body, *(o for o in meshes if HIDDEN_PROP in o and o is not body)] if body else []
    garments = [g for g in garments if g not in skin]
    starts = np.cumsum([0, *(len(rest[o.name]) for o in skin)])
    faces = [tuple(int(v + start) for v in p.vertices) for o, start in zip(skin, starts) for p in o.data.polygons]
    whole = lambda points: np.concatenate([points[o.name] for o in skin])  # noqa: E731
    depth = float(params.get("clip_depth_m", 0.002))
    under = {g.name: _skin_under(rest[g.name], whole(rest), faces) for g in garments}
    before = {n: _sunk(rest[n], whole(rest), faces, u, depth) for n, u in under.items()}
    out_dir = Path(params["output_dir"])
    images, report, skipped, warnings = [], [], [], []
    for pose in wanted:
        if not _apply_pose(armature, pose):
            skipped.append(pose)
            continue
        entry: dict[str, Any] = {"pose": pose, "stretched_edges_percent": {}, "volume_change_percent": {}}
        now = {o.name: _posed(o) for o in meshes}
        for obj in meshes:
            edges = _edges(obj)
            if len(now[obj.name]) != len(rest[obj.name]) or not len(edges):
                continue
            old = np.linalg.norm(rest[obj.name][edges[:, 0]] - rest[obj.name][edges[:, 1]], axis=1)
            new = np.linalg.norm(now[obj.name][edges[:, 0]] - now[obj.name][edges[:, 1]], axis=1)
            # Of the edges that this pose moves: a torn wrist must not get lost in a still body.
            far = np.linalg.norm(now[obj.name] - rest[obj.name], axis=1) > size * 0.01
            real = (old > size * 1e-5) & (far[edges[:, 0]] | far[edges[:, 1]])
            ratio = new[real] / old[real]
            entry["stretched_edges_percent"][obj.name] = round(float(((ratio > 2.5) | (ratio < 0.2)).mean() * 100), 2) if real.sum() > 20 else 0.0
            volume = _volume(rest[obj.name], obj)
            if volume is not None:
                entry["volume_change_percent"][obj.name] = round((_volume(now[obj.name], obj) / volume - 1) * 100, 1)
        if garments:
            entry["cloth_under_skin_percent"] = {
                n: round(float((_sunk(now[n], whole(now), faces, u, depth) & ~before[n]).mean() * 100), 2) for n, u in under.items()
            }
        for name, value in entry["stretched_edges_percent"].items():
            if value > 2:
                warnings.append(f"{pose}: {value}% of the edges of '{name}' that move are torn or crushed.")
        for name, value in entry["volume_change_percent"].items():
            if value < -15:
                warnings.append(f"{pose}: '{name}' lost {-value}% of its volume.")
        for name, value in entry.get("cloth_under_skin_percent", {}).items():
            if value > 1:
                warnings.append(f"{pose}: {value}% of '{name}' went under the skin.")
        shown = _render_views({
            "output_dir": str(out_dir), "object_names": [o.name for o in meshes if HIDDEN_PROP not in o], "mode": params.get("mode", "clay"),
            "angles_deg": params.get("angles_deg", [300]), "resolution": params.get("resolution", [420, 420]),
            "samples": params.get("samples", 8), "name": f"pose_{pose}", "evaluated": True, "elevation": 0.2, "sheet": False,
        })
        images += shown["images"]
        report.append(entry)
    return {
        "poses": report, "sheet_order": [r["pose"] for r in report], "skipped": skipped, "images": images,
        "contact_sheet": _contact_sheet(images, out_dir / "poses_sheet.png"), "warnings": warnings,
        "next": "Open the sheet. The numbers find a tear or a crossing; only looking finds a shoulder that bends in the wrong place.",
    }


def _volume(points: Any, obj: Any) -> float | None:
    """Only of a closed mesh; of an open one it means nothing."""
    if "meshmind_open" not in obj:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            obj["meshmind_open"] = any(not e.is_manifold for e in bm.edges)
        finally:
            bm.free()
    if obj["meshmind_open"]:
        return None
    obj.data.calc_loop_triangles()
    t = np.array([x.vertices[:] for x in obj.data.loop_triangles])
    value = float(np.einsum("ij,ij->i", points[t[:, 0]], np.cross(points[t[:, 1]], points[t[:, 2]])).sum() / 6)
    return value if abs(value) > 1e-12 else None


def _new_action(armature: Any, name: str) -> Any:
    old = bpy.data.actions.get(name)
    if old is not None:
        bpy.data.actions.remove(old)
    data = armature.animation_data or armature.animation_data_create()
    action = bpy.data.actions.new(name)
    action.use_fake_user = True  # kept in the file with no one playing it
    data.action = action
    for bone in armature.pose.bones:
        bone.rotation_mode = "QUATERNION"
    _reset_pose(armature)
    return action


def _key(armature: Any, frame: float, before: dict[str, Quaternion], moving: set[str]) -> None:
    for bone in armature.pose.bones:
        # The same turn has two signs: keep the one that does not spin between two keys.
        if bone.name in before and before[bone.name].dot(bone.rotation_quaternion) < 0:
            bone.rotation_quaternion.negate()
        before[bone.name] = bone.rotation_quaternion.copy()
        bone.keyframe_insert("rotation_quaternion", frame=frame)
        if bone.name in moving or bone_roles.role(bone.name) == "hips":
            bone.keyframe_insert("location", frame=frame)


def _fps() -> float:
    render = bpy.context.scene.render
    return render.fps / render.fps_base


def op_clip_create(params: dict[str, Any]) -> dict[str, Any]:
    """A clip from poses written as turns of bones. For tails, ears, wings and simple movements."""
    _load_or_reset_blend(params.get("blend_in"))
    armature, name = _armature(params), str(params["name"])
    keys = sorted(params["keys"], key=lambda k: float(k["time"]))
    loop = bool(params.get("loop", False))
    if len(keys) < 2 or float(keys[-1]["time"]) <= float(keys[0]["time"]):
        raise ValueError("A clip needs at least two keys at different times.")
    axes = {"x": X, "y": Y, "z": Z}
    _new_action(armature, name)
    before: dict[str, Quaternion] = {}
    moving = {n for key in keys for n in (key.get("moves") or {})}
    moving = {b for n in moving for b in _find_bones(armature, n)}
    fps, start = _fps(), float(keys[0]["time"])
    for i, key in enumerate(keys):
        source = keys[0] if loop and i == len(keys) - 1 else key  # the last equals the first, or the loop jumps
        _reset_pose(armature)
        order = {b.name: n for n, b in enumerate(armature.data.bones)}
        turns = []
        for bone, degrees in {**(params.get("base") or {}), **(source.get("turns") or {})}.items():
            found = _find_bones(armature, bone)
            if not found:
                raise ValueError(f"No bone '{bone}'. The skeleton has: {', '.join(order)}")
            turns += [(order[f], f, degrees) for f in found]
        for _, bone, degrees in sorted(turns):  # parents first
            for axis, value in zip("xyz", degrees):
                if value:
                    _turn(armature, bone, axes[axis], float(value))
        for bone, shift in (source.get("moves") or {}).items():
            for found in _find_bones(armature, bone):
                pose = armature.pose.bones[found]
                pose.matrix = Matrix.Translation(armature.matrix_world.to_3x3().inverted() @ Vector(shift)) @ pose.matrix
                bpy.context.view_layer.update()
        _key(armature, 1 + (float(key["time"]) - start) * fps, before, moving)
    return _finish_clip(params, armature, name, loop, [])


def _finish_clip(params: dict[str, Any], armature: Any, name: str, loop: bool, warnings: list[str], **extra: Any) -> dict[str, Any]:
    action = bpy.data.actions[name]
    first, last = action.frame_range
    action.use_frame_range = True
    action.frame_start, action.frame_end = first, last
    action.use_cyclic = loop
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = int(first), int(math.ceil(last))
    scene.frame_set(int(first))
    # Saved at rest, with no clip playing: a bake or another clip must not find it in this pose.
    armature.animation_data.action = None
    _reset_pose(armature)
    _save_blend(params.get("blend_out"))
    return {
        "clip": name, "armature": armature.name, "frames": int(round(last - first)) + 1, "seconds": round((last - first) / _fps(), 3),
        "loop": loop, "clips_in_scene": sorted(a.name for a in bpy.data.actions), **extra, "warnings": warnings,
    }


def _import_motion(path: Path) -> tuple[list[Any], float]:
    """What came in, and how many frames of this scene one frame of the file is worth."""
    before, render = set(bpy.data.objects), bpy.context.scene.render
    rate, ours = (render.fps, render.fps_base), _fps()
    suffix = path.suffix.lower()
    if suffix == ".bvh":
        bpy.ops.import_anim.bvh(filepath=str(path), update_scene_fps=False, update_scene_duration=False, use_fps_scale=True, rotate_mode="QUATERNION", axis_forward="-Z", axis_up="Y")
    elif suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif suffix == ".fbx":
        (bpy.ops.wm.fbx_import if hasattr(bpy.ops.wm, "fbx_import") else bpy.ops.import_scene.fbx)(filepath=str(path))
    else:
        raise ValueError(f"Unsupported clip format: {suffix} (use .bvh, .glb or .fbx)")
    ratio = ours / _fps()
    render.fps, render.fps_base = rate  # the FBX importer changes it, and with it the speed of every other clip
    return [o for o in bpy.data.objects if o not in before], ratio


def _direction(armature: Any, bone: Any) -> Vector:
    """Where the limb goes: to the next joint, since the tail of an imported bone may point anywhere."""
    role = _role_of(armature, bone.name)
    after = {"upper_arm": "lower_arm", "lower_arm": "hand", "upper_leg": "lower_leg", "lower_leg": "foot", "foot": "toe", "shoulder": "upper_arm"}
    tail = bone.tail_local
    if role and "_" in role:
        side, part = role.split("_", 1)
        following = _role_bones(armature).get(f"{side}_{after.get(part)}")
        if following:
            tail = following[0].head_local
    return (armature.matrix_world.to_3x3() @ (tail - bone.head_local)).normalized()


def op_clip_import(params: dict[str, Any]) -> dict[str, Any]:
    """Pass a clip of another skeleton to this one, bone by bone, by what each bone is."""
    _load_or_reset_blend(params.get("blend_in"))
    path = Path(params["path"])
    if not path.is_file():
        raise FileNotFoundError(f"Clip not found: {path}")
    target = _armature(params)
    kept = set(bpy.data.actions)
    came, ratio = _import_motion(path)
    try:
        rigs = [o for o in came if o.type == "ARMATURE"]
        if not rigs:
            raise ValueError(f"No skeleton in {path.name}.")
        source = rigs[0]
        actions = [a for a in bpy.data.actions if a not in kept]
        in_file = [_clip_name(a) for a in actions]
        if params.get("source_clip"):
            wanted = str(params["source_clip"])
            chosen = [a for a in actions if wanted in (a.name, _clip_name(a))]
            if not chosen:
                raise ValueError(f"No clip '{wanted}' in the file. It has: {', '.join(in_file)}")
            actions = chosen
        elif source.animation_data and source.animation_data.action in actions:
            actions = [source.animation_data.action]
        if not actions:
            raise ValueError(f"No movement in {path.name}.")
        report, warnings = _retarget(params, source, actions[0], target, ratio)
        if len(in_file) > 1 and not params.get("source_clip"):
            warnings.append(f"The file has {len(in_file)} clips ({', '.join(in_file)}), and one was used. Pass source_clip to choose.")
    finally:
        for obj in came:
            bpy.data.objects.remove(obj)
        # The clip of the other skeleton stays out of the file; so do its meshes and materials.
        for action in [a for a in bpy.data.actions if a not in kept and a.name != str(params["name"])]:
            bpy.data.actions.remove(action)
        bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    return _finish_clip(params, target, str(params["name"]), bool(params.get("loop") or params.get("cycle")), warnings, **report)


def _clip_name(action: Any) -> str:
    """The name in the file: without the number of a repeated one, nor the skeleton that FBX puts before it."""
    return re.sub(r"\.\d{3}$", "", action.name).rsplit("|", 1)[-1]


def _finger(name: str) -> tuple | None:
    """(side, finger, phalanx): Index02_L and LeftHandIndex2 are the same."""
    found, digits = bone_roles.FINGERS.search(name.lower()), re.findall(r"\d+", name)
    return (bone_roles.side(name)[0], found[0].replace("little", "pinky"), int(digits[-1]) if digits else 1) if found else None


def _retarget(params: dict[str, Any], source: Any, motion: Any, target: Any, ratio: float) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    data = source.animation_data or source.animation_data_create()
    data.action = motion
    if data.action_slot is None and motion.slots:
        data.action_slot = motion.slots[0]
    for track in list(data.nla_tracks):
        data.nla_tracks.remove(track)
    source_roles, target_roles = _role_bones(source), _role_bones(target)
    names = {str(k): str(v) for k, v in (params.get("bone_map") or {}).items()}
    # A bone with the same name is the same bone: tails, ears and paws have no common role.
    called = {b.name.rsplit(":", 1)[-1]: b.name for b in source.data.bones}
    pairs = {b.name: called[b.name.rsplit(":", 1)[-1]] for b in target.data.bones if b.use_deform and b.name.rsplit(":", 1)[-1] in called}
    for role, bones in target_roles.items():
        theirs = source_roles.get(role)
        if not theirs:
            continue
        for i, bone in enumerate(bones):
            # Spines have other counts: spread them, ends with ends.
            pick = round(i * (len(theirs) - 1) / max(1, len(bones) - 1)) if len(bones) > 1 else len(theirs) - 1
            pairs.setdefault(bone.name, theirs[pick].name)
    for mine, theirs in names.items():
        if mine not in target.data.bones or theirs not in source.data.bones:
            raise ValueError(f"bone_map: '{mine}' has to be a bone of the character, and '{theirs}' one of the clip ({', '.join(b.name for b in source.data.bones)}).")
        pairs[mine] = theirs
    fingers = {_finger(b.name): b.name for b in reversed(source.data.bones) if _finger(b.name)}
    for bone in target.data.bones:
        if bone.name not in pairs and _finger(bone.name) in fingers:
            pairs[bone.name] = fingers[_finger(bone.name)]
    if len(pairs) < 3:
        raise ValueError(f"Only {len(pairs)} bones were recognized. Pass bone_map with your bone and theirs. The clip has: {', '.join(b.name for b in source.data.bones)}")

    scene = bpy.context.scene
    fps = _fps()
    first, last = motion.frame_range
    scene.frame_set(int(first))  # the skeleton itself may move, and not only its bones
    bpy.context.view_layer.update()
    begin, stop = float(params.get("start") or 0), params.get("end")
    span = (last - first) * ratio / fps
    if not 0 <= begin < span or (stop is not None and not begin < float(stop)):
        raise ValueError(f"start and end are seconds of the clip, which has {span:.2f}.")
    first, last = first + begin * fps / ratio, min(last, first + float(stop) * fps / ratio) if stop is not None else last
    steps = max(1, int(round((last - first) * ratio)))
    if steps > 5000:
        raise ValueError(f"The clip has {steps} frames. Pass a shorter one.")

    s_world, t_world = source.matrix_world.to_quaternion(), target.matrix_world.to_quaternion()
    s_rest = {n: s_world @ source.data.bones[n].matrix_local.to_quaternion() for n in set(pairs.values())}
    t_rest = {n: t_world @ target.data.bones[n].matrix_local.to_quaternion() for n in pairs}
    # The two may not look the same way: compare the line from hip to hip.
    here, there = _facing(target, target_roles), _facing(source, source_roles)
    facing = here.rotation_difference(there) if here is not None and there is not None else Quaternion()
    back = facing.inverted()
    aim: dict[str, Quaternion] = {}
    for mine, theirs in pairs.items():
        role = _role_of(target, mine).split("_", 1)[-1]
        if role in {"upper_arm", "lower_arm", "hand", "upper_leg", "lower_leg"}:
            a, b = _direction(target, target.data.bones[mine]), back @ _direction(source, source.data.bones[theirs])
            # Bent legs at rest, as of an animal on its toes, keep their bend.
            keep = role.endswith("leg") and a.angle(b) > math.radians(15) or role == "hand" and a.angle(b) > math.radians(60)
            aim[mine] = Quaternion() if keep else a.rotation_difference(b)
        else:
            aim[mine] = Quaternion()

    standing = _hip_height(source, source_roles)
    size = _hip_height(target, target_roles) / standing
    hips = next((b.name for b in target_roles.get("hips", [])), None)
    theirs_hips = pairs.get(hips) if hips else None
    rest_place = source.matrix_world @ source.data.bones[theirs_hips].head_local if theirs_hips else Vector()
    if theirs_hips:
        # Some files have the skeleton at rest with the hips on the floor, and only the movement lifts it.
        height = (source.matrix_world @ source.pose.bones[theirs_hips].head).z
        if abs(height - standing) < abs(height - rest_place.z):
            rest_place.z = standing
    in_place, loop = bool(params.get("in_place", False)), bool(params.get("loop", False))

    turns: list[dict[str, Quaternion]] = []
    places: list[Vector] = []
    for step in range(steps + 1):
        at = first + step / ratio
        scene.frame_set(int(at), subframe=at - int(at))
        bpy.context.view_layer.update()
        turned = source.matrix_world.to_quaternion()
        frame = {}
        for mine, theirs in pairs.items():
            now = turned @ source.pose.bones[theirs].matrix.to_quaternion()
            moved = back @ (now @ s_rest[theirs].inverted()) @ facing
            frame[mine] = moved @ aim[mine] @ t_rest[mine]
        turns.append(frame)
        if theirs_hips:
            places.append(back @ (source.matrix_world @ source.pose.bones[theirs_hips].head - rest_place) * size)
        else:
            places.append(Vector())
    cycle = None
    if params.get("straighten") or params.get("cycle"):
        _straighten(turns, places, hips, t_rest, fps)
    if params.get("cycle"):
        loop = True
        begin_at, length, error = _find_cycle(turns, hips, fps)
        turns, places = turns[begin_at:begin_at + length + 1], places[begin_at:begin_at + length + 1]
        steps, cycle = length, [round(begin + begin_at / fps, 2), round(begin + (begin_at + length) / fps, 2)]
        if error > 8:
            warnings.append(f"The best cycle does not close well ({error:.0f} degrees on average): it may not be a walk or a run.")
    travel = places[-1] - places[0]
    if in_place:
        places = [p - Vector((travel.x, travel.y, 0)) * (i / steps) - Vector((places[0].x, places[0].y, 0)) for i, p in enumerate(places)]
    if loop:
        blend = max(2, min(steps // 3, int(fps * 0.25)))
        for k in range(blend + 1):
            share, i = 0.5 - 0.5 * math.cos(math.pi * k / blend), steps - blend + k
            for mine in pairs:
                turns[i][mine] = turns[i][mine].slerp(turns[0][mine] if turns[i][mine].dot(turns[0][mine]) >= 0 else -turns[0][mine], share)
            goal = places[0] + (Vector((0, 0, 0)) if in_place else Vector((travel.x, travel.y, 0)))
            places[i] = places[i].lerp(goal, share)

    follow = _followers(target, set(pairs)) if params.get("follow_through", True) else []
    name = str(params["name"])
    old = [(a, a.name) for a in bpy.data.actions if a.name == name and a is not motion]
    for action, _ in old:
        bpy.data.actions.remove(action)
    if motion.name == name:
        motion.name = name + "_source"
    _new_action(target, name)
    order = [b.name for b in target.data.bones if b.name in pairs]
    before: dict[str, Quaternion] = {}
    late: dict[str, Quaternion] = {}
    lowest: list[float] = []
    feet = [b.name for side in ("left", "right") for part in ("foot", "toe") for b in target_roles.get(f"{side}_{part}", [])]
    rest_low = min(((target.matrix_world @ p).z for n in feet for p in (target.data.bones[n].head_local, target.data.bones[n].tail_local)), default=0.0)
    unturn = t_world.inverted()
    into = target.matrix_world.to_3x3().inverted()
    rounds = 2 if loop and follow else 1  # the first round only gives the tail its speed
    for turn_round in range(rounds):
        for step in range(steps + 1):
            _reset_pose(target)
            for mine in order:
                bone = target.pose.bones[mine]
                bpy.context.view_layer.update()
                place = bone.matrix.translation.copy()
                if mine == hips:
                    place += into @ places[step]
                bone.matrix = Matrix.LocRotScale(place, unturn @ turns[step][mine], None)
            bpy.context.view_layer.update()
            for mine, stiff in follow:
                bone = target.pose.bones[mine]
                goal = bone.matrix.to_quaternion()
                past = late.get(mine, goal)
                late[mine] = past.slerp(goal if past.dot(goal) >= 0 else -goal, stiff)
                bone.matrix = Matrix.LocRotScale(bone.matrix.translation, late[mine], None)
                bpy.context.view_layer.update()
            if turn_round == rounds - 1:
                lowest.append(min(((target.matrix_world @ p).z for n in feet for p in (target.pose.bones[n].head, target.pose.bones[n].tail)), default=rest_low))
                _key(target, 1 + step, before, {hips} if hips else set())
    if hips and lowest:
        # The lowest point of the whole clip touches the ground where the foot rested.
        lift = rest_low - float(np.percentile(lowest, 5))
        if abs(lift) > _hip_height(target, target_roles) * 0.25:
            warnings.append("The feet never come near the ground in this clip, as in a swim or a fall: its height was kept.")
        elif abs(lift) > 1e-4:
            _raise_hips(target, name, hips, into @ Vector((0, 0, lift)))
    if loop and follow:
        _close(target, name, [m for m, _ in follow])
    sources = [{"kind": "clip", "file": Path(params["path"]).name, "license": str(params.get("license_id") or "unknown")}]
    if params.get("source_url"):
        sources[0]["url"] = str(params["source_url"])
    if params.get("sources"):
        sources = params["sources"]
    # On the clip itself: it goes with whatever is exported with it, and leaves when it is replaced.
    _set_sources(bpy.data.actions[name], sources)
    unmoved = [b.name for b in target.data.bones if b.use_deform and b.name not in pairs and b.name not in {m for m, _ in follow}]
    if unmoved:
        warnings.append(f"Bones that this clip does not move: {', '.join(unmoved)}.")
    if sources[0]["license"] == "unknown":
        warnings.append("The license of the clip is not known: pass license_id, or the asset is not cleared for commercial use.")
    return {
        "mapped_bones": pairs, "follow_through": [m for m, _ in follow], "travel_m": [round(float(x), 3) for x in travel],
        # In place, the ground passes under the feet: sliding is right.
        **({"cycle_seconds": cycle} if cycle else {}),
        "foot_slide_cm": None if in_place else _foot_slide(target, target_roles, steps, rest_low),
    }, warnings


def _straighten(turns: list, places: list, hips: str | None, rest: dict[str, Quaternion], fps: float) -> None:
    """A walk on a winding path, made to go straight ahead. The sway of each step stays."""
    if hips is None:
        return
    front = [(frame[hips] @ rest[hips].inverted()) @ Vector((0, -1, 0)) for frame in turns]
    heading = np.unwrap([math.atan2(v.x, -v.y) for v in front])
    reach = max(1, int(fps * 0.6))
    padded = np.pad(heading, reach, mode="edge")
    calm = np.convolve(padded, np.ones(2 * reach + 1) / (2 * reach + 1), mode="valid")
    where, before = places[0].copy(), places[0].copy()
    for i, frame in enumerate(turns):
        fix = Quaternion((0, 0, 1), -float(calm[i]))
        step = fix @ (places[i] - before)
        before = places[i].copy()
        where = where + step
        places[i] = Vector((where.x, where.y, places[i].z))
        for name in frame:
            frame[name] = fix @ frame[name]


def _find_cycle(turns: list, hips: str | None, fps: float) -> tuple[int, int, float]:
    """(first frame, frames, how far the ends are, in degrees) of the pair of steps that repeats best."""
    limbs = [n for n in turns[0] if (bone_roles.role(n) or "").split("_", 1)[-1] in {"upper_leg", "lower_leg", "foot", "upper_arm", "lower_arm"}] or list(turns[0])
    pose = np.array([[list(frame[n]) for n in limbs] for frame in turns])
    short, long = int(fps * 0.5), min(int(fps * 2.2), len(turns) - 2)
    if long <= short:
        raise ValueError("The clip is too short for a cycle of steps: it needs more than half a second.")

    def gap(a: int, b: int) -> float:
        dots = np.clip(np.abs((pose[a] * pose[b]).sum(axis=1)), 0, 1)
        return float(np.degrees(2 * np.arccos(dots)).mean())

    found = [
        (start, size, gap(start, start + size) + gap(start + 1, start + size + 1), gap(start, start + size // 2))
        for start in range(len(turns) - short - 1) for size in range(short, min(long, len(turns) - 2 - start) + 1)
    ]
    # Half a cycle later the legs are swapped. Where they are not, the character is standing still.
    widest = max((f[3] for f in found), default=0.0)
    best = None
    for start, size, ends, swing in found:
        if swing > max(5.0, widest * 0.6) and (best is None or ends < best[2] - 0.2):
            best = (start, size, ends)
    if best is None:
        raise ValueError("No repeated steps were found in this clip.")
    return best[0], best[1], best[2] / 2


def _facing(rig: Any, roles: dict[str, list[Any]]) -> Quaternion | None:
    """The turn about Z that takes +X to the line from the right hip to the left one."""
    left, right = roles.get("left_upper_leg"), roles.get("right_upper_leg")
    if not left or not right:
        return None
    line = rig.matrix_world.to_3x3() @ (left[0].head_local - right[0].head_local)
    return Quaternion((0, 0, 1), math.atan2(line.y, line.x))


def _hip_height(rig: Any, roles: dict[str, list[Any]]) -> float:
    hips, feet = roles.get("hips"), roles.get("left_foot") or roles.get("right_foot")
    ends = [(rig.matrix_world @ b.head_local).z for b in rig.data.bones]
    low = min(min(ends), (rig.matrix_world @ feet[0].head_local).z) if feet else min(ends)
    top = (rig.matrix_world @ hips[0].head_local).z if hips else max(ends)
    return max(top - low, 1e-3)


def _followers(rig: Any, mapped: set[str]) -> list[tuple[str, float]]:
    """Tail, ears and other chains: they arrive later than what carries them, the tip the latest."""
    out = []
    for bone in rig.data.bones:
        if bone.name in mapped or not bone.use_deform or bone_roles.role(bone.name) or bone_roles.FINGERS.search(bone.name.lower()):
            continue
        depth, parent = 0, bone.parent
        while parent is not None and parent.name not in mapped and parent.use_deform:
            depth, parent = depth + 1, parent.parent
        if parent is not None and re.search(r"\d\d(_[LR])?$", bone.name):
            out.append((bone.name, max(0.18, 0.5 - depth * 0.07)))
    return out


def _curves(rig: Any, name: str) -> list[Any]:
    action = bpy.data.actions[name]
    slot = rig.animation_data.action_slot
    return [c for layer in action.layers for strip in layer.strips for bag in [strip.channelbag(slot)] if bag for c in bag.fcurves]


def _raise_hips(rig: Any, name: str, hips: str, shift: Vector) -> None:
    own = rig.data.bones[hips].matrix_local.to_3x3().inverted() @ shift
    for curve in _curves(rig, name):
        if curve.data_path == f'pose.bones["{hips}"].location':
            for key in curve.keyframe_points:
                key.co.y += own[curve.array_index]
            curve.update()


def _close(rig: Any, name: str, bones: list[str]) -> None:
    for curve in _curves(rig, name):
        if any(curve.data_path == f'pose.bones["{b}"].rotation_quaternion' for b in bones):
            points = curve.keyframe_points
            gap, count = points[0].co.y - points[-1].co.y, len(points)
            for i, key in enumerate(points):
                key.co.y += gap * (i / (count - 1)) ** 4
            curve.update()


def _foot_slide(rig: Any, roles: dict[str, list[Any]], steps: int, ground: float) -> dict[str, float]:
    """How far a foot on the ground moves between two frames, at worst."""
    out = {}
    for side in ("left", "right"):
        bones = roles.get(f"{side}_toe") or roles.get(f"{side}_foot")
        if not bones:
            continue
        spots = []
        for step in range(steps + 1):
            bpy.context.scene.frame_set(1 + step)
            spots.append(np.array(rig.matrix_world @ rig.pose.bones[bones[0].name].head))
        spots = np.array(spots)
        down = spots[:, 2] < ground + 0.03
        both = down[1:] & down[:-1]
        jump = np.linalg.norm(np.diff(spots[:, :2], axis=0), axis=1)
        out[side] = round(float(jump[both].max() * 100), 1) if both.any() else 0.0
    return out


def op_clip_preview(params: dict[str, Any]) -> dict[str, Any]:
    """Frames of a clip side by side."""
    _load_or_reset_blend(params.get("blend_in"))
    name = str(params["clip"])
    action = bpy.data.actions.get(name)
    if action is None:
        raise ValueError(f"No clip '{name}'. The scene has: {', '.join(a.name for a in bpy.data.actions) or 'none'}")
    movers = []
    for obj in bpy.data.objects:
        slot = next((s for s in action.slots if s.name_display == obj.name), None)
        if obj.type == "ARMATURE" or slot is not None:
            data = obj.animation_data or obj.animation_data_create()
            if obj.type == "ARMATURE":
                _reset_pose(obj)
            data.action = action
            if slot is not None:
                data.action_slot = slot
            elif data.action_slot is None and action.slots:
                data.action_slot = action.slots[0]
            movers.append(obj)
    count = max(2, min(16, int(params.get("frames", 8))))
    first, last = action.frame_range
    images = []
    out = Path(params["output_dir"])
    for i in range(count):
        # A clip that loops ends as it starts: the last frame would be shown twice.
        share = i / (count if action.use_cyclic else count - 1)
        bpy.context.scene.frame_set(int(round(first + (last - first) * share)))
        images += _render_views({
            "output_dir": str(out), "object_names": params.get("object_names"), "mode": params.get("mode", "clay"),
            "angles_deg": [int(params.get("angle_deg", 0))], "resolution": params.get("resolution", [360, 360]),
            "samples": 8, "name": f"clip_{name}_{i:02d}", "evaluated": True, "elevation": 0.15, "sheet": False, "wide": 1.15,
        })["images"]
    return {"clip": name, "images": images, "contact_sheet": _contact_sheet(images, out / f"clip_{name}_sheet.png", columns=4)}


# ---------------------------------------------------------------- parts that move

def op_part_set_joint(params: dict[str, Any]) -> dict[str, Any]:
    """Put the pivot of a rigid part where it turns or slides, and say how far it goes."""
    _load_or_reset_blend(params.get("blend_in"))
    obj = _get_object(str(params["object_name"]))
    if obj.find_armature() is not None:
        raise ValueError(f"'{obj.name}' follows a skeleton. A joint is for a rigid part.")
    kind, axis = str(params["type"]).lower(), str(params["axis"]).lower()
    if kind not in {"hinge", "slide", "spin"} or axis not in {"x", "y", "z"}:
        raise ValueError("type is hinge, slide or spin; axis is x, y or z.")
    low, high = float(params.get("min", 0.0)), float(params.get("max", 360.0 if kind == "spin" else 0.0))
    if high <= low:
        raise ValueError("max has to be above min: degrees for hinge, meters for slide.")
    _make_single_user(obj)
    points = _world_vertices(obj)
    pivot = params.get("pivot", "center")
    corner, size = points.min(axis=0), np.ptp(points, axis=0)
    if isinstance(pivot, str):
        # "min_y max_z": the middle of the part, moved to these sides.
        place = corner + size / 2
        for word in pivot.lower().split():
            match = re.fullmatch(r"(min|max)_([xyz])", word)
            if match:
                i = "xyz".index(match[2])
                place[i] = corner[i] + (size[i] if match[1] == "max" else 0)
            elif word != "center":
                raise ValueError("pivot is a point [x, y, z], 'center', or sides such as 'max_y min_z'.")
    else:
        place = np.array([float(v) for v in pivot])
    spot = Vector(place)
    followers = [(c, c.matrix_world.copy()) for c in obj.children]
    parent = _get_object(str(params["parent"])) if params.get("parent") else obj.parent
    above = parent
    while above is not None:
        if above is obj:
            raise ValueError(f"'{parent.name}' already hangs from '{obj.name}'.")
        above = above.parent
    if parent is not None:
        _, turned, size_of = parent.matrix_world.decompose()
        if turned.angle > 1e-3 or (size_of - Vector((1, 1, 1))).length > 1e-3:
            raise ValueError(f"'{parent.name}' has a rotation or scale that was not applied, and the part would move along the wrong axis: run asset_normalize_transforms first, with scope parts.")
    before = {c.name: c.location.copy() for c in obj.children}
    obj.data.transform(Matrix.Translation(-spot) @ obj.matrix_world, shape_keys=True)
    if obj.matrix_world.determinant() < 0:
        obj.data.flip_normals()
    obj.parent = parent
    if parent is not None:
        obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.rotation_mode = "XYZ"
    obj.matrix_world = Matrix.Translation(spot)
    bpy.context.view_layer.update()
    for child, world in followers:
        child.matrix_world = world
        _shift_clips(child, child.location - before[child.name])
    joint = {
        "part": obj.name, "type": kind, "axis": axis.upper(), "axes": "Blender: Z up, front -Y",
        ("min_m" if kind == "slide" else "min_deg"): low, ("max_m" if kind == "slide" else "max_deg"): high,
        "parent": parent.name if parent else None, "pivot": [round(float(v), 4) for v in place],
    }
    obj[JOINT_PROP] = json.dumps(joint)
    if params.get("clip"):
        _joint_clip(obj, joint, str(params["clip"]), float(params.get("seconds", 1.0)))
    _save_blend(params.get("blend_out"))
    joints = [json.loads(o[JOINT_PROP]) for o in bpy.data.objects if JOINT_PROP in o]
    return {"joint": joint, "all_joints": joints, "warnings": []}


def _part_curves(obj: Any, action: Any) -> list[Any]:
    slot = next((s for s in action.slots if s.name_display == obj.name), None)
    bags = [strip.channelbag(slot) for layer in action.layers for strip in layer.strips] if slot else []
    return [bag for bag in bags if bag]


def _shift_clips(obj: Any, shift: Vector) -> None:
    """The clips of a part that slides, when what it hangs from got another pivot."""
    for action in bpy.data.actions:
        for curve in (c for bag in _part_curves(obj, action) for c in bag.fcurves if c.data_path == "location"):
            for key in curve.keyframe_points:
                key.co.y += shift[curve.array_index]
            curve.update()


def _joint_clip(obj: Any, joint: dict[str, Any], name: str, seconds: float) -> None:
    """Several parts may share a clip: each has its own slot in it."""
    action = bpy.data.actions.get(name) or bpy.data.actions.new(name)
    action.use_fake_user = True
    data = obj.animation_data or obj.animation_data_create()
    data.action = action
    slot = next((s for s in action.slots if s.name_display == obj.name), None) or action.slots.new("OBJECT", obj.name)
    data.action_slot = slot
    for bag in _part_curves(obj, action):
        bag.fcurves.clear()  # the joint may have been of another kind
    index, last = "XYZ".index(joint["axis"]), 1 + seconds * _fps()
    path = "location" if joint["type"] == "slide" else "rotation_euler"
    values = getattr(obj, path)
    start = values[index]
    low = joint.get("min_m", math.radians(joint.get("min_deg", 0)))
    high = joint.get("max_m", math.radians(joint.get("max_deg", 0)))
    # From where the part rests to its far end: a lid with limits from -100 to 0 opens, and does not close.
    first = low if joint["type"] == "spin" else min(max(0.0, low), high)
    end = high if joint["type"] == "spin" or abs(high - first) >= abs(low - first) else low
    for share, frame in ((0, 1), (0.5, (1 + last) / 2), (1, last)) if joint["type"] == "spin" else ((0, 1), (1, last)):
        values[index] = start + first + (end - first) * share
        obj.keyframe_insert(path, frame=frame)
    if joint["type"] == "spin":
        bag = next(b for layer in action.layers for strip in layer.strips for b in [strip.channelbag(slot)] if b)
        for curve in bag.fcurves:
            for key in curve.keyframe_points:
                key.interpolation = "LINEAR"
        action.use_cyclic = True
    values[index] = start
    data.action = None  # at rest until the game plays it


OPERATIONS = {
    "rig_landmarks": op_rig_landmarks,
    "rig_create": op_rig_create,
    "mesh_rebuild": op_mesh_rebuild,
    "rig_rename_bones": op_rig_rename_bones,
    "rig_transfer_weights": op_rig_transfer_weights,
    "rig_pose_test": op_rig_pose_test,
    "garment_from_body": op_garment_from_body,
    "body_hide_covered": op_body_hide_covered,
    "fur_tufts": op_fur_tufts,
    "clip_create": op_clip_create,
    "clip_import": op_clip_import,
    "clip_preview": op_clip_preview,
    "part_set_joint": op_part_set_joint,
}
