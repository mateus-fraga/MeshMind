"""A face that talks and blinks, on a body whose mouth and eyes are only painted. No AI.

The mouth is cut open along a line, with an inside, teeth and a tongue. The eyelids wait under the skin of the brow.
Jaw, tongue and eyelids get bones, and the same movements also exist as blend shapes.

Axes: Z up, the character looks to -Y, its left side is +X. Points are in world meters.
"""

from __future__ import annotations

import heapq
import math
import re
from pathlib import Path
from typing import Any

import bmesh  # type: ignore[import-not-found]
import bpy  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]
from mathutils import Matrix, Vector  # type: ignore[import-not-found]
from mathutils.bvhtree import BVHTree  # type: ignore[import-not-found]
from mathutils.kdtree import KDTree  # type: ignore[import-not-found]
from ops_character import (  # type: ignore[import-not-found]
    _armature,
    _edges,
    _find_bones,
    KIND_LAYER,
    _flat,
    _limit,
    _posed,
    _read_weights,
    _reset_pose,
    _spread,
    _write_weights,
)
from ops_games_pc import (  # type: ignore[import-not-found]
    LOD_SUFFIX_RE,
    _contact_sheet,
    _get_object,
    _load_or_reset_blend,
    _render_views,
    _save_blend,
    _world_vertices,
)
from ops_lods import _maps  # type: ignore[import-not-found]

FACE_PROP = "meshmind_face"
LENS = 0.36  # half the width that the preview lens covers, per meter of distance
MOUTH = ("mouth_front", "mouth_corner_l", "mouth_corner_r")
EYE = ("inner", "outer", "top", "bottom")
SKIN, ROOF, FLOOR, TEETH_UP, TEETH_LOW, TONGUE, LID_L, LID_R = range(8)  # the gums count as teeth
# jaw (share of open_deg), wide, round, press, tongue
SPEECH = {
    "sil": (0, 0, 0, 0, 0), "PP": (0, 0, 0.1, 1, 0), "FF": (0.1, 0.1, 0, 0.7, 0), "TH": (0.35, 0.1, 0, 0, 0.8), "DD": (0.28, 0.2, 0, 0, 0.6),
    "kk": (0.4, 0.1, 0, 0, 0), "CH": (0.28, 0, 0.5, 0, 0), "SS": (0.14, 0.5, 0, 0, 0.2), "nn": (0.28, 0.1, 0, 0, 0.8), "RR": (0.28, 0, 0.4, 0, 0.3),
    "aa": (1, 0, 0, 0, 0), "E": (0.6, 0.6, 0, 0, 0), "ih": (0.4, 0.5, 0, 0, 0), "oh": (0.72, 0, 0.6, 0, 0), "ou": (0.4, 0, 1, 0, 0),
}
# One side, from the middle to the back: (kind, height, width, gap after), in heights of the upper fang.
# The lower fang closes in front of the upper one, in the gap behind the third incisor. Sources in references/face.md.
CANINE = {
    "up": [("edge", 0.28, 0.20, 0), ("edge", 0.32, 0.22, 0), ("fang", 0.45, 0.30, 0.35), ("fang", 1.0, 0.58, 0.12), ("point", 0.20, 0.26, 0.08), ("point", 0.32, 0.45, 0.06),
           ("point", 0.38, 0.52, 0.03), ("point", 0.55, 0.90, 0), ("point", 0.35, 0.55, 0), ("point", 0.20, 0.30, 0)],
    "low": [("edge", 0.22, 0.16, 0), ("edge", 0.26, 0.18, 0), ("edge", 0.30, 0.22, 0.03), ("fang", 0.90, 0.58, 0.48), ("point", 0.15, 0.18, 0.12), ("point", 0.28, 0.38, 0.08),
            ("point", 0.32, 0.45, 0.06), ("point", 0.38, 0.52, 0.03), ("point", 0.55, 1.0, 0), ("point", 0.25, 0.42, 0)],
}
# In widths of the first upper incisor.
FLAT = {
    "up": [("block", 1.15, 1.0, 0.02), ("block", 1.0, 0.78, 0.02), ("block", 1.15, 0.86, 0.02), ("block", 0.95, 0.8, 0.02), ("block", 0.9, 0.8, 0.02), ("block", 0.8, 1.2, 0.02), ("block", 0.75, 1.1, 0)],
    "low": [("block", 0.95, 0.62, 0.02), ("block", 0.95, 0.68, 0.02), ("block", 1.05, 0.78, 0.02), ("block", 0.95, 0.8, 0.02), ("block", 0.9, 0.8, 0.02), ("block", 0.8, 1.25, 0.02), ("block", 0.75, 1.2, 0)],
}
BASIC = {"MouthOpen": "aa", "MouthWide": "E", "MouthRound": "ou", "MouthPressed": "PP"}


def _step(x: Any) -> Any:
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _tree_of(objects: list[Any]) -> BVHTree:
    points, faces = [], []
    for obj in objects:
        start = len(points)
        points += [Vector(p) for p in _world_vertices(obj)]
        faces += [tuple(v + start for v in p.vertices) for p in obj.data.polygons]
    return BVHTree.FromPolygons(points, faces, epsilon=0.0)


# ---------------------------------------------------------------- points

def _head_frame(obj: Any, points: dict[str, Vector]) -> tuple[Vector, float]:
    if len(points) >= 4:
        spots = np.array(list(points.values()))
        middle = (spots.min(0) + spots.max(0)) / 2
        return Vector(middle), float(np.linalg.norm(spots.max(0) - spots.min(0))) * 0.75
    rig = obj.find_armature()
    names = _find_bones(rig, "head") if rig else []
    world = _world_vertices(obj)
    if names:
        world = world[_read_weights(obj, names).sum(axis=1) > 0.5]
    else:
        top = world[:, 2].max()
        world = world[world[:, 2] > top - 0.2 * (top - world[:, 2].min())]
    if not len(world):
        raise ValueError("The body has no vertex on the head: pass center and size_m.")
    low, high = world.min(0), world.max(0)
    return Vector(((low[0] + high[0]) / 2, low[1] + (high[1] - low[1]) * 0.35, (low[2] + high[2]) / 2)), float((high - low)[[0, 2]].max()) * 0.62


def _view(angle: float, center: Vector, radius: float) -> tuple[Vector, Vector, Vector, Vector, float]:
    """Place of the camera, the way it looks, and right and up in the picture."""
    away = radius * 2.7
    out = Vector((math.cos(math.radians(angle)), math.sin(math.radians(angle)), 0))
    return center + out * away, -out, (-out).cross(Vector((0, 0, 1))), Vector((0, 0, 1)), away


def _draw_points(params: dict[str, Any], obj: Any, points: dict[str, Vector], center: Vector, radius: float, angles: list[int], side: int) -> dict[str, Any]:
    """The points on the face, the line where the mouth will be cut, and the outline of each eyelid. Nothing stays in the file."""
    colors = {"mouth": (1, 0.02, 0.02), "eye_l": (0.05, 1, 0.05), "eye_r": (0.05, 0.4, 1), "jaw_h": (1, 0.8, 0), "chin": (1, 0.8, 0)}
    spots = [(p, 0.011, next(c for k, c in colors.items() if n.startswith(k))) for n, p in points.items()]
    if all(n in points for n in MOUTH):
        mouth = _Mouth(points, None)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.transform(obj.matrix_world)
        _bend(bm, mouth, -1)
        line = _lip_line(BVHTree.FromBMesh(bm), mouth)
        bm.free()
        line = [Vector(p) for p in mouth.bend([tuple(p) for p in line], 1)] if line else []
        for a, b in zip(line, line[1:]):
            count = max(1, int((b - a).length / (radius * 0.006)))
            spots += [(a.lerp(b, i / count) + mouth.out * mouth.width * 0.02, 0.006, (1, 0.6, 0)) for i in range(count)]
    tree = _tree_of([obj, *(_get_object(n) for n in params.get("eye_objects") or [])])
    for which, color in (("l", colors["eye_l"]), ("r", colors["eye_r"])):
        if all(f"eye_{which}_{p}" in points for p in EYE):
            inner, outer, top, bottom = (points[f"eye_{which}_{p}"] for p in EYE)
            corners = [inner, top, outer, bottom, inner]
            for a, b in zip(corners, corners[1:]):
                middle = (inner + outer) / 2
                for i in range(12):
                    turn = math.pi / 2 * i / 12
                    spots.append((tree.find_nearest(middle + (a - middle) * math.cos(turn) + (b - middle) * math.sin(turn))[0], 0.004, color))
    marks, looks = [], {}
    for color in {c for _, _, c in spots}:
        bm = bmesh.new()
        for point, size, own in spots:
            if own == color:
                bmesh.ops.create_icosphere(bm, subdivisions=1, radius=radius * size, matrix=Matrix.Translation(point))
        data = bpy.data.meshes.new("MeshMind_Mark")
        bm.to_mesh(data)
        bm.free()
        looks[color] = _flat("MeshMind_Mark", color)
        data.materials.append(looks[color])
        mark = bpy.data.objects.new("MeshMind_Mark", data)
        bpy.context.collection.objects.link(mark)
        marks.append(mark)
    try:
        return _render_views({
            "output_dir": params["output_dir"], "name": "face", "mode": "lit", "angles_deg": angles, "resolution": [side, side], "elevation": 0.0,
            "frame": (center, radius), "distance": radius * 2.7, "object_names": [obj.name, *(params.get("eye_objects") or []), *(m.name for m in marks)],
        })
    finally:
        for mark in marks:
            bpy.data.objects.remove(mark)
        for look in looks.values():
            bpy.data.materials.remove(look)


def op_face_landmarks(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    obj = _get_object(params["object_name"])
    points = {str(k): Vector(v) for k, v in (params.get("points") or {}).items()}
    center, radius = _head_frame(obj, {} if params.get("picks") else points)
    if params.get("center"):
        center = Vector(params["center"])
    if params.get("size_m"):
        radius = float(params["size_m"]) / 2
    side = int(params.get("resolution", 800))
    tree = _tree_of([obj, *(_get_object(n) for n in params.get("eye_objects") or [])])
    missed = []
    for pick in params.get("picks") or []:
        place, way, right, up, _ = _view(float(pick["angle"]), center, radius)
        x, y = (float(v) / side * 2 - 1 for v in pick["at"])
        hit = tree.ray_cast(place, (way + right * x * LENS - up * y * LENS).normalized())[0]
        if hit is None:
            missed.append(pick["name"])
        else:
            points[str(pick["name"])] = hit
    unknown = sorted(set(points) - set(MOUTH) - {f"eye_{s}_{p}" for s in "lr" for p in EYE} - {"jaw_hinge", "chin"} - {n for n in points if re.fullmatch(r"mouth_line_\d+", n)})
    if unknown:
        raise ValueError(f"Unknown points: {', '.join(unknown)}.")
    angles = [int(x) for x in params.get("angles_deg", [270, 0, 180, 315])]
    made = _draw_points(params, obj, points, center, radius, angles, side)
    seen: dict[str, dict[str, list[int]]] = {}
    for name, point in points.items():
        for angle in angles:
            place, way, right, up, _ = _view(float(angle), center, radius)
            deep = (point - place).dot(way) * LENS
            seen.setdefault(name, {})[str(angle)] = [round(((point - place).dot(a) * s / deep + 1) * side / 2) for a, s in ((right, 1), (up, -1))]
    needed = [*MOUTH, *(f"eye_{s}_{p}" for s in "lr" for p in EYE)]
    return {
        "points": {k: [round(x, 4) for x in v] for k, v in points.items()}, "missing": [n for n in needed if n not in points],
        "picks_outside_the_body": missed, "pixels": seen, "center": [round(x, 4) for x in center], "size_m": round(radius * 2, 4),
        "images": made["images"], "contact_sheet": made["contact_sheet"],
        "next": "Open each picture of `images` and read the pixel of every missing point, from the top left corner. Call again with picks, the same center "
                "and size_m, and the points found so far, until every dot sits on the line of the mouth and on the rim of the eyes. The orange line is where the mouth "
                "will be cut: when it leaves the lips, add mouth_line_1, mouth_line_2... on them. Show it to the user before face_create.",
    }


def _all_points(given: dict[str, Any], middle: float, tree: BVHTree, want_eyes: bool) -> tuple[dict[str, Vector], list[str]]:
    points, copied = {str(k): Vector(v) for k, v in given.items()}, []
    wanted = [*MOUTH, *([f"eye_{s}_{p}" for s in "lr" for p in EYE] if want_eyes else [])]
    for name in wanted:
        other = name.replace("_l", "_r") if name.endswith("_l") or "_l_" in name else name.replace("_r", "_l") if name.endswith("_r") or "_r_" in name else None
        if name not in points and other in points:
            p = points[other]
            points[name] = Vector((2 * middle - p.x, p.y, p.z))
            copied.append(name)
    missing = [n for n in wanted if n not in points]
    if missing:
        raise ValueError(f"Missing points: {', '.join(missing)}. Find them with face_landmarks.")
    for name in wanted:
        place, _, _, gap = tree.find_nearest(points[name])
        across = ("mouth_corner_l", "mouth_corner_r") if name in MOUTH else (f"{name[:5]}_inner", f"{name[:5]}_outer")
        if name not in copied and gap > (points[across[0]] - points[across[1]]).length * 0.4:
            raise ValueError(f"{name} is {gap * 100:.1f} cm away from the skin: find it again with face_landmarks.")
        points[name] = place
    return points, copied


# ---------------------------------------------------------------- mouth

class _Mouth:
    """Axes of the mouth: `up` is across the lips, `out` is where it points to, `side` is its left."""

    def __init__(self, points: dict[str, Vector], hinge: Any) -> None:
        front, left, right = (points[n] for n in MOUTH)
        self.front, self.left, self.right = front, left, right
        self.middle = (left + right) / 2
        self.side = (left - right).normalized()
        self.width = (left - right).length
        ahead = front - self.middle
        ahead -= self.side * ahead.dot(self.side)
        forward = Vector((0, -1, 0))
        forward = (forward - self.side * forward.dot(self.side)).normalized()
        # The mouth of a muzzle says by itself where it points to. On a flat face a millimeter would tilt it: there, the face says.
        trust = float(_step((ahead.length / max(self.width, 1e-9) - 0.2) / 0.3))
        self.out = (forward * (1 - trust) + ahead.normalized() * trust).normalized() if ahead.length > 1e-6 else forward
        self.up = self.side.cross(self.out).normalized()
        if self.up.z < 0:
            self.up.negate()
        self.length = ahead.dot(self.out)
        if self.width < 1e-4 or self.length < self.width * 0.02:
            raise ValueError("mouth_front has to be in front of the two corners: look at the points again with face_landmarks.")
        self.size = max((self.width + self.length) / 2, self.width * 0.75)
        self.depth = max(self.length, self.width * 0.75)
        self.throat = self.middle + self.out * (self.length - self.depth)
        # The line of the lips goes up and down between the corners: the front and the extra points say where.
        knots = {self._turn(left): 0.0, self._turn(right): 0.0}
        for name, spot in points.items():
            if name == "mouth_front" or name.startswith("mouth_line_"):
                knots[self._turn(spot)] = float((spot - self.middle).dot(self.up))
        self.knots = np.array(sorted(knots.items()))
        self.hinge = Vector(hinge) if hinge else self.middle - self.out * max(self.length, self.width) * 0.7 + self.up * self.width * 0.15
        self.hinge_given = bool(hinge)

    def find_hinge(self, tree: BVHTree) -> None:
        """The jaw turns below the ears, about a third of the way from the mouth to the back of the head."""
        hits = [tree.ray_cast(self.throat + self.up * self.size * h, -self.out)[3] for h in (0.3, 0.8, 1.3)]
        hits = [h for h in hits if h]
        if hits and not self.hinge_given:
            deep = min(max(hits), self.width * 6)
            self.hinge = self.throat - self.out * deep * 0.35 + self.up * deep * 0.1

    def _turn(self, spot: Vector) -> float:
        rel = spot - self.throat
        return math.degrees(math.atan2(rel.dot(self.out), rel.dot(self.side)))

    def turns(self, points: Any) -> Any:
        """Direction of each point from the throat: about 0 to the left of the mouth, 90 to the front and 180 to the right."""
        rel = np.atleast_2d(np.asarray(points, dtype=float)) - np.array(self.throat)
        turn = np.degrees(np.arctan2(rel @ np.array(self.out), rel @ np.array(self.side)))
        return np.where(turn < -90, turn + 360, turn)

    def rise(self, points: Any) -> Any:
        """How far the line of the lips is above the flat plane, in the direction of each point."""
        turn = self.turns(points)
        at, high = self.knots[:, 0], self.knots[:, 1]
        k = np.clip(np.searchsorted(at, turn) - 1, 0, len(at) - 2)
        share = _step((turn - at[k]) / np.maximum(at[k + 1] - at[k], 1e-6))
        return high[k] + (high[k + 1] - high[k]) * share

    def bend(self, points: Any, sign: int) -> Any:
        """sign 1 gives the lips their real line; -1 makes it flat, which is how the cut is made."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        return points + sign * self.rise(points)[:, None] * np.array(self.up)

    def at(self, points: Any) -> tuple[Any, Any, Any]:
        """(side, out, up) of each point, from the middle of the corners and the plane of the lips."""
        rel = np.asarray(points, dtype=float) - np.array(self.middle)
        return rel @ np.array(self.side), rel @ np.array(self.out), rel @ np.array(self.up) - self.rise(points)


def _bend(bm: Any, mouth: _Mouth, sign: int) -> None:
    spots = mouth.bend([tuple(v.co) for v in bm.verts], sign)
    for v, p in zip(bm.verts, spots):
        v.co = p


def _lip_line(tree: BVHTree, mouth: _Mouth) -> list[Vector]:
    """The line on the skin, from the left corner to the right one. The tree is of the flat mouth."""
    line = []
    for turn in np.radians(np.linspace(mouth.knots[0, 0], mouth.knots[-1, 0], 181)):
        hit = tree.ray_cast(mouth.throat + mouth.up * 1e-5, mouth.side * math.cos(turn) + mouth.out * math.sin(turn))[0]
        if hit is not None:
            line.append(hit)
    return line


def _cut(bm: Any, mouth: _Mouth, point: Vector, normal: Vector, band: float, behind: float, snap: float) -> None:
    """Cut only the faces around the mouth: the rest of the body keeps its triangles."""
    reach = max(mouth.width, mouth.length) * 1.3
    faces = []
    for f in bm.faces:
        spots = [v.co - mouth.middle for v in f.verts]
        high = [p.dot(mouth.up) for p in spots]
        if min(high) <= band and max(high) >= -band and min(p.length for p in spots) < reach and max(p.dot(mouth.out) for p in spots) > behind:
            faces.append(f)
    geom = list({*faces, *(e for f in faces for e in f.edges), *(v for f in faces for v in f.verts)})
    bmesh.ops.bisect_plane(bm, geom=geom, dist=snap, plane_co=point, plane_no=normal, use_snap_center=True)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])


def _open_mouth(bm: Any, mouth: _Mouth, segments: int) -> tuple[list[Any], list[Any]]:
    """Cut the line of the lips and part it. Upper and lower lip, from the left corner to the right one."""
    tree = BVHTree.FromBMesh(bm)
    line = _lip_line(tree, mouth)
    along = np.concatenate([[0], np.cumsum([(b - a).length for a, b in zip(line, line[1:])])])
    snap = mouth.width * 0.006
    band = mouth.size * 0.35
    behind = -0.15 * mouth.width  # the groove between two lips goes deeper than the corners
    for spot in [mouth.left, mouth.right, *(line[int(np.argmin(np.abs(along - along[-1] * k / segments)))] for k in range(1, segments))]:
        way = (spot - mouth.throat).normalized()
        across = way.cross(mouth.up).normalized()
        _cut(bm, mouth, mouth.throat, across, band, behind, snap)
    for far in (0.22, -0.22, 0.08, -0.08, 0.0):
        _cut(bm, mouth, mouth.middle + mouth.up * mouth.size * far, mouth.up, abs(far) * mouth.size + snap, behind, snap if far else snap * 1.5)

    flat = {v for v in bm.verts if abs((v.co - mouth.middle).dot(mouth.up)) < 2e-5 and (v.co - mouth.middle).dot(mouth.out) > behind}
    ends = [min(flat, key=lambda v, c=c: (v.co - c).length) for c in (mouth.left, mouth.right)] if flat else []
    before, todo = {ends[0]: None} if ends else {}, ends[:1]
    while todo and ends[1] not in before:
        v = todo.pop(0)
        for e in v.link_edges:
            w = e.other_vert(v)
            if w in flat and w not in before:
                before[w] = (v, e)
                todo.append(w)
    if not ends or ends[1] not in before or max((e.co - c).length for e, c in zip(ends, (mouth.left, mouth.right))) > mouth.width * 0.15:
        raise ValueError(
            "The line of the mouth does not run over the skin from one corner to the other. Look at the three mouth points with "
            "face_landmarks. A body with holes or fused fur there needs mesh_rebuild first."
        )
    path, cuts, v = [ends[1]], [], ends[1]
    while before[v]:
        v, e = before[v]
        path.append(v)
        cuts.append(e)
    path.reverse()
    places = [v.co.copy() for v in path]
    bmesh.ops.split_edges(bm, edges=cuts)
    # One lip has the faces that run along the cut one way, and the other lip the ones that run back.
    rims: list[dict[int, Any]] = [{}, {}]
    above = [0.0, 0.0]
    spot = {tuple(round(x, 7) for x in p): i for i, p in enumerate(places)}
    for e in bm.edges:
        if len(e.link_faces) != 1:
            continue
        loop = e.link_loops[0]
        ends_at = [(spot.get(tuple(round(x, 7) for x in v.co)), v) for v in (loop.vert, loop.link_loop_next.vert)]
        if None in (ends_at[0][0], ends_at[1][0]) or abs(ends_at[0][0] - ends_at[1][0]) != 1:
            continue
        which = int(ends_at[0][0] > ends_at[1][0])
        rims[which].update({i: v for i, v in ends_at})
        above[which] += (e.link_faces[0].calc_center_median() - mouth.middle).dot(mouth.up)
    if any(len(rim) != len(places) for rim in rims):
        raise ValueError("The cut of the mouth did not open: move mouth_front or a corner a few millimeters.")
    if above[0] < above[1]:
        rims.reverse()
    upper, lower = ([rim[i] for i in range(len(places))] for rim in rims)
    return upper, lower


def _paint(uv: Any, face: Any, mouth: _Mouth, cell: int) -> None:
    """Each kind of thing in the mouth reads its own square of a small picture."""
    for loop in face.loops:
        rel = loop.vert.co - mouth.middle
        u = 0.5 + 0.35 * math.tanh(rel.dot(mouth.side) / mouth.width)
        v = 0.5 + 0.35 * math.tanh((rel.dot(mouth.out) + rel.dot(mouth.up)) / mouth.width)
        loop[uv].uv = ((cell % 2 + u) / 2, (cell // 2 + v) / 2)


def _closed(bm: Any, rings: list[list[Vector]], tag: Any, kind: int) -> list[Any]:
    """A closed solid through rings with the same number of points. A ring of one point is a tip."""
    made = [[bm.verts.new(p) for p in ring] for ring in rings]
    faces = []
    for a, b in zip(made, made[1:]):
        count = max(len(a), len(b))
        for i in range(count):
            j = (i + 1) % count
            corners = [a[i % len(a)], a[j % len(a)], b[j % len(b)], b[i % len(b)]]
            corners = [v for k, v in enumerate(corners) if v not in corners[:k]]
            if len(corners) > 2:
                faces.append(bm.faces.new(corners))
    faces += [bm.faces.new(ring) for ring in (made[0][::-1], made[-1]) if len(ring) > 2]
    for ring in made:
        for v in ring:
            v[tag] = kind
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    return faces


def _inner(tree: BVHTree, spot: Vector, size: float) -> bool:
    """Inside the body: a line to the outside goes through the skin an odd number of times."""
    votes = 0
    for way in (Vector((0.31, 0.11, 0.94)), Vector((-0.57, 0.23, 0.79)), Vector((0.13, 0.9, 0.41))):
        count, start = 0, spot.copy()
        while count < 40:
            hit = tree.ray_cast(start, way)[0]
            if hit is None:
                break
            count, start = count + 1, hit + way * size * 2e-3
        votes += count % 2
    return votes >= 2


def _inside(bm: Any, mouth: _Mouth, rims: tuple[list[Any], list[Any]], tag: Any, share: Any, teeth: str, slot: int, uv: Any, tree: BVHTree) -> None:
    upper, lower = rims
    count = len(upper)
    along = np.concatenate([[0], np.cumsum([(b.co - a.co).length for a, b in zip(upper, upper[1:])])])
    along /= along[-1]
    lips = [v.co.copy() for v in upper]

    def height(spot: Vector, way: Vector, wanted: float) -> float:
        hit = tree.ray_cast(spot, way)
        return min(wanted, hit[3] * 0.55) if hit[0] is not None else 0.0

    def settle(spots: list[Vector], margin: float) -> Vector:
        """How far to move these points towards the throat so that none comes near the skin."""
        shift = Vector()
        middle = sum(spots, Vector()) / len(spots)
        for _ in range(25):
            if all(_inner(tree, p + shift, mouth.size) and tree.find_nearest(p + shift)[3] > margin for p in spots):
                break
            shift += (mouth.throat - middle - shift) * 0.08
        return shift

    stops, tall = (0.1, 0.4, 0.75), (0.35, 1.0, 0.8)
    sheets: list[list[list[Any]]] = []
    throat = bm.verts.new(mouth.throat)
    throat[tag], throat[share] = ROOF, 0.5
    rings_shared: dict[tuple[int, int], Any] = {}
    for which, rim in enumerate(rims):
        way = mouth.up if which == 0 else -mouth.up
        rows = [rim]
        for r, (t, h) in enumerate(zip(stops, tall)):
            row = []
            for i, lip in enumerate(lips):
                edge = i in (0, count - 1)
                if edge and (r, i) in rings_shared:
                    row.append(rings_shared[r, i])
                    continue
                spot = lip.lerp(mouth.throat, t)
                rise = 0.0 if edge else height(spot, way, mouth.size * 0.24 * h) * float(_step(min(along[i], 1 - along[i]) / 0.18))
                spot = spot + way * rise
                if not edge and r:
                    spot += settle([spot], mouth.size * 0.05)
                v = bm.verts.new(spot)
                v[tag] = ROOF if which == 0 else FLOOR
                hold = 0.5 * float(_step(min(along[i], 1 - along[i]) / 0.2))
                lipshare = 0.5 - hold if which == 0 else 0.5 + hold
                v[share] = lipshare + (0.5 - lipshare) * max(0, t - 0.4)
                if edge:
                    rings_shared[r, i] = v
                row.append(v)
            rows.append(row)
        rows.append([throat] * count)
        sheets.append(rows)
    made = []
    for rows in sheets:
        first = next(e for e in rows[0][0].link_edges if e.other_vert(rows[0][0]) is rows[0][1] and len(e.link_faces) == 1)
        loop = next(x for x in first.link_loops)
        ahead = loop.vert is rows[0][0]  # the new face runs the other way along the lip
        for a, b in zip(rows, rows[1:]):
            for i in range(count - 1):
                corners = [a[i + 1], a[i], b[i], b[i + 1]] if ahead else [a[i], a[i + 1], b[i + 1], b[i]]
                corners = [v for k, v in enumerate(corners) if v not in corners[:k]]
                if len(corners) > 2:
                    made.append(bm.faces.new(corners))
    for e in {e for rim in rims for a, b in zip(rim, rim[1:]) for e in a.link_edges if e.other_vert(a) is b}:
        e.smooth = False  # the skin keeps its light up to the lip
    groups = [(made, 0)]

    if teeth != "none":
        groups += _dental(bm, mouth, tree, lips, height, tag, CANINE if teeth == "canine" else FLAT)
    sides, outs, _ = mouth.at(lips)
    rings = []
    # About a third as wide as long, as wide at the tip as in the body, and half as thick there, with a groove along the top.
    long = mouth.depth * 0.78
    back = mouth.throat + mouth.out * mouth.depth * 0.06
    for at, wide, thick in ((0, 0.75, 0.9), (0.3, 1.0, 1.0), (0.6, 1.05, 0.8), (0.85, 0.95, 0.55), (0.96, 0.6, 0.4), (1.0, 0.2, 0.25)):
        spot = back + mouth.out * long * at
        ahead = (spot - mouth.middle).dot(mouth.out)
        room = min([abs(s) for s, o in zip(sides, outs) if ahead - 1e-4 <= o < ahead + mouth.depth * 0.25] or [mouth.width / 2]) if ahead > 0 else mouth.width / 2
        floor = height(spot, -mouth.up, mouth.size * 0.19)
        half = min(max(long * 0.2, mouth.width * 0.17), max(room, mouth.width * 0.15) * 0.62) * wide
        tall = min(long * 0.11, floor * 0.6) * thick
        spot = spot - mouth.up * floor * 0.55
        ring = []
        for k, angle in enumerate(np.linspace(0, 2 * math.pi, 9)[:-1]):
            high = tall * math.sin(angle) * (0.55 if k == 2 else 1)
            ring.append(spot + mouth.side * half * math.cos(angle) + mouth.up * high)
        rings.append(ring)
    groups.append((_closed(bm, rings, tag, TONGUE), 2))
    for faces, cell in groups:
        for f in faces:
            f.material_index, f.smooth = slot, cell != 1 or len(f.verts) > 4
            _paint(uv, f, mouth, cell)


def _dental(bm: Any, mouth: _Mouth, tree: BVHTree, lips: list[Vector], height: Any, tag: Any, plan: dict[str, list[tuple]]) -> list[tuple[list[Any], int]]:
    """Two arches with gums. Each tooth has its place along the arch, and the upper arch closes around the lower one."""
    even = [Vector(p) for p in _resample(np.array([tuple(p) for p in lips]), 41)]
    points = np.array([tuple(p) for p in even])
    for _ in range(30):  # teeth stand in a clean curve, whatever the lips do
        points[1:-1] = (points[:-2] + 2 * points[1:-1] + points[2:]) / 4
    made = []
    for which, kind in (("up", TEETH_UP), ("low", TEETH_LOW)):
        way = mouth.up if which == "up" else -mouth.up
        teeth = plan[which]
        total = sum(w + g for _, _, w, g in teeth)
        unit, arch = 0.0, points
        for inset in np.arange(0.84, 0.3, -0.04):
            arch = np.array(mouth.throat) + (points - np.array(mouth.throat)) * (inset if which == "up" else inset * 0.94)
            half = along_len([Vector(p) for p in arch]) / 2
            unit = half * (0.76 if which == "up" else 0.78) / total  # the last fifth, by the corner, is cheek: it does not open all the way
            room = min(height(Vector(arch[i]), way, mouth.size) for i in (8, 14, 20, 26, 32))
            unit = min(unit, room / (0.9 if plan is CANINE else 1.5))
            gum = [Vector(p) + way * unit * 0.45 for p in arch[4:-4:4]]
            if all(_inner(tree, p, mouth.size) and tree.find_nearest(p)[3] > unit * 0.3 for p in gum):
                break
        line = [Vector(p) for p in _resample(arch, 81)]
        step = along_len(line) / 80

        def at(far: float, side: int, line: list[Vector] = line, step: float = step) -> tuple[Vector, Vector, Vector]:
            """Place on the arch, the way along it, and the way out to the lip."""
            i = min(79, max(0, int(40 + side * far / step)))
            share = 40 + side * far / step - i
            run = (line[i] - line[i + 1]).normalized()
            out = run.cross(mouth.up).normalized()
            if out.dot(line[i] - mouth.throat) < 0:
                out.negate()
            return line[i].lerp(line[i + 1], max(0.0, min(1.0, share))), run, out

        root = 0.34 if plan is CANINE else 1.0  # how far the gum is from the line of the lips
        for side in (-1, 1):
            far = teeth[0][2] * 0.02
            for shape, tall, wide, gap in teeth:
                spot, run, out = at((far + wide / 2) * unit, side)
                far += wide + gap
                deep = {"edge": 0.7, "fang": 0.65, "point": 0.5, "block": 0.6}[shape] * wide
                profile = {
                    "edge": ((-0.1, 1, 1, 0), (0.55, 0.95, 0.75, 0), (1, 0.75, 0.2, -0.04)),
                    "fang": ((-0.1, 1, 1, 0), (0.35, 0.8, 0.82, 0.03), (0.75, 0.46, 0.5, -0.02), (1, 0, 0, -0.16)),
                    "point": ((-0.1, 1, 1, 0), (0.45, 0.62, 0.7, 0), (1, 0, 0, 0)),
                    "block": ((-0.1, 0.84, 1, 0), (0.5, 1, 1, 0), (1, 0.94, 0.45, 0)),
                }[shape]
                rings = []
                for up, along, thick, back in profile:
                    middle = spot + way * unit * (root - tall * up) + (out * back * tall * unit if shape in {"fang", "edge"} else Vector())
                    if shape == "fang":  # the fangs lean back, along the jaw
                        middle = middle - mouth.out * unit * tall * 0.2 * up * up
                    corners = ((1, 0), (0.5, 0.87), (-0.5, 0.87), (-1, 0), (-0.5, -0.87), (0.5, -0.87)) if shape == "fang" and tall > 0.6 else ((1, 1), (-1, 1), (-1, -1), (1, -1))
                    ring = [middle + run * a * along * wide * unit / 2 + out * b * thick * deep * unit / 2 for a, b in corners]
                    rings.append(ring if along else [middle])
                made.append((_closed(bm, rings, tag, kind), 1))
        rings = []
        reach = far * unit
        for k in range(17):
            place = (k / 8 - 1) * reach * 1.0
            spot, run, out = at(abs(place), 1 if place > 0 else -1)
            fat = unit * (0.34 if plan is CANINE else 0.42) * (0.5 if k in (0, 16) else 1)
            low = root - (0.05 if k % 2 else 0.0)
            rings.append([spot + out * a * fat + way * unit * b for a, b in ((0.7, low), (1.0, low + 0.3), (0.5, low + 0.75), (-0.5, low + 0.75), (-1.0, low + 0.3), (-0.7, low))])
        made.append((_closed(bm, rings, tag, kind), 3))
    return made


def _resample(points: Any, count: int) -> Any:
    far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return np.stack([np.interp(np.linspace(0, far[-1], count), far, points[:, i]) for i in range(3)], axis=1)


def along_len(points: list[Vector]) -> float:
    return sum((b - a).length for a, b in zip(points, points[1:]))


def _mouth_material(name: str, folder: str | None) -> Any:
    """One small picture with four squares: inside, teeth, tongue and gums."""
    side = 32
    colors = ((0.27, 0.085, 0.10), (0.91, 0.87, 0.78), (0.72, 0.33, 0.35), (0.62, 0.31, 0.32))
    pixels = np.ones((side, side, 4), dtype=np.float32)
    for i, color in enumerate(colors):
        y, x = (i // 2) * side // 2, (i % 2) * side // 2
        pixels[y : y + side // 2, x : x + side // 2, :3] = color
    image = bpy.data.images.new(f"T_{name}_Mouth_BC", side, side)
    image.pixels.foreach_set(pixels.ravel())
    if folder:
        Path(folder).mkdir(parents=True, exist_ok=True)
        image.filepath_raw, image.file_format = str(Path(folder) / f"T_{name}_Mouth_BC.png"), "PNG"
        image.save()
    image.pack()
    mat = bpy.data.materials.new(f"M_{name.removeprefix('SK_')}_Mouth")
    mat.use_nodes = True
    mat.use_backface_culling = True
    shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Roughness"].default_value = 0.75
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    mat.node_tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
    return mat


# ---------------------------------------------------------------- eyelids

def _eyelid(bm: Any, points: dict[str, Vector], which: str, tree: BVHTree, skin: Any, tag: Any, kind: int, uv: Any, warnings: list[str]) -> dict[str, Any]:
    """A thin shell that turns about an axis behind the eye, so that a bone and a blend shape can do the same."""
    inner, outer, top, bottom = (points[f"eye_{which}_{p}"] for p in EYE)
    center = tree.find_nearest((inner + outer + top + bottom) / 4)[0]
    across = (outer - inner).normalized()
    # From the points, and not from the skin: under a brow or beside a nose, the skin looks another way.
    out = across.cross(top - bottom)
    if out.length < (outer - inner).length ** 2 * 1e-3:
        raise ValueError(f"The points of eye_{which} do not make an eye: top and bottom are at the same place, or in line with the corners.")
    out.normalize()
    if out.dot(sum((tree.find_nearest(p)[1] for p in (center, inner, outer, top, bottom)), Vector((0, -0.5, 0)))) < 0:
        out.negate()
    up = out.cross(across)
    if up.z < 0:
        up.negate()
    half, tall = (outer - inner).length / 2 * 1.16, max((top - bottom).dot(up), 1e-4) / 2 * 1.3
    if not 0.05 < tall / half < 4:
        raise ValueError(f"The points of eye_{which} do not make an eye: {tall / half:.2f} times as tall as wide.")
    shift = ((inner + outer) / 2 - center).dot(across)
    low = (bottom - center).dot(up) - tall * 0.23
    radius = max(half * 1.5, tall * 2.0)
    axis = center - out * radius
    gap, thick = half * 0.05, half * 0.10
    columns, rows = 13, 7
    closed: list[list[list[Vector]]] = [[], []]
    angles = []
    for i in range(columns):
        u = -math.cos(math.pi * i / (columns - 1))
        x = shift + half * u
        arch = max(math.sqrt(max(0.0, 1 - u * u)), 0.16)
        front, behind = [], []
        for r in range(rows):
            y = low + tall + tall * arch * (1 - 2 * r / (rows - 1))
            hit = tree.ray_cast(center + across * x + up * y + out * half * 1.5, -out, half * 4)[0]
            spot = hit if hit is not None else center + across * x + up * y
            # It lies on the skin, and its edge goes under it: only the lower one is seen, as in a real eyelid.
            lift = -gap if r == 0 or i in (0, columns - 1) else gap * 0.6 if r == rows - 1 else gap
            front.append(spot + out * lift)
            behind.append(spot + out * (lift - thick))
            rel = spot - axis
            angles.append(math.atan2(rel.dot(up), rel.dot(out)))
        closed[0].append(front)
        closed[1].append(behind)
    turn = (max(angles) - min(angles)) * 1.08

    def opened(p: Vector, back: float) -> Vector:
        rel = p - axis
        side = across * rel.dot(across)
        rest = rel - side
        spin = Matrix.Rotation(turn if across.cross(out).dot(up) > 0 else -turn, 3, across)
        return axis + side + spin @ (rest - out * back)

    back, hidden = 0.0, False
    everything = [p for layer in closed for column in layer for p in column]
    while back < radius and not hidden:
        spots = [opened(p, back) for p in everything]
        hidden = True
        for p in spots:
            place, normal, _, _ = tree.find_nearest(p)
            if (p - place).dot(normal) > -half * 0.02:
                hidden = False
                break
        if not hidden:
            back += half * 0.04
    if not hidden:
        warnings.append(f"The eyelid of eye_{which} does not fit under the brow: it shows while the eye is open. Look at the picture.")

    grid = [[[bm.verts.new(opened(p, back)) for p in column] for column in layer] for layer in closed]
    ends = {}
    for layer, made in zip(closed, grid):
        for column, verts in zip(layer, made):
            for p, v in zip(column, verts):
                v[tag] = kind
                ends[v] = p
    faces = []
    for layer, flip in zip(grid, (False, True)):
        for a, b in zip(layer, layer[1:]):
            for r in range(rows - 1):
                corners = [a[r], a[r + 1], b[r + 1], b[r]]
                faces.append(bm.faces.new(corners[::-1] if flip else corners))
    rim = [(c, 0) for c in range(columns)] + [(columns - 1, r) for r in range(1, rows)] + [(c, rows - 1) for c in range(columns - 2, -1, -1)] + [(0, r) for r in range(rows - 2, 0, -1)]
    for (c1, r1), (c2, r2) in zip(rim, [*rim[1:], rim[0]]):
        faces.append(bm.faces.new([grid[0][c1][r1], grid[0][c2][r2], grid[1][c2][r2], grid[1][c1][r1]]))
    for (c1, r1), (c2, r2) in zip(rim, [*rim[1:], rim[0]]):
        next(e for e in grid[0][c1][r1].link_edges if e.other_vert(grid[0][c1][r1]) is grid[0][c2][r2]).smooth = False
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    # Painted as the skin right above the eye, piece by piece where the texture goes on without a cut.
    lift = (max((p - center).dot(up) for p in everything) - min((p - center).dot(up) for p in everything)) * 1.02
    found: dict[Any, Any] = {}
    best = math.inf
    for way in (lift, -lift, lift * 0.75, -lift * 0.75, lift * 1.5, -lift * 1.5):  # or below it: the plainest piece, without an eyebrow or a shadow
        tried = {v: skin.read((p - center).dot(across), (p - center).dot(up) + way, center, across, up, out, half) for v, p in ends.items()}
        tried = {v: h for v, h in tried.items() if h is not None}
        if len(tried) < len(ends) or len({h[1] for h in tried.values()}) > 1:
            found = found or tried
            continue
        uneven = skin.uneven(list(tried.values())) + (0.0 if way > 0 else 0.01)
        if uneven < best:
            best, found = uneven, tried
    islands = [h[1] for h in found.values()]
    main = max(set(islands), key=islands.count) if islands else None
    plain = min(((ends[v] - center).length, h[0].x, h[0].y) for v, h in found.items() if h[1] == main)[1:] if found else (0.5, 0.5)
    whole = bool(found) and all(h[1] == main for h in found.values()) and len(found) == len(ends)
    for f in faces:
        f.smooth = True
        f.material_index = next((h[2] for h in found.values() if h[1] == main), 0)
        for loop in f.loops:
            if whole:
                loop[uv].uv = found[loop.vert][0]
            else:  # one color: the whole lid over a few pixels, in one piece, or the relief would break at each triangle
                rel = (ends[loop.vert] - center) / half
                loop[uv].uv = (plain[0] + rel.dot(across) * 1.5e-3, plain[1] + rel.dot(up) * 1.5e-3)
    return {"axis": axis, "across": across, "up": up, "half": half, "tall": tall, "out": out, "center": center, "turn": turn, "back": back, "closed": ends, "textured": whole, "hidden": hidden}


class _Skin:
    def __init__(self, read: Any, uneven: Any) -> None:
        self.read, self.uneven = read, uneven


def _skin_reader(obj: Any) -> _Skin:
    """The texture coordinate of the skin, and the island of the layout it belongs to."""
    data = obj.data
    layer = data.uv_layers.active
    points = [Vector(p) for p in _world_vertices(obj)]
    corners = [list(p.loop_indices) for p in data.polygons]
    tree = BVHTree.FromPolygons(points, [tuple(p.vertices) for p in data.polygons], epsilon=0.0)
    label = list(range(len(data.polygons)))

    def root(i: int) -> int:
        while label[i] != i:
            label[i] = label[label[i]]
            i = label[i]
        return i

    seen: dict[tuple, int] = {}
    if layer:
        for p in data.polygons:
            for i in p.loop_indices:
                key = (data.loops[i].vertex_index, round(layer.uv[i].vector.x, 5), round(layer.uv[i].vector.y, 5))
                if key in seen:
                    label[root(p.index)] = root(seen[key])
                seen[key] = p.index

    def read(x: float, y: float, center: Vector, across: Vector, up: Vector, out: Vector, half: float) -> tuple[Vector, int, int] | None:
        hit, _, face, _ = tree.ray_cast(center + across * x + up * y + out * half * 2, -out, half * 6)
        if hit is None or layer is None:
            return None
        loops = corners[face]
        from mathutils.interpolate import poly_3d_calc

        share = poly_3d_calc([points[data.loops[i].vertex_index] for i in loops], hit)
        mixed = sum((layer.uv[i].vector * s for i, s in zip(loops, share)), Vector((0, 0)))
        return mixed, root(face), data.polygons[face].material_index

    pictures: dict[int, Any] = {}

    def uneven(hits: list[tuple[Vector, int, int]]) -> float:
        """How much the color changes over these points."""
        slot = hits[0][2]
        if slot not in pictures:
            mat = data.materials[slot] if slot < len(data.materials) else None
            name = next((n for n, uses in (_maps(mat) if mat and mat.node_tree else {}).items() if "base_color" in uses), None)
            pictures[slot] = None
            if name:
                image = bpy.data.images[name]
                flat = np.empty(image.size[0] * image.size[1] * 4, dtype=np.float32)
                image.pixels.foreach_get(flat)
                pictures[slot] = flat.reshape(image.size[1], image.size[0], 4)[..., :3]
        picture = pictures[slot]
        if picture is None or not picture.size:
            return 0.0
        spots = [picture[int(h[0].y % 1 * picture.shape[0]) % picture.shape[0], int(h[0].x % 1 * picture.shape[1]) % picture.shape[1]] for h in hits]
        return float(np.std(spots, axis=0).max())

    return _Skin(read, uneven)


# ---------------------------------------------------------------- weights and shapes

def _which_lip(obj: Any, mouth: _Mouth, rims: tuple[list[int], list[int]], points: Any) -> Any:
    """True for what is below the line of the mouth. Around the lips, by the way over the skin: a lower lip may bulge above its own line."""
    edges = _edges(obj)
    around: dict[int, list[tuple[int, float]]] = {}
    for (a, b), long in zip(edges.tolist(), np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1).tolist()):
        around.setdefault(a, []).append((b, long))
        around.setdefault(b, []).append((a, long))
    gaps = []
    for rim in rims:
        reach = np.full(len(points), np.inf)
        queue = [(0.0, i) for i in rim[1:-1]]
        reach[rim[1:-1]] = 0
        while queue:
            far, i = heapq.heappop(queue)
            if far > reach[i] or far > mouth.size:
                continue
            for j, long in around.get(i, ()):
                if far + long < reach[j]:
                    reach[j] = far + long
                    heapq.heappush(queue, (far + long, j))
        gaps.append(reach)
    close = np.minimum(*gaps) < mouth.size * 0.5
    return np.where(close, gaps[1] < gaps[0], mouth.at(points)[2] < -1e-5)


def _jaw_share(obj: Any, mouth: _Mouth, tags: Any, given: Any, head: Any, rims: tuple[list[int], list[int]], points: Any, below: Any) -> Any:
    """How much each point follows the jaw: all of the chin, nothing above the lips, and smooth between."""
    side, out, up = mouth.at(points)
    hinge = float((mouth.hinge - mouth.middle).dot(mouth.out))
    share = np.zeros(len(points))
    known = np.zeros(len(points), dtype=bool)
    skin = tags == SKIN
    for mask, value in (
        (skin & ~below, 0.0), (skin & (out < hinge), 0.0), (skin & (head < 0.1), 0.0),
        (skin & below & (up < -0.12 * mouth.size) & (out > 0.25 * mouth.length) & (head > 0.5), 1.0),
        ((tags == TEETH_LOW) | (tags == TONGUE), 1.0), ((tags == TEETH_UP) | (tags >= LID_L), 0.0),
    ):
        share[mask], known[mask] = value, True
    inside = (tags == ROOF) | (tags == FLOOR)
    share[inside], known[inside] = given[inside], True
    for which, rim in enumerate(rims):
        along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points[rim], axis=0), axis=1))])
        hold = 0.5 * _step(np.minimum(along, along[-1] - along) / along[-1] / 0.2)
        share[rim], known[rim] = 0.5 - hold if which == 0 else 0.5 + hold, True
    # Right behind the corners the skin above the line also gives a little, or the corner would fold.
    near = skin & ~below & (np.minimum(*(np.linalg.norm(points - np.array(c), axis=1) for c in (mouth.left, mouth.right))) < 0.22 * mouth.size)
    corner = np.zeros(len(points), dtype=bool)
    corner[[*rims[0], *rims[1]]] = True
    known[near & ~corner] = False
    share = np.clip(_spread(share[:, None], known, _edges(obj), points)[:, 0], 0, 1)
    which, hold = _skin_beside(mouth, tags, below, points)
    hold[np.isin(tags, (TEETH_UP, TEETH_LOW))] = 0  # teeth are bone: all with the head, or all with the jaw
    return np.where(hold > 0, share + (share[which] - share) * hold, share)


def _skin_beside(mouth: _Mouth, tags: Any, below: Any, points: Any) -> tuple[Any, Any]:
    """For what is inside the mouth: the point of the skin beside it, and how much it has to go with it, or a tooth would come out of a cheek."""
    which, hold = np.arange(len(points)), np.zeros(len(points))
    for kinds, side in (((ROOF, TEETH_UP), ~below), ((FLOOR, TEETH_LOW), below)):
        skin = np.nonzero((tags == SKIN) & side & (np.linalg.norm(points - np.array(mouth.middle), axis=1) < mouth.size * 4))[0]
        mine = np.nonzero(np.isin(tags, kinds))[0]
        if len(skin) and len(mine):
            tree = KDTree(len(skin))
            for i in skin:
                tree.insert(points[i], int(i))
            tree.balance()
            for i in mine:
                _, near, gap = tree.find(points[i])
                which[i], hold[i] = near, float(1 - _step((gap / mouth.size - 0.12) / 0.4))
    return which, hold


def _shape_moves(mouth: _Mouth, points: Any, tags: Any, jaw: Any, below: Any, rims: tuple[list[int], list[int]], open_deg: float) -> Any:
    side, up, out = (np.array(v) for v in (mouth.side, mouth.up, mouth.out))
    line = points[rims[0]]
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    along = 1 - 2 * along / along[-1]  # 1 at the left corner, -1 at the right one
    # Where along the mouth, by the direction from the throat: the nearest point of a curved line would jump, and fold the skin.
    turns = np.maximum.accumulate(mouth.turns(line))
    where = np.interp(mouth.turns(points), turns, along)
    near = np.full(len(points), np.inf)
    for a, b in zip(line, line[1:]):
        d = b - a
        t = np.clip((points - a) @ d / max(d @ d, 1e-12), 0, 1)
        gap = np.linalg.norm(points - a - t[:, None] * d, axis=1)
        near = np.minimum(near, gap)
    size = mouth.size
    soft = np.exp(-((near / (0.32 * size)) ** 2)) * np.isin(tags, (SKIN, ROOF, FLOOR, TEETH_UP, TEETH_LOW))
    # The corners pull the cheek along, or it would fold.
    cheek = np.exp(-((near / (0.6 * size)) ** 2)) * np.isin(tags, (SKIN, ROOF, FLOOR, TEETH_UP, TEETH_LOW))
    corner = _step((np.abs(where) - 0.35) / 0.65)
    left = np.sign(where)[:, None] * side
    hinge = np.array(mouth.hinge)
    _, ahead, _ = mouth.at(points)
    tip = _step((ahead - (mouth.length - mouth.depth)) / mouth.depth) * (tags == TONGUE)
    lower = (tags == FLOOR) | (np.isin(tags, (SKIN, TEETH_LOW)) & below)

    def turned(degrees: float) -> Any:
        """Chin down: from the front of the face to below it, about the line between the two hinges."""
        angle = np.radians(degrees) * jaw
        rel = points - hinge
        flat = (rel @ side)[:, None] * side
        rest = rel - flat
        x, y = rest @ out, rest @ up
        cos, sin = np.cos(angle), np.sin(angle)
        return hinge + flat + (x * cos + y * sin)[:, None] * out + (y * cos - x * sin)[:, None] * up

    beside, hold = _skin_beside(mouth, tags, below, points)

    def moves(open_: float = 0, wide: float = 0, round_: float = 0, press: float = 0, tongue: float = 0, smile: float = 0, sad: float = 0, back: float = 0, snarl: float = 0) -> Any:
        new = turned(open_ * open_deg)
        new = new + (cheek * corner)[:, None] * size * (
            smile * (0.24 * up - 0.10 * out + 0.04 * left) + wide * (-0.14 * out + 0.07 * left + 0.03 * up) + round_ * (0.20 * out - 0.16 * left)
            + sad * (-0.15 * up + 0.02 * left) + back * (-0.20 * out + 0.03 * left)
        )
        new = new + (soft * (1 - corner))[:, None] * size * (round_ * 0.07 * out - press * 0.05 * out)
        new = new + (soft * (1 - corner) * lower)[:, None] * size * press * 0.03 * up
        new = new + tip[:, None] * size * tongue * 0.14 * up
        # What the lips and cheeks do besides the jaw, the inside beside them does too.
        extra = new - turned(open_ * open_deg)
        inside = np.isin(tags, (ROOF, FLOOR, TEETH_UP, TEETH_LOW))
        new = np.where(inside[:, None], new - extra + extra * (1 - hold)[:, None] + extra[beside] * hold[:, None], new)
        if snarl:  # the upper lip goes up over the fangs, and the teeth stay: that is what shows them. The corners come forward.
            upper = (tags == SKIN) & ~below | (tags == ROOF)
            lift = np.exp(-((near / (0.5 * size)) ** 2)) * upper * (1 - _step((np.abs(where) - 0.45) / 0.45)) * (0.45 + 0.55 * _step(np.abs(where) / 0.3))
            new = new + snarl * size * (lift[:, None] * (0.18 * up + 0.03 * out) + (cheek * corner)[:, None] * 0.07 * out)
        return new

    return moves


def _brow_moves(lids: dict[str, dict[str, Any]], points: Any, tags: Any, middle: float) -> Any:
    """The skin over the eyes, and the eyelid that waits under it. The eye itself stays."""
    def moves(up_: float = 0, inner: float = 0, down: float = 0) -> Any:
        new = points.copy()
        for lid in lids.values():
            center, across, up = (np.array(lid[k]) for k in ("center", "across", "up"))
            half = lid["half"]
            rel = points - center
            x, y = rel @ across / half, rel @ up / half  # across goes from the nose to the ear
            over = _step((y - lid["tall"] / half * 0.55) / 0.55)
            soft = np.exp(-(x**2 + (y - 1.1) ** 2 + (rel @ np.array(lid["out"]) / half) ** 2 * 0.5) / 1.3) * over * np.isin(tags, (SKIN, LID_L, LID_R))
            near_nose = _step((0.9 - x) / 1.6)
            new += (soft * (up_ * 0.55 + inner * 0.85 * (near_nose - 0.3) - down * 0.55 * (0.35 + 0.65 * near_nose)))[:, None] * half * up
            new -= (soft * down * 0.10 * near_nose)[:, None] * half * across
        return new

    return moves


def _teeth_out(mouth: _Mouth, points: Any, faces: list[tuple[int, ...]], tags: Any, open_deg: float) -> int:
    """With the mouth wide open, teeth, gums and tongue that came out through the face: there is no jaw under them, or no skull over them."""
    angle = math.radians(open_deg)
    down = np.array(mouth.up) * math.cos(angle) + np.array(mouth.out) * math.sin(angle)
    shell = [f for f in faces if all(tags[v] in (SKIN, ROOF, FLOOR) for v in f)]
    tree = BVHTree.FromPolygons([Vector(p) for p in points], shell, epsilon=0.0)
    out = 0
    for kind, way in ((TEETH_LOW, -down), (TONGUE, -down), (TEETH_UP, np.array(mouth.up))):
        for i in np.nonzero(tags == kind)[0]:
            hit = tree.ray_cast(Vector(points[i]) - Vector(way) * mouth.size * 0.01, Vector(way), mouth.size * 0.9)
            out += hit[0] is None and not _inner(tree, Vector(points[i]), mouth.size)  # inside the flesh nobody sees it
    return int(out)


def _add_bones(rig: Any, head: str, plan: list[tuple[str, str, Vector, Vector]]) -> None:
    bpy.context.view_layer.objects.active = rig
    hidden = rig.hide_get()
    rig.hide_set(False)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        inverse = rig.matrix_world.inverted()
        for name, parent, start, end in plan:
            bone = rig.data.edit_bones.new(name)
            bone.head, bone.tail = inverse @ start, inverse @ end
            bone.parent = rig.data.edit_bones[parent]
            bone.use_deform = True
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
        rig.hide_set(hidden)


def _pose_face(rig: Any, mouth: _Mouth | None, lids: dict[str, dict[str, Any]], open_deg: float, blink: float) -> None:
    """The same movements, made with the bones."""
    _reset_pose(rig)
    turns = []
    if mouth is not None and open_deg:
        turns.append(("Jaw", Matrix.Rotation(math.radians(open_deg) * (1 if mouth.side.cross(mouth.out).dot(mouth.up) < 0 else -1), 4, mouth.side), Vector()))
    for which, lid in lids.items():
        if blink:
            sign = -1 if lid["across"].cross(lid["out"]).dot(Vector((0, 0, 1))) > 0 else 1
            turns.append((f"Eyelid_{which.upper()}", Matrix.Rotation(lid["turn"] * blink * sign, 4, lid["across"]), lid["out"] * lid["back"] * blink))
    for name, spin, move in turns:
        bpy.context.view_layer.update()
        bone = rig.pose.bones[name]
        world = rig.matrix_world @ bone.matrix
        place = world.translation.copy()
        bone.matrix = rig.matrix_world.inverted() @ (Matrix.Translation(place + move) @ spin @ Matrix.Translation(-place) @ world)
    bpy.context.view_layer.update()


def op_face_create(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    obj = _get_object(params["object_name"])
    name = obj.name
    if LOD_SUFFIX_RE.search(name):
        raise ValueError("The body already has LODs: make the face before them, and the LODs again.")
    if FACE_PROP in obj:
        raise ValueError("This body already has a face. To change it, start again from the file before face_create.")
    if obj.data.shape_keys:
        raise ValueError("The body already has blend shapes, and cutting the mouth would break them. Make the face first.")
    speech, teeth = str(params.get("speech", "basic")), str(params.get("teeth", "canine"))
    if speech not in {"basic", "15", "none"} or teeth not in {"canine", "flat", "none"}:
        raise ValueError("speech is basic, 15 or none; teeth is canine, flat or none.")
    want_mouth, want_lids = bool(params.get("mouth", True)), bool(params.get("eyelids", True))
    if not want_mouth and not want_lids:
        raise ValueError("Nothing to do: mouth and eyelids are both false.")
    rig = obj.find_armature() or _armature(params)
    heads = _find_bones(rig, "head")
    if not heads:
        raise ValueError("The skeleton has no head bone: rename it with rig_rename_bones, or pass a skeleton of rig_create.")
    head = str(params.get("head_bone") or heads[0])
    taken = [n for n in ("Jaw", "Tongue", "Eyelid_L", "Eyelid_R", "Eye_L", "Eye_R") if n in rig.data.bones]
    if taken:
        raise ValueError(f"The skeleton already has {', '.join(taken)}.")
    _reset_pose(rig)
    eyes = [_get_object(n) for n in params.get("eye_objects") or []]
    warnings: list[str] = []
    tree = _tree_of([obj, *eyes])
    middle = float((rig.matrix_world @ rig.data.bones[head].head_local).x)
    given = dict(params.get("points") or {})
    if not want_mouth:
        given = {k: v for k, v in given.items() if not k.startswith("mouth")} | {k: [middle, 0, 0] for k in MOUTH}
    points, copied = _all_points(given, middle, tree, want_lids)
    points.update({k: tree.find_nearest(Vector(v))[0] for k, v in given.items() if want_mouth and re.fullmatch(r"mouth_line_\d+", k)})
    if copied:
        warnings.append(f"Copied from the other side: {', '.join(copied)}. A face that is not the same on both sides needs its own points.")
    if params.get("open_deg") is not None and not 5 <= float(params["open_deg"]) <= 50:
        raise ValueError("open_deg goes from 5 to 50.")
    spots = {k: v for k, v in points.items() if want_mouth or not k.startswith("mouth")}
    center, radius = _head_frame(obj, spots)
    if not params.get("approved"):
        made = _draw_points(params, obj, spots, center, radius * 1.15, [270, 0, 180, 315], 800)
        return {
            "state": "waiting for approval", "changed": False, "images": made["images"], "contact_sheet": made["contact_sheet"], "warnings": warnings,
            "points": {k: [round(x, 4) for x in v] for k, v in points.items()},
            "next": "Nothing was cut. Show the picture to the user: orange is where the mouth opens, green and blue is what each eyelid covers. "
                    "Correct the points they point out. Only after they agree, call again with the same points and approved: true.",
        }
    before = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    if not obj.data.uv_layers:
        raise ValueError("The body has no UV: unwrap and bake it first, because the eyelids copy the color of the skin.")
    if not obj.data.materials:
        obj.data.materials.append(bpy.data.materials.new(f"M_{name}"))
    reader = _skin_reader(obj)
    mouth = _Mouth(points, params.get("points", {}).get("jaw_hinge")) if want_mouth else None
    if mouth is not None:
        mouth.find_hinge(tree)
        if not _inner(tree, mouth.throat, mouth.size):
            raise ValueError(
                "Right behind the lips it is already hollow. Either this face has a mouth inside, and only needs bones and shapes made by hand, "
                "or the mesh has walls inside, as a draft of an AI model: then run mesh_rebuild first."
            )
    # Without a number, the front opens by about two thirds of the size of the mouth, whatever the length of the jaw.
    wide = math.degrees(math.asin(min(0.5, mouth.size * 0.65 / (mouth.front - mouth.hinge).length))) if mouth is not None else 22.0
    open_deg = float(params.get("open_deg") or max(8.0, wide))
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    tag, share = bm.verts.layers.int.new(KIND_LAYER), bm.verts.layers.float.new("meshmind_share")
    uv = bm.loops.layers.uv.active
    rims: tuple[list[Any], list[Any]] = ([], [])
    lids: dict[str, dict[str, Any]] = {}
    try:
        if mouth is not None:
            _bend(bm, mouth, -1)
            flat = BVHTree.FromBMesh(bm)
            rims = _open_mouth(bm, mouth, int(params.get("segments", 14)))
            obj.data.materials.append(_mouth_material(name, params.get("output_dir")))
            _inside(bm, mouth, rims, tag, share, teeth, len(obj.data.materials) - 1, uv, flat)
            _bend(bm, mouth, 1)
        if want_lids:
            for which, kind in (("l", LID_L), ("r", LID_R)):
                lids[which] = _eyelid(bm, points, which, tree, reader, tag, kind, uv, warnings)
        bm.verts.index_update()
        rim_ids = tuple([v.index for v in rim] for rim in rims)
        closed_at = {v.index: np.array(p) for lid in lids.values() for v, p in lid["closed"].items()}
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
        broken = sum(1 for e in bm.edges if not e.is_manifold)
        tags, shares = np.array([v[tag] for v in bm.verts]), np.array([v[share] for v in bm.verts])
        bm.verts.layers.float.remove(bm.verts.layers.float["meshmind_share"])
        bm.transform(obj.matrix_world.inverted())
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    obj.data.update()

    plan = []
    if mouth is not None:
        chin = Vector(params["points"]["chin"]) if params["points"].get("chin") else mouth.front - mouth.up * mouth.size * 0.3 - mouth.out * mouth.size * 0.1
        root = mouth.throat + mouth.out * mouth.depth * 0.12 - mouth.up * mouth.size * 0.05
        plan += [("Jaw", head, mouth.hinge, chin), ("Tongue", "Jaw", root, root + mouth.out * mouth.depth * 0.6)]
    for which, lid in lids.items():
        plan += [(f"Eyelid_{which.upper()}", head, lid["axis"], lid["center"]), (f"Eye_{which.upper()}", head, lid["axis"], lid["center"])]
    _add_bones(rig, head, plan)

    names = [b.name for b in rig.data.bones if b.use_deform]
    weights = _read_weights(obj, names)
    column = {n: i for i, n in enumerate(names)}
    new = tags != SKIN
    weights[new] = 0
    weights[new, column[head]] = 1
    world = _world_vertices(obj)
    if mouth is not None:
        below = _which_lip(obj, mouth, rim_ids, world)
        jaw = _jaw_share(obj, mouth, tags, shares, weights[:, column[head]], rim_ids, world, below)
        weights[:, column["Jaw"]] = weights[:, column[head]] * jaw
        weights[:, column[head]] *= 1 - jaw
        tongue = tags == TONGUE
        weights[tongue] = 0
        # The root stays halfway, as the throat does, or it would come out behind the corner of the mouth.
        along = (mouth.at(world)[1] - (mouth.length - mouth.depth)) / mouth.depth
        loose = 0.5 + 0.5 * _step((along - 0.05) / 0.45)
        weights[tongue, column["Tongue"]] = loose[tongue]
        weights[tongue, column[head]] = 1 - loose[tongue]
    for which, kind in (("L", LID_L), ("R", LID_R)):
        if f"Eyelid_{which}" in column:
            weights[tags == kind] = 0
            weights[tags == kind, column[f"Eyelid_{which}"]] = 1
    _write_weights(obj, names, _limit(weights))
    for eye in eyes:
        spots = _world_vertices(eye)
        on_left = spots[:, 0] > middle
        own = np.zeros((len(spots), len(names)))
        own[on_left, column["Eye_L"]] = own[~on_left, column["Eye_R"]] = 1
        _write_weights(eye, names, own)

    obj.shape_key_add(name="Basis", from_mix=False)
    inverse = np.linalg.inv(np.array(obj.matrix_world))

    def write(key: str, where: Any) -> None:
        block = obj.shape_key_add(name=key, from_mix=False)
        block.data.foreach_set("co", (where @ inverse[:3, :3].T + inverse[:3, 3]).astype(np.float32).ravel())
        block.value = 0.0

    keys, teeth_out = [], 0
    if mouth is not None:
        moves = _shape_moves(mouth, world, tags, weights[:, column["Jaw"]] + weights[:, column["Tongue"]], below, rim_ids, open_deg)
        teeth_out = _teeth_out(mouth, moves(1), [tuple(p.vertices) for p in obj.data.polygons], tags, open_deg)
        if teeth_out:
            warnings.append(f"{teeth_out} points of the teeth or the tongue come out through the face with the mouth wide open: look at the side, and use a smaller open_deg or move the corners back.")
        prefix = str(params.get("speech_prefix", "viseme_"))
        table = {k: SPEECH[v] for k, v in BASIC.items()} if speech == "basic" else {prefix + (k.lower() if prefix == "vrc.v_" else k): v for k, v in SPEECH.items()} if speech == "15" else {}
        for key, (a, b, c, d, e) in table.items():
            write(key, moves(a, b, c, d, e))
            keys.append(key)
        for key, mood in (("Smile", "smile"), ("MouthSad", "sad"), ("LipsBack", "back"), ("Snarl", "snarl")) if params.get("moods", True) else ():
            write(key, moves(**{mood: 1}))
            keys.append(key)
    for key, kinds in (("Blink", (LID_L, LID_R)), ("Blink_L", (LID_L,)), ("Blink_R", (LID_R,))) if lids else ():
        where = world.copy()
        for i, p in closed_at.items():
            if tags[i] in kinds:
                where[i] = p
        write(key, where)
        keys.append(key)
    if lids and params.get("moods", True):
        brows = _brow_moves(lids, world, tags, middle)
        for key, mood in (("BrowUp", "up_"), ("BrowInnerUp", "inner"), ("BrowDown", "down")):
            write(key, brows(**{mood: 1}))
            keys.append(key)
    obj[FACE_PROP] = True

    # The bones have to give the same face as the blend shapes.
    gaps = {}
    blocks = obj.data.shape_keys.key_blocks
    for label, key, jaw_deg, blink in (("jaw", next((k for k in keys if k in {"MouthOpen"} or k.endswith("aa")), None), open_deg, 0.0), ("eyelids", "Blink" if lids else None, 0.0, 1.0)):
        if key is None or (label == "jaw" and mouth is None):
            continue
        blocks[key].value = 1.0
        _reset_pose(rig)
        bpy.context.view_layer.update()
        by_shape = _posed(obj)
        blocks[key].value = 0.0
        _pose_face(rig, mouth, lids, jaw_deg, blink)
        gaps[label] = round(float(np.linalg.norm(_posed(obj) - by_shape, axis=1).max()) * 1000, 2)
    _reset_pose(rig)

    images, sheet = [], None
    if params.get("output_dir"):
        shared = {"output_dir": params["output_dir"], "mode": params.get("mode", "lit"), "angles_deg": params.get("angles_deg", [315]), "resolution": params.get("resolution", [480, 480]),
                  "elevation": 0.0, "frame": (center, radius * 1.15), "distance": radius * 1.15 * 2.7, "object_names": [name, *(e.name for e in eyes)], "sheet": False}
        for key in ["rest", *keys]:
            if key != "rest":
                blocks[key].value = 1.0
            bpy.context.view_layer.update()
            images += _render_views({**shared, "name": f"face_{key}"})["images"]
            if key != "rest":
                blocks[key].value = 0.0
        sheet = _contact_sheet(images, Path(params["output_dir"]) / "face_sheet.png", 4)
    _save_blend(params.get("blend_out"))
    after = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    painted = bool(lids) and not eyes
    return {
        "blend_shapes": keys, "bones": [b[0] for b in plan], "triangles_before": before, "triangles": after, "broken_edges": broken, "teeth_outside": teeth_out,
        "bones_against_shapes_mm": gaps,
        "eyelids": {k: {"turn_deg": round(math.degrees(v["turn"]), 1), "move_out_mm": round(v["back"] * 1000, 1), "hidden_when_open": v["hidden"], "skin_texture": v["textured"]} for k, v in lids.items()},
        "jaw_hinge": [round(x, 4) for x in mouth.hinge] if mouth else None, "open_deg": round(open_deg, 1) if mouth else None, "images": images, "sheet_order": ["rest", *keys], "contact_sheet": sheet,
        "painted_eyes": painted, "warnings": warnings,
    }


OPERATIONS = {"face_landmarks": op_face_landmarks, "face_create": op_face_create}
