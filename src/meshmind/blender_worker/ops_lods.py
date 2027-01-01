"""Compares the LODs at the size they have on the screen, and finds where the change from one to the next is hard to see."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from ops_games_pc import (  # type: ignore[import-not-found]
    HIDDEN_PROP,
    LOD_SUFFIX_RE,
    OPEN_PROP,
    _asset_name,
    _get_asset_meshes,
    _is_collision,
    _is_helper,
    _load_or_reset_blend,
    _lod_level,
    _render_views,
    _scene_bounds,
    _world_bbox,
)

# How much may change before it is noticed. Our own choice, written in the result: change them for a stricter game.
EDGE_PX = 0.5  # how far the outline moves, on average
COLOR = 0.10  # difference of color that counts, from 0 to 1
COLOR_SHARE = 0.05  # part of the body that may pass it
SHARPEST = 0.6  # sizes above this are not measured
STEP = 1.07


def _pixels(path: str) -> Any:
    image = bpy.data.images.load(path, check_existing=False)
    try:
        width, height = image.size
        data = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(data)
    finally:
        bpy.data.images.remove(image)
    data = data.reshape(height, width, 4)[::-1].copy()
    data[..., :3] *= data[..., 3:]  # so that the empty background does not leak into the edge
    return data


def _shrink(picture: Any, side: int) -> Any:
    """Each new pixel is the mean of the area it covers, as a far object is drawn with smooth edges."""
    for axis in (0, 1):
        size = picture.shape[axis]
        total = np.concatenate([np.zeros_like(picture.take([0], axis)), np.cumsum(picture, axis=axis, dtype=np.float64)], axis=axis)
        marks = np.linspace(0, size, side + 1)
        low = np.minimum(marks.astype(int), size - 1)
        part = (marks - low).reshape([-1 if a == axis else 1 for a in range(picture.ndim)])
        at = total.take(low, axis) * (1 - part) + total.take(low + 1, axis) * part
        picture = np.diff(at, axis=axis) * (side / size)
    return picture


def _spread(values: Any) -> Any:
    """Mean of each pixel with its eight neighbors."""
    edge = np.pad(values, 1)
    return sum(edge[1 + y : edge.shape[0] - 1 + y, 1 + x : edge.shape[1] - 1 + x] for y in (-1, 0, 1) for x in (-1, 0, 1)) / 9


def difference(one: Any, other: Any) -> dict[str, float]:
    """What changes between two pictures of the same size, RGBA with the color multiplied by alpha."""
    a, b = one[..., 3], other[..., 3]
    outline = np.abs(np.diff(a, axis=0)).sum() + np.abs(np.diff(a, axis=1)).sum()
    both = (a > 0.9) & (b > 0.9)
    # By small areas: a tuft of fur that sits one pixel to the side is not a change of color.
    apart = np.max([np.abs(_spread(one[..., c] - other[..., c])) for c in range(3)], axis=0)
    return {
        "edge_px": float(np.abs(a - b).sum() / max(outline * 0.8, 1e-6)),
        "lost_patch": float(_spread(np.abs(a - b)).max()),
        "color_share": float((apart[both] > COLOR).mean()) if both.any() else 0.0,
    }


def _hard_to_see(change: dict[str, float]) -> bool:
    # A whole patch of 3 x 3 pixels that appears or goes is an ear or a finger, even when the mean is small.
    return change["edge_px"] <= EDGE_PX and change["lost_patch"] < 0.6 and change["color_share"] <= COLOR_SHARE


def _save(picture: Any, path: Path) -> None:
    height, width = picture.shape[:2]
    image = bpy.data.images.new("MeshMind_Lods", width=width, height=height)
    try:
        image.pixels.foreach_set(picture[::-1].astype(np.float32).ravel())
        image.filepath_raw, image.file_format = str(path), "PNG"
        image.save()
    finally:
        bpy.data.images.remove(image)


def _on_gray(picture: Any) -> Any:
    out = picture.copy()
    out[..., :3] += 0.45 * (1 - picture[..., 3:])
    out[..., 3] = 1.0
    return out


def _row(one: Any, other: Any, tile: int) -> Any:
    """The level before and the next one in real size, then both enlarged, then what changed, in red."""
    a, b = _on_gray(one), _on_gray(other)
    side = a.shape[0]
    zoom = max(1, tile // side)

    def place(picture: Any) -> Any:
        canvas = np.full((tile, tile, 4), 0.45, dtype=np.float64)
        canvas[..., 3] = 1.0
        height = min(tile, picture.shape[0])
        top, cut = (tile - height) // 2, (picture.shape[0] - height) // 2
        canvas[top : top + height, top : top + height] = picture[cut : cut + height, cut : cut + height]
        return canvas

    changed = np.maximum(np.abs(one[..., 3] - other[..., 3]), np.abs(one[..., :3] - other[..., :3]).max(axis=2))
    red = b.copy()
    red[..., :3] *= 0.35
    red[..., 0] = np.maximum(red[..., 0], np.clip(changed * 2, 0, 1))
    large = [np.repeat(np.repeat(p, zoom, axis=0), zoom, axis=1) for p in (a, b, red)]
    line = np.ones((tile, 4, 4))
    tiles = [place(p) for p in (a, b, *large)]
    return np.concatenate([x for t in tiles for x in (t, line)], axis=1)


def op_lod_compare(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    out = Path(params["output_dir"])
    meshes = [o for o in _get_asset_meshes(params.get("object_names")) if not _is_helper(o.name)]
    levels = sorted({_lod_level(o.name) for o in meshes})
    if len(levels) < 2:
        raise ValueError("The scene has one level only: run mesh_generate_lods first.")
    fov, screen = float(params.get("camera_fov_deg", 60)), int(params.get("screen_height_px", 1080))
    if not 5 <= fov <= 150 or not 200 <= screen <= 8000:
        raise ValueError("camera_fov_deg goes from 5 to 150, vertical, and screen_height_px from 200 to 8000.")
    warnings = []
    names = {level: {LOD_SUFFIX_RE.sub("", o.name) for o in meshes if _lod_level(o.name) == level} for level in levels}
    for level in levels[1:]:
        gone = sorted(names[levels[0]] - names[level])
        if gone:
            warnings.append(f"Not in LOD{level}: {', '.join(gone)}. In the game they disappear at that change.")

    first = [o for o in meshes if _lod_level(o.name) == levels[0]]
    boxes = [_world_bbox(o) for o in first]
    low = np.min([list(b[0]) for b in boxes], axis=0)
    high = np.max([list(b[1]) for b in boxes], axis=0)
    size = float(max(high - low))
    center, radius = _scene_bounds(first)
    side, elevation = int(params.get("quality_px", 1000)), 0.12
    away = radius * 2.7
    # The lens of the preview covers 36/50 of the distance.
    full = size / (0.72 * away * math.sqrt(1 + elevation**2)) * side
    angles = [int(a) for a in params.get("angles_deg", [300, 120])]
    pictures: dict[tuple[int, int], Any] = {}
    for level in levels:
        made = _render_views({
            "output_dir": str(out), "name": f"lod{level}", "mode": "lit", "angles_deg": angles, "lod": level, "samples": 24,
            "object_names": params.get("object_names"), "resolution": [side, side], "distance": away, "elevation": elevation,
            "frame": (center, radius), "transparent": True,
        })
        for angle in angles:
            path = next(p for p in made["images"] if p.endswith(f"_{angle:03d}.png"))
            pictures[level, angle] = _pixels(path)
        for path in {*made["images"], made["contact_sheet"]} - {None}:
            Path(path).unlink(missing_ok=True)  # the sheet at the end has what matters

    top = min(SHARPEST, full / screen)
    sizes = [top / STEP**k for k in range(60) if top / STEP**k * screen >= 12]
    half = math.tan(math.radians(fov) / 2)
    sphere = float(np.linalg.norm(high - low))
    switches, rows, before = [], [], None
    for earlier, level in zip(levels, levels[1:]):
        found, worst = None, {}
        for share in reversed(sizes):  # from far to near, up to the first size where it shows
            pixels = max(4, round(side * share * screen / full))
            changes = [difference(_shrink(pictures[levels[0], a], pixels), _shrink(pictures[level, a], pixels)) for a in angles]
            worst = {k: max(c[k] for c in changes) for k in changes[0]}
            if not all(_hard_to_see(c) for c in changes):
                break
            found = (share, pixels, worst)
        tris = sum(sum(max(0, len(p.vertices) - 2) for p in o.data.polygons) for o in meshes if _lod_level(o.name) == level)
        entry: dict[str, Any] = {"from": earlier, "to": level, "triangles": tris}
        if found is None:
            entry.update({"screen_height": None, "shows": {k: round(v, 3) for k, v in worst.items()}})
            warnings.append(f"LOD{level} is noticed at every size: the shape or the color changed too much. Make it again with a larger ratio.")
            switches.append(entry)
            continue
        share, pixels, measured = found
        if before is not None and share >= before * 0.9:
            warnings.append(
                f"LOD{level} could already come in where LOD{earlier} does: LOD{earlier} saves little. Leave it out, or reduce it more."
            )
            share = before * 0.5
            pixels = max(4, round(side * share * screen / full))
            measured = {
                k: max(difference(_shrink(pictures[levels[0], a], pixels), _shrink(pictures[level, a], pixels))[k] for a in angles)
                for k in measured
            }
        before = share
        entry.update({
            "screen_height": round(share, 3), "object_px": round(share * screen), "distance_m": round(size / (2 * half * share), 1),
            "sphere_screen_size": round(share * sphere / size, 3),
            "changes": {k: round(v, 3) for k, v in measured.items()}, "at_the_limit_measured": found[0] == sizes[0],
        })
        switches.append(entry)
        rows.append((earlier, level, pixels))
    seen = []
    for distance in sorted({float(d) for d in params.get("camera_distances_m", []) if float(d) > 0}):
        share = size / (2 * half * distance)
        seen.append({
            "distance_m": distance, "object_px": round(share * screen), "screen_height": round(share, 3),
            "level": max([levels[0], *(s["to"] for s in switches if s["screen_height"] and share <= s["screen_height"])]),
        })
    if seen:
        last = max(s["level"] for s in seen)
        idle = [s["to"] for s in switches if s["screen_height"] and s["to"] > last]
        if idle:
            warnings.append(
                f"The camera never gets far enough to use {', '.join(f'LOD{i}' for i in idle)}: farthest distance given, {seen[-1]['distance_m']} m."
            )
    report = {
        "object_size_m": round(size, 3), "sphere_diameter_m": round(sphere, 3), "camera_fov_deg": fov, "screen_height_px": screen,
        "triangles_lod0": sum(sum(max(0, len(p.vertices) - 2) for p in o.data.polygons) for o in first),
        "levels": levels, "switches": switches, "camera_distances": seen,
        "limits": {"edge_px": EDGE_PX, "color": COLOR, "color_share": COLOR_SHARE, "largest_size_measured": round(sizes[0], 3)},
        "warnings": warnings,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "lods.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sheet = None
    if rows:
        tile = max(360, *(min(2 * pixels, 1000) for _, _, pixels in rows))
        lines = [_row(_shrink(pictures[a, angles[0]], px), _shrink(pictures[b, angles[0]], px), tile) for a, b, px in rows]
        sheet = str(out / "lods_sheet.png")
        _save(np.concatenate(lines, axis=0), Path(sheet))
    return {
        **report, "report": str(out / "lods.json"), "contact_sheet": sheet,
        "reading": "One row per change. Left to right: the level before and the next one in real size on that screen, the same two enlarged, "
                   "and in red what changed. Show it to the user at 100% zoom.",
    }


INPUTS = {"Base Color": "base_color", "Normal": "normal", "Roughness": "roughness", "Metallic": "metallic", "Alpha": "alpha",
          "Emission Color": "emission", "Occlusion": "occlusion"}


def _maps(material: Any) -> dict[str, Any]:
    """Each image of a material, with the inputs of the shader that read it."""
    found: dict[str, set[str]] = {}
    nodes = material.node_tree.nodes if material.node_tree else []
    for node in nodes:
        if node.type != "BSDF_PRINCIPLED" and not any(s.name == "Occlusion" for s in node.inputs):
            continue
        for socket in node.inputs:
            use = INPUTS.get(socket.name)
            todo, done = [link.from_node for link in socket.links] if use else [], set()
            while todo:
                other = todo.pop()
                if other in done:
                    continue
                done.add(other)
                if other.type == "TEX_IMAGE" and other.image:
                    found.setdefault(other.image.name, set()).add(use)
                todo += [link.from_node for s in other.inputs for link in s.links]
    return {name: sorted(uses) for name, uses in found.items()}


def _write_image(image: Any, folder: Path) -> Path:
    name = Path(image.filepath).name if image.filepath else image.name
    source = Path(bpy.path.abspath(image.filepath)) if image.filepath else None
    path = folder / (name if Path(name).suffix else f"{name}.png")
    if image.packed_file is not None:
        path.write_bytes(image.packed_file.data)
    elif source is not None and source.is_file():
        if source.resolve() != path.resolve():
            shutil.copyfile(source, path)
    else:
        copy = image.copy()
        copy.filepath_raw, copy.file_format = str(path.with_suffix(".png")), "PNG"
        copy.save()
        bpy.data.images.remove(copy)
        path = path.with_suffix(".png")
    return path


def _mask_map(orm: Path, out: Path) -> None:
    """Unity reads metallic in R, occlusion in G and smoothness in A."""
    image = bpy.data.images.load(str(orm), check_existing=False)
    image.colorspace_settings.name = "Non-Color"
    width, height = image.size
    data = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(data)
    bpy.data.images.remove(image)
    data = data.reshape(-1, 4)
    mask = np.stack([data[:, 2], data[:, 0], np.ones(len(data), np.float32), 1 - data[:, 1]], axis=1)
    made = bpy.data.images.new("MeshMind_Mask", width=width, height=height, alpha=True, is_data=True)
    made.alpha_mode = "CHANNEL_PACKED"  # or the three other channels would be multiplied by the smoothness
    made.pixels.foreach_set(mask.ravel())
    made.filepath_raw, made.file_format = str(out), "PNG"
    made.save()
    bpy.data.images.remove(made)


def _clip_facts(rig: Any) -> list[dict[str, Any]]:
    """How far each clip carries the character, which decides the root motion settings."""
    scene, data = bpy.context.scene, rig.animation_data_create() if rig.animation_data is None else rig.animation_data
    fps = scene.render.fps / scene.render.fps_base
    movers = [b.name for b in rig.data.bones if b.parent is None or b.parent.parent is None]
    out = []
    for action in bpy.data.actions:
        slot = next((s for s in action.slots if s.target_id_type == "OBJECT"), None)
        if slot is None or not any(c.data_path.startswith("pose.bones") for layer in action.layers for strip in layer.strips
                                   for bag in strip.channelbags for c in bag.fcurves):
            continue
        data.action, data.action_slot = action, slot
        first, last = (round(x) for x in action.frame_range)
        places = []
        for frame in (first, last):
            scene.frame_set(frame)
            places.append([rig.matrix_world @ rig.pose.bones[n].head for n in movers])
        moved = max((b - a).xy.length for a, b in zip(*places))
        out.append({"name": action.name, "frames": last - first, "seconds": round((last - first) / fps, 2), "travel_m": round(moved, 2)})
    return out


def op_handoff_facts(params: dict[str, Any]) -> dict[str, Any]:
    """What another tool has to know to import the asset. Writes the textures; the scene is not saved."""
    _load_or_reset_blend(params.get("blend_in"))
    everything = _get_asset_meshes(params.get("object_names"))
    meshes = [o for o in everything if not _is_helper(o.name)]
    if not meshes:
        raise ValueError("The scene has no mesh to deliver.")
    folder = Path(params["textures_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    materials, files = [], {}
    for material in sorted({m for o in meshes for m in o.data.materials if m}, key=lambda m: m.name):
        maps = []
        for name, uses in _maps(material).items():
            image = bpy.data.images[name]
            if name not in files:
                files[name] = _write_image(image, folder)
            entry = {"file": files[name].name, "used_as": uses, "size": [int(x) for x in image.size],
                     "srgb": image.colorspace_settings.name != "Non-Color"}
            if {"roughness", "metallic"} <= set(uses):
                entry["packed"] = "ORM"
                mask = files[name].with_name(files[name].stem.removesuffix("_ORM") + "_MaskMap.png")
                if params.get("mask_maps") and not mask.exists():
                    _mask_map(files[name], mask)
                if mask.exists():
                    entry["unity_mask_map"] = mask.name
            maps.append(entry)
        materials.append({"name": material.name, "maps": maps, "two_sided": not material.use_backface_culling})
    first = [o for o in meshes if _lod_level(o.name) == 0] or meshes
    boxes = [_world_bbox(o) for o in first]
    low, high = (np.array(f([list(b[i]) for b in boxes], axis=0)) for i, f in ((0, np.min), (1, np.max)))
    rig = next((r for r in (o.find_armature() for o in meshes) if r is not None), None)
    parts = []
    for name in sorted({_asset_name(o.name) for o in meshes}):
        own = {_lod_level(o.name): o for o in meshes if _asset_name(o.name) == name}
        base = own[min(own)]
        parts.append({
            "name": name, "objects": [own[k].name for k in sorted(own)],
            "triangles": {f"LOD{k}": sum(len(p.vertices) - 2 for p in own[k].data.polygons) for k in sorted(own)},
            "materials": [m.name for m in base.data.materials if m], "position_m": [round(x, 4) for x in base.matrix_world.translation],
            "blend_shapes": [k.name for k in base.data.shape_keys.key_blocks[1:]] if base.data.shape_keys else [],
            "hidden_by_clothes": HIDDEN_PROP in base, "open_surface": bool(base.get(OPEN_PROP)),
        })
    return {
        "size_m": {"width": round(float(high[0] - low[0]), 3), "depth": round(float(high[1] - low[1]), 3), "height": round(float(high[2] - low[2]), 3)},
        "lowest_point_m": round(float(low[2]), 3), "parts": parts, "materials": materials,
        "collision": sorted(o.name for o in everything if _is_collision(o.name)),
        "skeleton": None if rig is None else {
            "name": rig.name, "bones": len(rig.data.bones), "roots": [b.name for b in rig.data.bones if b.parent is None],
            "bone_names": [b.name for b in rig.data.bones],
        },
        "clips": [] if rig is None else _clip_facts(rig),
        "part_clips": [] if rig else sorted(a.name for a in bpy.data.actions),
        "blender_version": bpy.app.version_string,
    }


OPERATIONS = {"lod_compare": op_lod_compare, "handoff_facts": op_handoff_facts}
