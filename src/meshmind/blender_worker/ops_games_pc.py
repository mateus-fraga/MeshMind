"""Headless Blender 5.2 LTS operations for the MeshMind `games_pc` pipeline.

Notes for Blender 5.2 LTS compatibility:
- Uses `bpy.data` and `bmesh` (always inside `try / finally: bm.free()`).
- Never calls sculpt/paint operators or undo/redo (unsafe in `--background`).
- Never uses deprecated 4.x APIs (`use_auto_smooth`, `calc_normals_split`, `mat.use_nodes`).
- Avoids relying on global `active_object` where explicit object lookup is possible.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import bmesh  # type: ignore[import-not-found]
import bpy  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]  # bundled with Blender
from mathutils import Matrix, Vector  # type: ignore[import-not-found]
from mathutils.bvhtree import BVHTree  # type: ignore[import-not-found]

from subject_mask import bounds, subject_mask  # type: ignore[import-not-found]  # same folder


LOD_SUFFIX_RE = re.compile(r"_LOD(\d+)$")
COLLISION_PREFIXES = ("UCX_", "UBX_", "USP_", "UCP_")
SOURCES_PROP = "meshmind_sources"
HIDDEN_PROP = "meshmind_hidden"  # skin under the clothes, that the game turns off
# Clothes, tufts and pieces of a split body: open on purpose. "border": the edge meets another piece.
OPEN_PROP = "meshmind_open_surface"
SOURCE_UV = "UVMap_Source"
# Coordinates in meters for tiling textures. Only the bake reads them.
TILE_UV = "UVMap_Tile"


def _lod_level(name: str) -> int:
    match = LOD_SUFFIX_RE.search(name)
    return int(match.group(1)) if match else 0


def _is_collision(name: str) -> bool:
    return name.startswith(COLLISION_PREFIXES)


def _is_helper(name: str) -> bool:
    """Meshes that never count as the asset itself: collision and high-poly bake sources."""
    return name.startswith(COLLISION_PREFIXES) or bool(re.search(r"_(high|hp)$", name, re.I))


def _get_sources(obj: Any) -> list[dict[str, str]]:
    """Where an imported mesh came from. Empty for geometry built inside the worker."""
    try:
        return list(json.loads(obj.get(SOURCES_PROP, "[]")))
    except (TypeError, ValueError):
        return [{"kind": "external", "file": "unknown"}]


def _set_sources(obj: Any, sources: list[dict[str, str]]) -> None:
    unique = {json.dumps(item, sort_keys=True) for item in sources}
    if unique:
        obj[SOURCES_PROP] = json.dumps([json.loads(item) for item in sorted(unique)])


def _make_single_user(obj: Any) -> None:
    for slot in obj.material_slots:
        if slot.link == "OBJECT":
            # Everything here reads the materials of the mesh.
            material = slot.material
            slot.link = "DATA"
            slot.material = material
    if obj.data.users > 1:
        obj.data = obj.data.copy()


def _get_object(name: str) -> Any:
    # `SM_X` keeps working after mesh_generate_lods renames it to `SM_X_LOD0`.
    obj = bpy.data.objects.get(name) or bpy.data.objects.get(f"{name}_LOD0")
    if obj is None:
        raise ValueError(f"Object '{name}' not found in Blender scene.")
    return obj


def _get_mesh_objects(names: list[str] | None = None) -> list[Any]:
    if names:
        return [_get_object(n) for n in names]
    return [obj for obj in bpy.data.objects if obj.type == "MESH"]


def _asset_name(name: str) -> str:
    """Name of the asset a mesh belongs to: `UCX_SM_Door_01` and `SM_Door_LOD1` give `SM_Door`."""
    if _is_collision(name):
        name = re.sub(r"_\d+$", "", name.split("_", 1)[1])
    return re.sub(r"_(high|hp)$", "", LOD_SUFFIX_RE.sub("", name), flags=re.I)


def _get_asset_meshes(names: list[str] | None) -> list[Any]:
    """Meshes of the named assets, with their LODs and collision; every mesh without names."""
    meshes = _get_mesh_objects()
    if not names:
        return meshes
    wanted = {_asset_name(_get_object(n).name) for n in names}
    return [o for o in meshes if _asset_name(o.name) in wanted]


def _mesh_geometry_hash(obj: Any) -> str:
    """Stable hash of vertex positions and polygon indices for pre/post material checks."""
    mesh = obj.data
    digest = hashlib.sha256()
    for v in mesh.vertices:
        digest.update(f"{v.co.x:.5f},{v.co.y:.5f},{v.co.z:.5f};".encode("ascii"))
    for p in mesh.polygons:
        idx = ",".join(str(i) for i in p.vertices)
        digest.update(f"[{idx}]".encode("ascii"))
    return digest.hexdigest()


def _world_bbox(obj: Any) -> tuple[Vector, Vector]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def _ensure_single_selection(obj: Any) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _set_color_space(image: Any, color_space: str) -> None:
    try:
        image.colorspace_settings.name = color_space
    except (TypeError, ValueError, RuntimeError):
        image.colorspace_settings.name = "Non-Color" if color_space != "sRGB" else "sRGB"


def _load_channel(path: Path, resolution: int) -> Any:
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        # Read the stored values: a data map must never go through a color transform.
        _set_color_space(img, "Non-Color")
        buf = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        return buf[0::4][: resolution * resolution].copy()
    finally:
        bpy.data.images.remove(img)


def _pack_orm_images(
    ao_path: Path | None,
    rough_path: Path | None,
    metal_path: Path | None,
    output_path: Path,
    resolution: int,
) -> Path:
    """Pack AO (R), Roughness (G), and Metallic (B) into a single Non-Color PNG."""
    packed = np.ones(resolution * resolution * 4, dtype=np.float32)
    for channel, path, neutral in ((0, ao_path, 1.0), (1, rough_path, 0.5), (2, metal_path, 0.0)):
        packed[channel::4] = _load_channel(path, resolution) if path else neutral
    out_img = bpy.data.images.new(
        name=output_path.stem, width=resolution, height=resolution, alpha=False, float_buffer=False
    )
    _set_color_space(out_img, "Non-Color")
    out_img.pixels.foreach_set(packed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.filepath_raw = str(output_path)
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)
    return output_path


def _load_or_reset_blend(blend_path: str | None) -> None:
    """Open `blend_path`, or start an empty metric scene when no path was given.

    A path that does not exist is an error: an empty scene in its place would make every
    following step, the Quality Gate included, report success about nothing.
    """
    if blend_path:
        if not Path(blend_path).is_file():
            raise FileNotFoundError(f"Blend file not found: {blend_path}")
        bpy.ops.wm.open_mainfile(filepath=str(blend_path))
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0


def _save_blend(blend_path: str | None) -> None:
    if blend_path:
        target = Path(blend_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        bpy.context.preferences.filepaths.save_version = 0  # no .blend1 beside it at every step
        bpy.ops.wm.save_as_mainfile(filepath=str(target))


def op_scene_reset(params: dict[str, Any]) -> dict[str, Any]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = float(params.get("scale_length", 1.0))
    _save_blend(params.get("blend_out"))
    return {"objects": len(bpy.data.objects), "unit_system": scene.unit_settings.system}


def _uv_metrics(mesh: Any, world_area: float) -> dict[str, Any]:
    """Bounds and area of the UV map that carries the textures."""
    layer = mesh.uv_layers.get("UVMap") or mesh.uv_layers.active
    if layer is None or not mesh.loops:
        return {}
    uv = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    layer.uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    mesh.calc_loop_triangles()
    tri = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", tri)
    a, b, c = (uv[tri.reshape(-1, 3)[:, i]] for i in range(3))
    u, v = b - a, c - a
    area = float(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() * 0.5)
    return {
        "uv_min": [round(float(x), 5) for x in uv.min(axis=0)],
        "uv_max": [round(float(x), 5) for x in uv.max(axis=0)],
        "uv_area": round(area, 6),
        "world_area_m2": round(world_area, 6),
    }


def _material_images(mat: Any) -> list[dict[str, Any]]:
    if mat is None or mat.node_tree is None:
        return []
    return [
        {"name": n.image.name, "size": [int(x) for x in n.image.size]}
        for n in mat.node_tree.nodes
        if n.type == "TEX_IMAGE" and n.image is not None
    ]


def op_scene_inspect(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    items = []
    chosen = {o.name for o in _get_asset_meshes(params.get("object_names"))}
    for obj in bpy.data.objects:
        if params.get("object_names") and obj.name not in chosen:
            continue
        # Imported GLB nodes store quaternions: read the matrix, whatever the rotation mode.
        # And read it in world space: a scaled parent also reaches the engine.
        _, quaternion, scale = obj.matrix_world.decompose()
        rotation = quaternion.to_euler()
        entry: dict[str, Any] = {
            "name": obj.name,
            "type": obj.type,
            "location": [round(float(x), 5) for x in obj.location],
            "rotation_euler": [round(float(x), 5) for x in rotation],
            "scale": [round(float(x), 5) for x in scale],
            "materials": [m.name for m in obj.data.materials if m] if obj.type == "MESH" else [],
        }
        if obj.type == "MESH":
            mesh = obj.data
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
                tris = sum(len(f.verts) - 2 for f in bm.faces if len(f.verts) >= 3)
                open_surface = OPEN_PROP in obj
                non_manifold = sum(1 for e in bm.edges if (len(e.link_faces) > 2 if open_surface else not e.is_manifold))
                zero_area = sum(1 for f in bm.faces if f.calc_area() <= 1e-8)
                bm.transform(obj.matrix_world)
                world_area = sum(f.calc_area() for f in bm.faces)
            finally:
                bm.free()
            bmin, bmax = _world_bbox(obj)
            entry.update(
                {
                    "vertices": len(mesh.vertices),
                    "polygons": len(mesh.polygons),
                    "triangles": tris,
                    "ngons": ngons,
                    "non_manifold_edges": non_manifold,
                    "zero_area_faces": zero_area,
                    "uv_maps": [uv.name for uv in mesh.uv_layers],
                    "bbox_min": [round(float(v), 5) for v in bmin],
                    "bbox_max": [round(float(v), 5) for v in bmax],
                    "geometry_hash": _mesh_geometry_hash(obj),
                    "lod": _lod_level(obj.name),
                    "hidden_by_clothes": HIDDEN_PROP in obj,
                    "open_surface": str(obj.get(OPEN_PROP, "")),
                    "sources": _get_sources(obj),
                    "material_images": {
                        m.name: _material_images(m) for m in mesh.materials if m is not None
                    },
                    **_uv_metrics(mesh, world_area),
                }
            )
        items.append(entry)
    return {
        "blender_version": bpy.app.version_string,
        "object_count": len(items),
        "objects": items,
    }


def _world_vertices(obj: Any) -> Any:
    co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", co)
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    return co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def _pivot_point(objects: list[Any], pivot: str) -> Vector:
    points = [_world_vertices(o) for o in objects if len(o.data.vertices)]
    if not points or pivot == "none":
        return Vector((0.0, 0.0, 0.0))
    low = np.min([p.min(axis=0) for p in points], axis=0)
    high = np.max([p.max(axis=0) for p in points], axis=0)
    z = low[2] if pivot == "bottom_center" else (low[2] + high[2]) * 0.5
    return Vector((float(low[0] + high[0]) * 0.5, float(low[1] + high[1]) * 0.5, float(z)))


def _normalize_objects(objects: list[Any], pivot: str, scope: str) -> dict[str, Any]:
    """Apply rotation/scale and place the pivot without taking an assembly apart.

    scope="asset": one shared offset, every part keeps its place and shares the pivot.
    scope="parts": same placement, but each part keeps a pivot of its own (doors, drawers).
    scope="each":  every part goes to the world origin by itself (a sheet of loose props).
    """
    if pivot not in {"bottom_center", "center", "none"}:
        raise ValueError(f"Unsupported pivot: {pivot} (use bottom_center, center or none)")
    if scope not in {"asset", "parts", "each"}:
        raise ValueError(f"Unsupported scope: {scope} (use asset, parts or each)")
    warnings: list[str] = []
    ready = []
    for obj in objects:
        # Baking the matrix of a skinned mesh would break its bind pose.
        if obj.find_armature() is not None:
            warnings.append(f"Skipped '{obj.name}': it is deformed by an armature.")
        else:
            ready.append(obj)
        moving = [m.type for m in obj.modifiers if m.type in {"MIRROR", "ARRAY", "CURVE", "LATTICE"}]
        if moving:
            warnings.append(
                f"'{obj.name}' has {', '.join(moving)} not applied, and it depends on the pivot: "
                "apply it before normalizing and compare the dimensions."
            )

    bpy.context.view_layer.update()
    parents = set()
    worlds = {obj.name: obj.matrix_world.copy() for obj in ready}
    # Sockets, lights and unlisted meshes attached to a part follow it.
    followers = [
        (child, obj, child.matrix_world.copy())
        for obj in ready
        for child in obj.children
        if child not in ready
    ]
    for obj in ready:
        parent = obj.parent
        while parent is not None:
            parents.add(parent.name)
            parent = parent.parent
    for obj in ready:
        _make_single_user(obj)
        world = worlds[obj.name]
        obj.parent = None
        obj.data.transform(world, shape_keys=True)
        if world.determinant() < 0:
            obj.data.flip_normals()
        obj.rotation_mode = "XYZ"
        obj.matrix_world = Matrix.Identity(4)
        obj.data.update()
    bpy.context.view_layer.update()

    solid = [o for o in ready if not _is_collision(o.name)] or ready
    shared = _pivot_point(solid, pivot)
    shifts = {}
    for obj in ready:
        own = shared if scope == "asset" else _pivot_point([obj], pivot)
        obj.data.transform(Matrix.Translation(-own), shape_keys=True)
        obj.location = own - shared if scope == "parts" else Vector((0.0, 0.0, 0.0))
        obj.data.update()
        shifts[obj.name] = own if scope == "each" else shared
    bpy.context.view_layer.update()
    for child, obj, world in followers:
        child.matrix_world = Matrix.Translation(-shifts[obj.name]) @ world

    # glTF group nodes that only held these parts would be exported as empty nodes.
    for name in sorted(parents):
        node = bpy.data.objects.get(name)
        if node is not None and node.type == "EMPTY" and not node.children_recursive:
            bpy.data.objects.remove(node)
    bpy.context.view_layer.update()
    return {"normalized_objects": [o.name for o in ready], "warnings": warnings}


def op_scene_import_mesh(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    src = Path(params["path"])
    if not src.is_file():
        raise FileNotFoundError(f"Mesh file not found: {src}")
    suffix = src.suffix.lower()
    before, actions = set(bpy.data.objects.keys()), set(bpy.data.actions.keys())
    if suffix in {".glb", ".gltf"}:
        # The importer would add an icosphere mesh to draw the bones with.
        options = bpy.ops.import_scene.gltf.get_rna_type().properties
        extra = {"disable_bone_shape": True} if "disable_bone_shape" in options else {}
        bpy.ops.import_scene.gltf(filepath=str(src), **extra)
    elif suffix == ".obj":
        bpy.ops.wm.obj_import(filepath=str(src))
    elif suffix == ".fbx":
        if hasattr(bpy.ops.wm, "fbx_import"):
            bpy.ops.wm.fbx_import(filepath=str(src))
        else:
            bpy.ops.import_scene.fbx(filepath=str(src))
    elif suffix == ".stl":
        bpy.ops.wm.stl_import(filepath=str(src))
    else:
        raise ValueError(f"Unsupported mesh format for import: {suffix}")
    imported = [bpy.data.objects[n] for n in sorted(set(bpy.data.objects.keys()) - before)]
    meshes = [o for o in imported if o.type == "MESH"]
    if not meshes:
        raise ValueError(f"No mesh found in {src}")
    source = {"kind": str(params.get("source_kind", "external")), "file": src.name}
    if params.get("script_sha256"):
        source["script_sha256"] = str(params["script_sha256"])
    made = [a for a in bpy.data.actions if a.name not in actions]
    for item in [*meshes, *(o for o in imported if o.type == "ARMATURE"), *made]:
        _set_sources(item, params.get("sources") or [source])
    names = [o.name for o in imported]
    warnings: list[str] = []
    if params.get("normalize_on_import", False):
        warnings = _normalize_objects(
            meshes,
            str(params.get("pivot", "bottom_center")).lower(),
            str(params.get("scope", "asset")).lower(),
        )["warnings"]
    if params.get("name"):
        names = [_join([o for o in meshes], str(params["name"]))["object_name"]]
    _save_blend(params.get("blend_out"))
    return {
        "imported_objects": [n for n in names if n in bpy.data.objects],
        "warnings": warnings,
    }


def op_mesh_create_primitive(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    kind = str(params.get("primitive", "cube")).lower()
    name = str(params.get("name", f"SM_{kind.capitalize()}"))
    size = float(params.get("size", 1.0))
    location = tuple(float(x) for x in params.get("location", (0.0, 0.0, 0.0)))

    if kind == "cube":
        bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    elif kind == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=int(params.get("segments", 24)),
            radius=size * 0.5,
            depth=float(params.get("depth", size)),
            location=location,
        )
    elif kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=int(params.get("segments", 24)),
            ring_count=int(params.get("rings", 16)),
            radius=size * 0.5,
            location=location,
        )
    elif kind == "cone":
        bpy.ops.mesh.primitive_cone_add(
            vertices=int(params.get("segments", 24)),
            radius1=size * 0.5,
            depth=float(params.get("depth", size)),
            location=location,
        )
    elif kind == "plane":
        bpy.ops.mesh.primitive_plane_add(size=size, location=location)
    else:
        raise ValueError(f"Unsupported primitive: {kind}")

    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = f"{name}_Mesh"
    if params.get("dimensions"):
        want = [float(x) for x in params["dimensions"]]
        if len(want) != 3 or any(x < 0 for x in want):
            raise ValueError("dimensions must be [x, y, z] in meters.")
        have = np.ptp(_world_vertices(obj), axis=0)
        if any(w > 0 and h <= 1e-9 for w, h in zip(want, have)):
            raise ValueError("A plane has no thickness: use 0 for z, or a cube.")
        scale = [w / h if h > 1e-9 else 1.0 for w, h in zip(want, have)]
        if min(scale) <= 0:
            raise ValueError("dimensions must be greater than zero.")
        obj.data.transform(Matrix.Diagonal((*scale, 1.0)))
        obj.data.update()
    _save_blend(params.get("blend_out"))
    return {"object_name": obj.name, "primitive": kind, "geometry_hash": _mesh_geometry_hash(obj)}


def _set_modifier_settings(mod: Any, settings: dict[str, Any]) -> list[Any]:
    """Set modifier properties and return the objects they point to.

    Unknown names are errors: ignoring them would report success for a modifier that did nothing.
    """
    props = {p.identifier: p for p in mod.bl_rna.properties if not p.is_readonly}
    pointed = []
    for key, value in settings.items():
        prop = props.get(key)
        if prop is None:
            raise ValueError(
                f"Unknown setting '{key}' for modifier {mod.type}. "
                f"Available: {', '.join(sorted(props))}"
            )
        if prop.type == "POINTER" and isinstance(value, str):
            if prop.fixed_type.identifier == "Object":
                value = _get_object(value)
                pointed.append(value)
            elif prop.fixed_type.identifier == "Collection":
                value = bpy.data.collections[value]
            else:
                raise ValueError(f"Setting '{key}' cannot be given by name.")
        elif prop.type == "ENUM" and prop.is_enum_flag:
            value = set(value)
        setattr(mod, key, value)
    return pointed


def op_mesh_apply_modifier(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    obj = _get_object(params["object_name"])
    mod_type = str(params["modifier_type"]).upper()
    mod_name = str(params.get("name", mod_type.title()))
    apply = bool(params.get("apply", True))
    mod = obj.modifiers.new(name=mod_name, type=mod_type)
    if mod is None:
        raise ValueError(f"Modifier {mod_type} is not available for '{obj.name}'.")
    pointed = _set_modifier_settings(mod, dict(params.get("settings", {})))
    if mod_type == "BOOLEAN" and mod.operand_type == "OBJECT" and mod.object is None:
        raise ValueError("BOOLEAN needs settings.object with the name of the other mesh.")
    removed = []
    if apply:
        _make_single_user(obj)
        _ensure_single_selection(obj)
        bpy.ops.object.modifier_apply(modifier=mod.name)
        # What was cut in or added keeps its origin on record.
        _set_sources(obj, [s for o in (obj, *pointed) if o.type == "MESH" for s in _get_sources(o)])
        # The cutter did its job: left in the scene it would be exported as a visible part.
        if mod_type == "BOOLEAN" and params.get("remove_operand", True):
            for other in pointed:
                removed.append(other.name)
                bpy.data.objects.remove(other)
    _save_blend(params.get("blend_out"))
    return {
        "object_name": obj.name,
        "modifier_type": mod_type,
        "applied": apply,
        "removed_objects": removed,
    }


def _material_for(obj: Any, params: dict[str, Any]) -> tuple[Any, Any]:
    """The material named in params, on the object, with its Principled BSDF."""
    mat_name = str(params.get("material_name", f"M_{obj.name.removeprefix('SM_')}"))
    mat = bpy.data.materials.get(mat_name) or bpy.data.materials.new(name=mat_name)
    if not mat.node_tree:
        # Blender 5.x creates node trees automatically on new materials; guard for older builds.
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    output = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if output is None:
        output = nt.nodes.new("ShaderNodeOutputMaterial")
    if not output.inputs["Surface"].is_linked:
        nt.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    slots = obj.data.materials
    # A material that the object already uses is edited where it is.
    if mat.name not in [m.name for m in slots if m]:
        slot = int(params.get("slot", 0))
        if slot < len(slots):
            slots[slot] = mat
        elif slot == len(slots):
            slots.append(mat)
        else:
            raise ValueError(f"'{obj.name}' has {len(slots)} material slot(s); slot {slot} is out of range.")
    return mat, bsdf


def op_material_assign_pbr(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    obj = _get_object(params["object_name"])
    mat, bsdf = _material_for(obj, params)
    if "base_color" in params:
        rgba = list(params["base_color"])
        if len(rgba) == 3:
            rgba.append(1.0)
        bsdf.inputs["Base Color"].default_value = rgba
    if "metallic" in params:
        bsdf.inputs["Metallic"].default_value = float(params["metallic"])
    if "roughness" in params:
        bsdf.inputs["Roughness"].default_value = float(params["roughness"])

    _save_blend(params.get("blend_out"))
    return {
        "object_name": obj.name,
        "material_name": mat.name,
        "material_slots": [m.name if m else None for m in obj.data.materials],
        "geometry_hash": _mesh_geometry_hash(obj),
    }


def _tile_coordinates(obj: Any, slots: set[int], along: str, vertical: bool) -> int:
    """Write TILE_UV in meters on the faces of these slots, with the grain running along each piece."""
    mesh = obj.data
    layers = mesh.uv_layers
    if not layers:
        layers.new(name="UVMap")  # so that nothing takes the tile layer for the real one
    active = layers.active.name
    render = next((x.name for x in layers if x.active_render), active)
    if TILE_UV not in layers:
        layers.new(name=TILE_UV, do_init=False)
        layers.active = layers[active]
        layers[render].active_render = True

    scale = obj.matrix_world.to_scale()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv = bm.loops.layers.uv[TILE_UV]
    pending = {f for f in bm.faces if f.material_index in slots}
    pieces = 0
    while pending:
        piece, queue = [], [pending.pop()]
        while queue:
            face = queue.pop()
            piece.append(face)
            near = {f for v in face.verts for f in v.link_faces if f in pending}
            pending -= near
            queue.extend(near)
        points = [Vector(c * s for c, s in zip(v.co, scale)) for f in piece for v in f.verts]
        sides = [max(p[i] for p in points) - min(p[i] for p in points) for i in range(3)]
        main = sides.index(max(sides)) if along == "auto" else "xyz".index(along)
        # Without a shift, every leg of a table would show the same knot.
        shift = (0.37 * pieces, 0.61 * pieces)
        pieces += 1
        for face in piece:
            normal = [abs(c) for c in face.normal]
            facing = normal.index(max(normal))
            u = main if main != facing else (facing + 1) % 3
            v = 3 - facing - u
            # Keep U x V pointing out of the face, or the relief would look carved from inside.
            side = 1 if (u + 1) % 3 == v else -1
            flip = side if face.normal[facing] >= 0 else -side
            for loop in face.loops:
                p = [c * s for c, s in zip(loop.vert.co, scale)]
                a, b = p[u], flip * p[v]
                # Turned here and not in the shader, so that the normal map turns with it.
                loop[uv].uv = (shift[0] - b, shift[1] + a) if vertical else (shift[0] + a, shift[1] + b)
    bm.to_mesh(mesh)
    bm.free()
    return pieces


def op_material_from_textures(params: dict[str, Any]) -> dict[str, Any]:
    """Build a tiling PBR material from image files, at a real-world size, ready for the bake."""
    files = {k: Path(v) for k, v in dict(params["textures"]).items() if v}
    unknown = set(files) - {"base_color", "normal", "roughness", "metallic", "orm"}
    if unknown:
        raise ValueError(f"Unknown texture(s): {', '.join(sorted(unknown))}.")
    if "base_color" not in files:
        raise ValueError("textures needs at least base_color.")
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(f"Texture not found: {path}")
    size = float(params.get("tile_size_m", 1.0))
    if size <= 0:
        raise ValueError("tile_size_m must be larger than 0.")
    along = str(params.get("along", "auto")).lower()
    if along not in {"auto", "x", "y", "z"}:
        raise ValueError(f"Unsupported along: {along} (use auto, x, y or z).")
    direction = str(params.get("texture_direction", "horizontal")).lower()
    if direction not in {"horizontal", "vertical"}:
        raise ValueError(f"Unsupported texture_direction: {direction} (use horizontal or vertical).")
    convention = str(params.get("normal_convention", "opengl")).lower()
    if convention not in {"opengl", "directx"}:
        raise ValueError(f"Unsupported normal_convention: {convention} (use opengl or directx).")

    _load_or_reset_blend(params.get("blend_in"))
    obj = _get_object(params["object_name"])
    _make_single_user(obj)
    mat, bsdf = _material_for(obj, params)
    nt = mat.node_tree
    keep = {bsdf, *(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")}
    for node in [n for n in nt.nodes if n not in keep]:
        nt.nodes.remove(node)
    slots = {i for i, m in enumerate(obj.data.materials) if m == mat}
    pieces = _tile_coordinates(obj, slots, along, direction == "vertical")
    if not pieces:
        raise ValueError(f"No face of '{obj.name}' uses material '{mat.name}'.")

    uv_node = nt.nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = TILE_UV
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1 / size, 1 / size, 1)
    offset = [float(x) for x in params.get("offset_m") or (0, 0)]
    if len(offset) != 2:
        raise ValueError("offset_m needs two numbers: along the image and up the image.")
    mapping.inputs["Location"].default_value = (offset[0] / size, offset[1] / size, 0)
    nt.links.new(uv_node.outputs["UV"], mapping.inputs["Vector"])

    def texture(key: str, color_space: str) -> Any:
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(files[key].resolve()), check_existing=False)
        _set_color_space(node.image, color_space)
        node.image.pack()
        nt.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
        return node.outputs["Color"]

    nt.links.new(texture("base_color", "sRGB"), bsdf.inputs["Base Color"])
    if "orm" in files:
        split = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(texture("orm", "Non-Color"), split.inputs["Color"])
        nt.links.new(split.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(split.outputs["Blue"], bsdf.inputs["Metallic"])
    for key, socket, default in (("roughness", "Roughness", 0.6), ("metallic", "Metallic", 0.0)):
        if key in files:
            nt.links.new(texture(key, "Non-Color"), bsdf.inputs[socket])
        elif "orm" not in files:
            bsdf.inputs[socket].default_value = float(params.get(key, default))
    if "normal" in files:
        color = texture("normal", "Non-Color")
        if convention == "directx":
            split = nt.nodes.new("ShaderNodeSeparateColor")
            invert = nt.nodes.new("ShaderNodeMath")
            invert.operation = "SUBTRACT"
            invert.inputs[0].default_value = 1.0
            join = nt.nodes.new("ShaderNodeCombineColor")
            nt.links.new(color, split.inputs["Color"])
            nt.links.new(split.outputs["Green"], invert.inputs[1])
            nt.links.new(split.outputs["Red"], join.inputs["Red"])
            nt.links.new(invert.outputs["Value"], join.inputs["Green"])
            nt.links.new(split.outputs["Blue"], join.inputs["Blue"])
            color = join.outputs["Color"]
        normal_map = nt.nodes.new("ShaderNodeNormalMap")
        normal_map.uv_map = TILE_UV
        normal_map.inputs["Strength"].default_value = float(params.get("normal_strength", 1.0))
        nt.links.new(color, normal_map.inputs["Color"])
        nt.links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])

    source = {"kind": "texture", "file": files["base_color"].name, "license": str(params.get("license_id", "unknown"))}
    if params.get("source_url"):
        source["url"] = str(params["source_url"])
    _set_sources(obj, [*_get_sources(obj), source])
    _save_blend(params.get("blend_out"))
    return {
        "object_name": obj.name,
        "material_name": mat.name,
        "pieces": pieces,
        "source": source,
        "warnings": [] if source["license"] != "unknown" else [
            "No license_id: the export will be recorded as not cleared for commercial use."
        ],
    }


def op_asset_normalize_transforms(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    pivot = str(params.get("pivot", "bottom_center")).lower()
    scope = str(params.get("scope", "asset")).lower()
    result = _normalize_objects(_get_mesh_objects(params.get("object_names")), pivot, scope)
    _save_blend(params.get("blend_out"))
    return {**result, "pivot": pivot, "scope": scope}


def op_mesh_join(params: dict[str, Any]) -> dict[str, Any]:
    """Join parts into one named object, so they share one UV atlas and one bake."""
    _load_or_reset_blend(params.get("blend_in"))
    names = params.get("object_names")
    objects = [
        o
        for o in _get_mesh_objects(names)
        if names or not (_lod_level(o.name) or _is_helper(o.name))
    ]
    if not objects:
        raise ValueError("No mesh objects to join.")
    result = _join(objects, str(params["name"]))
    _save_blend(params.get("blend_out"))
    return result


def _join(objects: list[Any], name: str) -> dict[str, Any]:
    if any(o.find_armature() for o in objects):
        raise ValueError("mesh_join does not support meshes deformed by an armature.")
    if any(o.data.shape_keys for o in objects) and len(objects) > 1:
        raise ValueError("mesh_join would drop shape keys: join before creating them.")
    sources = [item for o in objects for item in _get_sources(o)]
    joined = [o.name for o in objects]
    clash = bpy.data.objects.get(name)
    if clash is not None and clash not in objects:
        raise ValueError(f"Object '{name}' already exists.")
    warnings = []
    bpy.context.view_layer.update()
    followers = [
        (c, c.matrix_world.copy()) for o in objects for c in o.children if c not in objects
    ]
    without_uv = [o.name for o in objects if not o.data.uv_layers]
    if without_uv and len(without_uv) < len(objects):
        warnings.append(f"No UV on {', '.join(without_uv)}: unwrap the joined object.")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        _make_single_user(obj)
        # Layers merge by name: the ones in use have to share it, or half the object loses its UV.
        layers = obj.data.uv_layers
        if layers and "UVMap" not in layers:
            layers.active.name = "UVMap"
        obj.hide_set(False)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
    if any(o.modifiers for o in objects):
        bpy.ops.object.convert(target="MESH")
    bpy.context.view_layer.objects.active = objects[0]
    if len(objects) > 1:
        bpy.ops.object.join()
    result = bpy.context.view_layer.objects.active
    result.name = name
    result.data.name = f"{name}_Mesh"
    _set_sources(result, sources)
    for child, world in followers:
        child.parent = result
        child.matrix_world = world
    return {
        "object_name": result.name,
        "joined_objects": joined,
        "warnings": warnings,
        "materials": [m.name for m in result.data.materials if m],
    }


def op_mesh_repair(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    objects = _get_mesh_objects(params.get("object_names"))
    merge_distance = float(params.get("merge_distance", 1e-4))
    triangulate = bool(params.get("triangulate", False))
    fill_holes_sides = int(params.get("fill_holes_sides", 0))
    summary = []
    for obj in objects:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=merge_distance)
            bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges[:])
            if fill_holes_sides > 0:
                bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=fill_holes_sides)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            if triangulate:
                bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
            bm.to_mesh(obj.data)
            obj.data.update()
            summary.append(
                {
                    "object_name": obj.name,
                    "vertices": len(obj.data.vertices),
                    "polygons": len(obj.data.polygons),
                }
            )
        finally:
            bm.free()
    _save_blend(params.get("blend_out"))
    return {"repaired": summary}


def op_mesh_retopo(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    obj = _get_object(params["object_name"])
    target_tris = int(params.get("target_tris", 2000))
    strategy = str(params.get("strategy", "decimate")).lower()
    if strategy == "decimate":
        current_tris = sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)
        ratio = min(1.0, max(0.01, target_tris / max(1, current_tris)))
        mod = obj.modifiers.new(name="MeshMind_Decimate", type="DECIMATE")
        mod.ratio = ratio
        _ensure_single_selection(obj)
        bpy.ops.object.modifier_apply(modifier=mod.name)
    elif strategy == "voxel":
        mod = obj.modifiers.new(name="MeshMind_Voxel", type="REMESH")
        mod.mode = "VOXEL"
        mod.voxel_size = float(params.get("voxel_size", 0.05))
        _ensure_single_selection(obj)
        bpy.ops.object.modifier_apply(modifier=mod.name)
    else:
        raise ValueError(f"Unsupported retopo strategy: {strategy} (use decimate or voxel)")
    _save_blend(params.get("blend_out"))
    final_tris = sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)
    return {"object_name": obj.name, "strategy": strategy, "final_tris": final_tris}


def _part_slots(name: str) -> list[tuple[Any, Any]]:
    return [(a, s) for a in bpy.data.actions for s in a.slots if s.target_id_type == "OBJECT" and s.name_display == name]


def _rename_part_clips(old: str, new: str) -> None:
    """The clip of a rigid part finds it by name, and a part with levels has another name."""
    if old != new:
        for _, slot in _part_slots(old):
            slot.name_display = new


def _copy_part_clips(source: str, target: str) -> None:
    for action, slot in _part_slots(target):
        action.slots.remove(slot)
    for action, slot in _part_slots(source):
        copy = action.slots.new("OBJECT", target)
        for strip in (s for layer in action.layers for s in layer.strips):
            bag = strip.channelbag(slot)
            for curve in bag.fcurves if bag else ():
                made = strip.channelbag(copy, ensure=True).fcurves.new(curve.data_path, index=curve.array_index)
                made.keyframe_points.add(len(curve.keyframe_points))
                for key, old in zip(made.keyframe_points, curve.keyframe_points):
                    key.co, key.interpolation = old.co, old.interpolation
                    key.handle_left, key.handle_right = old.handle_left, old.handle_right
                made.update()


def _keep_border(obj: Any, mod: Any) -> str:
    """The edge where two pieces of a body meet stays the same in every level, or the skin would open."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        border = sorted({v.index for e in bm.edges if e.is_boundary for v in e.verts})
    finally:
        bm.free()
    group = obj.vertex_groups.new(name="MeshMind_Border")
    if border:
        group.add(border, 1.0, "REPLACE")
    mod.vertex_group, mod.invert_vertex_group, mod.vertex_group_factor = group.name, True, 1000.0
    return group.name


def _pack_shapes(obj: Any) -> dict[str, tuple[float, list[int]]]:
    """Blend shapes as vertex groups, which the reduction mixes when it merges vertices. Blender does not reduce a mesh with shapes."""
    shapes = obj.data.shape_keys
    if shapes is None:
        return {}
    blocks = list(shapes.key_blocks)
    count = len(obj.data.vertices)

    def read(block: Any) -> Any:
        out = np.empty(count * 3, dtype=np.float32)
        block.data.foreach_get("co", out)
        return out.reshape(-1, 3)

    rest = read(blocks[0])
    moves = {b.name: read(b) - rest for b in blocks[1:]}
    obj.shape_key_clear()
    packed = {}
    for i, (name, move) in enumerate(moves.items()):
        reach = max(float(np.abs(move).max()), 1e-9)
        packed[name] = (reach, [obj.vertex_groups.new(name=f"MeshMind_Shape_{i}_{axis}").index for axis in "xyz"])
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        layer = bm.verts.layers.deform.verify()
        for v in bm.verts:
            for name, (reach, groups) in packed.items():
                for axis, group in enumerate(groups):
                    v[layer][group] = float(moves[name][v.index, axis] / reach * 0.5 + 0.5)
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    return packed


def _unpack_shapes(obj: Any, packed: dict[str, tuple[float, list[int]]]) -> None:
    if not packed:
        return
    count = len(obj.data.vertices)
    column = {group: (name, axis) for name, (_, groups) in packed.items() for axis, group in enumerate(groups)}
    moves = {name: np.full((count, 3), 0.5, dtype=np.float32) for name in packed}
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group in column:
                name, axis = column[g.group]
                moves[name][v.index, axis] = g.weight
    for group in sorted(column, reverse=True):
        obj.vertex_groups.remove(obj.vertex_groups[group])
    rest = np.empty(count * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", rest)
    obj.shape_key_add(name="Basis", from_mix=False)
    for name, (reach, _) in packed.items():
        block = obj.shape_key_add(name=name, from_mix=False)
        block.data.foreach_set("co", rest + (moves[name].ravel() - 0.5) * 2 * reach)
        block.value = 0.0


def op_mesh_generate_lods(params: dict[str, Any]) -> dict[str, Any]:
    """Create `<name>_LOD0..n`. Run it after UV and bake: the copies keep both."""
    _load_or_reset_blend(params.get("blend_in"))
    obj = _get_object(params["object_name"])
    ratios = [float(r) for r in params.get("ratios", [1.0, 0.5, 0.25])]
    base = LOD_SUFFIX_RE.sub("", obj.name)
    if _lod_level(obj.name):
        obj = _get_object(f"{base}_LOD0")
    warnings = []
    if not obj.data.uv_layers:
        warnings.append(
            "LODs created before UV: unwrapping them later gives each level a different layout, "
            "so they cannot share one texture. Unwrap and bake first."
        )
    for old in [o for o in bpy.data.objects if LOD_SUFFIX_RE.sub("", o.name) == base and _lod_level(o.name)]:
        bpy.data.objects.remove(old)
    before = obj.name
    obj.name = f"{base}_LOD0"
    _rename_part_clips(before, obj.name)
    created = []
    for idx, ratio in enumerate(ratios):
        if idx == 0:
            level = obj
            ratio = 1.0
        else:
            level = obj.copy()
            level.data = obj.data.copy()
            level.name = f"{base}_LOD{idx}"
            level.data.name = f"{level.name}_Mesh"
            for collection in obj.users_collection:
                collection.objects.link(level)
            _copy_part_clips(obj.name, level.name)
            packed = _pack_shapes(level)
            mod = level.modifiers.new(name=f"LOD{idx}_Decimate", type="DECIMATE")
            mod.ratio = max(0.05, min(1.0, ratio))
            keep = _keep_border(level, mod) if obj.get(OPEN_PROP) == "border" else None
            _ensure_single_selection(level)
            bpy.ops.object.modifier_apply(modifier=mod.name)
            if keep is not None:
                level.vertex_groups.remove(level.vertex_groups[keep])
            if level.vertex_groups and level.find_armature():
                # Vertices that were merged add up their bones, and engines keep 4.
                bpy.ops.object.vertex_group_limit_total(group_select_mode="BONE_DEFORM", limit=4)
                bpy.ops.object.vertex_group_normalize_all(group_select_mode="BONE_DEFORM", lock_active=False)
            _unpack_shapes(level, packed)
        tris = sum(max(0, len(p.vertices) - 2) for p in level.data.polygons)
        created.append({"name": level.name, "lod": idx, "ratio": ratio, "triangles": tris})
        asked = created[0]["triangles"] * ratio
        if idx and tris > asked * 1.15 + 20:
            warnings.append(
                f"{level.name} stopped at {tris} triangles, and {ratio:g} asked for {round(asked)}. Open edges, faces that share "
                "an edge with two others and loose pieces block the reduction. Rebuild the mesh before the LODs, "
                "then make a new UV and bake: mesh_rebuild for a character. mesh_retopo with voxel closes the edges of an object, "
                "but one with holes comes out hollow."
            )
    _save_blend(params.get("blend_out"))
    return {"lods": created, "warnings": warnings}


def _reads_tile_uv(mat: Any) -> bool:
    return any(n.type == "UVMAP" and n.uv_map == TILE_UV for n in mat.node_tree.nodes)


def _keep_source_uv(obj: Any) -> None:
    """Move the current UVs to their own layer and make the textures read from it.

    A new layout over textures made for the old one would scramble their colors.
    """
    layers = obj.data.uv_layers
    source = next((x for x in layers if x.active_render), layers.active)
    old_name = source.name
    source.name = SOURCE_UV
    layers.active = source
    layers.new(name="UVMap", do_init=True)
    for slot, mat in enumerate(obj.data.materials):
        if not _material_images(mat):
            continue
        if mat.users > 1:
            mat = mat.copy()
            obj.data.materials[slot] = mat
        nt = mat.node_tree
        uv_node = nt.nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = SOURCE_UV
        for node in list(nt.nodes):
            if node.type == "TEX_IMAGE" and not node.inputs["Vector"].is_linked:
                nt.links.new(uv_node.outputs["UV"], node.inputs["Vector"])
            elif node.type == "TEX_COORD":
                for link in list(node.outputs["UV"].links):
                    nt.links.new(uv_node.outputs["UV"], link.to_socket)
            elif node.type in {"UVMAP", "NORMAL_MAP"} and node.uv_map in {"", old_name}:
                node.uv_map = SOURCE_UV


def op_uv_unwrap_and_pack(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    names = params.get("object_names")
    objects = _get_mesh_objects(names)
    if not names:
        if any(_lod_level(o.name) for o in objects):
            raise ValueError(
                "The scene already has LODs, and each would get a different UV layout. "
                "Unwrap and bake before mesh_generate_lods, or pass object_names."
            )
        objects = [o for o in objects if not _is_helper(o.name)]
    resolution = int(params.get("texture_resolution", 2048))
    gutter_px = int(params.get("gutter_px", 16))
    # pack_islands leaves the margin on both sides of an island. ADD lands within about a pixel
    # of the gutter; FRACTION is exact, but many times slower. The 5% covers the final rescale.
    island_margin = gutter_px / max(1, resolution) / 2 * 1.05
    unwrapped = []
    warnings: list[str] = []
    for obj in objects:
        _make_single_user(obj)
        layers = obj.data.uv_layers
        # Tiling textures read their own layer, so the new layout does not disturb them.
        textured = any(_material_images(m) and not _reads_tile_uv(m) for m in obj.data.materials)
        if layers and SOURCE_UV not in layers and textured:
            _keep_source_uv(obj)
            warnings.append(
                f"'{obj.name}' already has textures. They keep their old layout, in {SOURCE_UV}, "
                "until bake_pbr_maps transfers them to the new one."
            )
        if not layers:
            layers.new(name="UVMap")
        elif "UVMap" not in layers:
            layers.active.name = "UVMap"
        layers.active = layers["UVMap"]
        layers["UVMap"].active_render = True
        # The unwrap follows the proportion of the active image: one of 4096 x 256 would crush every island.
        materials = list(obj.data.materials)
        for slot in range(len(materials)):
            obj.data.materials[slot] = None
        _ensure_single_selection(obj)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.0)
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(margin_method="ADD", margin=island_margin)
        bpy.ops.object.mode_set(mode="OBJECT")
        for slot, mat in enumerate(materials):
            obj.data.materials[slot] = mat
        unwrapped.append(obj.name)
    _save_blend(params.get("blend_out"))
    return {
        "unwrapped_objects": unwrapped,
        "island_margin": round(island_margin, 6),
        "warnings": warnings,
    }


def _principled(mat: Any) -> Any | None:
    if mat is None or mat.node_tree is None:
        return None
    return next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)


def _unbaked_inputs(mat: Any) -> list[str]:
    """Principled inputs in use that have no map among BC, N and ORM."""
    bsdf = _principled(mat)
    neutral = {"Alpha": 1.0, "Transmission Weight": 0.0, "Emission Strength": 0.0, "Coat Weight": 0.0}
    return [
        name
        for name, value in neutral.items()
        if bsdf.inputs[name].is_linked or abs(bsdf.inputs[name].default_value - value) > 1e-4
    ]


def _object_materials(obj: Any) -> list[Any]:
    """Every material of the object, filling empty slots so no face is left without one."""
    slots = obj.data.materials
    if not slots:
        slots.append(bpy.data.materials.new(name=f"M_{obj.name}"))
    for idx, mat in enumerate(slots):
        if mat is None:
            slots[idx] = bpy.data.materials.new(name=f"M_{obj.name}_{idx}")
    unique: dict[str, Any] = {m.name: m for m in slots}
    return list(unique.values())


class _EmitInput:
    """While active, each material emits one Principled input, so Cycles bakes its raw value.

    The DIFFUSE pass is not base color: a metal has no diffuse part and bakes black.
    """

    def __init__(self, materials: list[Any], socket: str) -> None:
        self.materials = materials
        self.socket = socket
        self.undo: list[tuple[Any, Any, Any, Any]] = []

    def __enter__(self) -> None:
        for mat in self.materials:
            bsdf = _principled(mat)
            nt = mat.node_tree
            output = nt.get_output_node("CYCLES") if bsdf else None
            if output is None:
                continue
            surface = output.inputs["Surface"]
            previous = surface.links[0].from_socket if surface.is_linked else None
            emit = nt.nodes.new("ShaderNodeEmission")
            source = bsdf.inputs[self.socket]
            if source.is_linked:
                nt.links.new(source.links[0].from_socket, emit.inputs["Color"])
            else:
                value = source.default_value
                color = [value] * 3 if isinstance(value, float) else list(value)[:3]
                emit.inputs["Color"].default_value = (*color, 1.0)
            nt.links.new(emit.outputs["Emission"], surface)
            self.undo.append((nt, emit, previous, surface))

    def __exit__(self, *_exc: object) -> None:
        for nt, emit, previous, surface in self.undo:
            nt.nodes.remove(emit)
            if previous is not None:
                nt.links.new(previous, surface)


def _occlusion_group() -> Any:
    """Node group that the glTF exporter reads for ambient occlusion."""
    group = bpy.data.node_groups.get("glTF Material Output")
    if group is None:
        group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        group.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return group


def _build_baked_material(obj: Any, name: str, maps: dict[str, str]) -> Any:
    """One material that reads the baked BC, N and ORM maps, for the whole object."""
    old = _object_materials(obj)
    mat = bpy.data.materials.new(name=f"{name}_baking")
    nt = mat.node_tree
    bsdf = _principled(mat)
    mat.use_backface_culling = True

    def texture(key: str, color_space: str, y: int) -> Any:
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(maps[key], check_existing=False)
        _set_color_space(node.image, color_space)
        node.image.pack()  # the .blend keeps working when it is moved
        node.location = (-700, y)
        return node

    base = texture("base_color", "sRGB", 300)
    nt.links.new(base.outputs["Color"], bsdf.inputs["Base Color"])
    orm = texture("orm", "Non-Color", 0)
    split = nt.nodes.new("ShaderNodeSeparateColor")
    split.location = (-350, 0)
    nt.links.new(orm.outputs["Color"], split.inputs["Color"])
    nt.links.new(split.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(split.outputs["Blue"], bsdf.inputs["Metallic"])
    occlusion = nt.nodes.new("ShaderNodeGroup")
    occlusion.node_tree = _occlusion_group()
    nt.links.new(split.outputs["Red"], occlusion.inputs["Occlusion"])
    normal = texture("normal", "Non-Color", -300)
    normal_map = nt.nodes.new("ShaderNodeNormalMap")
    normal_map.location = (-350, -300)
    nt.links.new(normal.outputs["Color"], normal_map.inputs["Color"])
    nt.links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])

    for poly in obj.data.polygons:
        poly.material_index = 0
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for previous in old:
        if previous.users == 0:
            bpy.data.materials.remove(previous)
    # A material of the same name that other objects still use must stay as it is.
    mat.name = name if name not in bpy.data.materials else f"{name}_Baked"
    return mat


def op_bake_pbr_maps(params: dict[str, Any]) -> dict[str, Any]:
    """Bake BC, N, AO, R and M in Cycles, pack ORM and connect the maps to the object."""
    _load_or_reset_blend(params.get("blend_in"))
    low_obj = _get_object(params["low_object"])
    high_obj = _get_object(params["high_object"]) if params.get("high_object") else None
    if not low_obj.data.uv_layers:
        raise ValueError(f"'{low_obj.name}' has no UV map: run uv_unwrap_and_pack first.")
    out_dir = Path(params["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = int(params.get("resolution", 1024))
    samples = int(params.get("samples", 16))
    base_name = LOD_SUFFIX_RE.sub("", low_obj.name)
    warnings: list[str] = []

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    bake = scene.render.bake
    bake.use_selected_to_active = high_obj is not None
    # Half a percent of the size: more than that reaches the neighboring part.
    extrusion = float(params.get("cage_extrusion") or low_obj.dimensions.length * 0.005)
    bake.cage_extrusion = extrusion
    bake.margin = int(params.get("edge_padding_px", max(4, res // 128)))
    if hasattr(bake, "margin_type"):
        bake.margin_type = str(params.get("margin_type", "ADJACENT_FACES"))

    # A part that moves must not carry the shadow of the closed position.
    isolate = bool(params.get("isolate", False))
    # Copies that sit on top of the object would darken its ambient occlusion.
    hidden = {}
    for obj in _get_mesh_objects():
        if obj in (low_obj, high_obj):
            continue
        if isolate or _lod_level(obj.name) or _is_helper(obj.name):
            hidden[obj.name] = obj.hide_render
            obj.hide_render = True

    targets = _object_materials(low_obj)
    sources = _object_materials(high_obj) if high_obj else targets
    for mat in sources:
        if _principled(mat) is None:
            warnings.append(f"Material '{mat.name}' has no Principled BSDF: color and metallic bake black.")
            continue
        lost = _unbaked_inputs(mat)
        if lost and params.get("link_textures", True):
            warnings.append(f"Material '{mat.name}' uses {', '.join(lost)}, which this bake does not transfer.")

    outputs: dict[str, str] = {}
    # (key, Cycles pass, Principled input to emit, color space, file suffix, samples)
    bake_specs = [
        ("base_color", "EMIT", "Base Color", "sRGB", "_BC.png", min(samples, 4)),
        ("metallic", "EMIT", "Metallic", "Non-Color", "_M.png", min(samples, 4)),
        ("normal", "NORMAL", None, "Non-Color", "_N.png", samples),
        ("ao", "AO", None, "Non-Color", "_AO.png", max(samples, 32)),
        ("roughness", "ROUGHNESS", None, "Non-Color", "_R.png", min(samples, 4)),
    ]
    for key, bake_type, socket, colorspace, suffix, pass_samples in bake_specs:
        scene.cycles.samples = pass_samples
        img = bpy.data.images.new(name=f"{base_name}{suffix}", width=res, height=res)
        _set_color_space(img, colorspace)
        nodes = []
        for mat in targets:
            nt = mat.node_tree
            tex_node = nt.nodes.new("ShaderNodeTexImage")
            tex_node.image = img
            for node in nt.nodes:
                node.select = False
            tex_node.select = True
            nt.nodes.active = tex_node
            nodes.append((nt, tex_node))
        bpy.ops.object.select_all(action="DESELECT")
        if high_obj:
            high_obj.select_set(True)
        low_obj.select_set(True)
        bpy.context.view_layer.objects.active = low_obj
        if socket:
            with _EmitInput(sources, socket):
                result = bpy.ops.object.bake(type=bake_type)
        else:
            result = bpy.ops.object.bake(type=bake_type)
        if result != {"FINISHED"}:
            raise RuntimeError(f"Cycles bake '{key}' did not finish: {result}")
        target = out_dir / f"T_{base_name}{suffix}"
        img.filepath_raw = str(target)
        img.file_format = "PNG"
        img.save()
        outputs[key] = str(target)
        for nt, tex_node in nodes:
            nt.nodes.remove(tex_node)
        bpy.data.images.remove(img)

    ao = _load_channel(Path(outputs["ao"]), res)
    if float(np.mean(ao[ao > 0.02] if (ao > 0.02).any() else ao)) < 0.25 or float(np.mean(ao < 0.02)) > 0.7:
        warnings.append(
            "Ambient occlusion is almost black: something covers the object. "
            "For a part that opens, bake again with isolate: true."
        )
    if params.get("delight_albedo", False):
        strength = max(0.0, min(1.0, float(params.get("delight_strength", 0.5))))
        _delight_base_color_image(Path(outputs["base_color"]), ao, res, strength)
    outputs["orm"] = str(
        _pack_orm_images(
            ao_path=Path(outputs["ao"]),
            rough_path=Path(outputs["roughness"]),
            metal_path=Path(outputs["metallic"]),
            output_path=out_dir / f"T_{base_name}_ORM.png",
            resolution=res,
        )
    )
    for name, state in hidden.items():
        bpy.data.objects[name].hide_render = state

    material = None
    if params.get("link_textures", True):
        name = str(params.get("material_name", f"M_{base_name.removeprefix('SM_')}"))
        material = _build_baked_material(low_obj, name, outputs).name
        if high_obj:
            _set_sources(low_obj, [*_get_sources(low_obj), *_get_sources(high_obj)])
        for layer in (SOURCE_UV, TILE_UV):
            old_uv = low_obj.data.uv_layers.get(layer)
            if old_uv is not None:
                low_obj.data.uv_layers.remove(old_uv)
        if any(_lod_level(n) for n in hidden):
            warnings.append("LODs were created before this bake: run mesh_generate_lods again.")
    _save_blend(params.get("blend_out"))
    return {
        "baked_maps": outputs,
        "resolution": res,
        "cage_extrusion": round(extrusion, 5),
        "material_name": material,
        "delighted": bool(params.get("delight_albedo", False)),
        "warnings": warnings,
    }


def _delight_base_color_image(bc_path: Path, ao_flat: Any, resolution: int, strength: float) -> None:
    """Attenuate baked cavity shadows and extreme specular highlights in a neural Base Color map."""
    if strength <= 0.0:
        return
    img = bpy.data.images.load(str(bc_path), check_existing=False)
    try:
        _set_color_space(img, "Non-Color")
        n_px = resolution * resolution
        buf = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        rgba = buf[: n_px * 4].reshape(n_px, 4).copy()
    finally:
        bpy.data.images.remove(img)

    rgb = rgba[:, :3]
    luma = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
    valid = luma > 0.015
    if not np.any(valid):
        return

    # 1) Lift ambient/cavity shadows that are already represented by the separate AO channel.
    ao_clamped = np.clip(ao_flat[:n_px], 0.35, 1.0)
    lift = 1.0 / (ao_clamped ** (0.45 * strength))
    lifted_rgb = np.clip(rgb * lift[:, None], 0.0, 1.0)

    # 2) Pull in what is far brighter or darker than the rest. Only the part beyond the knee
    # shrinks: moving the whole tone would make it darker than its neighbor and leave a band.
    luma2 = 0.2126 * lifted_rgb[:, 0] + 0.7152 * lifted_rgb[:, 1] + 0.0722 * lifted_rgb[:, 2]
    low, high = np.percentile(luma2[valid], [5, 95])
    keep = 1.0 - 0.6 * strength
    target = np.where(luma2 > high, high + (luma2 - high) * keep, np.where(luma2 < low, low + (luma2 - low) * keep, luma2))
    # Limited, and fading out near black: a navy blue multiplied up to the tone of the rest is pure blue.
    gain = np.clip(target / np.maximum(luma2, 1e-4), 0.6, 1.5)
    gain = 1.0 + (gain - 1.0) * np.clip((luma2 - 0.02) / 0.1, 0.0, 1.0)
    lifted_rgb = np.clip(lifted_rgb * gain[:, None], 0.0, 1.0)

    rgba[:, :3] = lifted_rgb
    out_img = bpy.data.images.new(
        name=bc_path.stem, width=resolution, height=resolution, alpha=False, float_buffer=False
    )
    _set_color_space(out_img, "Non-Color")
    out_img.pixels.foreach_set(rgba.reshape(-1))
    out_img.filepath_raw = str(bc_path)
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)


def _view_basis(view: str) -> tuple[Vector, Vector, Vector]:
    """Return `(right, up, view_dir_toward_camera)` in Blender world space (Z-up, -Y front)."""
    v = view.strip().lower()
    if v == "front":
        return Vector((1.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0)), Vector((0.0, -1.0, 0.0))
    if v == "back":
        return Vector((-1.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0)), Vector((0.0, 1.0, 0.0))
    if v == "right":
        return Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0)), Vector((1.0, 0.0, 0.0))
    if v == "left":
        return Vector((0.0, -1.0, 0.0)), Vector((0.0, 0.0, 1.0)), Vector((-1.0, 0.0, 0.0))
    if v == "top":
        return Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0))
    if v == "iso":
        view_dir = Vector((1.0, -1.0, 0.75)).normalized()
        right = Vector((0.0, 0.0, 1.0)).cross(view_dir)
        right = Vector((1.0, 1.0, 0.0)).normalized() if right.length < 1e-5 else right.normalized()
        up = view_dir.cross(right).normalized()
        return right, up, view_dir
    raise ValueError(f"Unsupported view '{view}'. Choose front, back, left, right, top, or iso.")


def _spread(rgb: Any, filled: Any, allowed: Any, passes: int) -> None:
    """Grow the colors into the allowed texels around them, in place."""
    for _ in range(passes):
        total, count = np.zeros_like(rgb), np.zeros(filled.shape, dtype=np.float32)
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            near = np.roll(filled, step, axis)
            near[(0 if step > 0 else -1,) if axis == 0 else (slice(None), 0 if step > 0 else -1)] = False
            total += np.roll(rgb, step, axis) * near[..., None]
            count += near
        new = allowed & ~filled & (count > 0)
        if not new.any():
            return
        rgb[new] = total[new] / count[new, None]
        filled |= new


def _bake_current_color(obj: Any, resolution: int) -> Any:
    """What the object looks like now, in its UVMap, as the sRGB values of a PNG.

    Copying the old image would not do: it may belong to another layout, or to one of many materials.
    """
    layers = obj.data.uv_layers
    layers.active = layers["UVMap"]
    materials = _object_materials(obj)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.render.bake.use_selected_to_active = False
    scene.render.bake.margin = max(4, resolution // 128)
    image = bpy.data.images.new(name="MeshMind_Current", width=resolution, height=resolution)
    _set_color_space(image, "sRGB")
    nodes = []
    for mat in materials:
        node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        for other in mat.node_tree.nodes:
            other.select = False
        node.select = True
        mat.node_tree.nodes.active = node
        nodes.append((mat.node_tree, node))
    # Blender does not bake what is hidden.
    hidden = obj.hide_render, obj.hide_viewport, obj.hide_get()
    obj.hide_render = obj.hide_viewport = False
    obj.hide_set(False)
    _ensure_single_selection(obj)
    with _EmitInput(materials, "Base Color"):
        bpy.ops.object.bake(type="EMIT")
    obj.hide_render, obj.hide_viewport = hidden[:2]
    obj.hide_set(hidden[2])
    for tree, node in nodes:
        tree.nodes.remove(node)
    buffer = np.empty(resolution * resolution * 4, dtype=np.float32)
    image.pixels.foreach_get(buffer)
    bpy.data.images.remove(image)
    return buffer.reshape(resolution, resolution, 4)[..., :3].copy()


def _world_triangles(obj: Any) -> tuple[Any, Any, Any]:
    """(loops, corners, corner normals) of every triangle, in world space."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    loops, indices = np.empty(count * 3, dtype=np.int32), np.empty(count * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", loops)
    mesh.loop_triangles.foreach_get("vertices", indices)
    verts = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", verts)
    matrix = np.array(obj.matrix_world, dtype=np.float32)
    verts = verts.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    # Of the corners, not of the vertices: on a box, the ones of the vertices point outwards in diagonal.
    normals = np.empty(len(mesh.loops) * 3, dtype=np.float32)
    mesh.corner_normals.foreach_get("vector", normals)
    normals = normals.reshape(-1, 3) @ np.linalg.inv(matrix[:3, :3])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    loops = loops.reshape(-1, 3)
    return loops, verts[indices.reshape(-1, 3)], normals[loops]


def _sample(rgba: Any, x: Any, y: Any) -> Any:
    """Colors between pixels. Weighted by the alpha, so that the hidden color of the cutout stays out."""
    height, width = rgba.shape[:2]
    x, y = np.clip(x - 0.5, 0, width - 1), np.clip(y - 0.5, 0, height - 1)
    left, low = np.floor(x).astype(int), np.floor(y).astype(int)
    right, high = np.minimum(left + 1, width - 1), np.minimum(low + 1, height - 1)
    fx, fy = (x - left)[:, None], (y - low)[:, None]
    solid = np.concatenate([rgba[..., :3] * rgba[..., 3:], rgba[..., 3:]], axis=2)
    mixed = (solid[low, left] * (1 - fx) + solid[low, right] * fx) * (1 - fy) + (
        solid[high, left] * (1 - fx) + solid[high, right] * fx
    ) * fy
    mixed[:, :3] /= np.maximum(mixed[:, 3:], 1e-4)
    return mixed


def op_neural_pixel_match(params: dict[str, Any]) -> dict[str, Any]:
    """Project a reference picture onto the texels that its camera sees, over the current color."""
    _load_or_reset_blend(params.get("blend_in"))
    obj = _get_object(params["object_name"])
    if "UVMap" not in obj.data.uv_layers:
        raise ValueError(f"'{obj.name}' has no UV map: run uv_unwrap_and_pack first.")
    frame = [_get_object(n) for n in params.get("frame_objects") or [obj.name]]
    ref_path = Path(params["reference_image"]).resolve()
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference image not found: {ref_path}")
    out_path = Path(params["output_path"]).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = max(64, int(params.get("resolution", 1024)))
    strength = max(0.0, min(1.0, float(params.get("blend_strength", 0.85))))
    cutoff = max(0.0, min(0.95, float(params.get("normal_cutoff", 0.2))))
    view_name = str(params.get("view", "front"))
    basis = _view_basis(view_name)
    _make_single_user(obj)
    right, up, toward = (np.array(v, dtype=np.float32) for v in basis)
    warnings: list[str] = []
    if any(o.modifiers for o in frame):
        warnings.append("Modifiers are not seen by the projection: apply them first.")
    if any(o.name.startswith(f"{LOD_SUFFIX_RE.sub('', obj.name)}_LOD") and o != obj for o in _get_mesh_objects()):
        warnings.append("The LODs keep the old texture: run this before mesh_generate_lods.")

    # Blender stores the rows from the bottom up, the same way the UV counts.
    picture = bpy.data.images.load(str(ref_path), check_existing=False)
    try:
        _set_color_space(picture, "Non-Color")
        width, height = int(picture.size[0]), int(picture.size[1])
        if not width or not height:
            raise ValueError(f"Not a picture that Blender can read: {ref_path}")
        rgba = np.empty(width * height * 4, dtype=np.float32)
        picture.pixels.foreach_get(rgba)
        rgba = rgba.reshape(height, width, 4)
    finally:
        bpy.data.images.remove(picture)

    corners = np.concatenate([_world_triangles(o)[1].reshape(-1, 3) for o in frame])
    if not len(corners):
        raise ValueError(f"'{obj.name}' has no triangles to project onto.")
    across, along = corners @ right, corners @ up
    span_x, span_y = max(float(np.ptp(across)), 1e-5), max(float(np.ptp(along)), 1e-5)
    mask, how = subject_mask(rgba)
    if mask is not None:
        left, low, end_x, end_y = bounds(mask)
        rgba[..., 3] = np.where(mask, np.maximum(rgba[..., 3], 0.0), 0.0)
        ratio = ((end_x - left) / (end_y - low)) / (span_x / span_y)
        if not 0.87 < ratio < 1.15:
            warnings.append(
                f"The proportion of the subject in the picture is {ratio:.2f} times the one of the object seen from "
                f"'{view_name}', and the picture was stretched to fit. Check the view, or pass frame_objects."
            )
    else:
        margin = max(0.0, min(0.3, float(params.get("margin_ratio", 0.05))))
        scale = min(width / span_x, height / span_y) * (1 - 2 * margin)
        left, low = (width - span_x * scale) / 2, (height - span_y * scale) / 2
        end_x, end_y = width - left, height - low
        warnings.append(
            "The subject could not be told from the background, so the whole picture was used and the "
            "background may show on the object. Pass a picture with a transparent background."
        )

    # Another object that uses the same material must not receive this texture.
    for slot, mat in enumerate(obj.data.materials):
        if mat is not None and mat.users > 1 and any(mat.name in o.data.materials for o in _get_mesh_objects() if o != obj):
            obj.data.materials[slot] = mat.copy()
    canvas = _bake_current_color(obj, res)

    trees = []
    for item in frame if obj in frame else [*frame, obj]:
        bm = bmesh.new()
        bm.from_mesh(item.data)
        bm.transform(item.matrix_world)
        trees.append(BVHTree.FromBMesh(bm))
        bm.free()
    ray = Vector(basis[2])
    lift = max(1e-4, float(np.linalg.norm(np.ptp(corners, axis=0))) * 0.002)

    uv = np.empty(len(obj.data.loops) * 2, dtype=np.float32)
    obj.data.uv_layers["UVMap"].uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2) * res
    islands = np.zeros((res, res), dtype=bool)
    found: list[tuple[Any, Any, Any, Any]] = []
    for loops, points, normals in zip(*_world_triangles(obj)):
        a, b, c = uv[loops]
        area = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(float(area)) < 1e-7:
            continue
        x0, y0 = np.maximum(np.floor(uv[loops].min(axis=0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(uv[loops].max(axis=0)).astype(int), res)
        if x1 <= x0 or y1 <= y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        w0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / area
        w1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / area
        weights = np.stack([w0, w1, 1 - w0 - w1], axis=2)
        inside = (weights >= -1e-4).all(axis=2)
        rows, cols = np.where(inside)
        islands[rows + y0, cols + x0] = True
        if not len(rows) or float((normals @ toward).max()) <= cutoff:
            continue
        weights = weights[inside]
        facing = weights @ normals
        facing = (facing / np.maximum(np.linalg.norm(facing, axis=1, keepdims=True), 1e-8)) @ toward
        seen = facing > cutoff
        found.append((rows[seen] + y0, cols[seen] + x0, (weights @ points)[seen], facing[seen]))

    if not islands.any():
        raise ValueError(f"The UVMap of '{obj.name}' is empty or outside 0-1: run uv_unwrap_and_pack first.")
    projected = np.zeros((res, res), dtype=bool)
    reachable = 0
    if found:
        rows, cols, places, facing = (np.concatenate(part) for part in zip(*found))
        x = left + (places @ right - across.min()) / span_x * (end_x - left)
        y = low + (places @ up - along.min()) / span_y * (end_y - low)
        colors = _sample(rgba, x, y)
        # Full strength soon after the cutoff: a slow ramp leaves a ghost of the old color on the front.
        ramp = np.clip((facing - cutoff) / 0.25, 0, 1)
        weight = strength * ramp * ramp * (3 - 2 * ramp) * colors[:, 3]
        weight[(x < 0) | (x > width) | (y < 0) | (y > height)] = 0
        for i in np.where(ramp > 0.05)[0]:
            origin = Vector(places[i]) + ray * lift
            if any(tree.ray_cast(origin, ray)[0] is not None for tree in trees):
                weight[i] = 0
            else:
                reachable += 1
        used = weight > 0.004
        rows, cols, weight = rows[used], cols[used], weight[used, None]
        canvas[rows, cols] = canvas[rows, cols] * (1 - weight) + colors[used, :3] * weight
        projected[rows, cols] = True
    matched = int(projected.sum())
    if not matched:
        warnings.append(f"Nothing was projected: no face of '{obj.name}' is visible from '{view_name}'.")
    elif strength and matched < reachable * 0.6:
        warnings.append(
            f"Only {matched / reachable:.0%} of the visible side received the picture: its outline does not match the object."
        )
    # Only between the islands. Inside them, the next texel is another part of the object.
    _spread(canvas, projected, ~islands, max(4, res // 128))

    pixels = np.ones((res, res, 4), dtype=np.float32)
    pixels[..., :3] = np.clip(canvas, 0, 1)
    image = bpy.data.images.new(name=out_path.stem, width=res, height=res, alpha=False, float_buffer=False)
    _set_color_space(image, "sRGB")
    image.pixels.foreach_set(pixels.reshape(-1))
    image.filepath_raw = str(out_path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)

    result = bpy.data.images.load(str(out_path), check_existing=False)
    _set_color_space(result, "sRGB")
    result.pack()
    for mat in _object_materials(obj):
        bsdf = _principled(mat)
        if bsdf is None:
            warnings.append(f"Material '{mat.name}' has no Principled BSDF and was left as it was.")
            continue
        tree = mat.node_tree
        layout, texture = tree.nodes.new("ShaderNodeUVMap"), tree.nodes.new("ShaderNodeTexImage")
        layout.uv_map = "UVMap"
        texture.image = result
        tree.links.new(layout.outputs["UV"], texture.inputs["Vector"])
        tree.links.new(texture.outputs["Color"], bsdf.inputs["Base Color"])

    digest = hashlib.sha256(ref_path.read_bytes()).hexdigest()
    source = {
        "kind": "texture",
        "file": str(params.get("reference_name") or ref_path.name),
        "license": str(params.get("license_id") or "unknown"),
        "sha256": digest,
    }
    if params.get("source_url"):
        source["url"] = str(params["source_url"])
    if source["license"] == "unknown":
        warnings.append("No license_id for the picture: the export will be recorded as not cleared for commercial use.")
    # Saying the license in a second run corrects the first.
    earlier = [s for s in _get_sources(obj) if s.get("sha256") != digest or s.get("license") != "unknown"]
    _set_sources(obj, [*earlier, source])
    _save_blend(params.get("blend_out"))
    return {
        "object_name": obj.name,
        "output_path": str(out_path),
        "view": view_name,
        "resolution": res,
        "subject": how,
        "matched_texels": matched,
        "coverage_ratio": round(matched / max(1, int(islands.sum())), 5),
        "warnings": warnings,
    }


def _build_preview_override_material(mode: str) -> Any | None:
    """Create a temporary material override for diagnostic preview modes."""
    if mode == "lit":
        return None
    mat = bpy.data.materials.new(name=f"MeshMind_Preview_{mode}")
    nt = mat.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    if mode == "clay":
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.72, 0.72, 0.72, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.65
        nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    elif mode == "normals":
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        vec_scale = nt.nodes.new("ShaderNodeVectorMath")
        vec_scale.operation = "SCALE"
        vec_scale.inputs["Scale"].default_value = 0.5
        vec_add = nt.nodes.new("ShaderNodeVectorMath")
        vec_add.operation = "ADD"
        vec_add.inputs[1].default_value = (0.5, 0.5, 0.5)
        emit = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(geom.outputs["Normal"], vec_scale.inputs[0])
        nt.links.new(vec_scale.outputs["Vector"], vec_add.inputs[0])
        nt.links.new(vec_add.outputs["Vector"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out_node.inputs["Surface"])
    elif mode == "culling_magenta":
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        front = nt.nodes.new("ShaderNodeBsdfPrincipled")
        front.inputs["Base Color"].default_value = (0.65, 0.68, 0.72, 1.0)
        front.inputs["Roughness"].default_value = 0.7
        back = nt.nodes.new("ShaderNodeEmission")
        back.inputs["Color"].default_value = (1.0, 0.0, 1.0, 1.0)
        back.inputs["Strength"].default_value = 1.5
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(geom.outputs["Backfacing"], mix.inputs["Fac"])
        nt.links.new(front.outputs["BSDF"], mix.inputs[1])
        nt.links.new(back.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out_node.inputs["Surface"])
    else:
        bpy.data.materials.remove(mat)
        raise ValueError(f"Unsupported preview mode: {mode}")
    return mat


def _scene_bounds(meshes: list[Any]) -> tuple[Vector, float]:
    if not meshes:
        return Vector((0.0, 0.0, 0.5)), 1.5
    mins = []
    maxs = []
    for obj in meshes:
        bmin, bmax = _world_bbox(obj)
        mins.append(bmin)
        maxs.append(bmax)
    gmin = Vector((min(v.x for v in mins), min(v.y for v in mins), min(v.z for v in mins)))
    gmax = Vector((max(v.x for v in maxs), max(v.y for v in maxs), max(v.z for v in maxs)))
    center = (gmin + gmax) * 0.5
    radius = max(0.25, (gmax - gmin).length * 0.5)
    return center, radius


def _contact_sheet(paths: list[str], output_path: Path, columns: int | None = None) -> str | None:
    """Put the views side by side, two per row, or three when there are many: one picture to show the user."""
    if len(paths) < 2:
        return None
    tiles = []
    for path in paths:
        img = bpy.data.images.load(path, check_existing=False)
        width, height = img.size
        pixels = np.empty(width * height * 4, dtype=np.float32)
        img.pixels.foreach_get(pixels)
        tiles.append(pixels.reshape(height, width, 4))
        bpy.data.images.remove(img)
    columns = min(columns or (2 if len(tiles) <= 4 else 3), len(tiles))
    while len(tiles) % columns:
        tiles.append(np.ones_like(tiles[0]))
    rows = [np.concatenate(tiles[i : i + columns], axis=1) for i in range(0, len(tiles), columns)]
    sheet = np.concatenate(rows[::-1], axis=0)  # Blender stores the bottom row first
    out = bpy.data.images.new("MeshMind_Sheet", width=sheet.shape[1], height=sheet.shape[0])
    out.pixels.foreach_set(sheet.ravel())
    out.filepath_raw = str(output_path)
    out.file_format = "PNG"
    out.save()
    bpy.data.images.remove(out)
    return str(output_path)


def op_render_preview_views(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    return _render_views(params)


def _render_views(params: dict[str, Any]) -> dict[str, Any]:
    """Render the open scene, as it is posed now."""
    out_dir = Path(params["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    angles = [int(a) for a in params.get("angles_deg", [45, 135, 225, 315])]
    mode = str(params.get("mode", "lit")).lower()
    label = str(params.get("name") or f"preview_{mode}")
    res_x, res_y = params.get("resolution", [512, 512])
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(params.get("samples", 16))
    scene.render.resolution_x = int(res_x)
    scene.render.resolution_y = int(res_y)
    scene.render.image_settings.file_format = "PNG"
    if params.get("transparent"):
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"
    if hasattr(scene.view_settings, "view_transform"):
        scene.view_settings.view_transform = "Standard" if mode in {"normals", "culling_magenta"} else "AgX"

    # Only LOD0 is on screen at a time in the game: hide what would be drawn on top of it.
    lod = int(params.get("lod", 0))
    chosen = {o.name for o in _get_asset_meshes(params.get("object_names"))}
    meshes = []
    for obj in _get_mesh_objects():
        covered = HIDDEN_PROP in obj and obj.name not in (params.get("object_names") or [])
        obj.hide_render = covered or obj.name not in chosen or _lod_level(obj.name) != lod or _is_helper(obj.name)
        if not obj.hide_render:
            meshes.append(obj)
    if not meshes:
        raise ValueError(f"The scene has no mesh to render at LOD{lod}.")
    target, radius = params.get("frame") or _scene_bounds(meshes)
    if params.get("evaluated"):
        # Follow the pose, at a distance that does not change from one frame to the next.
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        target, _ = _scene_bounds([o.evaluated_get(graph) for o in meshes])
        radius *= float(params.get("wide", 1.1))
    # The lens covers the longer side: on a wide picture, step back until the object fits in the height.
    shape = max(int(res_x), int(res_y)) / max(1, min(int(res_x), int(res_y)))
    distance = float(params.get("distance", radius * 2.7 * shape))

    # Neutral studio: three area lights that follow the camera, so every angle is lit the same.
    studio = []
    if not any(obj.type == "LIGHT" for obj in bpy.data.objects):
        for name, turn, height, power, size in (
            ("Key", -60.0, 1.5, 380.0, 1.2),
            ("Fill", 50.0, 0.6, 90.0, 2.4),
            ("Rim", 165.0, 0.9, 110.0, 1.6),
        ):
            light = bpy.data.lights.new(name=f"MeshMind_{name}Light", type="AREA")
            light.energy = power * radius * radius
            light.size = radius * size
            light_obj = bpy.data.objects.new(light.name, light)
            bpy.context.collection.objects.link(light_obj)
            studio.append((light_obj, math.radians(turn), height))

    if scene.world is None:
        scene.world = bpy.data.worlds.new("MeshMind_World")
    if studio and scene.world.node_tree:
        bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg:
            # Light enough for metal to have something to reflect.
            bg.inputs["Color"].default_value = (0.32, 0.34, 0.37, 1.0)
            bg.inputs["Strength"].default_value = 0.7

    override_mat = _build_preview_override_material(mode)
    if override_mat is not None:
        bpy.context.view_layer.material_override = override_mat

    cam_data = bpy.data.cameras.new(name="MeshMind_PreviewCam")
    cam_data.clip_start = distance * 0.01
    cam_data.clip_end = distance * 10.0
    cam_obj = bpy.data.objects.new(name="MeshMind_PreviewCam", object_data=cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    rendered = []
    try:
        for angle in angles:
            rad = math.radians(angle)
            cam_obj.location = target + Vector(
                (math.cos(rad) * distance, math.sin(rad) * distance, distance * float(params.get("elevation", 0.55)))
            )
            direction = target - cam_obj.location
            cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
            for light_obj, turn, height in studio:
                around = Vector((math.cos(rad + turn), math.sin(rad + turn), height)) * radius * 2.6
                light_obj.location = target + around
                light_obj.rotation_euler = (-around).to_track_quat("-Z", "Y").to_euler()
            out_path = out_dir / f"{label}_{angle:03d}.png"
            scene.render.filepath = str(out_path)
            bpy.ops.render.render(write_still=True)
            rendered.append(str(out_path))
    finally:
        if override_mat is not None:
            bpy.context.view_layer.material_override = None
            bpy.data.materials.remove(override_mat)
        bpy.data.objects.remove(cam_obj)
        bpy.data.cameras.remove(cam_data)
        for light_obj, _, _ in studio:
            bpy.data.lights.remove(light_obj.data)
    sheet = _contact_sheet(rendered, out_dir / f"{label}_sheet.png") if params.get("sheet", True) else None
    return {"images": rendered, "contact_sheet": sheet, "angles_deg": angles, "mode": mode}


def _play_part_clips(objects: list[Any]) -> None:
    """The exporters write the clip of a rigid part only when a track plays it. The file is not saved after this."""
    for obj in objects:
        for action in bpy.data.actions:
            slot = next((s for s in action.slots if s.target_id_type == "OBJECT" and s.name_display == obj.name), None)
            if slot is None or obj.type == "ARMATURE" or (obj.animation_data and obj.animation_data.action is action):
                continue
            track = (obj.animation_data or obj.animation_data_create()).nla_tracks.new()
            track.name = action.name
            strip = track.strips.new(action.name, int(action.frame_range[0]), action)
            strip.action_slot, strip.extrapolation = slot, "NOTHING"


@contextlib.contextmanager
def _faces_free_in_clips() -> Any:
    """The FBX exporter writes every blend shape in every clip, even at zero: in the game, a walk would then hold the mouth shut.

    Leaves out the shapes that do not move in the clip."""
    from io_scene_fbx import export_fbx_bin as exporter  # type: ignore[import-not-found]

    original = exporter.AnimationCurveNodeWrapper

    class OnlyWhatMoves(original):  # type: ignore[misc, valid-type]
        def __init__(self, elem_key: Any, kind: str, *args: Any, **more: Any) -> None:
            super().__init__(elem_key, kind, *args, **more)
            self.still = False
            self.shape = kind == "SHAPE_KEY"

        def set_keyframes(self, times: Any, values: Any) -> None:
            self.still = self.shape and not np.any(values)
            super().set_keyframes(times, values)

        def __bool__(self) -> bool:
            return not self.still and super().__bool__()

    exporter.AnimationCurveNodeWrapper = OnlyWhatMoves
    try:
        yield
    finally:
        exporter.AnimationCurveNodeWrapper = original


def op_asset_export(params: dict[str, Any]) -> dict[str, Any]:
    _load_or_reset_blend(params.get("blend_in"))
    out_path = Path(params["output_path"])
    fmt = str(params.get("format", out_path.suffix.lstrip(".") or "glb")).lower()
    if fmt not in {"glb", "fbx"}:
        raise ValueError(f"Unsupported export format: {fmt}")
    lods = str(params.get("lods", "auto")).lower()
    alone = re.fullmatch(r"lod(\d+)", lods)
    if lods not in {"auto", "all"} and alone is None:
        raise ValueError(f"Unsupported lods: {lods} (use auto, all, or one level: lod0, lod1, ...)")
    warnings: list[str] = []

    # Collision meshes belong in the file; a high-poly bake source does not.
    meshes = [
        o
        for o in _get_asset_meshes(params.get("object_names"))
        if _is_collision(o.name) or not _is_helper(o.name)
    ]
    if not meshes:
        raise ValueError("The scene has no mesh to export.")
    extra = [o for o in meshes if _lod_level(o.name)]
    if alone is not None and int(alone.group(1)):
        level = int(alone.group(1))
        meshes = [o for o in extra if _lod_level(o.name) == level]
        if not meshes:
            raise ValueError(f"The scene has no LOD{level}.")
    elif extra and (alone is not None or (lods == "auto" and fmt == "glb")):
        # Core glTF has no LOD switch: viewers and engines would draw every level at once.
        meshes = [o for o in meshes if o not in extra]
        warnings.append(
            f"Exported LOD0 only; left out {', '.join(sorted(o.name for o in extra))}. "
            "Use FBX, or lods='all', to export every level."
        )
    wanted = {o.name for o in meshes}
    for obj in meshes:
        parent = obj.parent
        while parent is not None:
            wanted.add(parent.name)
            parent = parent.parent
        armature = obj.find_armature()
        if armature is not None:
            wanted.add(armature.name)
    bpy.ops.object.select_all(action="DESELECT")
    for name in wanted:
        obj = bpy.data.objects[name]
        obj.hide_set(False)
        obj.hide_select = False
        obj.select_set(True)

    apply_modifiers = bool(params.get("apply_modifiers", True))
    if apply_modifiers and any(o.data.shape_keys for o in meshes):
        apply_modifiers = False
        warnings.append("Modifiers were not applied, because that would drop the shape keys.")

    for name in wanted:
        # Whatever a clip does not move stays at rest, and not where another clip left it.
        for bone in bpy.data.objects[name].pose.bones if bpy.data.objects[name].type == "ARMATURE" else ():
            bone.matrix_basis = Matrix.Identity(4)
    _play_part_clips([bpy.data.objects[n] for n in wanted])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "glb":
        bpy.ops.export_scene.gltf(
            filepath=str(out_path),
            export_format="GLB",
            export_yup=bool(params.get("y_up", True)),
            export_apply=apply_modifiers,
            use_selection=True,
            # The clips are written from frame 1: a loop would stop for that frame at each turn.
            export_anim_slide_to_zero=True,
            export_animations=bool(params.get("clips", True)),
        )
    else:
        with _faces_free_in_clips():
            bpy.ops.export_scene.fbx(
                filepath=str(out_path),
                use_selection=True,
                object_types={"EMPTY", "ARMATURE", "MESH", "OTHER"},
                use_mesh_modifiers=apply_modifiers,
                apply_scale_options="FBX_SCALE_ALL",
                axis_forward="-Z",
                axis_up="Y",
                add_leaf_bones=False,
                bake_anim=bool(params.get("clips", True)),
                # Without a skeleton, a clip belongs to its parts, and not to each object of the file.
                bake_anim_use_all_actions=any(bpy.data.objects[n].type == "ARMATURE" for n in wanted),
                path_mode="COPY" if params.get("textures", True) else "STRIP",
                embed_textures=bool(params.get("textures", True)),
            )
        if any(_material_images(m) for o in meshes for m in o.data.materials):
            warnings.append(
                "FBX carries base color and normal only: deliver the _ORM texture file with it."
            )
    written = [bpy.data.objects[n] for n in wanted]
    rigs = [o for o in written if o.type == "ARMATURE"]
    clips = [] if not params.get("clips", True) else [a for a in bpy.data.actions if rigs or any(s.name_display == o.name for s in a.slots for o in written)]
    sources = {json.dumps(x, sort_keys=True) for item in [*meshes, *rigs, *clips] for x in _get_sources(item)}
    return {
        "exported_path": str(out_path),
        "format": fmt,
        "size_bytes": out_path.stat().st_size,
        "exported_meshes": sorted(o.name for o in meshes),
        "sources": [json.loads(x) for x in sorted(sources)],
        "blender_version": bpy.app.version_string,
        "warnings": warnings,
    }


def op_blender_exec_python(params: dict[str, Any]) -> dict[str, Any]:
    """Opt-in fallback execution inside Blender worker (blocked unless explicitly enabled)."""
    _load_or_reset_blend(params.get("blend_in"))
    code = str(params["code"])
    namespace: dict[str, Any] = {"bpy": bpy, "bmesh": bmesh, "result": None}
    exec(code, namespace, namespace)  # noqa: S102 - explicitly gated opt-in fallback
    _save_blend(params.get("blend_out"))
    return {"result": json.loads(json.dumps(namespace.get("result"), default=str))}


OPERATIONS = {
    "scene_reset": op_scene_reset,
    "scene_inspect": op_scene_inspect,
    "scene_import_mesh": op_scene_import_mesh,
    "mesh_create_primitive": op_mesh_create_primitive,
    "mesh_apply_modifier": op_mesh_apply_modifier,
    "material_assign_pbr": op_material_assign_pbr,
    "material_from_textures": op_material_from_textures,
    "mesh_join": op_mesh_join,
    "asset_normalize_transforms": op_asset_normalize_transforms,
    "mesh_repair": op_mesh_repair,
    "mesh_retopo": op_mesh_retopo,
    "mesh_generate_lods": op_mesh_generate_lods,
    "uv_unwrap_and_pack": op_uv_unwrap_and_pack,
    "bake_pbr_maps": op_bake_pbr_maps,
    "neural_pixel_match": op_neural_pixel_match,
    "render_preview_views": op_render_preview_views,
    "asset_export": op_asset_export,
    "blender_exec_python": op_blender_exec_python,
}
