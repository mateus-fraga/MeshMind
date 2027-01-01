"""MeshMind MCP Server (JSON-RPC 2.0 over stdio, zero required external dependencies)."""

from __future__ import annotations

import json
import re
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from meshmind import __version__, gpu
from meshmind.artcraft import RECIPES, create_texture
from meshmind.blender_bridge import BlenderBridge
from meshmind.character_tools import TOOLS as CHARACTER_TOOLS
from meshmind.geometry_qa import compute_hausdorff_distance, detect_floaters
from meshmind.gltf_check import inspect_glb
from meshmind.handoff import ENGINES as HANDOFF_ENGINES
from meshmind.handoff import write_handoff
from meshmind.neural import (
    ALLOWED_BG_REMOVERS,
    VIEWS,
    NeuralRegistry,
    NeuralRequest,
    check_image_similarity,
    compute_chamfer_distance,
    create_default_registry,
    slice_prop_sheet,
    split_views,
)
from meshmind.neural import character as character_models
from meshmind.neural.pictures import is_turned, open_rgba
from meshmind.profiles import list_profiles, load_profile
from meshmind.provenance import (
    CREDIT_LICENSES,
    NO_RESALE_LICENSES,
    is_commercial_safe,
    normalize_license,
    sha256_file,
    write_provenance_for_asset,
)
from meshmind.quality_gate import validate_scene_report
from meshmind.rig_check import inspect_rig
from meshmind.sculta_bridge import MINIMUM_RECOMMENDED_VERSION, ScultaBridge
from meshmind.security import ExecutionPolicy
from meshmind.viewer import write_viewer
from meshmind.workspace import asset_folder

# Commands whose only result is a changed scene.
SCENE_EDITS = {
    "mesh_create_primitive",
    "mesh_apply_modifier",
    "mesh_join",
    "material_assign_pbr",
    "material_from_textures",
    "mesh_repair",
    "mesh_retopo",
    "mesh_generate_lods",
    "asset_normalize_transforms",
    "uv_unwrap_and_pack",
    "scene_import_mesh",
    "bake_pbr_maps",
    "neural_pixel_match",
    *(name for name, _, _, _, changes in CHARACTER_TOOLS if changes),
}

CAMERA = {
    "camera_fov_deg": {"type": "number", "default": 60, "description": "Vertical field of view of the camera of the game."},
    "screen_height_px": {"type": "integer", "default": 1080},
    "camera_distances_m": {
        "type": "array",
        "items": {"type": "number"},
        "description": "Nearest, usual and farthest distance of the camera, from the model sheet.",
    },
}
ASSETS_SCHEMA = {
    "type": "array",
    "items": {"type": "string"},
    "description": "Only these assets, each with its LODs and collision. Default: the whole scene.",
}
PIVOT_SCHEMA = {
    "type": "string",
    "enum": ["bottom_center", "center", "none"],
    "default": "bottom_center",
}
SCOPE_SCHEMA = {
    "type": "string",
    "enum": ["asset", "parts", "each"],
    "default": "asset",
    "description": (
        "asset: parts keep their places and share one pivot. "
        "parts: same places, but each part keeps its own pivot (doors, drawers). "
        "each: every part goes to the origin by itself."
    ),
}

MCP_PROTOCOL_VERSION = "2024-11-05"


def _tool_spec(
    name: str,
    description: str,
    properties: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties or {},
            "required": required or [],
        },
    }


def _wait(args: dict[str, Any]) -> float:
    return min(600.0, max(0.0, float(args.get("wait_seconds", 45))))


def _record_path(mesh: Path) -> Path:
    return mesh.with_name(f"{mesh.name}.sources.json")


class MeshMindMCPServer:
    """Orchestrates MeshMind Phase 1 MCP tools backed by an isolated Blender 5.2 LTS worker."""

    def __init__(
        self,
        *,
        bridge: BlenderBridge | None = None,
        policy: ExecutionPolicy | None = None,
        sculta_bridge: ScultaBridge | None = None,
        neural_registry: NeuralRegistry | None = None,
    ) -> None:
        self.policy = policy or ExecutionPolicy.from_env()
        self.bridge = bridge or BlenderBridge(policy=self.policy)
        self.sculta = sculta_bridge or ScultaBridge()
        self.neural = neural_registry or create_default_registry()
        self._tools: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], dict[str, Any]]]] = {}
        self._register_builtin_tools()

    def _register(
        self,
        spec: dict[str, Any],
        handler: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        self._tools[spec["name"]] = (spec, handler)

    def _register_builtin_tools(self) -> None:
        self._register(
            _tool_spec("profile_list", "List available MeshMind target profiles."),
            lambda _args: {"profiles": list_profiles()},
        )
        self._register(
            _tool_spec(
                "profile_get",
                "Inspect a MeshMind target profile configuration (e.g. games_pc).",
                {"name": {"type": "string", "default": "games_pc"}},
            ),
            lambda args: load_profile(str(args.get("name", "games_pc"))).raw,
        )
        self._register(
            _tool_spec(
                "blender_status",
                "Check whether the isolated Blender 5.2 LTS headless worker is available.",
            ),
            lambda _args: {
                "meshmind_version": __version__,
                "available": self.bridge.available,
                "blender_bin": self.bridge.blender_bin,
                "exec_python_enabled": self.policy.allow_exec_python,
            },
        )
        self._register(
            _tool_spec(
                "sculta_status",
                "Check whether the optional Sculta CLI (v0.6.0+, MIT) is available for base-mesh prototyping.",
            ),
            lambda _args: {
                "available": self.sculta.available,
                "command": self.sculta.command,
                "minimum_recommended_version": MINIMUM_RECOMMENDED_VERSION,
            },
        )
        self._register(
            _tool_spec(
                "neural_list_backends",
                "List Phase 2 neural 3D generation backends, hardware requirements, availability, "
                "and commercial licensing status. No model weights are bundled in MeshMind.",
                {
                    "include_opt_in": {"type": "boolean", "default": True},
                    "commercial_only": {"type": "boolean", "default": False},
                },
            ),
            self._handle_neural_list_backends,
        )
        self._register(
            _tool_spec(
                "gpu_status",
                "Which AI model has the video card, others that are open, and the free memory. Only one model runs at "
                "a time. run_prefix goes before the command of a model that has no MeshMind tool, to wait its turn.",
                {},
            ),
            lambda args: {**gpu.status(), "run_prefix": [sys.executable, "-m", "meshmind", "gpu", "run", "--name", "MODEL", "--"]},
        )
        self._register(
            _tool_spec(
                "neural_generate_asset",
                "Generate a raw 3D mesh from an image or text prompt using a registered Phase 2 neural "
                "adapter plugin. Several pictures of the same object, one per side, make ONE model: the front in "
                "image_path, the others in views. Enforces MIT background removal (birefnet-lite/rembg) and explicit "
                "opt-in for restricted backends (sf3d, hunyuan3d). Pass a picture with a transparent "
                "background: some backends remove it with a non-commercial model. Generated meshes must still pass "
                "through the Blender repair/retopo/UV/bake/Quality Gate pipeline. If another AI model has the video "
                "card, it waits for it to end, and answers state: waiting when wait_seconds was not enough.",
                {
                    "backend_id": {"type": "string", "default": "pixal3d"},
                    "wait_seconds": {
                        "type": "number",
                        "default": 45,
                        "description": "How long to wait for another AI model to leave the video card before answering.",
                    },
                    "output_path": {"type": "string"},
                    "image_path": {"type": "string", "description": "One object, seen from the front. Never a sheet with several sides."},
                    "views": {
                        "type": "object",
                        "properties": {view: {"type": "string"} for view in VIEWS if view != "front"},
                        "additionalProperties": False,
                        "description": "Pictures of other sides of the same object, for a backend with "
                        "takes_views_as_configured. right is the side at the right of who looks at the front: the face looks to the left of the picture.",
                    },
                    "several_objects": {
                        "type": "boolean",
                        "default": False,
                        "description": "The picture is right: what looks like several figures is one asset.",
                    },
                    "prompt": {"type": "string"},
                    "seed": {"type": "integer"},
                    "background_remover": {
                        "type": "string",
                        "enum": sorted(ALLOWED_BG_REMOVERS),
                        "default": "birefnet-lite",
                    },
                    "pixel_match": {"type": "boolean", "default": False},
                    "prop_sheet": {"type": "boolean", "default": False},
                    "accept_restricted_license": {
                        "type": "boolean",
                        "default": False,
                        "description": "Only when the user agreed to an asset that is not for commercial use.",
                    },
                    "image_license_id": {
                        "type": "string",
                        "description": "License of the input picture; own-work when the user made it. Without it, "
                        "the export is not cleared for commercial use.",
                    },
                    "image_source_url": {"type": "string", "description": "Page the picture came from."},
                    "blend_in": {
                        "type": "string",
                        "description": "Optional .blend scene to import the generated mesh into.",
                    },
                    "blend_out": {
                        "type": "string",
                        "description": (
                            "Optional .blend output path. When provided, imports and normalizes the "
                            "generated mesh into Blender while recording neural license provenance."
                        ),
                    },
                    "name": {"type": "string", "description": "Optional object name when importing into Blender."},
                    "normalize_on_import": {"type": "boolean", "default": True},
                    "pivot": PIVOT_SCHEMA,
                    "scope": SCOPE_SCHEMA,
                },
                required=["output_path"],
            ),
            self._handle_neural_generate_asset,
        )
        self._register(
            _tool_spec(
                "neural_pixel_match",
                "Project pixels from a reference image onto front-facing visible UV texels of a mesh "
                "inside the isolated Blender worker (Phase 2 Pixel Match) and attach to Base Color. Run it after "
                "uv_unwrap_and_pack and before bake_pbr_maps. Best with a transparent or plain background, "
                "taken from straight ahead of the chosen view.",
                {
                    "object_name": {"type": "string"},
                    "reference_image": {"type": "string"},
                    "output_path": {"type": "string"},
                    "view": {
                        "type": "string",
                        "enum": ["front", "back", "left", "right", "top", "iso"],
                        "default": "front",
                    },
                    "resolution": {"type": "integer", "default": 1024},
                    "blend_strength": {"type": "number", "default": 0.85},
                    "normal_cutoff": {"type": "number", "default": 0.2},
                    "margin_ratio": {
                        "type": "number",
                        "default": 0.05,
                        "description": "Only for a picture whose subject cannot be told from the background.",
                    },
                    "frame_objects": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Every object that the picture shows, when object_name is one part of it.",
                    },
                    "license_id": {
                        "type": "string",
                        "description": "License of the picture; own-work when the user made it. Without it, the "
                        "export is not cleared for commercial use.",
                    },
                    "source_url": {"type": "string", "description": "Page the picture came from."},
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                },
                required=["object_name", "reference_image", "output_path"],
            ),
            self._handle_neural_pixel_match,
        )
        self._register(
            _tool_spec(
                "neural_slice_prop_sheet",
                "Slice a grid prop-sheet image into individual PNG crops and a manifest JSON "
                "for batch Phase 2 image-to-3D generation.",
                {
                    "image_path": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "rows": {"type": "integer", "minimum": 1},
                    "cols": {"type": "integer", "minimum": 1},
                    "prefix": {"type": "string", "default": "SM_Prop"},
                    "padding_px": {"type": "integer", "default": 0},
                    "names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Final name of each prop (SM_Barrel, ...), row by row, without the empty cells.",
                    },
                },
                required=["image_path", "output_dir", "rows", "cols"],
            ),
            self._handle_neural_slice_prop_sheet,
        )
        self._register(
            _tool_spec(
                "neural_split_views",
                "Cut a picture that shows several sides of ONE character or object (front and back, a turnaround) into one "
                "picture per side, at the same scale. No AI. The result goes to neural_generate_asset in views. For "
                "different objects use neural_slice_prop_sheet.",
                {
                    "image_path": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "views": {
                        "type": "array", "minItems": 2,
                        "items": {"type": "string", "enum": list(VIEWS)},
                        "description": "The side of each figure, from left to right and then the next row. right is the "
                        "side at the right of who looks at the front: the face looks to the left of the picture.",
                    },
                    "name": {"type": "string", "default": "view", "description": "Start of the file names."},
                },
                required=["image_path", "output_dir", "views"],
            ),
            lambda args: split_views(
                Path(args["image_path"]), Path(args["output_dir"]),
                views=[str(v) for v in args["views"]], name=str(args.get("name", "view")),
            ),
        )
        self._register(
            _tool_spec(
                "neural_perceptual_check",
                "Compare the subject of a reference picture with a render of the same view (one view, not the "
                "contact sheet), and/or two meshes. Useful to choose between attempts; it does not say "
                "whether one is good.",
                {
                    "reference_image": {"type": "string"},
                    "rendered_image": {"type": "string"},
                    "mesh_a_path": {"type": "string"},
                    "mesh_b_path": {"type": "string"},
                    "samples": {"type": "integer", "default": 4096},
                },
            ),
            self._handle_neural_perceptual_check,
        )
        self._register(
            _tool_spec(
                "sculta_preview",
                "Render a Sculta script in seconds, without Blender: a four-view PNG with every part, and "
                "optionally a dimensioned three-view SVG. Use it to show the shape to the user and get "
                "approval before UV, bake and export.",
                {
                    "script_path": {"type": "string"},
                    "preview_out": {"type": "string", "description": "PNG to write."},
                    "drawing_out": {"type": "string", "description": "Optional SVG with measures."},
                    "glb_out": {"type": "string", "description": "Optional GLB of this round, for model_viewer."},
                    "size": {"type": "integer", "default": 1024},
                    "strict": {"type": "boolean", "default": True},
                },
                required=["script_path", "preview_out"],
            ),
            self._handle_sculta_preview,
        )
        self._register(
            _tool_spec(
                "model_viewer",
                "Write one HTML page where the user turns the model, on the computer or phone, with no internet: "
                "views, wireframe, measures, a person for scale, and the parts one by one or taken apart. "
                "Pass the GLB of every round to compare them. Works for a draft and for the final asset.",
                {
                    "models": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}, "label": {"type": "string"}},
                            "required": ["path"],
                        },
                        "description": "GLB files, from the oldest round to the newest, which opens first.",
                    },
                    "output_path": {"type": "string", "description": "HTML to write, e.g. preview/SM_Chest.html."},
                    "title": {"type": "string"},
                    "language": {"type": "string", "enum": ["pt", "en"], "default": "pt"},
                },
                required=["models", "output_path"],
            ),
            self._handle_model_viewer,
        )
        self._register(
            _tool_spec(
                "asset_folder",
                "Create the folders of one asset (delivery, source, textures, preview, work) and return their "
                "paths. With tidy, move the loose files of its root into them. Nothing is deleted or replaced.",
                {
                    "path": {"type": "string", "description": "Folder of the asset, e.g. models/SM_Chest."},
                    "tidy": {"type": "boolean", "default": False},
                    "dry_run": {"type": "boolean", "default": False, "description": "Only say what would move."},
                },
                required=["path"],
            ),
            lambda args: asset_folder(
                Path(args["path"]), tidy=args.get("tidy") is True, dry_run=args.get("dry_run") is True
            ),
        )
        self._register(
            _tool_spec(
                "texture_create",
                "Make a tiling texture set with MaterialCraft, from ArtCraft (no AI): wood boards, hammered metal, "
                "stone or plain fabric; for clothes, realistic (denim, knit, leather, velvet, brocade), cartoon (toon_cloth, "
                "toon_knit, toon_leather) or wild (galaxy, op_art, holo_scales, magma, patchwork); in the color asked for, or the user's own MaterialCraft graph. Returns the "
                "arguments for material_from_textures and a picture. While it says running, call it again with "
                "the same arguments: 512 takes about a minute, 1024 a few.",
                {
                    "output_dir": {"type": "string", "description": "One folder per texture, e.g. textures/wood."},
                    "material": {"type": "string", "enum": sorted(RECIPES)},
                    "color": {"type": "string", "description": "Mean color, such as #7a5230. Default: the usual one."},
                    "wear": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.5,
                             "description": "Dirt, scuffs, rust. 0 is new: use it for clean brass or steel."},
                    "seed": {"type": "integer", "minimum": 0, "maximum": 19, "default": 0, "description": "Another drawing."},
                    "size": {"type": "integer", "enum": [256, 512, 1024, 2048], "default": 1024},
                    "tile_size_m": {"type": "number", "description": "Meters covered by one repetition."},
                    "graph_path": {"type": "string", "description": "A .sbs or .mcmat of the user, instead of material."},
                    "graph_inputs": {"type": "object", "description": "Values for the inputs of that graph."},
                    "wait_seconds": {"type": "number", "default": 45, "description": "Answer after this long, even if running."},
                },
                required=["output_dir"],
            ),
            create_texture,
        )
        self._register(
            _tool_spec(
                "sculta_prototype_to_blender",
                "Generate a strict watertight base mesh (.glb) with Sculta (MIT) and import/normalize it into Blender for finishing.",
                {
                    "script_path": {"type": "string"},
                    "glb_out": {"type": "string"},
                    "blend_out": {"type": "string"},
                    "strict": {"type": "boolean", "default": True},
                    "scene": {
                        "type": "boolean",
                        "default": True,
                        "description": "Export every named part. False exports only the last one changed.",
                    },
                    "normalize_on_import": {"type": "boolean", "default": True},
                    "pivot": PIVOT_SCHEMA,
                    "scope": SCOPE_SCHEMA,
                    "name": {"type": "string", "description": "Join every part into one object with this name."},
                    "blend_in": {
                        "type": "string",
                        "description": "Add to this scene instead of starting an empty one.",
                    },
                },
                required=["script_path", "glb_out", "blend_out"],
            ),
            self._handle_sculta_prototype_to_blender,
        )

        # Scene & structured modeling
        self._register(
            _tool_spec(
                "scene_inspect",
                "List objects, triangles, topology metrics, UVs, and materials in a .blend scene.",
                {"object_names": ASSETS_SCHEMA, "blend_in": {"type": "string"}},
            ),
            lambda args: self._run_worker("scene_inspect", args),
        )
        self._register(
            _tool_spec(
                "scene_reset",
                "Reset scene to empty metric workspace (1 unit = 1 meter).",
                {"blend_out": {"type": "string"}, "scale_length": {"type": "number", "default": 1.0}},
            ),
            lambda args: self._run_worker("scene_reset", args),
        )
        self._register(
            _tool_spec(
                "scene_import_mesh",
                "Import a raw mesh (.glb, .gltf, .obj, .fbx, .stl) into the pipeline scene.",
                {
                    "path": {"type": "string"},
                    "name": {"type": "string", "description": "Join every part into one object with this name."},
                    "normalize_on_import": {"type": "boolean", "default": False},
                    "pivot": PIVOT_SCHEMA,
                    "scope": SCOPE_SCHEMA,
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                },
                required=["path"],
            ),
            self._handle_scene_import_mesh,
        )
        self._register(
            _tool_spec(
                "mesh_create_primitive",
                "Create a named primitive mesh (cube, cylinder, sphere, cone, plane).",
                {
                    "primitive": {"type": "string", "default": "cube"},
                    "name": {"type": "string"},
                    "size": {"type": "number", "default": 1.0},
                    "dimensions": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Final [x, y, z] in meters, e.g. [0.9, 0.04, 2.1]. Overrides size.",
                    },
                    "segments": {"type": "integer", "default": 24},
                    "rings": {"type": "integer", "default": 16},
                    "depth": {"type": "number", "description": "Height of a cylinder or cone."},
                    "location": {"type": "array", "items": {"type": "number"}},
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                },
            ),
            lambda args: self._run_worker("mesh_create_primitive", args),
        )
        self._register(
            _tool_spec(
                "mesh_apply_modifier",
                "Add and optionally apply a Blender modifier (BEVEL, BOOLEAN, SOLIDIFY, etc.). "
                "Objects in settings are given by name, e.g. {\"object\": \"SM_Cutter\", \"operation\": \"DIFFERENCE\"}. "
                "An unknown setting is an error.",
                {
                    "object_name": {"type": "string"},
                    "modifier_type": {"type": "string"},
                    "settings": {"type": "object"},
                    "apply": {"type": "boolean", "default": True},
                    "name": {"type": "string"},
                    "remove_operand": {
                        "type": "boolean",
                        "default": True,
                        "description": "After an applied BOOLEAN, delete the other mesh from the scene.",
                    },
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                },
                required=["object_name", "modifier_type"],
            ),
            lambda args: self._run_worker("mesh_apply_modifier", args),
        )
        self._register(
            _tool_spec(
                "material_assign_pbr",
                "Create, edit or assign a Principled BSDF material. A material the object already uses is "
                "edited in place; a new one goes to `slot`.",
                {
                    "object_name": {"type": "string"},
                    "material_name": {"type": "string"},
                    "base_color": {"type": "array", "items": {"type": "number"}},
                    "metallic": {"type": "number"},
                    "roughness": {"type": "number"},
                    "slot": {"type": "integer", "default": 0},
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                },
                required=["object_name"],
            ),
            lambda args: self._run_worker("material_assign_pbr", args),
        )

        self._register(
            _tool_spec(
                "material_from_textures",
                "Build a material from tiling texture files (wood, metal, stone) at a real-world size. Run it "
                "after mesh_join and before bake_pbr_maps, which transfers the result to the UV of the asset. "
                "It replaces the material of the same name on the object.",
                {
                    "object_name": {"type": "string"},
                    "material_name": {"type": "string"},
                    "textures": {
                        "type": "object",
                        "description": "Paths of the image files. base_color is required.",
                        "properties": {
                            "base_color": {"type": "string"},
                            "normal": {"type": "string"},
                            "roughness": {"type": "string"},
                            "metallic": {"type": "string"},
                            "orm": {"type": "string", "description": "G = roughness, B = metallic."},
                        },
                        "required": ["base_color"],
                    },
                    "tile_size_m": {
                        "type": "number",
                        "default": 1.0,
                        "description": "Meters covered by one repetition of the texture.",
                    },
                    "along": {
                        "type": "string",
                        "enum": ["auto", "x", "y", "z"],
                        "default": "auto",
                        "description": "Direction of the grain. auto: the longest side of each piece.",
                    },
                    "texture_direction": {
                        "type": "string",
                        "enum": ["horizontal", "vertical"],
                        "default": "horizontal",
                        "description": "How the grain runs in the image.",
                    },
                    "offset_m": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Shift of the image in meters, to put its joints on modeled ones.",
                    },
                    "normal_convention": {"type": "string", "enum": ["opengl", "directx"], "default": "opengl"},
                    "normal_strength": {"type": "number", "default": 1.0},
                    "roughness": {"type": "number", "description": "Used when there is no map. Default 0.6."},
                    "metallic": {"type": "number", "description": "Used when there is no map. Default 0."},
                    "slot": {"type": "integer", "default": 0},
                    "license_id": {
                        "type": "string",
                        "description": "License of the textures, e.g. CC0-1.0, or own-work when the user made them.",
                    },
                    "source_url": {"type": "string", "description": "Page the textures came from."},
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                },
                required=["object_name", "textures"],
            ),
            lambda args: self._run_worker("material_from_textures", args),
        )

        self._register(
            _tool_spec(
                "mesh_join",
                "Join parts into one named object, keeping their materials, so they share one UV atlas "
                "and one bake. With a single object it just renames it. Parts that move stay separate.",
                {
                    "name": {"type": "string", "description": "Final name, e.g. SM_CoffeeTable."},
                    "object_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Default: every mesh of the scene.",
                    },
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                },
                required=["name"],
            ),
            lambda args: self._run_worker("mesh_join", args),
        )

        # Repair, retopo, LODs, normalization
        self._register(
            _tool_spec(
                "mesh_repair",
                "Merge doubles, remove degenerate geometry, recalc normals, optionally triangulate.",
                {
                    "object_names": {"type": "array", "items": {"type": "string"}},
                    "merge_distance": {"type": "number", "default": 0.0001},
                    "fill_holes_sides": {"type": "integer", "default": 0},
                    "triangulate": {"type": "boolean", "default": False},
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                },
            ),
            lambda args: self._run_worker("mesh_repair", args),
        )
        self._register(
            _tool_spec(
                "mesh_retopo",
                "Reduce or remesh geometry via decimate or voxel remesh.",
                {
                    "object_name": {"type": "string"},
                    "target_tris": {"type": "integer", "default": 2000},
                    "strategy": {"type": "string", "enum": ["decimate", "voxel"], "default": "decimate"},
                    "voxel_size": {"type": "number", "default": 0.05},
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                },
                required=["object_name"],
            ),
            lambda args: self._run_worker("mesh_retopo", args),
        )
        self._register(
            _tool_spec(
                "mesh_generate_lods",
                "Create <name>_LOD0, _LOD1, ... (e.g. ratios [1.0, 0.5, 0.25]). Run it after UV and bake: "
                "the levels copy the UVs and the material.",
                {
                    "object_name": {"type": "string"},
                    "ratios": {"type": "array", "items": {"type": "number"}},
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                },
                required=["object_name"],
            ),
            lambda args: self._run_worker("mesh_generate_lods", args),
        )
        self._register(
            _tool_spec(
                "asset_normalize_transforms",
                "Apply rotation/scale and move the pivot (default: base of the whole asset at Z=0), keeping "
                "the parts of an assembly in place.",
                {
                    "object_names": {"type": "array", "items": {"type": "string"}},
                    "pivot": PIVOT_SCHEMA,
                    "scope": SCOPE_SCHEMA,
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                },
            ),
            lambda args: self._run_worker("asset_normalize_transforms", args),
        )

        # UV & PBR bake
        self._register(
            _tool_spec(
                "uv_unwrap_and_pack",
                "Unwrap UVs with Smart UV Project and pack islands with profile-based gutter.",
                {
                    "object_names": {"type": "array", "items": {"type": "string"}},
                    "texture_resolution": {"type": "integer", "default": 2048},
                    "gutter_px": {"type": "integer", "default": 16},
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                },
            ),
            lambda args: self._run_worker("uv_unwrap_and_pack", args),
        )
        self._register(
            _tool_spec(
                "bake_pbr_maps",
                "Bake BC, N, AO, R and M in Cycles, pack ORM (R=AO, G=Rough, B=Metal) and replace the "
                "materials of the object with one that uses the maps, ready for GLB. Covers every material "
                "slot. Needs UVs. The slowest step: about minutes at 2048.",
                {
                    "low_object": {"type": "string"},
                    "high_object": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "resolution": {"type": "integer", "default": 1024},
                    "cage_extrusion": {
                        "type": "number",
                        "description": "Meters the rays start above the low mesh. Default: 0.5% of its size.",
                    },
                    "isolate": {
                        "type": "boolean",
                        "default": False,
                        "description": "Hide every other object, so they cast no occlusion. For parts that move.",
                    },
                    "samples": {"type": "integer", "default": 16},
                    "edge_padding_px": {"type": "integer", "description": "Default: resolution / 128."},
                    "margin_type": {
                        "type": "string",
                        "enum": ["ADJACENT_FACES", "EXTEND"],
                        "default": "ADJACENT_FACES",
                    },
                    "link_textures": {"type": "boolean", "default": True},
                    "delight_albedo": {
                        "type": "boolean",
                        "default": False,
                        "description": "Attenuate baked shadows and specular highlights in Base Color (Phase 2).",
                    },
                    "delight_strength": {"type": "number", "default": 0.5},
                    "material_name": {"type": "string"},
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                },
                required=["low_object", "output_dir"],
            ),
            lambda args: self._run_worker("bake_pbr_maps", args),
        )

        # Quality Gate, preview & export
        self._register(
            _tool_spec(
                "asset_validate",
                "Run the Quality Gate on a .blend (or scene_data) and, with glb_path, on the exported file. "
                "metrics.checks_not_run names what was not checked: report it with the result.",
                {
                    "blend_in": {"type": "string"},
                    "object_names": ASSETS_SCHEMA,
                    "scene_data": {"type": "object"},
                    "profile": {"type": "string", "default": "games_pc"},
                    "category": {"type": "string", "default": "prop_medium"},
                    "tris_max": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Triangle limit agreed with the user for this asset. Replaces the one of the "
                        "category, which for a character is only a suggestion. Never raise it to make the gate pass.",
                    },
                    "part_limits": {
                        "type": "object",
                        "additionalProperties": {"type": "integer"},
                        "description": "Triangles agreed for each part, by object name: {\"SK_Wolf_Head\": 8000}.",
                    },
                    "glb_path": {"type": "string"},
                    "mesh_path": {"type": "string"},
                    "reference_mesh_path": {"type": "string"},
                    "max_hausdorff_m": {"type": "number", "default": 0.02},
                    "strict_warnings": {"type": "boolean", "default": False},
                },
            ),
            self._handle_asset_validate,
        )
        self._register(
            _tool_spec(
                "mesh_qa_advanced",
                "Run optional Trimesh/Open3D checks: floaters detection and Hausdorff distance.",
                {
                    "mesh_path": {"type": "string"},
                    "reference_mesh_path": {"type": "string"},
                    "samples": {"type": "integer", "default": 2048},
                    "min_gap_m": {"type": "number", "default": 0.005},
                },
                required=["mesh_path"],
            ),
            self._handle_mesh_qa_advanced,
        )
        self._register(
            _tool_spec(
                "gltf_inspect",
                "Inspect a GLB 2.0 container (extensionsRequired, buffers) and run gltf-validator if installed.",
                {"path": {"type": "string"}},
                required=["path"],
            ),
            lambda args: inspect_glb(Path(args["path"])).to_dict(),
        )
        wait = {"type": "number", "default": 45, "description": "How long to wait for another AI model to leave the video card."}
        self._register(
            _tool_spec(
                "neural_character_models",
                "AI models for skeleton (UniRig) and movement (Kimodo): which are installed, license and memory. Both may be "
                "used in a game that is sold. rig_create and clip_import do not need them.",
                {},
            ),
            lambda args: {"models": character_models.list_models()},
        )
        self._register(
            _tool_spec(
                "neural_rig_mesh",
                "Make a skeleton and weights with UniRig, for a creature that rig_create does not fit. Waits its turn on the "
                "video card. The bones come without useful names: rename them with rig_rename_bones.",
                {
                    "mesh_path": {"type": "string", "description": "GLB, FBX or OBJ, up to about 50,000 triangles."},
                    "output_path": {"type": "string", "description": "GLB to write."},
                    "seed": {"type": "integer", "default": 12345, "description": "Another one gives another skeleton."},
                    "blend_out": {"type": "string", "description": "Also open the result as a scene."},
                    "wait_seconds": wait,
                },
                required=["mesh_path", "output_path"],
            ),
            self._handle_neural_rig_mesh,
        )
        self._register(
            _tool_spec(
                "neural_make_motion",
                "Make a movement from words with Kimodo, as a BVH of a human skeleton, and pass it to the character when "
                "blend_in is given. Waits its turn on the video card. One person, no animals.",
                {
                    "prompt": {"type": "string", "description": "One sentence in English: 'A person sneaks forward, crouched'."},
                    "output_path": {"type": "string", "description": "BVH to write."},
                    "seconds": {"type": "number", "default": 5},
                    "seed": {"type": "integer", "default": 0},
                    "model": {"type": "string", "default": "kimodo-soma-rp"},
                    "blend_in": {"type": "string"},
                    "blend_out": {"type": "string"},
                    "armature": {"type": "string"},
                    "name": {"type": "string", "description": "Name of the clip in the character."},
                    "loop": {"type": "boolean", "default": False},
                    "in_place": {"type": "boolean", "default": False},
                    "wait_seconds": wait,
                },
                required=["prompt", "output_path"],
            ),
            self._handle_neural_make_motion,
        )
        for name, text, fields, required, _ in CHARACTER_TOOLS:
            self._register(_tool_spec(name, text, fields, required), lambda args, name=name: self._run_worker(name, args))
        self._register(
            _tool_spec(
                "rig_inspect",
                "Check the skeleton, weights, moving parts and clips of an exported GLB, without Blender: vertices "
                "without weight, sums, more than 4 bones per vertex, roots, left and right pairs, loops that do not "
                "close. not_checked names what only poses can show. asset_validate runs it too, with glb_path.",
                {
                    "path": {"type": "string", "description": "GLB file."},
                    "humanoid": {"type": "boolean", "default": False, "description": "Also look for the 15 bones of a Unity Humanoid."},
                    "looping_clips": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Clips that must loop. Without it, names such as Idle, Walk and Run are checked.",
                    },
                },
                required=["path"],
            ),
            lambda args: inspect_rig(
                Path(args["path"]), humanoid=args.get("humanoid") is True, looping_clips=args.get("looping_clips")
            ),
        )
        self._register(
            _tool_spec(
                "render_preview_views",
                "Render 4 canonical preview angles (45, 135, 225, 315 deg) in lit, clay, normals, or "
                "culling_magenta mode, plus one contact sheet with all of them to show the user.",
                {
                    "output_dir": {"type": "string"},
                    "mode": {
                        "type": "string",
                        "enum": ["lit", "clay", "normals", "culling_magenta"],
                        "default": "lit",
                    },
                    "angles_deg": {"type": "array", "items": {"type": "integer"}},
                    "resolution": {"type": "array", "items": {"type": "integer"}},
                    "distance": {"type": "number", "description": "Camera distance in meters."},
                    "object_names": ASSETS_SCHEMA,
                    "lod": {"type": "integer", "default": 0, "description": "Which LOD to show."},
                    "samples": {"type": "integer", "default": 16},
                    "blend_in": {"type": "string"},
                },
                required=["output_dir"],
            ),
            lambda args: self._run_worker("render_preview_views", args),
        )
        self._register(
            _tool_spec(
                "asset_export",
                "Export asset to GLB (or FBX) and generate .provenance.json sidecar.",
                {
                    "output_path": {"type": "string"},
                    "format": {"type": "string", "default": "glb"},
                    "profile": {"type": "string", "default": "games_pc"},
                    "category": {"type": "string", "default": "prop_medium"},
                    "y_up": {"type": "boolean", "default": True},
                    "apply_modifiers": {"type": "boolean", "default": True},
                    "write_provenance": {"type": "boolean", "default": True},
                    "roundtrip_verify": {"type": "boolean", "default": True},
                    "seed": {"type": "integer"},
                    "object_names": ASSETS_SCHEMA,
                    "lods": {
                        "type": "string",
                        "pattern": "^(auto|all|lod[0-9]+)$",
                        "default": "auto",
                        "description": "auto: every level in FBX, LOD0 only in GLB (glTF has no LOD switch). lod1: that level "
                        "alone, for an engine that wants one file per level.",
                    },
                    "clips": {"type": "boolean", "default": True, "description": "false leaves the animations out."},
                    "source_licenses": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "License of a picture or texture that was not given before, by file name: "
                        "{\"photo.png\": \"own-work\"}. Only what the user stated.",
                    },
                    "license_id": {
                        "type": "string",
                        "description": (
                            "SPDX id that covers every source, e.g. CC0-1.0. Without it an asset with "
                            "imported meshes is recorded as not cleared for commercial use."
                        ),
                    },
                    "backend": {"type": "string", "default": "procedural_blender"},
                    "backend_version": {"type": "string"},
                    "upstream_generator": {"type": "string"},
                    "upstream_version": {"type": "string"},
                    "upstream_script_sha256": {"type": "string"},
                    "blend_in": {"type": "string"},
                },
                required=["output_path"],
            ),
            self._handle_asset_export,
        )

        self._register(
            _tool_spec(
                "lod_compare",
                "Compare the LODs at the size they have on the screen of the game: where each one can come in without being "
                "noticed, in screen height, distance, and the values of Unity and Unreal, and a picture of both side by side. "
                "All parts of a character count together. Says when a level does not serve. After mesh_generate_lods.",
                {
                    "blend_in": {"type": "string"},
                    "output_dir": {"type": "string"},
                    "object_names": ASSETS_SCHEMA,
                    **CAMERA,
                    "angles_deg": {"type": "array", "items": {"type": "integer"}, "default": [300, 120]},
                },
                required=["blend_in", "output_dir"],
            ),
            lambda args: self._run_worker("lod_compare", args),
        )
        self._register(
            _tool_spec(
                "asset_handoff",
                "Last step: write the whole delivery in one folder, for another skill, tool or person to import: FBX for Unity "
                "(every LOD in one file) and for Unreal (one file per level), GLB, textures, and a document that explains itself, "
                "<name>.handoff.md and .json, with measures, LOD switches, materials, skeleton, clips, steps in the engine, "
                "license and checks. Exports and runs the Quality Gate by itself.",
                {
                    "blend_in": {"type": "string"},
                    "output_dir": {"type": "string", "description": "A new folder, such as delivery/SK_Wolf."},
                    "name": {"type": "string", "description": "Final name of the asset: SK_Wolf."},
                    "engines": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(HANDOFF_ENGINES)},
                        "default": ["unity", "unreal"],
                        "description": "The GLB goes in any case: the checks read it.",
                    },
                    "language": {"type": "string", "enum": ["en", "pt"], "default": "en", "description": "Language of the document."},
                    "object_names": ASSETS_SCHEMA,
                    "category": {"type": "string", "default": "prop_medium"},
                    "profile": {"type": "string", "default": "games_pc"},
                    "tris_max": {"type": "integer", "minimum": 1, "description": "As in asset_validate."},
                    "part_limits": {"type": "object", "additionalProperties": {"type": "integer"}},
                    "looping_clips": {"type": "array", "items": {"type": "string"}, "description": "As in rig_inspect."},
                    **CAMERA,
                    "lods_report": {"type": "string", "description": "lods.json of lod_compare, to not measure again."},
                    "source_licenses": {"type": "object", "additionalProperties": {"type": "string"}, "description": "As in asset_export."},
                    "license_id": {"type": "string", "description": "As in asset_export."},
                    "notes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "What was agreed with the user and the file does not show: who the character is, what may be swapped.",
                    },
                },
                required=["blend_in", "output_dir", "name"],
            ),
            self._handle_asset_handoff,
        )

        if self.policy.allow_exec_python:
            self._register(
                _tool_spec(
                    "blender_exec_python",
                    "OPT-IN ONLY: Execute Python code inside the isolated Blender worker.",
                    {
                        "code": {"type": "string"},
                        "blend_in": {"type": "string"},
                        "blend_out": {"type": "string"},
                    },
                    required=["code"],
                ),
                lambda args: self._run_worker("blender_exec_python", args),
            )

    def _run_worker(self, command: str, args: dict[str, Any]) -> dict[str, Any]:
        result = self.bridge.run(command, args)
        if not result.ok:
            raise RuntimeError(result.error or f"Blender worker command '{command}' failed.")
        if command in SCENE_EDITS and not args.get("blend_out"):
            result.data.setdefault("warnings", []).append(
                "Nothing was saved: pass blend_out to keep this change."
            )
        return result.data

    def _handle_asset_validate(self, args: dict[str, Any]) -> dict[str, Any]:
        profile = load_profile(str(args.get("profile", "games_pc")))
        scene_data = args.get("scene_data")
        if scene_data is None and not args.get("blend_in"):
            raise ValueError("asset_validate needs blend_in (or scene_data).")
        if scene_data is None:
            scene_data = self._run_worker(
                "scene_inspect",
                {"blend_in": args.get("blend_in"), "object_names": args.get("object_names")},
            )
        glb_path = Path(args["glb_path"]) if args.get("glb_path") else None
        mesh_path = Path(args["mesh_path"]) if args.get("mesh_path") else None
        ref_path = Path(args["reference_mesh_path"]) if args.get("reference_mesh_path") else None
        report = validate_scene_report(
            scene_data,
            profile=profile,
            category=str(args.get("category", "prop_medium")),
            glb_path=glb_path,
            mesh_path=mesh_path,
            reference_mesh_path=ref_path,
            max_hausdorff_m=float(args.get("max_hausdorff_m", 0.02)),
            strict_warnings=bool(args.get("strict_warnings", False)),
            tris_max=int(args["tris_max"]) if args.get("tris_max") else None,
            part_limits=self._limits_of(args),
        )
        return report.to_dict()

    def _handle_mesh_qa_advanced(self, args: dict[str, Any]) -> dict[str, Any]:
        mesh_path = Path(args["mesh_path"])
        result: dict[str, Any] = {
            "floaters": detect_floaters(
                mesh_path,
                min_gap_m=float(args.get("min_gap_m", 0.005)),
            ).to_dict()
        }
        if args.get("reference_mesh_path"):
            result["hausdorff"] = compute_hausdorff_distance(
                Path(args["reference_mesh_path"]),
                mesh_path,
                samples=int(args.get("samples", 2048)),
            ).to_dict()
        return result

    def _verify_roundtrip(self, exported_path: Path) -> dict[str, Any]:
        """Re-import exported asset into a clean Blender worker session to verify integrity."""
        with tempfile.TemporaryDirectory(prefix="meshmind_rt_") as tmp_dir:
            rt_blend = Path(tmp_dir) / "roundtrip.blend"
            imp = self.bridge.run(
                "scene_import_mesh",
                {"path": str(exported_path), "blend_out": str(rt_blend)},
            )
            if not imp.ok:
                return {"ok": False, "error": imp.error}
            insp = self.bridge.run("scene_inspect", {"blend_in": str(rt_blend)})
            if not insp.ok:
                return {"ok": False, "error": insp.error}
            meshes = [o for o in insp.data.get("objects", []) if o.get("type") == "MESH"]
            total_tris = sum(int(o.get("triangles", 0)) for o in meshes)
            return {
                "ok": len(meshes) > 0 and total_tris > 0,
                "mesh_count": len(meshes),
                "total_triangles": total_tris,
            }

    def _handle_sculta_preview(self, args: dict[str, Any]) -> dict[str, Any]:
        res = self.sculta.eval_script(
            Path(args["script_path"]),
            Path(args["glb_out"]) if args.get("glb_out") else None,
            strict=bool(args.get("strict", True)),
            preview_path=Path(args["preview_out"]),
            drawing_path=Path(args["drawing_out"]) if args.get("drawing_out") else None,
            size=int(args.get("size", 1024)),
        )
        if not res.ok:
            raise RuntimeError(res.error or "Sculta preview failed.")
        return {
            "preview": res.preview_path,
            "drawing": res.drawing_path,
            "glb": res.output_path,
            "report": res.stdout.strip(),
            "warnings": res.warnings,
        }

    def _handle_model_viewer(self, args: dict[str, Any]) -> dict[str, Any]:
        english = str(args.get("language", "pt")).lower().startswith("en")
        models = [
            (str(m.get("label") or f"{'Round' if english else 'Rodada'} {number}"), Path(m["path"]))
            for number, m in enumerate(args["models"], 1)
        ]
        page = write_viewer(
            models, Path(args["output_path"]), title=str(args.get("title") or ""), language="en" if english else "pt"
        )
        megabytes = round(page.stat().st_size / 1e6, 1)
        return {"page": str(page), "megabytes": megabytes, "models": [label for label, _ in models]}

    def _handle_neural_list_backends(self, args: dict[str, Any]) -> dict[str, Any]:
        return {
            "backends": self.neural.list_backends(
                include_opt_in=bool(args.get("include_opt_in", True)),
                commercial_only=bool(args.get("commercial_only", False)),
            ),
            "allowed_background_removers": sorted(ALLOWED_BG_REMOVERS),
        }

    def _handle_neural_generate_asset(self, args: dict[str, Any]) -> dict[str, Any]:
        req = NeuralRequest(
            backend_id=str(args.get("backend_id", "pixal3d")),
            output_path=Path(args["output_path"]),
            image_path=Path(args["image_path"]) if args.get("image_path") else None,
            prompt=str(args["prompt"]) if args.get("prompt") else None,
            seed=int(args["seed"]) if args.get("seed") is not None else None,
            background_remover=str(args.get("background_remover", "birefnet-lite")),
            pixel_match=bool(args.get("pixel_match", False)),
            prop_sheet=bool(args.get("prop_sheet", False)),
            views={str(view): Path(str(path)) for view, path in (args.get("views") or {}).items()},
            several_objects=args.get("several_objects") is True,
            # Only a real true: the text "false" is also true for bool().
            accept_restricted_license=args.get("accept_restricted_license") is True,
        )
        result = self.neural.generate(req, wait_seconds=_wait(args))
        payload = result.to_dict()
        if result.metadata.get("gpu_busy"):
            payload["state"] = "waiting"
            payload["next"] = "Call again with the same arguments until the card is free. Nothing was started."
        payload["next_pipeline_steps"] = []
        if not result.ok or not result.output_path:
            return payload

        raw = Path(result.output_path)
        sources: list[dict[str, Any]] = [{
            "kind": "neural",
            "file": raw.name,
            "backend": result.backend_id,
            "license": result.license_id,
            "sha256": sha256_file(raw),
            "background_remover": str(result.metadata.get("background_remover", req.background_remover)),
        }]
        if not result.commercial_safe:
            sources[0]["commercial_safe"] = "false"
        if req.seed is not None:
            sources[0]["seed"] = str(req.seed)
        unknown = False
        for view, path in ({"front": req.image_path, **req.views} if req.image_path is not None else {}).items():
            picture = {
                "kind": "image",
                "file": path.name,
                "license": str(args.get("image_license_id") or "unknown"),
            }
            if args.get("image_source_url"):
                picture["url"] = str(args["image_source_url"])
            if req.views:
                picture["view"] = view
            sources.append(picture)
            unknown = unknown or picture["license"] == "unknown"
        if unknown:
            payload["warnings"].append(
                "No image_license_id: the export will be recorded as not cleared for commercial use."
            )
        # The record goes with the mesh, for whoever imports it later with scene_import_mesh.
        _record_path(raw).write_text(json.dumps({"sources": sources}, indent=2) + "\n", encoding="utf-8")

        steps = ["mesh_repair", "mesh_retopo", "uv_unwrap_and_pack", "bake_pbr_maps",
                 "render_preview_views", "mesh_generate_lods", "asset_export", "asset_validate"]
        if req.pixel_match:
            steps.insert(3, "neural_pixel_match")
        if args.get("blend_out"):
            try:
                imp_data = self._run_worker(
                    "scene_import_mesh",
                    {
                        "path": str(raw),
                        "blend_in": args.get("blend_in"),
                        "blend_out": str(args["blend_out"]),
                        "normalize_on_import": bool(args.get("normalize_on_import", True)),
                        "pivot": str(args.get("pivot", "bottom_center")),
                        "scope": str(args.get("scope", "asset")),
                        "name": args.get("name"),
                        "sources": sources,
                    },
                )
            except RuntimeError as exc:
                # Minutes of GPU are not thrown away because of the import.
                raise RuntimeError(f"The mesh was generated at {raw}, but the import failed: {exc}") from exc
            payload["blend_out"] = str(args["blend_out"])
            payload["imported_objects"] = imp_data.get("imported_objects", [])
            payload["warnings"] = [*payload["warnings"], *imp_data.get("warnings", [])]
        else:
            steps.insert(0, "scene_import_mesh")
        payload["next_pipeline_steps"] = steps
        return payload

    @staticmethod
    def _limits_of(args: dict[str, Any]) -> dict[str, int] | None:
        """Only of the parts that are being looked at."""
        chosen, limits = args.get("object_names"), args.get("part_limits")
        return {k: v for k, v in limits.items() if k in {re.sub(r"_LOD\d+$", "", str(n)) for n in chosen}} if chosen and limits else limits

    @staticmethod
    def _in_line(work: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """The answer of a model, or that it is still waiting for the card."""
        try:
            return {"ok": True, **work()}
        except gpu.GpuBusy as exc:
            return {
                "ok": False, "state": "waiting", "error": str(exc),
                "next": "Call again with the same arguments until the card is free. Nothing was started.",
            }

    def _handle_neural_rig_mesh(self, args: dict[str, Any]) -> dict[str, Any]:
        mesh = Path(str(args["mesh_path"]))
        result = self._in_line(lambda: character_models.rig_mesh(
            mesh, Path(str(args["output_path"])), seed=int(args.get("seed", 12345)), wait_seconds=_wait(args)
        ))
        if not result["ok"]:
            return result
        made = Path(result["output_path"])
        sources = [
            {"kind": "neural", "file": made.name, "backend": "unirig", "license": result["license"], "seed": str(result["seed"]), "sha256": sha256_file(made)},
            *self._sources_of(mesh),
        ]
        _record_path(made).write_text(json.dumps({"sources": sources}, indent=2) + "\n", encoding="utf-8")
        if args.get("blend_out"):
            try:
                scene = self._run_worker("scene_import_mesh", {"path": str(made), "blend_out": str(args["blend_out"]), "sources": sources})
            except RuntimeError as exc:
                raise RuntimeError(f"The skeleton was made at {made}, but the import failed: {exc}") from exc
            result.update(blend_out=str(args["blend_out"]), imported_objects=scene["imported_objects"])
        result["next_pipeline_steps"] = ["rig_inspect", "rig_rename_bones", "rig_pose_test"]
        return result

    def _handle_neural_make_motion(self, args: dict[str, Any]) -> dict[str, Any]:
        if args.get("blend_in") and not args.get("name"):
            raise ValueError("Pass name: how the clip is called in the character.")
        result = self._in_line(lambda: character_models.make_motion(
            str(args["prompt"]), Path(str(args["output_path"])), seconds=float(args.get("seconds", 5)),
            seed=int(args.get("seed", 0)), model=str(args.get("model", "kimodo-soma-rp")), wait_seconds=_wait(args),
        ))
        if not result["ok"] or not args.get("blend_in"):
            return result
        made = Path(result["output_path"])
        source = {"kind": "clip", "file": made.name, "backend": "kimodo", "license": result["license"], "seed": str(result["seed"])}
        given = {k: args[k] for k in ("blend_in", "blend_out", "armature", "name", "loop", "in_place") if k in args}
        try:
            result["clip"] = self._run_worker("clip_import", {**given, "path": str(made), "license_id": result["license"], "sources": [source]})
        except RuntimeError as exc:
            raise RuntimeError(f"The movement was made at {made}, but the character did not take it: {exc}") from exc
        return result

    @staticmethod
    def _sources_of(mesh: Path) -> list[dict[str, str]]:
        """What was recorded beside a file when it was exported or generated, if it is still the same file."""
        digest = sha256_file(mesh) if mesh.is_file() else ""
        for path in (mesh.with_suffix(mesh.suffix + ".provenance.json"), _record_path(mesh)):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                known = [dict(s) for s in record["sources"]]
                if digest == (record.get("asset_sha256") or known[0].get("sha256")):
                    if record.get("asset_sha256") and not record.get("commercial_safe"):
                        # What was said of the whole asset holds, whatever its parts are.
                        known.append({"kind": "external", "file": mesh.name, "license": str(record.get("license", "unknown"))})
                    return known
            except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
                continue
        return [{"kind": "external", "file": mesh.name}]

    def _handle_neural_pixel_match(self, args: dict[str, Any]) -> dict[str, Any]:
        picture = Path(str(args["reference_image"]))
        if not is_turned(picture):
            return self._run_worker("neural_pixel_match", args)
        with tempfile.TemporaryDirectory(prefix="meshmind_picture_") as folder:
            upright = Path(folder) / f"{picture.stem}.png"
            open_rgba(picture).save(upright)
            return self._run_worker(
                "neural_pixel_match", {**args, "reference_image": str(upright), "reference_name": picture.name}
            )

    def _handle_scene_import_mesh(self, args: dict[str, Any]) -> dict[str, Any]:
        """A mesh that neural_generate_asset wrote keeps its license, however it is imported."""
        for origin in ("sources", "source_kind", "script_sha256"):
            args.pop(origin, None)
        path = Path(str(args.get("path", "")))
        # Any record of the folder: the mesh may have been copied under another name.
        records = sorted(path.parent.glob("*.sources.json")) if path.is_file() else []
        digest = sha256_file(path) if records else None
        for record in records:
            try:
                sources = json.loads(record.read_text(encoding="utf-8"))["sources"]
                if sources[0]["sha256"] == digest:
                    args["sources"] = sources
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                continue  # not our file: the mesh stays external, with no known license
        return self._run_worker("scene_import_mesh", args)

    def _handle_neural_slice_prop_sheet(self, args: dict[str, Any]) -> dict[str, Any]:
        return slice_prop_sheet(
            Path(args["image_path"]),
            Path(args["output_dir"]),
            rows=int(args["rows"]),
            cols=int(args["cols"]),
            prefix=str(args.get("prefix", "SM_Prop")),
            padding_px=int(args.get("padding_px", 0)),
            names=[str(n) for n in args.get("names") or []],
        )

    def _handle_neural_perceptual_check(self, args: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for pair in (("reference_image", "rendered_image"), ("mesh_a_path", "mesh_b_path")):
            if bool(args.get(pair[0])) != bool(args.get(pair[1])):
                raise ValueError(f"{pair[0]} and {pair[1]} go together.")
        if not args.get("reference_image") and not args.get("mesh_a_path"):
            raise ValueError("Pass reference_image and rendered_image, or mesh_a_path and mesh_b_path.")
        if args.get("reference_image") and args.get("rendered_image"):
            out["image_similarity"] = check_image_similarity(
                Path(args["reference_image"]),
                Path(args["rendered_image"]),
            )
        if args.get("mesh_a_path") and args.get("mesh_b_path"):
            out["chamfer"] = compute_chamfer_distance(
                Path(args["mesh_a_path"]),
                Path(args["mesh_b_path"]),
                samples=int(args.get("samples", 4096)),
            )
        return out

    def _handle_sculta_prototype_to_blender(self, args: dict[str, Any]) -> dict[str, Any]:
        script_path = Path(args["script_path"])
        glb_out = Path(args["glb_out"])
        blend_out = Path(args["blend_out"])
        res = self.sculta.eval_script(
            script_path,
            glb_out,
            strict=bool(args.get("strict", True)),
            scene=bool(args.get("scene", True)),
        )
        if not res.ok or not res.output_path:
            raise RuntimeError(res.error or "Sculta prototype generation failed.")
        imp_data = self._run_worker(
            "scene_import_mesh",
            {
                "path": res.output_path,
                "blend_out": str(blend_out),
                "normalize_on_import": bool(args.get("normalize_on_import", True)),
                "pivot": str(args.get("pivot", "bottom_center")),
                "scope": str(args.get("scope", "asset")),
                "source_kind": "sculta",
                "script_sha256": res.script_sha256,
                "name": args.get("name"),
                "blend_in": args.get("blend_in"),
            },
        )
        return {
            "sculta_glb": res.output_path,
            "script_sha256": res.script_sha256,
            "blend_out": str(blend_out),
            "imported_objects": imp_data.get("imported_objects", []),
            "warnings": [*res.warnings, *imp_data.get("warnings", [])],
        }

    def _handle_asset_export(self, args: dict[str, Any]) -> dict[str, Any]:
        export_data = self._run_worker("asset_export", args)
        exported_path = Path(export_data["exported_path"])
        if args.get("roundtrip_verify", True):
            rt = self._verify_roundtrip(exported_path)
            expected = export_data.get("exported_meshes")
            if rt.get("ok") and expected is not None and rt["mesh_count"] != len(expected):
                rt = {**rt, "ok": False, "error": f"expected {len(expected)} mesh(es): {rt}"}
            export_data["roundtrip"] = rt
            if not rt.get("ok", False):
                raise RuntimeError(
                    f"Round-trip verification failed for {exported_path}: {rt.get('error', rt)}"
                )
        if args.get("write_provenance", True):
            sources = export_data.get("sources", [])
            said = {str(k): str(v) for k, v in dict(args.get("source_licenses") or {}).items()}
            for source in sources:
                # Completes what nobody had said. A known license, or the one of a generator, stays.
                if source.get("kind") in {"texture", "image", "clip"} and source.get("license", "unknown") == "unknown":
                    source["license"] = said.get(str(source.get("file")), "unknown")
            external = [s for s in sources if s.get("kind") == "external"]
            neural_sources = [s for s in sources if s.get("kind") == "neural"]
            # Nobody but the user knows the license of a file that came from outside, and a
            # restricted texture, picture or backend cannot be cleared by passing license_id here.
            unclear = [
                s for s in sources
                if s.get("kind") in {"texture", "image", "clip", "neural"}
                and (s.get("commercial_safe") == "false" or not is_commercial_safe(s.get("license", "unknown")))
            ]
            restricted = [s for s in unclear if s.get("kind") == "neural"]
            if restricted and not external:
                default_license = restricted[0].get("license", "unknown")
            elif external or unclear:
                default_license = "unknown"
            elif neural_sources:
                default_license = neural_sources[0].get("license", "MIT")
            else:
                default_license = "procedural-blender"
            notes = [
                f"Not cleared for commercial use because of the {s.get('kind')} '{s.get('file', '?')}': "
                f"license {s.get('license', 'unknown')}."
                + (" If you know it, export again with source_licenses." if s.get("license", "unknown") == "unknown" else "")
                for s in unclear
            ] + [
                f"Name the author of '{s.get('file', '?')}' ({s['license']}): {s.get('url', 'the page it came from')}."
                for s in sources
                if normalize_license(s.get("license", "")) in CREDIT_LICENSES
            ] + [
                f"'{s.get('file', '?')}' ({s['license']}) may be used inside the game, sold or not, but its file may not be passed on alone."
                for s in sources
                if normalize_license(s.get("license", "")) in NO_RESALE_LICENSES
            ]
            default_backend = (
                f"neural_{neural_sources[0].get('backend', 'unknown')}"
                if neural_sources and not args.get("backend")
                else str(args.get("backend", "procedural_blender"))
            )
            default_upstream = args.get("upstream_generator") or (
                neural_sources[0].get("backend") if neural_sources else None
            )
            default_version = f"blender-{export_data.get('blender_version', 'unknown')}"
            sidecar = write_provenance_for_asset(
                exported_path,
                profile=str(args.get("profile", "games_pc")),
                category=str(args.get("category", "prop_medium")),
                backend=default_backend,
                backend_version=str(args.get("backend_version", default_version)),
                license_id=str(args.get("license_id", default_license)),
                # license_id speaks for an imported external mesh. It cannot override a texture
                # or neural backend whose recorded license is restricted.
                commercial_safe=False if unclear else None,
                sources=sources,
                seed=args.get("seed", next((int(s["seed"]) for s in neural_sources if s.get("seed")), None)),
                notes=notes or None,
                upstream_generator=default_upstream,
                upstream_version=args.get("upstream_version"),
                upstream_script_sha256=args.get("upstream_script_sha256"),
            )
            export_data["provenance_path"] = str(sidecar)
        return export_data

    def _handle_asset_handoff(self, args: dict[str, Any]) -> dict[str, Any]:
        name, out = str(args["name"]), Path(args["output_dir"])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError("name takes letters, digits, _ and - only: it is the name of the files.")
        engines = list(dict.fromkeys(args.get("engines") or ["unity", "unreal"]))
        wrong = sorted(set(engines) - set(HANDOFF_ENGINES))
        if wrong:
            raise ValueError(f"Unknown engine: {', '.join(wrong)}. Use {', '.join(HANDOFF_ENGINES)}.")
        language = str(args.get("language", "en"))
        if language not in {"en", "pt"}:
            raise ValueError("language is en or pt.")
        pt = language == "pt"
        scene = {"blend_in": args["blend_in"], "object_names": args.get("object_names")}
        facts = self._run_worker("handoff_facts", {**scene, "textures_dir": str(out / "textures"), "mask_maps": "unity" in engines})
        levels = sorted({int(level[3:]) for part in facts["parts"] for level in part["triangles"]})

        lods = None
        if args.get("lods_report"):
            lods = json.loads(Path(args["lods_report"]).read_text(encoding="utf-8"))
            if lods.get("levels") != levels or lods.get("triangles_lod0") != sum(p["triangles"].get("LOD0", 0) for p in facts["parts"]):
                raise ValueError("lods_report is from another version of the model: run lod_compare again, or leave it out.")
        elif len(levels) > 1:
            lods = self._run_worker("lod_compare", {**scene, **{k: args[k] for k in CAMERA if k in args}, "output_dir": str(out / "lods")})

        # A prop made of parts gives one file per part, so that each gets its own LODs. A character is one file.
        groups = {name: args.get("object_names")}
        if facts["skeleton"] is None and len(facts["parts"]) > 1:
            groups = {p["name"]: [p["objects"][0]] for p in facts["parts"]}
        shared = {k: args[k] for k in ("license_id", "source_licenses", "category", "profile") if k in args}
        files: list[dict[str, str]] = []
        warnings: list[str] = []

        def export(path: str, engine: str, what: str, **more: Any) -> dict[str, Any]:
            made = self._handle_asset_export({**shared, "blend_in": args["blend_in"], "output_path": str(out / path), **more})
            files.append({"path": path, "engine": engine, "for": what, "sha256": sha256_file(out / path)})
            # What it says about the maps and the levels left out is in the document.
            warnings.extend(w for w in made["warnings"] if not w.startswith(("Exported LOD0 only", "FBX carries")))
            return made

        def what_for(texture: str) -> str:
            if texture.endswith("_MaskMap.png"):
                return "só para a Unity" if pt else "for Unity only"
            return "textura" if pt else "texture"

        every = "todos os níveis" if pt else "every level"
        glb = export(f"gltf/{name}.glb", "gltf", "ver e conferir; só o LOD0" if pt else "to view and check; LOD0 only", object_names=args.get("object_names"))
        for base, objects in groups.items():
            if "unity" in engines:
                export(f"unity/{base}.fbx", "unity", f"Unity, {every}", format="fbx", object_names=objects)
            if "unreal" in engines:
                own = next((p for p in facts["parts"] if p["name"] == base), None) if facts["skeleton"] is None else None
                for level in [int(k[3:]) for k in own["triangles"]] if own else levels:
                    clips = level == 0 and bool(facts["clips"] or facts["part_clips"])
                    export(
                        f"unreal/{base}_LOD{level}.fbx" if len(levels) > 1 else f"unreal/{base}.fbx", "unreal",
                        f"Unreal, LOD{level}" + ((", com as animações" if pt else ", with the animations") if clips else ""),
                        format="fbx", lods=f"lod{level}", clips=clips, textures=level == 0, object_names=objects,
                    )
        files += [{"path": f"textures/{x}", "engine": "all", "for": what_for(x), "sha256": sha256_file(out / "textures" / x)}
                  for x in sorted(p.name for p in (out / "textures").iterdir())]
        if lods and lods.get("contact_sheet") and Path(lods["contact_sheet"]).is_relative_to(out):
            files.append({"path": str(Path(lods["contact_sheet"]).relative_to(out)), "engine": "all",
                          "for": "os níveis lado a lado, no tamanho da troca" if pt else "the levels side by side, at the size of the switch",
                          "sha256": sha256_file(Path(lods["contact_sheet"]))})

        glb_path = out / f"gltf/{name}.glb"
        gate = self._handle_asset_validate({**scene, "glb_path": str(glb_path), **{k: args[k] for k in ("category", "profile", "tris_max", "part_limits") if k in args}})
        rig = inspect_rig(glb_path, humanoid=True, looping_clips=args.get("looping_clips"))
        if facts["skeleton"]:
            facts["skeleton"]["humanoid_missing"] = rig["humanoid_bones_missing"]
            torn = {i["object_name"] for i in rig["issues"] if i["code"] == "ANIM_LOOP_GAP"}
            loops = {c["name"]: c["checked_as_loop"] for c in rig["clips"]}
            written = {c["name"]: c["seconds"] for c in rig["clips"]}
            facts["clips"] = [
                {**c, "seconds": round(written[c["name"]], 2), "loop": None if c["name"] in torn else loops[c["name"]]}
                for c in facts["clips"] if c["name"] in written
            ]
        issues = [{k: i[k] for k in ("code", "severity", "message")} for i in [*(x for x in gate["issues"] if not x["code"].startswith(("RIG_", "ANIM_"))), *rig["issues"]]
                  if i["code"] != "RIG_HUMANOID"]
        record = json.loads(Path(glb["provenance_path"]).read_text(encoding="utf-8"))
        data = {
            "handoff_version": 1, "name": name, "category": str(args.get("category", "prop_medium")), "engines": engines, "files": files, **facts,
            "lods": lods and {k: v for k, v in lods.items() if k not in {"report", "contact_sheet", "reading"}},
            "quality": {
                "passed": bool(gate["passed"] and rig["passed"]),
                "issues": [i for n, i in enumerate(issues) if i not in issues[:n]],
                "not_checked": [*gate["metrics"].get("checks_not_run", []), *(x for x in rig["not_checked"] if x not in gate["metrics"].get("checks_not_run", []))],
                "opened_in_engine": False,
            },
            "license": {k: record.get(k) for k in ("license", "commercial_safe", "sources", "notes")},
            "notes": [str(x) for x in args.get("notes") or []], "normal_maps": "OpenGL (+Y)", "orm_channels": "R occlusion, G roughness, B metallic",
            "made_with": f"MeshMind {__version__}, Blender {facts['blender_version']}",
        }
        document = out / f"{name}.handoff.md"
        document.write_text(write_handoff(data, language), encoding="utf-8")
        document.with_suffix(".json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {
            "document": str(document), "data": str(document.with_suffix(".json")), "files": [f["path"] for f in files],
            "passed": data["quality"]["passed"], "issues": data["quality"]["issues"], "commercial_safe": record.get("commercial_safe"),
            "lods": lods and lods["switches"], "contact_sheet": lods and lods.get("contact_sheet"),
            "warnings": list(dict.fromkeys([*warnings, *((lods or {}).get("warnings", []))])),
        }

    def list_tools(self) -> list[dict[str, Any]]:
        return [spec for spec, _ in self._tools.values()]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        if name == "blender_exec_python":
            self.policy.require_exec_python()
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        _, handler = self._tools[name]
        return handler(dict(arguments or {}))

    def handle_jsonrpc(self, message: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return None

        method = message.get("method")
        msg_id = message.get("id")
        has_valid_id = (
            "id" in message
            and msg_id is not None
            and isinstance(msg_id, (str, int))
            and not isinstance(msg_id, bool)
        )

        # JSON-RPC 2.0 §4.1 & MCP specification: notifications carry no `id` (or use the
        # `notifications/*` namespace) and MUST NOT receive any response. Replying with
        # `{"id": null, ...}` causes strict MCP clients (e.g. Antigravity Go client) to
        # close the connection with `invalid request`.
        if not has_valid_id:
            return None
        if isinstance(method, str) and method.startswith("notifications/"):
            return None
        if not isinstance(method, str) or not method:
            if "result" in message or "error" in message:
                return None
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32600, "message": "Invalid Request: missing method"},
            }

        raw_params = message.get("params")
        params = raw_params if isinstance(raw_params, dict) else {}

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "meshmind", "version": __version__},
                },
            }
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"tools": self.list_tools()},
            }
        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            raw_args = params.get("arguments")
            tool_args = raw_args if isinstance(raw_args, dict) else {}
            try:
                output = self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(output, indent=2)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                # Intentional MCP protocol boundary: convert tool failures into a structured
                # ToolResult (`isError: True`) so the stdio server stays alive.
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                        "isError": True,
                    },
                }
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        for line in stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                stdout.write(json.dumps(resp) + "\n")
                stdout.flush()
                continue
            if isinstance(msg, list):
                batch_resp = [
                    r for item in msg if isinstance(item, dict)
                    if (r := self.handle_jsonrpc(item)) is not None
                ]
                if batch_resp:
                    stdout.write(json.dumps(batch_resp) + "\n")
                    stdout.flush()
                continue
            resp = self.handle_jsonrpc(msg)
            if resp is not None:
                stdout.write(json.dumps(resp) + "\n")
                stdout.flush()
