"""MCP contracts of the tools for characters, clothes, clips and moving parts."""

from __future__ import annotations

from typing import Any

TEXT = {"type": "string"}
NUMBER = {"type": "number"}
POINT = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
NAMES = {"type": "array", "items": {"type": "string"}}
SCENE = {"blend_in": TEXT, "blend_out": TEXT}
VIEWS = {
    "output_dir": TEXT,
    "mode": {"type": "string", "enum": ["lit", "clay", "normals", "culling_magenta"], "default": "clay"},
    "resolution": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
}
TEMPLATE = {
    "type": "string",
    "enum": ["biped", "quadruped", "bird", "chains"],
    "default": "biped",
    "description": "biped: arms and legs, on the whole foot or on the toes. quadruped: four legs. bird: legs without arms; "
    "wings are chains. chains: no body, for a snake, a rope or a tentacle.",
}
LANDMARKS = {
    "type": "object",
    "additionalProperties": POINT,
    "description": "World points in meters, only those to correct: hips, chest, neck, head, head_top, shoulder_l, elbow_l, "
    "wrist_l, hand_l, thigh_l, knee_l, ankle_l, ball_l, toe_l. The right side mirrors the left; pass _r when it differs. "
    "On the toes, ankle_l is the raised heel. The character looks to -Y and its left is +X.",
}
FACE_POINTS = {
    "type": "object",
    "additionalProperties": POINT,
    "description": "World points in meters: mouth_front, mouth_corner_l, mouth_corner_r; eye_l_inner, eye_l_outer, eye_l_top, eye_l_bottom and "
    "the same for eye_r. Optional: mouth_line_1, mouth_line_2... where the lips curve between those, jaw_hinge, chin. One side alone is mirrored. "
    "Its left is +X.",
}
ALLOW_OUTSIDE = {**NAMES, "description": "Landmarks or chains that may be outside the body, because there is no mesh there. Only what the user agreed to."}
CHAINS = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": TEXT, "points": {"type": "array", "items": POINT, "minItems": 2}, "bones": {"type": "integer"},
            "parent": TEXT, "mirror": {"type": "boolean"},
        },
        "required": ["name", "points"],
    },
    "description": 'Rows of bones: tail, ears, jaw, fingers, wings, skirt, rope. {"name": "Ear", "points": [base, tip], '
    '"bones": 2, "parent": "Head", "mirror": true} makes Ear01_L to Ear02_R. The parent of a mirrored one is the _L bone.',
}

# (name, description, properties, required, changes the scene)
TOOLS: tuple[tuple[str, str, dict[str, Any], list[str], bool], ...] = (
    (
        "rig_landmarks",
        "Guess where the joints of a character are and render them inside the body, before making the skeleton. Correct "
        "the points that are out of place and call again. Changes nothing in the file.",
        {**VIEWS, "blend_in": TEXT, "object_names": NAMES, "template": TEMPLATE, "landmarks": LANDMARKS, "chains": CHAINS,
         "angles_deg": {"type": "array", "items": {"type": "number"}, "description": "270 is the front, 0 the left side."}},
        ["output_dir", "blend_in"], False,
    ),
    (
        "mesh_rebuild",
        "Make one closed body from a torn mesh, such as the draft of an AI model: closes holes, sets apart parts that only "
        "touch (a hand and the thigh, the tail and a leg) by the skeleton, takes off fused tufts of fur, and reduces. No AI. "
        "Call rig_landmarks first and pass the same points, with the tail in chains. The old mesh stays as <name>_High, to "
        "bake color and relief from. The new one has no UV and no skeleton.",
        {**SCENE, "object_name": TEXT, "template": TEMPLATE, "landmarks": LANDMARKS, "chains": CHAINS, "allow_outside": ALLOW_OUTSIDE,
         "target_tris": {"type": "integer", "default": 15000},
         "tufts_off_m": {"type": "number", "default": 0, "description": "Takes off what is thinner than twice this: 0.022 for the fur of a 1.8 m character. 0 keeps everything. Hands, feet and face always stay."},
         "keep_bones": {"type": "array", "items": TEXT, "description": "Thin parts that stay when tufts go: [\"Ear_L\", \"Ear_R\"]."},
         "keep": {"type": "array", "items": {"type": "object", "properties": {"center": POINT, "radius": NUMBER, "mirror": {"type": "boolean", "default": True}}, "required": ["center", "radius"]},
                  "description": "Balls where thin parts stay: horns, a jewel, glasses."},
         "separate": {"type": "boolean", "default": True, "description": "false keeps together parts that touch."},
         "voxel_m": {"type": "number", "description": "Smallest detail. Default: size / 340."}},
        ["object_name", "blend_in", "blend_out"], True,
    ),
    (
        "rig_create",
        "Create the skeleton and the weights of a character or creature, at most 4 bones per vertex. No AI. Call "
        "rig_landmarks first, and rig_pose_test after. Before LODs. It stops, and makes nothing, when a point is outside the body.",
        {**SCENE, "object_names": NAMES, "name": TEXT, "template": TEMPLATE, "landmarks": LANDMARKS, "chains": CHAINS, "allow_outside": ALLOW_OUTSIDE,
         "rigid": {"type": "object", "additionalProperties": TEXT, "description": 'Meshes that follow one bone without bending: {"SK_Eyes": "Head"}.'},
         "replace": {"type": "boolean", "default": False, "description": "Throw away the skeleton the mesh already has."}},
        ["blend_in"], True,
    ),
    (
        "face_landmarks",
        "Close-ups of the face, to mark the mouth and the eyes before face_create. Read the pixel of each point in the pictures and "
        "pass it in picks: the tool finds the place on the skin. It draws the points and, in orange, the line where the mouth will be cut.",
        {"blend_in": TEXT, "object_name": TEXT, "output_dir": TEXT, "points": FACE_POINTS,
         "picks": {"type": "array", "items": {"type": "object", "properties": {"name": TEXT, "angle": NUMBER, "at": {"type": "array", "items": NUMBER, "minItems": 2, "maxItems": 2}}, "required": ["name", "angle", "at"]},
                   "description": "Pixels in the picture of that angle (270 front, 0 its left side, 180 its right side, 315 between), from the top left corner: {\"name\": \"mouth_front\", \"angle\": 270, \"at\": [418, 690]}. Needs the center and size_m of the call that made the picture."},
         "center": POINT, "size_m": NUMBER, "resolution": {"type": "integer", "default": 800},
         "angles_deg": {"type": "array", "items": {"type": "integer"}, "default": [270, 0, 180, 315]},
         "eye_objects": {**NAMES, "description": "Eyes that are meshes of their own."}},
        ["blend_in", "object_name", "output_dir"], False,
    ),
    (
        "face_create",
        "Give a closed face a mouth that opens, with an inside, gums, teeth and tongue, and eyelids that blink, with bones and blend shapes for "
        "speech and mood. For a muzzle or a flat face. No AI. The first call only shows the line of the cut: nothing is made until the "
        "user agrees and approved is true. After rig_create and the bake, before fur and LODs.",
        {**SCENE, "object_name": TEXT, "output_dir": TEXT, "points": FACE_POINTS,
         "approved": {"type": "boolean", "default": False, "description": "true only after the user saw the picture of the line and agreed."},
         "mouth": {"type": "boolean", "default": True}, "eyelids": {"type": "boolean", "default": True},
         "teeth": {"type": "string", "enum": ["canine", "flat", "none"], "default": "canine", "description": "canine: fangs, for wolves, foxes, cats. flat: people and plant eaters."},
         "speech": {"type": "string", "enum": ["basic", "15", "none"], "default": "basic", "description": "basic: 4 mouths. 15: the full set of visemes."},
         "speech_prefix": {"type": "string", "default": "viseme_", "description": "Names of the 15. \"vrc.v_\" for VRChat."},
         "moods": {"type": "boolean", "default": True},
         "open_deg": {"type": "number", "description": "How far the jaw opens in the widest mouth. Default: by the size of the mouth."},
         "head_bone": TEXT, "armature": TEXT, "eye_objects": {**NAMES, "description": "Eyes that are meshes of their own: they get the eye bones."},
         "segments": {"type": "integer", "default": 14},
         "angles_deg": {"type": "array", "items": {"type": "integer"}, "default": [315]}, "mode": {"type": "string", "enum": ["lit", "clay", "normals"], "default": "lit"}},
        ["blend_in", "object_name", "points", "output_dir"], True,
    ),
    (
        "rig_rename_bones",
        "Rename the bones of a skeleton from outside, with its weights and clips. With an empty names it only lists them, "
        "with parent and position.",
        {**SCENE, "armature": TEXT, "names": {"type": "object", "additionalProperties": TEXT}},
        ["blend_in", "names"], True,
    ),
    (
        "rig_transfer_weights",
        "Make clothes, hair or accessories follow the body: copy the weights of the nearest skin and fill the rest smoothly.",
        {**SCENE, "body": TEXT, "object_names": NAMES,
         "rigid": {"type": "boolean", "default": False, "description": "Each loose piece moves whole: buttons, buckles, armor plates."},
         "max_distance_m": NUMBER, "max_angle_deg": {"type": "number", "default": 35}},
        ["blend_in", "body", "object_names"], True,
    ),
    (
        "rig_pose_test",
        "Bend the character in extreme poses, measure torn edges, lost volume and cloth that went under the skin, and render "
        "a sheet. Changes nothing in the file.",
        {**VIEWS, "blend_in": TEXT, "armature": TEXT, "object_names": NAMES, "body": TEXT,
         "garments": {**NAMES, "description": "Clothes to compare with body. Default: those made by garment_from_body."},
         "poses": {"type": "array", "items": {"type": "string", "enum": [
             "rest", "arms_up", "arms_crossed", "elbows_bent", "squat", "stride", "twist", "fist", "chains_up", "chains_side"]}},
         "clip_depth_m": {"type": "number", "default": 0.002}, "angles_deg": {"type": "array", "items": {"type": "number"}}},
        ["output_dir", "blend_in"], False,
    ),
    (
        "garment_from_body",
        "Make a garment from the skin it covers: cut, pushed outward, with an edge, and already with weights. A good base "
        "for shirts, trousers, gloves, socks and simple coats. Collars, pockets and folds are modeled after it.",
        {**SCENE, "body": TEXT, "name": TEXT,
         "bones": {**NAMES, "description": "What it covers. UpperArm means both sides, Tail the whole chain."},
         "cuts": {
             "type": "array",
             "items": {"type": "object", "properties": {
                 "bone": TEXT, "at": NUMBER,
                 "axis": {"type": "string", "enum": ["x", "y", "z"]}, "min": NUMBER, "max": NUMBER, "both_sides": {"type": "boolean"}}},
             "description": 'Where hems and cuffs end, straight. Across a limb, on both sides: {"bone": "UpperArm", "at": 0.8} is a short '
             'sleeve, {"bone": "LowerLeg", "at": 0.9} a trouser leg. Across the body, in meters: {"axis": "z", "min": 0.95} is a hem.',
         },
         "offset_m": {"type": "number", "default": 0.008, "description": "Gap to the skin: 0.005 tight, 0.015 loose, 0.03 a coat."},
         "thickness_m": {"type": "number", "default": 0.003}, "loosen": {"type": "integer", "default": 10, "description": "More hides the muscles under it."},
         "layer": {"type": "integer", "default": 1}, "material_name": TEXT, "color": POINT},
        ["blend_in", "body", "name", "bones"], True,
    ),
    (
        "body_hide_covered",
        "Split the skin that an outfit covers into an object of its own, for the game to turn off with the outfit. Keeps a "
        "strip near the hems, and the shading at the border. Run it on the final body, once for each piece that comes off, with "
        "its own hidden_name.",
        {**SCENE, "body": TEXT, "garments": NAMES, "hidden_name": TEXT, "reach_m": {"type": "number", "default": 0.08},
         "margin_faces": {"type": "integer", "default": 2}},
        ["blend_in", "body", "garments"], True,
    ),
    (
        "fur_tufts",
        "Solid tufts of fur over the body, for the outline: tail, cheeks, chest, elbows. They follow the skeleton and take "
        "the color of the skin under the root. Makes its own LODs, with fewer and larger tufts.",
        {**SCENE, "body": TEXT, "name": TEXT, "bones": NAMES, "length_m": {"type": "number", "default": 0.05},
         "spacing_m": {"type": "number", "default": 0.02}, "width_m": NUMBER, "lift_deg": {"type": "number", "default": 30},
         "direction": {**POINT, "description": "Default: along the bone, as fur grows. Given for the left side; the right one mirrors it."},
         "near": {
             "type": "array",
             "items": {"type": "object", "properties": {"center": POINT, "radius": NUMBER, "mirror": {"type": "boolean", "default": True}}, "required": ["center", "radius"]},
             "description": "Only inside these balls, for a part of what the bone covers: the cheeks, and not the whole Head.",
         },
         "avoid": {**NAMES, "description": "Clothes: no fur under them."}, "tris_max": {"type": "integer", "default": 5000},
         "lods": {"type": "array", "items": {"type": "number"}, "description": "[1, 0.5, 0.25]"}, "seed": {"type": "integer", "default": 0},
         "material_index": {"type": "integer", "description": "Default: the material of the skin under each tuft."}},
        ["blend_in", "body", "name", "bones"], True,
    ),
    (
        "clip_create",
        "Write a clip from a few poses, as turns of bones about the world axes. For idles, tails, ears, wings and simple "
        "movements of any creature. No AI.",
        {**SCENE, "armature": TEXT, "name": TEXT, "loop": {"type": "boolean", "default": False},
         "base": {"type": "object", "additionalProperties": POINT, "description": 'Turns that every key has, unless it says another for that bone. Arms down from a T-pose: {"UpperArm_L": [0, 70, 0], "UpperArm_R": [0, -70, 0]}.'},
         "keys": {
             "type": "array", "minItems": 2,
             "items": {"type": "object", "properties": {
                 "time": {"type": "number", "description": "Seconds."},
                 "turns": {"type": "object", "additionalProperties": POINT, "description": 'Degrees about X, Y and Z: {"Tail01": [0, 0, 25]}. +X leans a standing body forward.'},
                 "moves": {"type": "object", "additionalProperties": POINT, "description": 'Meters: {"Hips": [0, 0, -0.02]}.'}}, "required": ["time"]},
             "description": "A key without turns is the base, or the rest pose without one. With loop, the last key repeats the first."}},
        ["blend_in", "name", "keys"], True,
    ),
    (
        "clip_import",
        "Bring a movement from a BVH, GLB or FBX file, made for another skeleton, to this character. Matches the bones by what "
        "they are, scales the steps, and makes tail and ears follow late.",
        {**SCENE, "path": TEXT, "armature": TEXT, "name": TEXT, "source_clip": {**TEXT, "description": "When the file has several."},
         "loop": {"type": "boolean", "default": False},
         "start": {"type": "number", "description": "Seconds: use only from here."}, "end": NUMBER,
         "cycle": {"type": "boolean", "default": False, "description": "Find the two steps that repeat best in a long walk or run, straighten them and loop them."},
         "straighten": {"type": "boolean", "default": False, "description": "Turn a winding path into a straight one."},
         "in_place": {"type": "boolean", "default": False, "description": "The game moves the character, not the clip."},
         "follow_through": {"type": "boolean", "default": True, "description": "Tail, ears and other chains swing. Turn it off when the engine has springs for them."},
         "bone_map": {"type": "object", "additionalProperties": TEXT, "description": "For names it does not recognize: your bone to theirs."},
         "license_id": {**TEXT, "description": "License of the clip: cc0, own-work... Without it the asset is not cleared for sale."},
         "source_url": TEXT},
        ["blend_in", "path", "name"], True,
    ),
    (
        "clip_preview",
        "Render frames of a clip side by side, to look at the movement. Changes nothing in the file.",
        {**VIEWS, "blend_in": TEXT, "clip": TEXT, "object_names": NAMES, "frames": {"type": "integer", "default": 8},
         "angle_deg": {"type": "number", "default": 0, "description": "0 is the side, 270 the front."}},
        ["output_dir", "blend_in", "clip"], False,
    ),
    (
        "part_set_joint",
        "Make a rigid part of an object move: put its pivot on the hinge, rail or axle, hang it from its parent, and record "
        "the axis and the limits for the programmer. Doors, lids, drawers, wheels, levers. Not for a mesh that bends.",
        {**SCENE, "object_name": TEXT, "parent": TEXT, "type": {"type": "string", "enum": ["hinge", "slide", "spin"]},
         "axis": {"type": "string", "enum": ["x", "y", "z"]},
         "min": {"type": "number", "default": 0}, "max": {**NUMBER, "description": "Degrees for hinge, meters for slide. A lid hinged at the back opens with min -100, max 0 about x."},
         "pivot": {"description": 'A point [x, y, z] in meters, "center", or the sides of the part, such as "max_y min_z" for the back lower edge.'},
         "clip": {**TEXT, "description": "Also write a clip, from where the part rests to its far limit. Parts with the same clip name move together."},
         "seconds": {"type": "number", "default": 1}},
        ["blend_in", "object_name", "type", "axis"], True,
    ),
)
