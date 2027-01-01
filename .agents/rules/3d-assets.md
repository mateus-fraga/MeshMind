---
description: Working with 3D assets made by MeshMind
globs: "**/*.sculta, **/*.blend, **/*.glb, **/*.fbx, **/*.provenance.json"
---

# 3D assets

- New asset: `meshmind-asset` leads and calls the others. Existing mesh: `meshmind-finish`. Only the shape: `meshmind-shape`. Into Unity: `meshmind-unity`. Character, creature, clothes or moving parts: `meshmind-character`. A rig that bends badly: `meshmind-rig-check`.
- Before modeling, ask for what is missing: where it will be used, how it should look, the texture of each material and which parts are separate.
- Show the user the shape before spending time on UV and bake. In a `.sculta` script, name every part that must exist: a list, or a name that starts with `_`, is left out.
- `.blend`, `.glb` and `.fbx` are binary: change them with the MeshMind tools, never as text.
- Do not edit `.provenance.json` by hand. A mesh from outside is not cleared for commercial use until its license is given in `license_id`.
- One AI model on the video card at a time. Before opening one, look at `gpu_status`. If an agent, another conversation or the user has one open, wait for it to end.
- An asset is ready when `asset_validate` passed on the exported file, not when the export ended.
