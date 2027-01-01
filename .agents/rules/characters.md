---
description: Characters, creatures and parts that move
globs: "**/SK_*"
---

# Characters and parts that move

- `meshmind-character` has the method and the research: body, budget, skeleton, clothes, fabric, fur, clips, moving parts. It serves any animal, style and engine: ask, never assume one.
- The number of triangles is agreed with the user and may change during the work, always out loud. Pass it in `tris_max` and `part_limits`. Never raise it to make the gate pass.
- Tell apart what a source says, what was measured and what is only a suggestion. The references mark each one.
- At most 4 bones per vertex, weights adding up to 1, one root, scale 1, and every left bone with its right one: `rig_inspect` checks it in the GLB.
- Clothes, body and clips share the same skeleton and the same rest pose.
- A rigid part that moves is a separate object with the pivot where it turns, not a bone.
- Order: body, texture, skeleton, poses, clothes, fur, clips, hidden skin, LODs. Each copies the one before, so a bad shoulder is corrected before dressing.
- After `rig_create`, always `rig_pose_test`, and open the sheet. After `clip_import`, always `clip_preview`.
- A point of the skeleton outside the body stops `rig_create`. Show the picture and correct it with the user. `allow_outside` is only for a part without a mesh, and after the user agrees.
- `face_create` with `approved: true` only after the user saw the picture of the line and said yes in the chat.
- Only what allows personal and commercial use goes in: clips, meshes, textures and models. Pass `license_id`.
- One AI model on the video card at a time: look at `gpu_status`, wait for the one that is open to end, and use `run_prefix` for those without a MeshMind tool.
- Numbers do not show how a body bends. Without somebody looking at the poses, write "not checked".
