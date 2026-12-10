ASK
vork ask SCENE|- QUESTIONS|- [--set camera=NAME]
JSON lists in/out (same order). Use '-' for either SCENE or QUESTIONS to read stdin.
If any question fails, the command reports the failure and writes no answer list.
at gives scene seconds or a list with one answer per time.
{"clip":"info"} reads the 3D or canvas clip's duration, fps, resolution, frame_count,
first_frame, last_frame and exact frame_duration in seconds. See vork help session --all.
Canvas nodes support transform, bounds and screen in output pixels.
node + read: transform|bounds|screen|rig. Masks/clips/filters refuse dependent
canvas bounds/screen. In 3D, instance picks a copy for transform, bounds or screen.
For screen, camera picks the view. screen returns
projected bounds and inside (fraction in frame; ignores occlusion).
<!-- help-example rig -->
{"node":"walker","read":"rig","at":0.5} reads native or imported 3D IK.
<!-- /help-example -->
Each answer lists the owner's rig records in authored order. Each row gives
name (null if unnamed), ik (authored joint selectors), weight (sampled), reached
and miss_distance. The distance is in world metres between the tip and the
evaluated target origin at full effort, before weight blending and later rig
records. reached is true at or below 0.001 m, including during a partial-weight
fade if the full solve reaches. Both reach fields are null for disabled,
invalid, absent-input or degenerate solves. A node with no rig records gives [].
Omit at for time zero. A list-valued at returns one record array per time.
Use the rig owner's node without instance. Canvas nodes have no rig read.
See vork help ask --all for the flat-floor recipe.
material + read: inputs returns evaluated inputs by name, including defaults, at
scene time (default 0). For example:
<!-- help-example material -->
  vork ask scene.json '[{"material":"bread_crumb","read":"inputs","at":[0,3.5,7]}]'
<!-- /help-example -->
Values use the units in vork help materials and the program's input declarations.
Image references include image, channel and color_space, plus any binding factor
or attribute. A null channel leaves channel selection to the program. A null
color_space uses image metadata or the format default. Buffer and other resource
inputs name their sources. Bundled view LUTs name their library program and any
output display or luminance settings needed to select the LUT.
Shading-point values such as the unperturbed normal
are marked per_shading_point. Noise and other expressions inside the shader
are evaluated when shading the surface, outside the material input table.
image + read: info.
{"asset":"model.glb","read":"info"} reads glTF/GLB, FBX, USD, SPZ or Gaussian PLY on the CPU.
Use an asset node's file path, or any path relative to SCENE (absolute paths work).
For a bare file in a POSIX shell, run this from its directory.
<!-- help-example asset-info -->
  printf '%s\n' '{"version":2,"nodes":[]}' | vork ask - '[{"asset":"model.glb","read":"info"}]'
<!-- /help-example -->
materials[].base_color_factor is the imported material's linear RGBA multiplier for
base color, before textures and scene overrides. It defaults to [1,1,1,1].
materials[].has_textures flags a texture on any supported material socket.
For FBX, the factor comes from the converted material.
USD materials with textures also list `texture_coordinates` by socket.
Each entry identifies the primvar, authored constant, or fallback in USD's
bottom-left texture coordinate convention.
Read bounds.vork for imported geometry and bounds.asset for geometry in the asset frame.
Each is [min,max] in the rest pose, or null for empty bounds.
For FBX, both bounds are in vork's frame (metres, +Y up): the importer converts FBX units
and axes on read, so source_to_vork is identity. Node bounds include descendants
before scene placement and overrides. See vork help nodes for override keys.
import_convention describes the import frame (+Y up, +Z front, metres), or null
for Gaussian captures. source_to_vork is a column-major matrix. Check the model's
actual facing in a previs render.
Counts sum distinct imported meshes and their vertices
after flat-normal generation. Instances count mesh placements (one per capture).
Clip durations are in seconds from zero. Node rows include file and parent indices and
a column-major transform from node-local coordinates to the vork import frame.
primitive_materials lists each primitive's material before scene overrides. Match mesh
to nodes[].mesh and material to materials[].index. A null material selects the default.
Rows are ordered by mesh, then by primitive (its zero-based index within the mesh).
FBX uses indices from the converted document. Shared meshes appear once.
primitive_material_count includes rows beyond the limit. Gaussian captures have zero rows.
Full totals and overall bounds are always returned. Lists show up to 1024 entries
each. Long names and warning details are shortened.
<!-- help-example text-size -->
{"text":"title","read":"size"}: canvas layout box, line_count, lines with
<!-- /help-example -->
advance/baseline in local pixels.
<!-- help-example path-length -->
{"path":"curve","read":"length"}: canvas length in local units, ignores pathLength.
<!-- /help-example -->
3D: field names a path; buffer accepts optional range [first,count] or read count.
A buffer in simulation.state is read from the simulation at each at time: vork runs
it on the GPU from the nearest checkpoint, then copies just the range back
(a dense grid element is x + nx*(y + ny*z); a library solver's help gives the
element order of its buffers). Count is the visible element count.
<!-- help-reference -->
  vork ask ink.json '[{"buffer":"ink_stats","at":[1.5,3]}]'
<!-- /help-reference -->
Buffers that frame or install programs write refuse.
A node's tool data reads back with {"field":"nodes.NAME.extras"}.
{"ray":{"origin":[0,1,5],"direction":[0,0,-1],"max_distance":100},"at":0.5} casts a
world ray (metres; any nonzero direction; max_distance optional) at scene time at.
It answers the nearest drawn triangle as {node, point, normal, distance}, adding
instance for an instanced mesh, or null for no hit. normal is the unit geometric
normal facing the origin. Imported nodes answer as asset/name; unnamed nodes as null.
Hidden or inactive subtrees, cameras, lights and empty nodes are never hit; per-ray
visibility flags do not apply. Curves, points, implicit fields, volumes and Gaussian
splats refuse when they could be nearer than the triangle hit.
audio names a subtree; window [start,end) seconds required; at offsets it
(default 0). Omit read for 48 kHz stereo samples. file writes WAV or analysis
JSON; requires one at time.
read loudness: rms, peak, rms_dbfs, peak_dbfs (silence: null dBFS; no LUFS/true peak).
read spectrum: Hann-windowed mono average; magnitudes and frequency_step in Hz.
<!-- generated-limits:start -->
Spectrum window: 4..65536 power-of-two samples at 48000 Hz.
Simulated buffer reads: at most 262144 values per batch (elements x components x times,
2 per count answer); a buffer that grows is charged its grown length, so read a
range of a growing buffer.
<!-- generated-limits:end -->

Inside a composited canvas group, path length and text size use the child's local
geometry. Transform includes the group's placement. Bounds and screen that depend
on a group compositor report its name because its shader can move or replace pixels.

Use the same node name for a 3D node inside a canvas world. Transform and bounds
use the owning world's coordinates in metres. Screen uses the world's camera and
the canvas placement, returning a geometric box in output pixels and depth in
metres. Inside measures the fraction of the projected footprint that survives
both the camera's capture rectangle and the canvas output edges. Times follow
the clocks of the enclosing pictures. Transform and bounds also work in worlds
nested through a canvas texture. A texture has no unique screen placement.
A clip, mask, filter or compositor on the picture's path can prevent a screen read.

<!-- all -->
## Clear a flat floor after retargeting

For a steady error, measure the sole deficit once and lift the character by that
amount. Use the motion root when shot placement must stay fixed.

For a changing deficit, make a measurement copy of the scene next to the original
so relative asset paths still resolve. Set the foot-plant weights to zero and
remove their weight tracks from that copy. Choose heel and toe points in the
local frames of the joints that carry them, with the shoe thickness included.
Use scene seconds across the section you want to bake. For an imported walker,
the read names may be `walker/root` and `walker/foot.L`, while the track path
for hips is `["nodes","walker","nodes","hips","translation"]`.

<!-- help-example floor-bake -->
```python
import json
import subprocess

import numpy as np


def transforms(scene, nodes, times):
    questions = [{"node": n, "read": "transform", "at": times} for n in nodes]
    reply = subprocess.run(["vork", "ask", str(scene), "-"],
                           input=json.dumps(questions), text=True,
                           capture_output=True, check=True)
    return {n: np.asarray(rows).reshape(-1, 4, 4).transpose(0, 2, 1)
            for n, rows in zip(nodes, json.loads(reply.stdout))}


def floor_layer(unplanted, parent, sole_points, root_path, times, height=0):
    # sole_points maps node names to lists of joint-local [x, y, z] points.
    worlds = transforms(unplanted, [parent, *sole_points], times)
    lowest = np.full(len(times), np.inf)
    for node, points in sole_points.items():
        matrix = worlds[node]
        y = matrix[:, 1, :3] @ np.asarray(points).T + matrix[:, 1, 3, None]
        lowest = np.minimum(lowest, y.min(axis=1))
    upward = np.zeros((len(times), 3, 1))
    upward[:, 1, 0] = np.maximum(0, height - lowest)
    delta = np.linalg.solve(worlds[parent][:, :3, :3], upward)[:, :, 0]
    return {"blend": "combine", "tracks": [{
        "path": root_path, "keys": [[t, d.tolist()] for t, d in zip(times, delta)]
    }]}
```
<!-- /help-example -->

Append this one translation layer to the original scene, with the authored
plants restored. Keys hold their endpoints, so include zero-offset keys where
the correction should end. Read the final sole transforms halfway between
keys, including during lift-off and fades. Refine the bake times where needed.
If a plant places the sole underground, raise its world-space ankle goal until
the goal's height plus the sole's vertical offset clears the floor. Ask for
`rig` to check whether the goal is reachable and sample the blended foot again.
Re-bake after retarget or timing edits.
