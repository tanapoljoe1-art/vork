TAKE — publish evaluated simulation outputs for playback

<!-- help-example publish -->
vork take publish SCENE --output FILE.vtake
<!-- /help-example -->
<!-- help-example export -->
vork take export FILE.vtake --output DIRECTORY
<!-- /help-example -->

Publish evaluates supported compute-driven triangle, point and instanced geometry,
volumes and implicit fields over the scene's render clock. Rigid takes keep the solver poses needed for each output frame and its shutter
endpoints. A frame between ticks keeps both surrounding poses so certified
interpolation can replay it. Use --ticks to keep every solver step for retiming
or tick-level analysis. Every solver step still contributes diagnostics.

Compact rigid columns keep a dense keyframe at least every 32 stored samples.
Each changed row stores a 16-bit signed difference from the preceding sample for each
32-bit component word, with a full-word escape for a difference outside the
range. A column seek reads one dense keyframe and its indexed patches. A fresh
keyframe bounds total patch bytes below one dense column and the patch count
at 31. Unchanged rows add no patch records. All stored components
replay bit for bit (zero position and rotation error). Playback holds the last
pose and warns when a request falls in an omitted interval.
Set render.duration to cover the motion you want to replay.
Pass the renderable scene JSON to publish. For a sim builder reply, first save its
scene member as a separate file beside the reply (vork help sim/rigid).
If a mesh runs skinning or morphs before compute, the producer must write
each recorded column that would otherwise come from native deformation.
Publish prints JSON with generation and, when a rigid island finished a tick without a
certificate, rigid_uncertified (ticks, seconds and bodies per solver) on stdout.
Progress and notices go to stderr.
The JSON footer index inside the .vtake references compact binary
rigid_interval_batches in the archive payload for degraded advances (ticks
where at least one island finished without a certificate; older archives store
inline rigid_intervals). Each entry names the solver and its outputs, the tick
at the end of the advance, and the degraded islands with their run-length
encoded member body IDs, uncertified_seconds and limiting_elements. Body IDs
follow the builder's body list, starting at zero. A limiting element may be a
collider row beyond that list. Callback notices are in simulation_notices. The
archive's last 16 bytes are the little-endian u64 footer offset and the
eight-byte version marker (VTAKE002 for compact rigid takes, VTAKE001 for
archives containing only dense columns from the original format).
At the end, stderr prints one take publish summary line. For each rigid solver
it gives the degraded seconds (time advanced after sweep exhaustion or a stalled
refinement), the longest degraded run and its body, the share of uncertified
advances (ticks that exhausted their sweep budget or failed and are drawn without
interpolation), the largest speed any body gained above its
lowest speed so far, and any initial overlaps. Bodies are named by their pieces
node and instance ID, colliders by their node. The index retains numeric body
IDs for lookup in the instance columns.
rigid_sweeps_exhausted summarizes each body's consecutive uncertified ticks when
the run ends. A run longer than one render frame produces a warning. The limiting
elements in the index can help identify initial overlaps or overly detailed
hulls. Lowering dt can also reduce them.

For point playback, bind the mesh node to this geometry:

<!-- help-example playback -->
    "spray_geometry": {
      "topology": "points",
      "take": "pour.vtake",
      "generation": "GENERATION_FROM_PUBLISH",
      "output": "spray",
      "attributes": {"POSITION": "positions"},
      "widths": "diameters",
      "ids": "point_ids"
    }
<!-- /help-example -->

The take path is relative to the scene JSON. Use the producer mesh node name
for output. Keep the producer's typed buffer declarations and capacities,
including indices for triangles and grid dimensions for implicit fields.
Remove the producer's status binding and simulation programs from the
playback scene. Each output holds its latest sample at the consuming node's
local time.

For compute-driven instancers (including counted particle instances and custom fixed-count or counted compute instancers), keep the producer mesh, its instances.attributes, and any instances.count or ids buffers. Set instances.take, generation and output as for rigid playback. The archive stores each recorded instance column (clipped to the live prefix when instances.count is present).

For rigid bodies, copy the renderable producer scene to play.json beside the
original. In each pieces mesh's instances block, set take to the archive path
relative to play.json, generation to the string printed by publish, and output
to the producer pieces node name. The sim reply lists these names in
result.added.pieces[].node.

For a playback-only scene, delete the simulation block, all programs with
schedule "simulation", and the materials that run them. This includes the rigid
solver's generated programs and materials (for example, run_wake_changes for
a solver named run). Remove or rewire any remaining passes
or tracks that use the deleted solver resources. Keep the render geometry,
render materials, and every buffer named by instances.ids or instances.attributes,
including POSITION (centre of mass), TRANSLATION, ROTATION, velocity and turn.
Keep their types and row counts. Unreferenced solver buffers may stay, including
the solver's temporary state and contact buffers.

<!-- help-reference -->
  vork check play.json
  vork render play.json --at 1 --out playback.png
<!-- /help-reference -->

For smoke, keep the generated volume node and its medium material and program.
In the playback copy, remove the simulation block, the programs with schedule
"simulation", and the materials that run those programs as above. Remove
tile_grid from the volume geometry. Add take, generation and output to that
same geometry entry.
For a smoke solver named fire with an archive beside play.json, add these
members to geometry.fire_volume:

    "take": "take.vtake",
    "generation": "GENERATION_FROM_PUBLISH",
    "output": "fire_volume"

Use the producer volume node's name for output. Keep topology "volume", the
existing attributes and their buffer declarations, and the node's transform
and material bindings. The take supplies the recorded sparse grids. The old
tile directory buffers can stay if nothing references them. Use std/path to
check and render the volume.

<!-- help-reference -->
  vork check play.json --profile std/path
  vork render play.json --profile std/path --at 1 --out smoke.png
<!-- /help-reference -->

Within a shutter, a certified interval interpolates the centre of mass and
turns the rotation by the recorded net turn, so a fast spin keeps its direction
and multi-sweep collision ticks blur smoothly. An interval with sweep exhaustion
or an uncertified contact path holds its preceding tick until the next committed
pose. Live and take rendering use the same rule.

Export writes Alembic Ogawa triangle/point geometry and OpenVDB fields to a new directory.
Implicit fields also export their zero surface as world-space Alembic meshes.
Use the directory as geometry.take to play the exported files in vork.
Sparse volumes export one OpenVDB file per sample. Each named channel retains its scalar or vector type and the recorded index-to-world transform. The exported directory supports the same volume playback binding.

`vork take export` refuses archives containing instance outputs (rigid bodies or counted-particle instances) or curve outputs; play those from the native .vtake archive. Export requires vork-take-io beside vork or selected with VORK_TAKE_IO.

Read committed rigid events with `vork take events FILE.vtake --generation GEN --solver NAME`.
The command emits one JSON object per line. Python reads the same rows with
`vork.take.events(file, generation=gen, solver=name)`. TypeScript uses
`for await (const event of vork.take.events(file, {generation, solver}))`.
A recorded quiet solver yields zero rows. A missing stream or generation mismatch raises an error.
Each row identifies the two endpoints, tick, offset within the tick and scene time in seconds.
The world-space point, unit normal and impulse on B locate the effect. Breaks also carry angular impulse.
The break normal is approximate. It points between the two centres and can differ from the fracture-face normal.
An unnamed body's `{"id":17}` identifies the stable instance in that solver generation's piece receipt.
