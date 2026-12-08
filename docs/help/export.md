EXPORT — evaluated glTF 2.0 assets and native animation (0.5)

vork export SCENE --out ASSET.glb|ASSET.gltf [--root NODE]
            [--at SECONDS] [--frame-start FRAME] [--frame-end FRAME]
            [--allow-loss CODE]...

Default: whole-scene snapshot at zero. --at takes seconds (numeric or rational);
--root selects a subtree in evaluated world placement. Either inclusive frame
endpoint produces one clip at scene FPS. Missing endpoints use zero/last frame.
--at conflicts with ranges. Clip time starts at zero; the report lists source
frames. Native triangles and skin/TRS need no camera or GPU.

Select a rigged imported character with `--root NAME` to bake its solved joint
rotations and morph weights. The result retains the source mesh and skin.
Use a character without material or imported-node overrides or authored
children. A frame range samples placement, the character's own clips, IK and
retargeted motion as LINEAR keys and requires --allow-loss animation_resampling.
Visibility, matte and light-link losses apply to ancestors as well.

Animation, geometry, materials, loss codes and SDK calls: vork help export --all.
<!-- all -->
Animation preserves native joint nodes, inverse bind matrices, JOINTS_0 and all
four WEIGHTS_0 influences over rest geometry. External joints and their ancestors
are included as transform dependencies for subtree skins; unrelated object
payloads outside the selection are omitted. Flat skinned meshes
omit NORMAL so shading remains flat after deformation. More influence sets,
morphs, post-skin compute/subdivision/displacement and imported asset expansion in clips
remain refused; influences are never silently truncated.

Uncomplicated single-layer LINEAR/STEP TRS preserves source breakpoints and
interpolation. Layered, aimed, Euler-interpolated and cubic motion samples the
renderer evaluator at source frames, retains quaternion sign continuity and
requires --allow-loss animation_resampling: between-frame motion may differ. No error-bounded key reduction.
Cameras and punctual lights animate through node TRS. Core glTF cannot animate
optics, light intensity, visibility, materials or layer policy; keyed properties
outside TRS/layer weights refuse in clips. No animation pointer extension.
<!-- generated-limits:start -->
Above 100001 source frames or 1000000 node samples, reduce the range or subtree.
<!-- generated-limits:end -->

Native triangles and standard shapes preserve hierarchy, mesh sharing, material
ranges, normals, UVs and authored tangents. When nodes reference the same unskinned
geometry with different materials, GLB and glTF store the vertex data and each
index range once. Each material combination gets a mesh whose primitives reference
those same accessors and bind the materials in the node's slot order. For example,
twelve colors on one sphere use one copy of the sphere data and twelve mesh
definitions. Matching bindings reuse the mesh definition too. Separate geometry
IDs and skinned meshes retain their own encoding. In the export report, vertices
and triangles count each mesh definition. `buffer_bytes` counts binary storage.

Static snapshots include rigid imported triangle hierarchies with their source materials
and textures. Repeated placements of a source share its glTF meshes. Asset material
and imported-node overrides require a separate bake.

Static instance TRS columns become
nodes sharing meshes; zero-scale instances stay hidden. Live counts, time-offset
instances and compute-written columns are refused. Nonwhite native unbound
colors are preserved as _VORK_COLOR_0. All-white native vertex colors are omitted.
Static curves use their authored basis and widths in a triangle approximation.
Use --allow-loss curve_tessellation to accept the approximation.
std/openpbr core factors and still base-color/emission PNGs are supported.
Metallic/roughness images pack into G/B; sizes and samplers must match. Normal
images require authored tangents. HDR emission factors and clearcoat use required
Khronos material extensions.
OpenPBR and glTF BRDFs can produce different highlights. Other active inputs,
custom programs and unevaluated geometry stages fail with an authoring fix.

Standard projective cameras and punctual lights are delivered where representable.
Suns become directional lights through KHR_lights_punctual.
Environment/area lighting, finite emitter extent, light links and lens blur are
reported losses. Whole-scene export also reports the default environment.
Review NAME.export.json and fix refusals. For intentional losses repeat --allow-loss CODE
to acknowledge omissions: light_representation for area/environment lights,
environment_lighting for the default environment, audio for node sound. Consumer lighting is outside the asset contract.

GLB is one self-contained file. glTF writes JSON plus a relative content-addressed
binary resource and PNG files. NAME.export.json records selection,
time/FPS, source hash, counts, required extensions and per-source dispositions.
The source hash is BLAKE3 over the canonical JSON of the parsed authored
scene before expansion, followed by the export's buffer and texture inputs.
Canonical JSON is compact ASCII with recursively sorted object keys in
Unicode code point order and unchanged array order. Number tokens retain
their digits and decimal point, with a lowercase e and explicit sign
when an exponent is present. Strings escape quotes and backslashes,
use \b, \t, \n, \f and \r for those controls, and use lowercase Unicode
escapes for other U+0000–U+001F controls and non-ASCII characters.
Supplementary characters use surrogate pairs. Scene whitespace, key
order and Unicode escape spelling leave the hash stable. Each buffer
contributes its UTF-8 name in key order followed by its decoded
little-endian words.
Textures contribute the source file bytes in export traversal order,
preceded by the UTF-8 image name for individually exported textures.
Reports produced with the former binary scene encoding have a different
source hash for the same inputs.
No asset is published after a refusal or an unacknowledged loss; refusals cannot be acknowledged.

TS: exportAsset(scenePath, {out, root?, at?, frameStart?, frameEnd?, allowLosses?}) returns the report.
Python: export_asset(scene_path, out, root=None, at=None, frame_start=None, frame_end=None, allow_losses=None).
These call the CLI; writeScene/write_scene still write authored scene JSON.

For simulation playback and Alembic/OpenVDB export, see `vork help take`.
