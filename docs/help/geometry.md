GEOMETRY
Std builders expand geometry to buffers before decoding. Shorthand and signatures: vork help std --all.
COLOR_n buffers accept linear RGB (vec3, alpha 1) or RGBA (vec4).
Use floating point colour components in 0..1, not byte values in 0..255;
glTF normalized unsigned byte/short accessors are decoded on import.
Bind authored colours explicitly with material attribute bindings;
only imported glTF materials multiply base colour by COLOR_0 automatically.
Attribute values use the same linear Rec.709 space as constant material colours;
an sRGB picker value must be converted to linear before storing it.

Points draw spheres unless the geometry sets point_shape: "disc": then each row is
an open circular sheet, diameter widths, facing its attributes.NORMAL (one finite
nonzero local vec3 per row). Discs glint and vanish edge-on; material double_sided,
alpha and thin_walled transmission apply as on any open sheet; displace moves the centre.

Bevels, normal maps, sweep elbows, implicit surfaces and stage order: vork help geometry --all.
<!-- all -->
Std extrude rounds inward with bevel_depth (metres) and bevel_resolution
(quarter-circle steps); depth/bounds stay fixed.
Missing NORMAL attributes use face normals; authored NORMAL values control smoothing.
Imported assets and std builders expose UVs as TEXCOORD_0 (and TEXCOORD_n when present); std builders emit TEXCOORD_0 but no TANGENT attribute.
Anisotropy uses TANGENT or material geometry_tangent; without either it uses a
fallback frame, not the UV direction.
Use bundled Aileron Bold (Aileron-Bold.otf) from the vork install's examples/2d/assets/ or your own font file.
Text size is metres per font em. Small strokes/bevel highlights can be undersampled;
try more camera samples. Shutter sampling matters for moving detail. Extra bevel
segments and denoising cannot guarantee recovery. Samples cannot recover missing geometry.

Normal maps use glTF/MikkTSpace: B = cross(N,T.xyz)*T.w. Derivative frames
recover handedness from UVs and the original normal, with no image-V sign flip.
Positive UV repeats/offsets preserve authored tangents; rotated, nonpositive-scale
or alternate-UV maps use derivatives. Missing tangents also use derivatives.
Use Non-Color normal textures; do not flip green to compensate for image V.

For a rounded pipe elbow, replace the corner in std/sweep's path with samples
of a tangent arc. For an XY quarter-turn from +X to +Y around (cx, cy), use
[cx + r*sin(t), cy - r*cos(t), z] for t from 0 to pi/2. Connect the straight
legs to the arc endpoints. Profile resolution controls the cross-section.

IMPLICIT SURFACE REFERENCE
Implicit geometry uses `topology: "implicit"` and exactly one attribute naming
an f32 dense buffer (`dims: [x,y,z]`, each >= 2). The attribute name is arbitrary.
The surface is the zero of the trilinearly interpolated field; negative is inside,
and the increasing-field gradient is the outward normal. The field need not be a
distance field. Samples are cell centres in local [-1,1]³, x contiguous;
node transforms place the domain. Boundary samples must be strictly positive.
Ordinary mesh materials shade the surface, including OpenPBR transmission.
Use surface materials without subsurface shading or displacement on implicit geometry.

GEOMETRY STAGE ORDER
scene.geometry_stages defaults to ["deform","compute","displace"]. Each named
stage may occur once. deform includes native morphs/skin and the existing fused
subdivision path; compute runs ordinary geometry programs, including cloth;
displace runs material displacement. For displacement before a solver, use
["deform","displace","compute"]. Canonical solver inputs sample their ordered
stateless predecessor prefix at each fixed-clock tick, including replay.
This does not admit compute-produced subdivision cages or computed colliders;
use native fixed triangles or a native collider proxy as diagnostics request.
Every stage required by an authored mesh must be listed; otherwise the error
names the node and the stage to add. Unused stages may be omitted, including an
empty list for scenes without geometry effects.

To move fixed strands, bind their POSITION buffer as the output of a frame
compute program. Dispatch one invocation per control point. Initialize POSITION
with the rest points and keep widths and curve_vertex_counts fixed. For fur
bound to a skinned mesh, see skin-curves in vork help std --all.
