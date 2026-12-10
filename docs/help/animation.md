ANIMATION
For a first motion-graphics clip, see vork help 2d.
scene.animation is an ordered list of layers containing tracks or a glTF clip.
Track paths are arrays of scene path segments. Keys increase in seconds and hold
endpoints. Numbers and interpolable CSS/SVG properties default to LINEAR. Booleans and
resources default to STEP. Literal strings such as text content always use STEP,
switching at the key time for every authored interpolation mode.
CUBICSPLINE uses [time,value] (zero tangents) or [time,value,in_tangent,out_tangent];
tangents are value units per second, scaled by segment duration. Euler keys interpolate angles in radians; quaternions
take the short arc. Example rotation track:
  {"path":["nodes","turntable","rotation"],"keys":[[0,{"euler":[0,0,0]}],[4,{"euler":[0,6.283185,0]}]]}
See vork help field animation for all track paths and key shapes. A loop repeats the layer span; combine composes rotations.
For reverse clip playback, set a negative speed and an offset that reaches
the part of the clip that moves. A node-owned layer reads source time as
offset + speed * owner time. For example, with speed -1 and an owner clock
that starts at 2 seconds, offset 3 starts the clip at 1 second. A looping
clip can wrap backwards from offset zero.
Bools and camera names switch at effective layer weight >=0.5; zero-weight cuts
are inactive. A render.camera cut can supply the initial camera.
Settings and topology are fixed. Nonstructural numeric scene fields and material/program inputs
use the same track format.

Camera tracks, exact clocks and canvas keys: vork help animation --all.
For positional IK, joint limits, foot plants and clip retargeting, see vork help animation --all.
Recipes: vork help springs, sequences, captions.
<!-- all -->
For a camera with a world-space point target [x,y,z], key ["nodes", camera-name, "target"]
with three-number vectors. For a named target, animate the named node's translation.
Aiming and focus use evaluated poses at install, at each frame and at each shutter
sample. If an evaluated target coincides with the aiming node's origin, the error names
the node and sample time. Unused base poses may coincide.

Clock fields (duration, image.time, simulation t0/dt, key times) accept numeric
seconds or rational strings; FPS accepts numeric or rational rates. Transforms,
materials, speeds, offsets and weights remain numeric. Output frame and simulation
tick identities stay integer with FPS and t0/dt respectively. Numeric weights use the ordinary evaluator. Media clocks retain exact STEP/LINEAR/cubic results
through layer controls, loops and blends until source-frame selection. For a
numeric clock field, vork uses the fraction with the smallest denominator that
rounds to the same binary64 number. Ties go to the smallest absolute numerator.
Fraction strings give exact values.
Buffer clocks use their stored IEEE values. A left-side cut stays on that side
through retiming and previous-pose subtraction. Continuous animation uses the
endpoint value.

STEP changes at the key time and holds until the next key. For frame-aligned keys, cuts,
activation and footage boundaries, use the frame-time formula in vork help sequences.
With motion blur on, frame f samples [f+o, f+o+S] frames, where S is motion_blur.shutter (default 0.5)
and o is 0 for position start, -S/2 for center (default) and -S for end. A STEP key at time t switches
cleanly at frame f when (f-1+o+S)/FPS <= t <= (f+o)/FPS. For center that window contains (f-0.5)/FPS for
any S up to 1; for start, key at f/FPS; for end, key at (f-1)/FPS. The window guarantees a clean switch
across the whole shutter interval. With S above 1 no key time guarantees one: adjacent frames' intervals
overlap, and whether a frame shows both values depends on where its samples fall.

Canvas paths/text key filter, d, fill, stroke, stroke-* and text styles with
ordinary track paths. CSS colours and compatible SVG paths interpolate. Incompatible
paint and path values switch halfway in LINEAR.
Structured CSS/SVG keys use LINEAR or STEP with replace; numeric keys also support
CUBICSPLINE and combine. Resource allocation and composition topology stay fixed.

## Character goals and clip retargeting

Put positional IK records in the character node's ordered `rig` array. Each
`ik` lists contiguous descendant joints from the fixed root to the tip. Three
joints use a two-bone solve. Longer chains use up to 32 FABRIK iterations.
For imported rigs, use joint selectors relative to the asset, for example
`thigh.L` instead of `walker/thigh.L`.
`target` and optional `pole` name ordinary nodes sampled in world space.
At full weight the solver aims the tip and preserves its incoming world
orientation (rotation and scale signs; ancestors' stretch never turns it) where
limits allow it. A joint's optional `limits` entry gives a
unit rest-space `axis`, a `swing` cone half-angle and a `twist` interval in radians.
A chain solves in its parent's evaluated frame, so aimed and nonuniformly scaled
ancestors are honoured. A chain below another chain solves after it; records
sharing a root solve in array order. A joint has one rig owner and no `target`.
While a goal or pole is inactive, its record leaves the incoming animation.

<!-- help-example foot-plant -->
```json
{"rig":[{"name":"plant","ik":["thigh.L","shin.L","ankle.L"],"target":"left_mark","pole":"left_knee"}]}
```
<!-- /help-example -->

Key `["nodes","walker","rig","plant","weight"]` from zero to one to blend
from the incoming animation. Keep the goal fixed through stance. Keep weight
and goal keys in a layer that is on: where their layer's weight is zero they
fall back to the authored values (weight 1). Check warns when every weight key
of a record is in one layer that is off or keyed to zero.

For a clip from another skeleton, add `retarget` inside `clip`. Its `bone_map`
maps source selectors to target selectors; `root` names the mapped source
motion root, usually the pelvis. It must stand above a mapped foot on both
skeletons: that height scales the motion. Optional `source_pose` and `target_pose`
give absolute parent-local reference quaternions keyed by joint selector.
Unmapped target joints keep their incoming locals, and the clip plays relative
to the motion root's parent: animate an unmapped skeleton root or the asset
node to place it. A mapped joint's rotation is the clip's, so a turn keyed on
a mapped floor root does not place the body. A `combine` retarget layer adds
the clip's pose relative to its reference pose. Later animation layers can
override the result. Retargeting transfers rotations, never mirrors: where a
sampled scale sign mirrors a mapped joint against its reference pose, that joint
and the mapped joints below it keep their incoming pose, and a warning names it.

An imported joint whose local is a matrix with shear, or a collapsed axis, that
translation, rotation and scale cannot express keeps that matrix exactly. Tracks,
clip channels, retarget maps and IK chains that would rewrite it are refused,
naming the joint; edit a joint above or below it. Morph weights on its mesh
still animate, and character export keeps them.
