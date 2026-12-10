PROFILES
Choose with --profile; profile settings are separate from scene content.

Profile     Speed       Use                         Main omissions
std/previs  fastest     clay shot blocking          pinhole, lit curves, no fog
std/final   moderate    delivery (default)          approximate GI, 8 samples
std/path    slowest     interiors, glass, bounces   finite depth/budget, 64 samples

Std/previs uses clay surfaces and studio lights. A warning in the log and
render metadata names the custom materials it replaces. To keep them, derive
<!-- help-example previs-materials -->
a profile with {"version":1,"base":"std/previs","shading":"material"}.
<!-- /help-example -->
Add "fragment":null to use scene lights.

Send the std/previs clay clip as the reference video for camera, blocking and timing.
Start with about five seconds. Previs supplies 1280x720 and 24 fps for fields the scene omits.
Set render.resolution and render.fps in the scene or override either with --set. For a photographic look,
describe it in the prompt or supply a separate photograph as the look image.

Resolution leaves the per-pixel budget unchanged.

Final and previs report raster simplifications in the log and receipt. They omit fog
and media, draw physical hair as lit curves, and use a pinhole for open apertures.
Final samples the authored shutter for motion blur. Previs captures a single instant.
Use std/path for these effects, multi-bounce lighting and automatic progressive photon caustics (under small lights, compact emitters and suns; see vork help lights --all).
Screen refraction can miss surfaces hidden from the camera.
Final allows up to twelve secondary events, with limits of one diffuse, one glossy and twelve transmission events.
Final's approximate GI can omit bounced paths such as camera → diffuse → glossy → light.
When a custom surface disables spatial GI reconstruction, the whole view uses one-hit ray GI with whole-image denoising. The receipt names the material.
More samples cannot recover omitted paths; choose --profile std/path for full bounce lighting.
Path budget is independent of denoise. To set per-lobe bounce limits in a
custom path profile, see vork help profiles --all.
Previs and final use a cheaper implicit-field boundary test; exact zero
faces, edges and tangencies can differ. Use path to judge those shapes.
Final and path denoise with bundled OIDN by default. --set denoise=false uses the profile
reconstruction (raw path samples for path); --set denoise=sequence adds cross-frame denoising across neighbouring frames for animations (off by default).
--set seed=42 makes sampling repeatable with
unchanged evaluated scene inputs, frame identity, render settings and backend.
Compare on the same machine and build. Reauthoring a pose can change its float
transform; other GPUs/drivers can change numeric results.
<!-- generated-limits:start -->
--set samples=N overrides the budget (1..4096); more samples reduce noise at a time cost.
<!-- generated-limits:end -->
Small text, thin geometry and subpixel bevel highlights can need extra camera samples;
see vork help geometry for the spatial sampling limits.
Linux AMD supports GPU OIDN with HIP 7. Windows AMD and Linux/Windows Intel GPU denoising await hardware qualification.
Final normally renders eight samples with GPU OIDN. If it cannot open a supported
GPU denoiser, it uses 32 samples and film reconstruction. Soft shadows can look
grainy. A sample count in the custom profile takes precedence over the fallback.
--set samples=N takes precedence over both. For smoother shadows,
--set denoise=true allows CPU OIDN where available and can add seconds per frame.
See vork help limits --all for lighting approximations and scene-size limits.
<!-- all -->
PROFILE FILE REFERENCE
Use --profile FILE with a JSON profile such as
<!-- help-example samples -->
{"version":1,"base":"std/final","sampling":{"samples":16}}.
<!-- /help-example -->
Relative profile paths on a render call resolve from the working directory,
including in a kept session. To load a profile as std/NAME, put NAME.json in the
installed libraries/std/profiles directory. Each file declares its own version.
A base can be a std name or a file relative
to the including file. Objects merge recursively. Omitted fields inherit.
A root file must choose primary (raster or ray). Shading defaults to material.
Use shading=clay for neutral matte surfaces. fragment=std/studio replaces the
lighting for the render. Set fragment to null to use scene lights.
delivery=std/delivery/previs supplies 720p24 when the scene omits those fields.
Other installed fragments and delivery defaults use the same naming convention
in libraries/std/fragments and libraries/std/delivery.

secondary.bounces defaults to zero. Per-lobe limits are nested objects with a
bounces field (secondary.diffuse.bounces, secondary.glossy.bounces and
secondary.transmission.bounces) that inherit the total bounce limit when
omitted, for example
<!-- help-example secondary-bounces -->
{"version":1,"base":"std/path","secondary":{"bounces":6,"diffuse":{"bounces":3},"glossy":{"bounces":4},"transmission":{"bounces":6}}}.
<!-- /help-example -->
secondary.indirect_clamp defaults to zero (unclamped).
Raster accepts total and transmission limits from 0 through 12, and diffuse and
glossy limits of 0 or 1 (inheriting at most one bounce). Solid glass counts
entry, internal reflections and exit against the smaller limit. In ray
profiles, straight/matched solid crossings also spend min(secondary.bounces,
secondary.transmission.bounces) (12 in std/path), while cutouts, thin transparent
sheets and submerged lower-priority overlapping dielectric boundaries share a
fixed internal 64-crossing per-path safety limit; truncating either emits
transparent_crossing_limit. A positive indirect clamp requires primary=ray.
sampling.samples accepts 1..4096 or auto. For auto, set sampling.auto_samples
for the preferred budget and sampling.fallback_samples for native reconstruction.
Both budgets accept 1..4096. sampling.seed defaults to zero.
sampling.noise_target sets a positive relative error target for path sampling.
Use null for fixed sampling. reconstruct accepts auto, oidn, sequence, film or none.
sampling.budget_ms and sampling.ray_budget are reserved. Omit both fields.

--set accepts resolution, fps, camera, samples, seed and denoise. Explicit call
values win. --set denoise=true requests OIDN and permits CPU execution; --set denoise=sequence
adds cross-frame temporal denoising on sequences (and matches true on stills).
With reconstruct=auto, ray profiles use OIDN with a CPU fallback.
--set denoise=false uses raw samples for ray. For raster it preserves
reconstruct=none and uses film for the other reconstruction modes.

The bundled std/path sets secondary.indirect_clamp to 10. To compare bright indirect light
<!-- help-example unclamped-path -->
with an unclamped reference, derive {"version":1,"base":"std/path","secondary":{"indirect_clamp":0}}.
<!-- /help-example -->
The clamp limits individual indirect path contributions; direct lighting and automatic photon caustics bypass it. Automatic photon caustics respect secondary.bounces and per-lobe bounce limits (see vork help lights --all for eligible lights, materials and fallback warnings).
