RENDER
vork render SCENE --out PATH [--at SECONDS | [--frame-start N] [--frame-end N]] [--profile P]
  [--set KEY=VALUE ...] [--channels LIST] [--exr-codec CODEC] [--png-depth 8|16] [--diagnostics]
<!-- generated-call-keys:start -->
--set KEY=VALUE accepts resolution, fps, seed, samples, denoise, camera.
<!-- generated-call-keys:end -->
Use WxH for resolution, a name for camera, sequence for cross-frame denoise, and JSON for other values. --set applies to every
destination. A camera override also takes precedence over animated render.camera cuts
for that render. --at takes seconds (number or rational string); --frame-start and
--frame-end take inclusive absolute frame indices. See vork help outputs.
--gpu cpu or VORK_GPU=cpu selects software Vulkan (see vork help limits).
--gpu N or VORK_GPU=N selects hardware GPU N in PCI bus order; check multi-GPU
NVIDIA Linux indices with nvidia-smi.
--gpu-memory-mib MIB on render or session sets the GPU memory vork plans within.
Use a positive whole number of MiB. The default uses device headroom. The allowance
covers the worker across session edits and worker replacement. Driver-internal and
third-party scratch memory can exceed this budget.
Static geometry page and object storage estimates use the worker allowance during scene installation.

For view and colour settings, kept sessions and movies, use vork help render --all.
For sound sources, gain, mute and WAV export, see vork help sound.

<!-- all -->
VIEW
composition.space defaults to "3d". Write "space":"2d" for a canvas.
composition.view is a local material binding, never inherited. Default:
std/agx for worlds, std/standard for canvases. A nested canvas painted inline
in its parent cannot take a view. Both programs take exposure (stops) and gamma;
AgX also takes look and lut. AgX maps unit white below screen white. For screen-white from unit RGB use std/standard.
std/agx, std/standard and blender/filmic limit exposure to −120 through +120 stops.
Animate named view inputs with material tracks; use STEP for look and bools.
Grade before the view in composition.compositor; put white balance and grain
there. Raw world EXR bypasses the view. Only world pictures receive output dither. For sampling noise use samples/denoise (vork help profiles).
composition.color_space selects working RGB; output.display selects encoding.
Worlds use Linear Rec.709. Canvases blend in sRGB (default), Display P3, Linear
Rec.709, Linear Rec.2020 or ACEScg; sRGB paints and images convert before blending.
Output a Display P3 canvas to Display P3 to keep its gamut; default sRGB clips it.
A canvas with a view, compositor, world or linear working space uses floating
point until output; otherwise it uses 8-bit. RGB backgrounds affect camera
escapes and opacity passthrough; light the scene with an environment.

SESSION
vork session retains the GPU, pipelines and scene; SDK Session wraps it (vork help sdk).
Its JSON-lines protocol is a versioned public contract: vork help session.
A reported GPU loss or GPU timeout ends the session, so quit and restart vork before trying again because repeated attempts can leave a Mac GPU unresponsive.
Restart the session after changing the compiler, its runtime or helpers, or the media decoder installation.
Edits through a shared writable mapping become visible to a kept session when the OS updates the file timestamps, which can happen on sync or unmap.
open accepts a scene path or document; base resolves document-relative files.
Before the first successful render, open validates and publishes the scene. The first render
installs its requested profile and delivery. If installation fails, render reports the error
and the revision stays current. Later opens prepare edits using the last successful delivery.
Open prepares under the edited scene's default camera selection when it can.
If the edited scene needs a selection, open prepares under the last render's
selected camera if it still exists. Otherwise, open publishes the revision and
defers preparation to the next render.
Select a camera for that render with "set":{"camera":"NAME"} (Python: set={"camera":"NAME"}).
The selection applies only to that render and overrides any camera cuts. Omit it
to use the scene’s render.camera or cuts.
A render can instead bring its own camera, "view" (vork help session --all, VIEW).
Reopen the whole edit; omitted fields reset to defaults, failed opens keep the
previous revision. After a refused edit, render replies report the revision drawn
and include a session_edit_refused warning until an open succeeds. Open replies
identify revision and changed track paths (unnamed items by position).
Identical scenes report reused; eligible edits report updated
(e.g. light energy/colour or moving a camera with a fixed point target).
Open reports reloaded for a rebuilt edit or replaced when switching scene files. A program edit that runs Slang code
generation during open reports recompiled.
provisional=true requests the first available image, labelled in the reply and
meta.json. Render again for final output. close releases retained resources.
--no-audio and --export-identity require one-shot vork render.

MOVIES
Set render.duration and render.fps. Encodings: vork help outputs.
For separate workers and a joined MP4, use vork help parallel-mp4.
Motion-blur shutter is in output frames; exposure seconds = shutter/fps. Previous-pose and shutter sample
times clamp to zero before layer retiming.

EXPOSURE
The stdout summary measures display RGB weighted by alpha; fully transparent means
undefined, opaque black counts. It reports clipping (any display channel >=99%),
near-black share (display Rec.709 luma <2.5%) and mean display luma.
A canvas with no world, view or compositor shows authored colours and skips the
clipped share; linear canvases and P3 shown as sRGB pass their view and report it.

Setup: vork help limits. Progress and interruption: vork help diagnostics.
