COMPOSITOR
For a first motion-graphics clip, see vork help 2d.
composition.compositor is ordered material-name|{material,name?,resolution?};
material may be inline. The last image is output. Use images.<name>.composition.compositor
for a capture. Worlds and canvases run their graphs before their views.
Groups, bindings, channel encodings and shader functions: vork help compositor --all.

<!-- help-example bloom -->
The bloom recipe comes from `examples/compositor-bloom.json`.
<!-- /help-example -->
Prepare thresholds beauty at half size. Downsample builds the pyramid. Upsample blurs each coarser
image and adds the matching finer image. The final pass uses the default combine
stage to add the glow to the original beauty. Set levels to the number of pyramid
images, including prepare. See `vork help std/bloom` for threshold and strength.
See `vork help std --all` for `std/bloom` (compositor bloom) and `std.procedurals` (noise and patterns).

<!-- all -->
On a named group, "composition":{"space":"2d","compositor":["outline"]} draws
the children over transparent black on a local grid the size of render.resolution.
The graph sees the assembled children, including child filters. The parent places
the result once, applying the group's filter, clip, mask, opacity and blend in
painter order. Upper siblings draw over it. Nodes keep their names, animation
clocks and sound routing across a group compositor. The shader context follows
the group's local clock. Scene-owned material keys follow scene time. Use an alpha or luminance mask to
read a group's effected pixels. A vector clip needs shape geometry.
The group resolves antialiasing before parent blending. Overlapping edges can
change with an identity graph, and rotating the result resamples its pixels.
resolution: [width,height] or positive output scale (floor, min 1); default output
size. Last image is resampled to output size.
Bindings: {step:earlier-name}, {image:name}, {channel:color|noisy_image|depth|view_normal|object_index|object_index_coverage|motion|shadow_catcher|aov:<name>|lightgroup:<name>}.
Light group channels (`{channel:"lightgroup:NAME"}`, `{channel:"lightgroup:ungrouped"}`) require `std/path` and return raw scene-linear RGB that partition the rendered `noisy_image.rgb` (`sum(groups) = noisy_image.rgb`, up to float rounding). Scaling or tinting stored groups matches a new render with changed group intensity or colour only for unclamped transport: bundled `std/path` clamps indirect contributions (`secondary.indirect_clamp: 10`) before storage, so post-render scaling diverges from re-rendering when indirect samples hit the clamp (derive a profile with `secondary.indirect_clamp: 0` for unclamped relighting; moving a light, changing its size, shape or `spread`, or changing geometry or materials always needs a new render).
Step names are graph-local. No temporal history.
Canvas accepts only channel color, no AOV or rendered-image input. Camera fields
are identity/zero and ctx.samples is 1. Canvas images are premultiplied in
composition.color_space, including file inputs. Default sRGB uses code values;
decode for linear maths.
Channels read raw values. First visible hit: depth .x in view-axis metres
(background 1e10), view_normal .xyz signed camera-space unit vector with authored
smoothing (background 0), object_index .x numeric ID (background 0).
motion .xy is current minus previous in pixels, +Y down.
float4 composite(CompositeContext, Inputs) returns premultiplied RGBA in working
encoding (scene-linear for worlds). A non-finite result refuses the frame.
File/video samples are premultiplied before filtering. Runs after shutter
accumulation/denoising or canvas drawing, before the view.
compositor_sample(uv) reads the previous result (first: beauty or canvas picture).
compositor_sample(image,uv): clamped bilinear; compositor_load(image,int2):
clamped pixel; compositor_size(image): pixels; compositor_size(): previous size.
UV origin is top-left; ctx.size is working extent.

## Antialiased object and ink masks

Raster compositor programs can bind an Image to `{"coverage":{"object_index":[12,13]}}`.
Its first component is the fraction of camera sample weight belonging to either object.
Transparent layers contribute in front-to-back order. Misses count toward the total
sample weight. The selection includes IDs even when more than four objects cover a pixel.
Use `{"channel":"aov:ink","resolve":"coverage"}` for a scalar material AOV. Read either mask
with `compositor_load` or filter it with `compositor_sample`.

For a selection made in the compositor, bind `{"channel":"object_index_coverage"}`
and call `compositor_coverage(image, pixel, rank)` at integer pixel coordinates.
Its `id` is uint and its `coverage` is float. Ranks 0 through 3 use descending weight
and ascending object ID for ties. Background has ID zero. Empty ranks return zero for
both fields. Sum selected weights before filtering the matte. Lower ranks are discarded
without rescaling the weights that remain.
