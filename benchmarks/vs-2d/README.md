# 2D MP4 exports

Warm medians in seconds. Each cell reads **pool NVIDIA L4 / Apple M4**.
The scene sources and stress settings are in [scenes.py](scenes.py).
An authored scene can declare its frame check in a sibling `.review.json` file
with the same filename stem. Without one, the runner expects a nonuniform frame.

## Fastest measured settings

Both devices ran vork commit `df7c56f5f8cbfb0b8ccb4dcf47da51d87413d8b0`.
Against each competitor’s fastest measured settings, vork exported fastest on 9 of 12 clips on NVIDIA L4 and 11 of 12 on Apple M4.

| Scene | Frames | vork | Remotion | HyperFrames | fframes |
| --- | ---: | ---: | --- | --- | --- |
| Hello World | 150 | **1.418** / **0.778** | 5.393 (`default-8-libx264-ultrafast`) / 1.707 (`angle-10-libx264-ultrafast`) | 9.352 (`software-4-h264_nvenc`) / 3.081 (`software-5-h264_videotoolbox`) | 2.122 (`cpu-all-libx264`) / 0.834 (`skia-3-h264_videotoolbox`) |
| Vertical Bars | 120 | 1.267 / 0.648 | 4.280 (`default-8-libx264-ultrafast`) / 1.489 (`default-10-libx264-ultrafast`) | 8.496 (`auto-4-libx264`) / 2.966 (`software-10-libx264`) | **1.019** (`cpu-all-libx264`) / **0.600** (`cpu-all-libx264`) |
| Slack Thread | 930 | **8.383** / **4.533** | 26.264 (`default-6-h264_nvenc`) / 5.894 (`angle-10-h264_videotoolbox`) | 25.486 (`gpu-8-h264_nvenc`) / 11.292 (`gpu-5-h264_videotoolbox`) | 8.663 (`skia-2-libx264`) / 4.764 (`skia-3-libx264`) |
| Wiki Growth | 1,050 | **4.725** / **4.770** | 28.584 (`default-7-h264_nvenc`) / 6.620 (`angle-10-h264_videotoolbox`) | 25.566 (`gpu-8-h264_nvenc`) / 11.431 (`software-5-h264_videotoolbox`) | 8.871 (`skia-max-libx264`) / 4.968 (`cpu-all-h264_videotoolbox`) |
| Ferry Ridership | 120 | 1.367 / **0.662** | 4.791 (`angle-egl-8-libx264-ultrafast`) / 1.506 (`angle-10-libx264-ultrafast`) | 8.147 (`gpu-4-libx264`) / 2.752 (`software-5-libx264`) | **1.120** (`cpu-all-libx264`) / 0.674 (`cpu-all-h264_videotoolbox`) |
| Trail Lower Third | 120 | **1.317** / **0.654** | 4.983 (`default-auto-libx264-ultrafast`) / 1.499 (`angle-10-libx264-ultrafast`) | 8.648 (`auto-4-libx264`) / 2.936 (`software-5-h264_videotoolbox`) | 1.873 (`cpu-all-h264_nvenc`) / 0.676 (`cpu-all-h264_videotoolbox`) |
| Moving shapes | 150 | **1.868** / **0.852** | 8.575 (`vulkan-8-libx264-ultrafast`) / 2.108 (`angle-10-libx264-ultrafast`) | 14.461 (`software-4-h264_nvenc`) / 4.399 (`gpu-5-h264_videotoolbox`) | 3.477 (`skia-max-h264_nvenc`) / 0.904 (`skia-2-h264_videotoolbox`) |
| Moving text | 150 | **1.517** / **0.826** | 6.718 (`default-8-libx264-ultrafast`) / 1.843 (`angle-10-libx264-ultrafast`) | 12.632 (`software-4-h264_nvenc`) / 4.319 (`gpu-5-h264_videotoolbox`) | 3.225 (`skia-1-h264_nvenc`) / 0.904 (`cpu-all-h264_videotoolbox`) |
| Image wall | 150 | **1.468** / **0.806** | 6.308 (`default-8-libx264-ultrafast`) / 1.732 (`angle-10-libx264-ultrafast`) | 10.979 (`software-4-h264_nvenc`) / 3.637 (`gpu-5-h264_videotoolbox`) | 5.180 (`skia-1-libx264`) / 0.864 (`skia-1-h264_videotoolbox`) |
| Video wall | 240 | **2.972** / **1.877** | 19.128 (`angle-egl-6-h264_nvenc`) / 6.312 (`angle-5-h264_videotoolbox`) | 16.384 (`gpu-8-h264_nvenc`) / 5.331 (`auto-5-h264_videotoolbox`) | 3.924 (`skia-2-h264_nvenc`) / 2.714 (`skia-2-h264_videotoolbox`) |
| Shadows and blur | 150 | 3.023 / **1.623** | 7.596 (`vulkan-8-libx264-ultrafast`) / 2.245 (`default-10-libx264-ultrafast`) | 12.559 (`software-4-h264_nvenc`) / 3.872 (`software-5-h264_videotoolbox`) | **3.021** (`skia-max-h264_nvenc`) / 2.319 (`cpu-all-h264_videotoolbox`) |
| Long clip | 1,800 | **4.174** / **7.991** | 47.674 (`default-8-h264_nvenc`) / 10.464 (`angle-10-h264_videotoolbox`) | 43.391 (`gpu-8-h264_nvenc`) / 19.580 (`auto-auto-h264_videotoolbox`) | 19.610 (`skia-2-libx264`) / 8.385 (`cpu-all-h264_videotoolbox`) |

Bold marks the lowest median on each device. Each competitor used the
fastest configuration from the sweep for that clip and device. The replay
ran those configurations again, with vork at its default export settings.
Each trial times process launch through a complete 1080p30 H.264 MP4. The
table uses the median of three warm exports after one initial export. The
fastest two engines' warm ranges overlap on three clips on each device.
[Configuration sweep](#configuration-sweep)

On L4, the Shadows and blur vork series was repeated after a renderer
panic. The Video wall fframes series had two crashes across two runs.
Its cell uses the first three successful warm exports in run order.
The results records include the original attempts and the retakes.

Remotion lists graphics, concurrency and encoder. HyperFrames lists browser
graphics, requested workers and encoder. Fframes lists its CPU renderer or
Skia context count and encoder. Skia uses Vulkan on L4 and Metal on M4.
`auto` lets the engine choose, and `max` selects fframes’ MaxPerformance
policy. The encoders share a 12 Mb/s target. The delivered bitrate can vary
by codec and clip.

## Original benchmark settings

| Scene | Frames | vork | Remotion | HyperFrames | fframes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hello World | 150 | 1.467 / 0.822 | 6.343 / 2.176 | 10.456 / 3.707 | 2.420 / 0.851 |
| Vertical Bars | 120 | 1.317 / 0.691 | 4.735 / 1.900 | 9.547 / 4.073 | 1.518 / 0.692 |
| Slack Thread | 930 | 8.785 / 4.551 | 30.511 / 9.889 | 29.837 / 12.187 | 8.782 / 4.519 |
| Wiki Growth | 1,050 | 4.625 / 4.916 | 33.860 / 10.565 | 32.200 / 12.063 | 9.162 / 5.059 |
| Ferry Ridership | 120 | 1.417 / 0.679 | 5.238 / 1.892 | 9.191 / 3.462 | 1.618 / 0.723 |
| Trail Lower Third | 120 | 1.367 / 0.679 | 5.892 / 1.913 | 9.604 / 3.732 | 1.969 / 0.689 |
| Moving shapes | 150 | 1.918 / 0.900 | 13.538 / 2.891 | 16.068 / 4.984 | 8.597 / 0.946 |
| Moving text | 150 | 1.568 / 0.832 | 9.546 / 2.429 | 13.996 / 4.829 | 6.944 / 0.957 |
| Image wall | 150 | 1.517 / 0.823 | 9.140 / 2.230 | 12.389 / 4.096 | 5.179 / 0.878 |
| Video wall | 240 | 3.021 / 1.898 | 25.583 / 6.179 | 17.831 / 5.681 | 9.563 / 2.594 |
| Shadows and blur | 150 | 4.374 / 3.604 | 10.567 / 2.711 | 13.863 / 11.943 | 5.130 / 2.519 |
| Long clip | 1,800 | 4.223 / 8.030 | 62.492 / 17.528 | 56.362 / 19.447 | 19.854 / 8.608 |

Each trial times process launch through a complete 1080p30 H.264 MP4.
Trial 0 is the first export in the prepared workspace. The table uses
the next three trials. Setup, assets, builds and bundles are prepared
before timing. The target is 12 Mb/s, 4:2:0, without audio.

The [engine pins](engines.json) fix vork to the main revision at kickoff,
Remotion to 4.0.548, HyperFrames to 0.10.11 and fframes to an upstream commit.
On the L4, vork and HyperFrames use NVENC. Remotion and fframes use libx264.
The four M4 paths use VideoToolbox. Remotion uses default Chromium graphics
settings and fframes uses Skia GPU. HyperFrames is Apache-2.0 at this pin.
[HyperFrames license](https://github.com/heygen-com/hyperframes/blob/v0.10.11/LICENSE)

The timings cover these shared ports. Layout baked into the project ports,
font rasterization, shadow edges and delivered bitrates affect comparability.

The original trial files retain the Slack Thread fframes export that omitted
the authored cursor shadow (8.920 s on L4 and 4.543 s on M4). The table uses
the corrected replay for that cell, measured on the same GPU classes.

[Original pool L4 trials](measurements/l4.json) · [Original Apple M4 trials](measurements/m4.json) ·
Separate fframes 4K replay on [L4](measurements/fframes-upstream-l4.json)
and [M4](measurements/fframes-upstream-m4.json).



## Configuration sweep

`--sweep` adds the Remotion browser graphics and concurrency matrix. On Linux,
it screens the default, ANGLE EGL, Vulkan and ANGLE with automatic concurrency
and every integer up to the available logical CPU count. On macOS it screens
the default and ANGLE. Both machines try libx264 and require the documented
hardware encoder for the hardware trials (NVENC or VideoToolbox).
The sweep also tries x264 ultrafast at automatic and full CPU concurrency,
and rechecks the earlier chart's Chrome for Testing / ANGLE EGL / two-tab
configuration on Linux with the current pins. Other capture and quality
options use CLI defaults.
[Remotion graphics](https://www.remotion.dev/docs/gl-options) ·
[Remotion hardware encoding](https://www.remotion.dev/docs/hardware-acceleration) ·
[Remotion x264 presets](https://www.remotion.dev/docs/options/x264-preset)

HyperFrames screens automatic, hardware and software browser graphics,
with automatic workers, one worker, half the logical CPUs and the full CPU
count. Each explicit candidate is capped at 24 before duplicates are removed.
The sweep uses the same bitrate target for software H.264 and `--gpu`.
Each HyperFrames trial receipt records `capture_workers` from the last
capture progress message, or `null` if capture progress was unavailable.
The pinned CLI can use fewer workers than requested. Capture quality and the
automatic fast-capture checks follow the original replay. In the pinned release, the draft quality setting
also lowers JPEG capture quality. [HyperFrames CLI settings](https://github.com/heygen-com/hyperframes/blob/v0.10.11/docs/packages/cli.mdx)

Fframes screens the upstream tiny-skia CPU path with all logical cores and
the native Skia GPU path with MaxPerformance and explicit context counts up
to the policy's default of one context per three logical cores. It tries
libx264 medium and the platform hardware encoder. The original fframes
benchmark documents VideoToolbox for its Skia Metal path and libx264 for
Skia Vulkan. Our adapter also exercises FFmpeg's optional NVENC encoder on L4.
[Upstream fframes benchmark](https://github.com/dmtrKovalenko/fframes/tree/32925901ed826010373cccf695355499585f57f8/render-bench/vs-remotion)

Each configuration gets a first export and two warm exports per scene. The three
fastest successful configurations per engine by warm median, all those within
5% of the fastest warm median, and the default configurations get a third warm export.
Compare their warm medians after reviewing the exported frames. Retain
failed exports in the raw results. The baseline settings for vork stay in
use throughout.

## Rerun

Run `vork setup` with a build whose `vork --version` reports the full pinned
commit. Put that build, FFmpeg, ffprobe and uv on PATH. Replays that include
Remotion or HyperFrames also need Node 24.22.0 and, on Linux, Chromium's system
libraries. Building the fframes adapter requires stable Rust, Clang, pkg-config
and x264 development files. The four project ports are in the pinned source
checkout. From the repository root, stage a detached input checkout and run:

```sh
git worktree add --detach /tmp/vs-2d-source d2fced594631ff671c69711bcb02c5813dc7895f
bash benchmarks/vs-2d/build-fframes.sh /tmp/vs-2d-fframes
FFRAMES_BENCH=/tmp/vs-2d-fframes/target/release/vork-suite \
  bash benchmarks/vs-2d/run.sh /tmp/vs-2d-source /tmp/vs-2d-export
```

The evidence directory contains individual times, measured bitrate,
utilisation samples and a frame from each successful cell. It also records
the observed version, commit and SHA-256 of the vork and fframes executables.
Use `--vork-commit FULL_SHA` to benchmark another revision. A local build
may report an abbreviated commit matching that pin.
Rebuild archive copies with the pinned commit embedded using `VORK_BUILD_COMMIT`
for vork, or the build script above for fframes. The default replay exits nonzero when a selected cell fails, including a
native binary with a missing or mismatched commit. A sweep keeps individual
configuration failures in the evidence and requires one complete series per
selected scene and engine. Add `--scene ID` to replay selected
scenes and `--engine ENGINE` to replay only the selected engines. The wrapper
installs browsers only for browser engines with selected cells. The default
replay includes vork and FFmpeg on the encoder-control scene. With an explicit
engine selection, that scene runs only when vork is selected, and only measures
vork. A selection with no applicable cells exits nonzero. The public snapshot
includes the frozen Ferry Ridership and Trail Lower Third scenes and the fonts
used by those scenes and Moving Text. Pass `.` as the source checkout when
selecting only bundled or synthetic scenes from the public repository.
Replaying the four project ports requires the full source checkout. The separate
upstream test uses its own warm-up and 8 Mb/s target:

```sh
headless_shell=$(find /tmp/vs-2d-export/chromium -type f -name chrome-headless-shell | head -n 1)
bash benchmarks/vs-2d/run-upstream.sh /tmp/vs-2d-fframes "$headless_shell" /tmp/vs-2d-upstream
```

Add `--sweep` to the rerun command to measure the configuration matrix. On
Linux, install NV Codec Headers and make them visible to `pkg-config` if you
want to test fframes with NVENC. In a copy of the pinned
`ffmpeg-sys-fframes` 9.0.0 source, add
`enable!(configure, "BUILD_NVENC", "ffnvcodec");` after its
`BUILD_NVENC` / `nvenc` declaration. That FFmpeg build disables
autodetection. Set `FFRAMES_FFMPEG_SYS` to the absolute source directory and
pass `--nvenc` after the checkout path to `build-fframes.sh`.

The upstream replay uses one dependency lock on Linux and macOS. The published
upstream measurements used enhanced-resolve 5.27.2 on Linux and 5.27.1 on macOS.

## Tests

Run the replay tests:

```sh
uv run --no-project --python 3.12 --with fonttools==4.61.1 \
  python -m unittest discover -s benchmarks/vs-2d
```

In the fframes checkout created by the build script, run the adapter test.
On Linux use the same empty `FFMPEG_MARCH` and `FFMPEG_MTUNE` as the build.

```sh
VS2D_FFRAMES_COMMIT=$(git rev-parse HEAD) FFMPEG_FORCE_BUILD=1 \
  cargo +stable test --locked --release -p vs-remotion-bench --bin vork-suite
```
