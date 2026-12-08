SDK
Use plain TS objects or Python dicts with JSON field names. For a starter see vork help init.
Use matching SDK and renderer versions. On render and the Session constructor,
Python gpu_memory_mib and TypeScript gpuMemoryMiB set the worker GPU memory allowance in MiB.
Regenerate SDK-written scenes with the matching SDK after upgrading.

Python 3.11+: pip install vork in a venv (Ubuntu system Python: python3-venv).
Install the renderer separately with npm install -g @voyager-so/vork, the curl
installer or the platform archive (https://github.com/voyager-so/vork#install).
TypeScript: install @voyager-so/vork with npm. Use Node 22.18+ or an older
type-stripping Node with --experimental-strip-types.
Bundled SDKs: python/ and sdk/ under ~/.local/lib/vork on Linux/macOS or
%LOCALAPPDATA%\Programs\vork on Windows. For a custom install use its python/
and sdk/. For platform-specific venv commands, create a Python starter in a new
directory with `vork init my-python-shot --language python` and open my-python-shot/README.md.

Builders, scene writers, Session examples and schema: vork help sdk --all.
<!-- all -->
Python std(function, **options); TS named builders (e.g. roundedBox, extrude,
text). Merge returned buffers and geometry maps. See vork help std --all.
write_scene(scene, path, base_dir) / writeScene(scene, path, baseDir) rebase paths
and externalize large buffers. Base defaults to cwd; pass the original scene
directory when moving a loaded scene.
<!-- member scene.$schema -->
Scene JSON may include `"$schema": "https://voyager.so/vork/schema/scene.schema.json"` for editor
completion and validation. This metadata does not affect rendering and is never
fetched by vork. `vork init` includes it automatically. SDK writers preserve an explicit `$schema`
but do not insert one.
<!-- /member -->
Writers never delete files: buffer sidecars from earlier saves stay, since another
scene may reference them; remove ones no scene uses yourself. Serialize writes at the same
destination. Copy JSON and all referenced files together for snapshots. New files
use 0666 subject to umask; replacement JSON keeps its mode.

render(scene_path, out, at=0) / render(path, options) return exposure and warnings;
they require current meta.json with warnings. SDK CLI phases forward stderr progress.
SDK render at and environmentImage/environment_image fps take numbers. Scene
clock fields, CLI --at and --set fps also accept rational strings.

For two looks at the generated starter in one Python process:
<!-- help-example session-python -->
    import json
    from pathlib import Path
    from vork import Session

    scene = json.loads(Path("scene.json").read_text())
    scene["render"]["duration"] = 1
    with Session() as session:
        session.open(scene, base=".")
        session.render("before.png", profile="std/previs")
        scene["nodes"][0]["translation"][0] += 0.25
        session.open(scene, base=".")
        session.render("after.png", profile="std/previs")

        session.render("clip.mp4", frame_start=0, frame_end=1, profile="std/previs")
<!-- /help-example -->
As with `vork render`, a range accepts a frame directory (no extension or trailing /), `%06d.exr`, `.mp4`, or `.mov`.

Session.render results include revision, reuse, installs and provisional. Edit semantics:
vork help render --all.
In Python an installed native wheel takes precedence over VORK_BIN.
Types: vork.types / TS Scene.
`TextPaint` was renamed to `Paint` in 0.7.0 (text now takes material paints too); use `Paint`.
Schema: sdk/scene.schema.json in the archive; packages/ts/scene.schema.json in source.
