"""Source scenes and deterministic stress workloads for the export suite."""
from pathlib import Path
import random
import subprocess

INPUTS = Path(__file__).resolve().parent / "inputs"

REAL = {
    "hello-world": "bench/corpus/2d-workflows/ports/01-hello-world/port.json",
    "vertical-bars": "bench/corpus/2d-workflows/ports/02-bar-chart/port.json",
    "slack-thread": "bench/realistic/slack-thread/scene.json",
    "wiki-growth": "bench/realistic/wiki-growth/scene.json",
}

BUNDLED = ("ferry-ridership", "trail-lower-third")

SYNTHETIC = {
    "moving-shapes": (3000, 5),
    "moving-text": (480, 5),
    "image-wall": (72, 5),
    "video-wall": (12, 8),
    "shadow-blur": (240, 5),
    "long-clip": (48, 60),
}
CONTROL_ENGINES = ("vork", "ffmpeg")
ENCODER_CONTROLS = ("encoder-control",)

PALETTE = ["#9ac4f8", "#c684da", "#f1b085", "#79d9bd", "#efe298", "#f28aaa"]


def applicable_engines(scene, engines):
    if scene in ENCODER_CONTROLS:
        return [engine for engine in engines if engine in CONTROL_ENGINES]
    return [engine for engine in engines if engine != "ffmpeg"]


def box(width, height):
    return f"M0 0h{width}v{height}h-{width}Z"


def grid(index, columns, rows):
    width, height = 1880 // columns, 1040 // rows
    return 20 + index % columns * width, 20 + index // columns * height, width, height


def asset(folder, name, index, duration=None):
    source = "testsrc2=size=320x180:rate=30"
    hue = f"hue=h={index * 37}"
    options = ["-frames:v", "1", "-threads", "1"] if duration is None else [
        "-t", str(duration), "-c:v", "libx264", "-preset", "veryfast", "-threads", "2", "-pix_fmt", "yuv420p",
    ]
    target = folder / name
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, "-vf", hue,
                    *options, target], check=True)
    return name


def synthetic(name, folder):
    count, duration = SYNTHETIC[name]
    rng = random.Random(98132)
    nodes, images = [], {}
    font = INPUTS / "assets/Aileron-Bold.otf"
    for index in range(count):
        color = PALETTE[index % len(PALETTE)]
        if name == "moving-text":
            x, y, _, _ = grid(index, 20, 24)
            node = {"type": "text", "content": f"{index:03}  {index * 37 % 997:03}",
                    "font": str(font), "font-size": 20, "fill": color}
        elif name == "video-wall":
            x, y, width, height = grid(index, 4, 3)
            key = f"tile-{index}"
            images[key] = {"file": asset(folder, f"{key}.mp4", index, duration)}
            node = {"type": "path", "d": box(width - 10, height - 10),
                    "fill": {"image": key, "fit": "cover"}}
        elif name == "image-wall":
            x, y, width, height = grid(index, 12, 6)
            key = f"tile-{index % 18}"
            if key not in images:
                images[key] = {"file": asset(folder, f"{key}.png", index)}
            node = {"type": "path", "d": box(width - 12, height - 12),
                    "fill": {"image": key, "fit": "cover"}}
        elif name == "shadow-blur":
            x, y, width, height = grid(index, 20, 12)
            node = {"type": "path", "d": box(width - 25, height - 25), "fill": color,
                    "filter": "blur(2px)" if index % 3 == 0 else "drop-shadow(6px 8px 8px #112033)"}
        else:
            radius = rng.randrange(3, 49 if name == "moving-shapes" else 126)
            x, y = rng.randrange(1920), rng.randrange(1080)
            node = {"type": "path", "fill": color,
                    "d": f"M-{radius} 0a{radius} {radius} 0 1 0 {2 * radius} 0"
                         f"a{radius} {radius} 0 1 0 -{2 * radius} 0Z",
                    "opacity": 0.75}
        node.update(name=f"object-{index}", translation=[x, y, 0])
        if name != "video-wall":
            distance = 90 if name in ("moving-shapes", "long-clip") else 6
            node["animation"] = [{"tracks": [{
                "path": ["translation"], "interpolation": "CUBICSPLINE",
                "keys": [[0, [x, y, 0]], [duration / 3, [x + distance, y + distance, 0]],
                         [duration * 2 / 3, [x - distance, y, 0]], [duration, [x, y, 0]]],
            }]}]
        nodes.append(node)
    return {"version": 2, "composition": {"space": "2d", "viewBox": [0, 0, 1920, 1080]},
            "render": {"resolution": [1920, 1080], "fps": 30, "duration": duration,
                       "background": "#29334a"}, "images": images, "nodes": nodes}
