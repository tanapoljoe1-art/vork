"""Write a minimal rolling surface-emission smoke plume scene to stdout."""
import argparse
import json

import vork


def build_scene(voxel_size=0.25):
    scene = {
        "version": 2,
        "nodes": [
            {"type": "camera", "name": "camera", "translation": [18, 12, 38], "target": [0, 10, 0],
             "material": {"program": "std/camera", "inputs": {"lens": 50}}},
            {"type": "light", "name": "sun", "shape": "sun", "energy": 3.5, "translation": [14, 16, 10], "target": [0, 0, 0]},
            {"type": "light", "name": "sky", "shape": "environment", "energy": 0.04, "material": "sky"},
            {"type": "mesh", "name": "ground", "geometry": {"std": "box", "size": [120, 0.2, 120]},
             "translation": [0, -0.1, 0], "materials": ["ground"]},
        ],
        "materials": {
            "sky": {"program": "std/sky"},
            "ground": {"inputs": {"base_color": [0.16, 0.15, 0.14], "specular_roughness": 0.92}},
        },
        "render": {"camera": "camera", "resolution": [960, 540], "fps": 24, "duration": 3,
                   "motion_blur": {"shutter": 0}},
    }
    vent = {"shape": "sphere", "center": [0, 3, 0], "radius": 2.5, "region": "surface"}
    vork.sim.smoke(
        scene,
        name="plume",
        dt=1 / 24,
        seed=19,
        domain={"center": [0, 16, 0], "size": [32, 32, 32], "voxel_size": voxel_size},
        sources=[
            {**vent, "field": "density", "operation": "maximum", "value": 0.6},
            {**vent, "field": "temperature", "operation": "maximum", "value": 80},
            {**vent, "field": "velocity", "operation": "maximum", "value": [0.8, 10, 0]},
        ],
        boundary={"x_min": "open", "x_max": "open", "y_min": "closed", "y_max": "open",
                  "z_min": "open", "z_max": "open"},
        buoyancy=0.008,
        cooling_rate=0.15,
        shaping={"turbulence": {"swirl_size": 4.0, "amplitude": 1.6,
                                "threshold_field": "density", "threshold": 0.005}},
        look={"extinction": 3.0, "emission": [0, 0, 0]},
    )
    return scene


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voxel-size", type=float, default=0.25)
    args = parser.parse_args()
    print(json.dumps(build_scene(args.voxel_size)))
