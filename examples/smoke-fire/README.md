# Smoke and fire

Generate five editable scenes with the matching vork Python SDK and executable.
Use `python3` if that is the name of your Python command.

```sh
python examples/smoke-fire/generate.py /tmp/smoke-fire
vork render /tmp/smoke-fire/campfire.json --profile std/path --at 0.5 --out /tmp/campfire.png
vork render /tmp/smoke-fire/chimney-smoke.json --profile std/path --at 1 --out /tmp/chimney.png
vork help sim smoke
```

Use `--look candle` to generate a single scene. The solver starts at ambient
conditions and advances on a fixed clock. Set `--at` to give each source time
to build up. Use `std/path` to see the volume.

| Look | Time in seconds | Source |
| --- | ---: | --- |
| Campfire | 0.5 | Warm inlet with lateral acceleration from [swirl.slang](swirl.slang) |
| Candle | 0.25 | Small, hot inlet above the wick |
| Explosion puff | 0.167 | Brief lobed burst from [puff.slang](puff.slang) |
| Chimney smoke | 1 | Warm soot rising from the chimney mouth |
| Ground fog | 0.167 | Shallow bank from [fog.slang](fog.slang) |

Edit the inlet rates, domain and medium settings in [generate.py](generate.py),
then regenerate the scenes. Density controls absorption and scattering.
For a rolling smoke-only plume using `region: "surface"` shell emission, run:

```sh
python examples/smoke-fire/surface_plume.py > /tmp/surface-plume.json
vork render /tmp/surface-plume.json --profile std/path --at 2 --out /tmp/surface-plume.png
```
Temperature drives an artistic emission ramp in the three hot looks. The
explosion puff models buoyant motion in an incompressible gas. Use a larger
domain if the plume reaches the walls during a longer render.

Exhaustive setup warms the smoke solver. Custom programs can compile on first
use. Advancing one second replays 120 simulation ticks from the start or resumes
from a saved checkpoint. Lowering image resolution reduces rendering work while
the simulation grid and tick count stay fixed.
