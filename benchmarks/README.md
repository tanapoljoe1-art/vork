# Rendering benchmarks

Each comparison times complete renders or exports on the same machines. The
exception is the EEVEE side of the bird movies, which projects movie time from
warm frames and leaves out simulation.

- [2D exports vs Remotion, HyperFrames and fframes](vs-2d/README.md): the pinned
  NVIDIA L4 replay of twelve 1080p clips puts vork 2.4–14.8× ahead of Remotion
  and 3.2–13.3× ahead of HyperFrames.
- [Seven movies vs Blender EEVEE](vs-eevee/README.md): vork rendered every 1080p
  movie 1.1–2.3× faster.
- [One million birds](birds/README.md): a 192-frame 1080p skim in 92 s on one L4,
  simulation and encoding included, against 774–1,059 s projected for EEVEE to
  draw the same flock.

Each comparison gives its build, settings and timing method. The shared vork
scene inputs are beside [the runner](run.py). [Asset credits](assets/README.md)
cover the included models.
