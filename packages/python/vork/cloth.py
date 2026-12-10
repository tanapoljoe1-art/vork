"""Retired Python cloth helper; cloth now lives in vork.sim.soft."""


def attach(*args, **kwargs):
    raise RuntimeError(
        "vork.cloth.attach has been retired; use "
        "vork.sim.soft(scene, name=..., body=..., pins=..., collider=...) "
        "instead (see `vork help sim/soft`)"
    )
