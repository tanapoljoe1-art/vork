"""Authoring contracts for native cloth via vork.sim.soft and retirement of vork.cloth.attach."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vork
from vork.cloth import attach


def scene():
    return dict(
        version=2,
        nodes=[
            dict(
                type="mesh",
                name="fabric",
                geometry="mesh",
                materials=[dict(inputs=dict(base_color=[1, 0, 0]))],
            )
        ],
        buffers=dict(
            p=dict(type="vec3", data=[[0, 0, 0], [1, 0, 0], [0, 0, 1]]),
            uv=dict(type="vec2", data=[[0, 0], [1, 0], [0, 1]]),
            idx=dict(type="u32", data=[0, 1, 2]),
        ),
        geometry=dict(mesh=dict(attributes=dict(POSITION="p", TEXCOORD_0="uv"), indices="idx")),
    )


class ClothTest(unittest.TestCase):
    def test_legacy_attach_is_retired_with_actionable_error(self):
        with self.assertRaises(RuntimeError) as ctx:
            attach(scene(), "fabric", pins=[0])
        msg = str(ctx.exception)
        self.assertIn("vork.sim.soft", msg)
        self.assertIn("vork help sim/soft", msg)

    def test_sim_soft_builds_native_cloth_with_zero_inline_programs(self):
        s = scene()
        s["simulation"] = dict(dt="1/120", t0=0, seed=42, state=[], init=[], steps=[])
        before = copy.deepcopy(s["nodes"][0]["materials"])
        vork.sim.soft(s, name="cloth", body="fabric", pins=[0], dt="1/120")
        self.assertEqual(s["simulation"]["dt"], "1/120")
        self.assertEqual(s["simulation"]["seed"], 42)
        self.assertEqual(s["nodes"][0]["materials"], before)
        self.assertEqual(s["nodes"][0]["geometry"], "mesh")
        self.assertTrue(
            all("source" not in p and "program" in p for p in s["programs"].values())
        )
        self.assertEqual(s["buffers"]["cloth_mass"]["data"][0], 0.0)
        self.assertGreater(s["buffers"]["cloth_mass"]["data"][1], 0.0)


if __name__ == "__main__":
    unittest.main()
