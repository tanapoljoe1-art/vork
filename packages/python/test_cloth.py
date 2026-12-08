"""Authoring contracts for private fixed-clock cloth, without a GPU."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vork.cloth import attach, closed_components, outward


def scene():
    return dict(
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
        ),
        geometry=dict(mesh=dict(attributes=dict(POSITION="p", TEXCOORD_0="uv"))),
    )


class ClothTest(unittest.TestCase):
    def test_only_closed_oriented_components_get_interior_recovery(self):
        # The tetrahedron has independent render vertices on each face.
        a, b, c, d = (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)
        points = [a, c, b, a, b, d, b, c, d, c, a, d,
                  (4, 0, 0), (4, 1, 0), (4, 0, 1),
                  (5, 0, 0), (5, 1, 0), (5, 0, 1)]
        faces = [list(range(i, i + 3)) for i in range(0, len(points), 3)]
        labels = closed_components(points, faces)
        self.assertGreater(labels[0], 0)
        self.assertEqual(labels, [labels[0]] * 4 + [0, 0])
        faces[0].reverse()
        self.assertEqual(closed_components(points, faces), [0] * 6)

    def test_closed_components_are_wound_outward_and_sheets_kept(self):
        # A split-vertex tetrahedron wound inside out, and an open triangle.
        a, b, c, d = (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)
        points = [a, b, c, a, d, b, b, d, c, c, d, a, (5, 0, 0), (6, 0, 0), (5, 1, 0)]
        faces = [list(range(i, i + 3)) for i in range(0, 15, 3)]
        labels = closed_components(points, faces)
        self.assertEqual(labels, [1, 1, 1, 1, 0])
        wound = outward(points, faces, labels)
        volume = sum(
            (lambda p, q, r: p[0] * (q[1] * r[2] - q[2] * r[1]) - p[1] * (q[0] * r[2] - q[2] * r[0])
             + p[2] * (q[0] * r[1] - q[1] * r[0]))(*(points[i] for i in f))
            for f in wound[:4]
        )
        self.assertGreater(volume, 0)
        self.assertEqual(wound[:4], [[f[0], f[2], f[1]] for f in faces[:4]])
        self.assertEqual(wound[4], faces[4])
        # An outward solid is unchanged.
        self.assertEqual(outward(points, wound, labels), wound)

    def test_surface_and_clock_preserved(self):
        s = scene()
        s["simulation"] = dict(dt="1/120", t0=0, seed=42, state=[], init=[], steps=[])
        before = copy.deepcopy(s["nodes"][0]["materials"])
        attach(s, "fabric", pins=[0])
        self.assertEqual(s["simulation"]["dt"], "1/120")
        self.assertEqual(s["simulation"]["seed"], 42)
        self.assertEqual(s["nodes"][0]["materials"], before)
        g = s["geometry"][s["nodes"][0]["geometry"]]
        self.assertEqual(g["attributes"]["TEXCOORD_0"], "uv")
        self.assertNotEqual(g["attributes"]["POSITION"], "p")
        grown = s["simulation"]["repeats"][-1]["grow"]["buffers"]
        self.assertTrue(all(s["buffers"][k]["dims"] == [1, 1, 1] for k in grown))
        self.assertTrue(
            all(
                '#include "sim/soft/solver.slang"' in p["source"]
                for p in s["programs"].values() if "source" in p
            )
        )

    def test_self_contact_without_a_body_emits_no_body_hooks(self):
        s = scene()
        attach(s, "fabric")
        for name, program in s["programs"].items():
            with self.subTest(program=name):
                source = program.get("source", "")
                self.assertNotIn("cloth_body_generate", source)
                self.assertNotIn("cloth_collider_update", source)

    def test_rest_positions_and_named_capacity_receipt(self):
        s = scene()
        positions = copy.deepcopy(s["buffers"]["p"]["data"])
        attach(s, "fabric", collision_margin=0.006)
        grow = s["simulation"]["repeats"][-1]["grow"]
        self.assertEqual(s["buffers"][grow["count"]], dict(type="u32", data=[0]))
        self.assertEqual(len(grow["buffers"]), 8)
        self.assertTrue(set(grow["buffers"]).issubset(s["simulation"]["state"]))
        rest = next(v for k, v in s["buffers"].items() if k.endswith("rest_position"))
        self.assertEqual(rest["data"], positions)
        self.assertTrue(all("contact_status" in s["materials"][name]["inputs"] for name, program in s["programs"].items() if "source" in program))

    def test_contact_refresh_does_not_depend_on_iteration_factors(self):
        for iterations in (2, 30, 32, 34, 64, 66):
            with self.subTest(iterations=iterations):
                s = scene()
                attach(s, "fabric", iterations=iterations)
                sim = s["simulation"]
                steps = sim["steps"]
                self.assertEqual(sum(k.endswith("_reserve_contacts") for k in steps), 1)
                sweeps = sum(
                    repeat["iterations"] for repeat in sim["repeats"]
                    if steps[repeat["end"] - 1].endswith("_apply_contacts")
                )
                self.assertEqual(sweeps, iterations)

    def test_collider_contacts_are_solved_after_the_last_structural_sweep(self):
        s = scene()
        s["nodes"].append(dict(type="mesh", name="collider", geometry="mesh"))
        attach(s, "fabric", collider="collider", iterations=30)
        steps = s["simulation"]["steps"]
        publish = next(i for i, step in enumerate(steps) if step.endswith("_publish"))
        prefix = steps[publish].removesuffix("publish")
        # The final refresh gathers collider rows only; self rows keep the
        # tick's single self-contact refresh.
        self.assertEqual(steps[publish-6:publish], [prefix + name for name in (
            "snapshot", "count_body_contacts", "reserve_contacts",
            "body_generate", "contacts", "apply_contacts")])
        self.assertEqual(sum(step.endswith("_self_refit") for step in steps), 1)
        self.assertIn(dict(start=publish-2, end=publish, iterations=30),
                      s["simulation"]["repeats"])

    def test_collider_accepts_inline_and_read_only_state_rows(self):
        # The SDK reads source rows. Installation owns geometry reference admission.
        for inline in [True, False]:
            s = scene()
            position = dict(type="vec3", data=[[0, -1, 0], [1, -1, 0], [0, -1, 1]])
            indices = dict(type="u32", data=[0, 2, 1])
            if inline:
                shape = dict(attributes=dict(POSITION=position), indices=indices)
            else:
                s["buffers"].update(collider_p=position, collider_indices=indices)
                s["simulation"] = dict(dt="1/240", state=["collider_p"])
                shape = dict(attributes=dict(POSITION="collider_p"), indices="collider_indices")
            shape["attributes"]["NORMAL"] = dict(type="vec3", data=[[0, 1, 0]] * 3)
            s["geometry"]["proxy"] = shape
            s["nodes"].append(dict(type="mesh", name="collider", geometry="proxy"))
            with self.subTest(inline=inline):
                attach(s, "fabric", collider="collider")
                self.assertTrue(any({"geometry": "collider"} in m.get("inputs", {}).values()
                                    for m in s["materials"].values()))

    def test_collider_requires_source_positions(self):
        for attributes in ({}, {"POSITION": dict(type="vec3", dims=[3, 1, 1])}):
            s = scene()
            s["geometry"]["proxy"] = dict(attributes=attributes)
            s["nodes"].append(dict(type="mesh", name="collider", geometry="proxy"))
            before = copy.deepcopy(s)
            with self.subTest(attributes=attributes):
                with self.assertRaisesRegex(
                    ValueError, "cloth collider POSITION: provide an in-memory vec3 data buffer"
                ):
                    attach(s, "fabric", collider="collider")
                self.assertEqual(s, before)

    def test_collider_ownership_is_checked_at_scene_admission(self):
        for options in ({}, {"name": "jelly"}):
            with self.subTest(options=options):
                s = scene()
                s["simulation"] = dict(dt="1/240", solvers=[
                    dict(library="sim/soft", options=options),
                ])
                s["geometry"]["proxy"] = dict(
                    attributes=dict(POSITION="p"),
                    status=dict(buffer="jelly_inversion"),
                )
                s["nodes"].append(dict(type="mesh", name="proxy", geometry="proxy"))
                attach(s, "fabric", collider="proxy")
                self.assertTrue(any({"geometry": "proxy"} in m.get("inputs", {}).values()
                                    for m in s["materials"].values()))

    def test_authored_predecessor_normals_survive(self):
        s = scene()
        normals = [[0, -1, 0]] * 3
        s["buffers"]["artist_normal"] = dict(type="vec3", data=normals)
        s["geometry"]["mesh"]["attributes"]["NORMAL"] = "artist_normal"
        attach(s, "fabric")
        g = s["geometry"][s["nodes"][0]["geometry"]]
        self.assertEqual(s["buffers"][g["attributes"]["NORMAL"]]["data"], normals)

    def test_invalid_attachment_is_transactional(self):
        for kwargs in [
            dict(dt=0),
            dict(iterations=3),
            dict(density=0),
            dict(collision_margin=-1),
            dict(pins=[3]),
            dict(collider="fabric"),
        ]:
            s = scene()
            original = copy.deepcopy(s)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                attach(s, "fabric", **kwargs)
            self.assertEqual(s, original)

    def test_duplicate_faces_are_rejected(self):
        s = scene()
        s["buffers"]["index"] = dict(type="u32", data=[0, 1, 2, 2, 1, 0])
        s["geometry"]["mesh"]["indices"] = "index"
        with self.assertRaisesRegex(ValueError, "remove duplicate"):
            attach(s, "fabric")

    def test_clock_and_frame_errors_name_fix(self):
        s = scene()
        s["simulation"] = dict(dt="1/120")
        with self.assertRaisesRegex(ValueError, "share scene.simulation.dt"):
            attach(s, "fabric", dt="1/240")
        s = scene()
        s["nodes"][0]["translation"] = [1, 0, 0]
        with self.assertRaisesRegex(ValueError, "bake translation"):
            attach(s, "fabric")
        s = scene()
        attach(s, "fabric")
        with self.assertRaisesRegex(ValueError, "already attached|in-memory"):
            attach(s, "fabric")


if __name__ == "__main__":
    unittest.main()
