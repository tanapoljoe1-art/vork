import copy
import tempfile
import unittest

import vork
import json
from pathlib import Path
from vork._assembly import assemble, resource_name


class LibraryCore(unittest.TestCase):
    def test_geo_reads_saved_operands_and_adds_to_live_scene(self):
        scene = {'version': 2, 'nodes': [], 'geometry': {'box': {'std': 'box'}}}
        with tempfile.TemporaryDirectory() as directory:
            snapshot = vork.write_scene(scene, Path(directory) / 'snapshot.json')
            # This resource belongs to the live scene and cannot be sent as JSON.
            unrelated = {'data': object()}
            scene['buffers'] = {'unrelated': unrelated}
            result = vork.geo.bevel(scene, 'soft', input='box', width=0.1, scene_path=snapshot)
            self.assertEqual(result['added']['geometry'], ['soft_mesh'])
            self.assertIn('soft_mesh', scene['geometry'])
            self.assertIs(scene['buffers']['unrelated'], unrelated)
            self.assertIn('hill_mesh', vork.geo.terrain(scene, 'hill',
                          height=[[0, 0], [0, 1]], spacing=1)['added']['geometry'])

    def test_volume_scatter_feeds_fracture_and_rejects_pieces(self):
        scene = {'version': 2, 'nodes': [], 'geometry': {'box': {'std': 'box', 'size': [0.6, 0.28, 0.24]}}}
        sites = vork.geo.scatter(scene, 'sites', geometry='box', volume_count=6, seed=7)
        self.assertEqual(len(sites), 6)
        self.assertEqual(sites, vork.geo.scatter(scene, 'sites', geometry='box', volume_count=6, seed=7))
        cut = vork.geo.fracture(scene, 'brick', input='box', sites=sites)
        self.assertEqual(len(cut['pieces']), 6)
        self.assertGreater(len(cut['adjacency']), 0)
        rough = vork.geo.fracture(
            scene, 'rough', input='box', sites=sites, seed=3,
            noise={'amplitude': 0.01, 'wavelength': 0.06, 'detail': 0.015, 'octaves': 3},
        )
        self.assertEqual(len(rough['pieces']), 6)
        self.assertGreater(len(rough['adjacency']), 0)
        rough_geom = scene['geometry'][rough['pieces'][0]['name']]
        self.assertGreater(len(rough_geom['attributes']['POSITION']['data']), 120)
        with self.assertRaises(TypeError):
            vork.geo.fracture(scene, 'bad', input='box', pieces=6)

    def test_fracture_preserves_attributes_slots_seams_and_rejects_atomically(self):
        # Outward-wound 0.48 x 0.009 x 0.36 box translated to (3, 2, -5).
        positions = [
            [3 - 0.24, 2 - 0.0045, -5 - 0.18], [3 + 0.24, 2 - 0.0045, -5 - 0.18],
            [3 + 0.24, 2 + 0.0045, -5 - 0.18], [3 - 0.24, 2 + 0.0045, -5 - 0.18],
            [3 - 0.24, 2 - 0.0045, -5 + 0.18], [3 + 0.24, 2 - 0.0045, -5 + 0.18],
            [3 + 0.24, 2 + 0.0045, -5 + 0.18], [3 - 0.24, 2 + 0.0045, -5 + 0.18],
        ]
        indices = [
            0, 2, 1, 0, 3, 2,  # -Z
            4, 5, 6, 4, 6, 7,  # +Z
            0, 4, 7, 0, 7, 3,  # -X
            1, 2, 6, 1, 6, 5,  # +X
            0, 1, 5, 0, 5, 4,  # -Y
            3, 7, 6, 3, 6, 2,  # +Y
        ]
        scene = {
            'version': 2,
            'nodes': [],
            'buffers': {'positions': {'type': 'vec3', 'data': positions}},
            'geometry': {
                'source': {
                    'attributes': {
                        'POSITION': 'positions',
                        'COLOR_0': {'type': 'vec4', 'data': [[0.25, 0.5, 0.75, 1.0]] * 8},
                        'TEXCOORD_0': {'type': 'vec2', 'data': [[0.25, 0.75]] * 8},
                    },
                    'indices': {'type': 'u32', 'data': indices},
                    'material_ranges': [
                        {'start': 18, 'count': 18, 'material_index': 1},
                        {'start': 0, 'count': 18, 'material_index': 0},
                        {'start': 18, 'count': 0, 'material_index': 0},
                    ],
                },
            },
        }
        sites = [[2.9, 2.0, -5.0], [3.1, 2.0, -5.0]]
        cut = vork.geo.fracture(
            scene, 'pane', input='source', sites=sites,
            materials=['front', 'back'], interior_material='edge',
        )
        self.assertEqual(len(cut['pieces']), 2)
        self.assertEqual(len(cut['adjacency']), 1)
        seam = cut['adjacency'][0]
        self.assertAlmostEqual(seam['area'], 0.009 * 0.36, places=6)
        for got, want in zip(seam['centroid'], (3.0, 2.0, -5.0)):
            self.assertAlmostEqual(got, want, places=6)
        for node in scene['nodes']:
            self.assertEqual(node['materials'], ['front', 'back', 'edge'])
            geom = scene['geometry'][node['geometry']]
            slots = {r['material_index'] for r in geom['material_ranges']}
            self.assertEqual(slots, {0, 1, 2})
            for r in geom['material_ranges']:
                if r['material_index'] < 2:
                    s, e = r['start'], r['start'] + r['count']
                    for c in geom['attributes']['COLOR_0']['data'][s:e]:
                        for a, b in zip(c, (0.25, 0.5, 0.75, 1.0)):
                            self.assertAlmostEqual(a, b, places=5)
                    for uv in geom['attributes']['TEXCOORD_0']['data'][s:e]:
                        for a, b in zip(uv, (0.25, 0.75)):
                            self.assertAlmostEqual(a, b, places=5)
        # Duplicate name and open mesh reject without mutating scene.
        before = copy.deepcopy(scene)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            vork.geo.fracture(scene, 'pane', input='source', sites=sites)
        self.assertEqual(scene, before)
        bad_scene = copy.deepcopy(before)
        bad_scene['geometry']['open'] = copy.deepcopy(bad_scene['geometry']['source'])
        bad_scene['geometry']['open']['indices']['data'] = indices[:-3]
        bad_scene['geometry']['open'].pop('material_ranges')
        snap = copy.deepcopy(bad_scene)
        with self.assertRaises(ValueError):
            vork.geo.fracture(bad_scene, 'bad', input='open', sites=sites)
        self.assertEqual(bad_scene, snap)

    def test_assembly(self):
        scene = {'version': 2, 'nodes': []}
        for name in ['hill', 'island']:
            key = resource_name(name, 'height')
            self.assertEqual(key, name + '_height')
            fragment = {'buffers': {key: {'type': 'f32', 'data': [1]}},
                        'nodes': [{'name': key, 'type': 'node'}]}
            self.assertEqual(assemble(scene, name, fragment)['added'], {'buffers': [key], 'nodes': [key]})
        before = copy.deepcopy(scene)
        with self.assertRaisesRegex(ValueError, 'island: duplicate nodes'):
            assemble(scene, 'island', {'buffers': {'island_new': {}}, 'nodes': fragment['nodes']})
        self.assertEqual(scene, before)
        self.assertTrue(vork.geo)
        self.assertFalse(hasattr(vork.sim, 'validate'))
        for bad in ['a.b', 'a/b']:
            with self.assertRaises(ValueError):
                resource_name(bad, 'height')
            with self.assertRaises(ValueError):
                resource_name('hill', bad)
            with self.assertRaises(ValueError):
                assemble(scene, 'hill', {'nodes': [{'name': 'hill_' + bad}]})

    def test_contract(self):
        cases = Path(__file__).resolve().parents[2] / 'libraries/sim/smoke/contract-cases.json'
        for i, case in enumerate(json.loads(cases.read_text())):
            scene = {'version': 2, 'nodes': []} | case.get('scene', {})
            with self.subTest(case=case):
                options = dict(name='gas' + str(i), **case['options'])
                if 'error' in case:
                    with self.assertRaisesRegex(ValueError, case['error']):
                        vork.sim.smoke(scene, **options)
                else:
                    result = vork.sim.smoke(scene, **options)
                    self.assertIn(options['name'] + '_density', result['added']['buffers'])
                    self.assertEqual(scene['simulation']['t0'], 0)
                    if 'steps' in case:
                        expected = [options['name'] + '_' + step for step in case['steps']]
                        self.assertEqual(scene['simulation']['steps'][:len(expected)], expected)
