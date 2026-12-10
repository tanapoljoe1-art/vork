import re
import unittest
from typing import get_type_hints, is_typeddict
import vork
from vork import std, _render_arguments as render_arguments
import vork.types as types


class TextPaintRename(unittest.TestCase):
    message = 'TextPaint was renamed to Paint in vork 0.7.0; use Paint'

    def test_old_types_import_names_replacement(self):
        with self.assertRaisesRegex(ImportError, f'^{re.escape(self.message)}$'):
            from vork.types import TextPaint

    def test_old_types_attribute_names_replacement(self):
        with self.assertRaisesRegex(ImportError, f'^{re.escape(self.message)}$'):
            types.TextPaint

    def test_old_types_attribute_probes_name_replacement(self):
        with self.assertRaisesRegex(ImportError, f'^{re.escape(self.message)}$'):
            hasattr(types, "TextPaint")
        with self.assertRaisesRegex(ImportError, f'^{re.escape(self.message)}$'):
            getattr(types, "TextPaint", None)

    def test_package_import_reports_missing_export(self):
        with self.assertRaisesRegex(ImportError, "^cannot import name 'TextPaint' from 'vork'"):
            from vork import TextPaint

    def test_other_missing_attributes_raise_attribute_error(self):
        with self.assertRaises(AttributeError):
            vork.TextPaint
        with self.assertRaises(AttributeError):
            types.MissingPaint


class GeneratedTypes(unittest.TestCase):
    def test_compositor_step_binding_replaces_node_binding(self):
        self.assertEqual(set(get_type_hints(types.StepBinding)), {"step"})
        self.assertEqual(types.StepBinding.__required_keys__, {"step"})
        self.assertFalse(hasattr(types, "NodeBinding"))

    def test_argv_builder_is_private(self):
        import vork
        self.assertFalse(hasattr(vork, "render_arguments"))

    def test_all_references_resolve(self):
        for value in vars(types).values():
            if is_typeddict(value):
                get_type_hints(value)
        self.assertIn('nodes', types.Scene.__required_keys__)

    def test_object_unions_preserve_shared_fields_and_branch_requirements(self):
        self.assertNotIn('passes', get_type_hints(types.FileProgram))
        self.assertNotIn('passes', get_type_hints(types.SourceProgram))
        self.assertNotIn('bindings', get_type_hints(types.FileProgram))
        self.assertIn('type', types.InlineBuffer.__required_keys__)
        self.assertIn('file', types.FileProgram.__required_keys__)
        self.assertNotIn('source', types.FileProgram.__required_keys__)
        self.assertIn('pass_index', get_type_hints(types.TransformNode))
        self.assertIn('blend', get_type_hints(types.TrackLayer))

    def test_public_variants_have_semantic_names(self):
        for name in ('TransformNode', 'MeshNode', 'AssetNode', 'CameraNode', 'LightNode',
                     'Settings', 'ProfileFile', 'InlineBuffer', 'FileBuffer',
                     'FileProgram', 'SourceProgram', 'TrackLayer', 'ClipLayer'):
            self.assertTrue(is_typeddict(getattr(types, name)), name)

    def test_only_seed_samples_and_denoise_are_public_settings(self):
        self.assertEqual(set(get_type_hints(types.Settings)), {'seed', 'samples', 'denoise'})
        for internal in ['RasterIntegrator', 'PathIntegrator', 'Denoiser', 'FastGi', 'Probes']:
            self.assertFalse(hasattr(types, internal), internal)

    def test_geometry_includes_kernel_buffers_and_authoring_shorthand(self):
        fields = get_type_hints(types.BufferGeometry)
        self.assertIn('attributes', types.BufferGeometry.__required_keys__)
        self.assertNotIn('std', fields)
        self.assertIn('std', types.StdGeometry.__required_keys__)
        self.assertIn('font', get_type_hints(types.StdGeometry))
        for name in ['StdSphereGeometry', 'StdTextGeometry', 'StdExtrudeGeometry']:
            self.assertFalse(hasattr(types, name), name)

    def test_std_uses_shared_cli(self):
        self.assertEqual(std('rounded_box', name='ball')['geometry']['ball']
                         ['attributes']['POSITION'], 'ball_position')

    def test_removed_render_aliases_fail(self):
        for option in ['samples', 'resolution', 'previs']:
            with self.assertRaisesRegex(TypeError, 'unknown option'):
                render_arguments('shot.json', 'a.png', **{option: 1})

    def test_render_channels_default_and_all(self):
        self.assertEqual(render_arguments('shot.json', 'a.png'), ['render', 'shot.json', '--out', 'a.png'])
        self.assertEqual(render_arguments('shot.json', 'a.png', channels=['all']),
                         ['render', 'shot.json', '--out', 'a.png', '--channels', 'all'])

    def test_render_options_map_to_cli_flags(self):
        self.assertEqual(render_arguments('shot.json', 'a.png', at=0, set={'resolution': [64, 32]}),
                         ['render', 'shot.json', '--out', 'a.png', '--at', '0', '--set', 'resolution=[64,32]'])
        self.assertEqual(render_arguments('shot.json', 'a.png', at='1/24'),
                         ['render', 'shot.json', '--out', 'a.png', '--at', '1/24'])
        for size in ('16x24', '16,24'):
            self.assertEqual(render_arguments('shot.json', 'a.png', set={'resolution': size})[-2:],
                             ['--set', 'resolution=' + size])
        self.assertEqual(render_arguments('shot.json', 'a.png', set={'camera': 'side view'}),
                         ['render', 'shot.json', '--out', 'a.png', '--set', 'camera="side view"'])
        for key in ['render.camera', 'render.background', 'render.resolution', 'settings.seed', 'exposure']:
            with self.assertRaisesRegex(TypeError, 'unknown render-call field'):
                render_arguments('shot.json', 'a.png', set={key: 1})
        self.assertEqual(render_arguments('shot.json', 'a.png', set={'samples': 7}),
                         ['render', 'shot.json', '--out', 'a.png', '--set', 'samples=7'])
        self.assertNotIn('--previs', render_arguments('shot.json', ['a.mp4', 'b']))
        self.assertEqual(render_arguments('shot.json', 'a.png', profile='std/draft', set={'seed': 4}),
                         ['render', 'shot.json', '--out', 'a.png', '--profile', 'std/draft', '--set', 'seed=4'])
        for key in ('frame_start', 'frame_end'):
            with self.assertRaises(TypeError):
                render_arguments('shot.json', 'frames/', set={key: 1})
        self.assertEqual(render_arguments('shot.json', 'frames/', frame_start=3, frame_end=7),
                         ['render', 'shot.json', '--out', 'frames/', '--frame-start', '3', '--frame-end', '7'])

    def test_at_time_accepts_float_or_rational_string_across_entry_points(self):
        from typing import Optional, Union

        expected = Optional[Union[float, str]]
        for fn in (vork.render, render_arguments, vork.Session.render, vork.export_asset):
            self.assertEqual(get_type_hints(fn)['at'], expected, fn.__qualname__)

    def test_examples_do_not_import_private_vork_modules(self):
        import ast
        from pathlib import Path

        examples = Path(__file__).resolve().parents[2] / 'examples'
        if not examples.is_dir():
            self.skipTest('examples directory unavailable')
        offenders = []
        for path in sorted(examples.rglob('*.py')):
            tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('vork._'):
                    offenders.append(f'{path.relative_to(examples)}:{node.lineno}: {node.module}')
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith('vork._'):
                            offenders.append(f'{path.relative_to(examples)}:{node.lineno}: {alias.name}')
        self.assertEqual(offenders, [])

    def test_generated_builder_contracts_resolve_and_match_rust_schemas(self):
        import inspect
        import json
        from pathlib import Path
        import vork.sim.contract as sim_contract

        for value in vars(sim_contract).values():
            if is_typeddict(value):
                get_type_hints(value)

        # VolumeSource is a discriminated union, not a widened float | Vector field.
        self.assertIs(get_type_hints(sim_contract.ScalarVolumeSource)['value'], float)
        self.assertEqual(get_type_hints(sim_contract.VelocityVolumeSource)['value'], sim_contract.Vector)
        self.assertNotIn('blend_rate', get_type_hints(sim_contract.ScalarVolumeSource))
        self.assertIn('blend_rate', get_type_hints(sim_contract.ScalarBlendVolumeSource))

        # RigidCollider omits node-owned placement/motion fields and forbids mass on triangle meshes.
        primitive_fields = set(get_type_hints(sim_contract.RigidPrimitiveCollider))
        mesh_fields = set(get_type_hints(sim_contract.RigidMeshCollider))
        self.assertIn('mass', primitive_fields)
        self.assertNotIn('mass', mesh_fields)
        for field in ('translation', 'rotation', 'velocity', 'angular_velocity'):
            self.assertNotIn(field, primitive_fields)
            self.assertNotIn(field, mesh_fields)
        for struct in (
            sim_contract.RigidBody,
            sim_contract.RigidFrame,
        ):
            self.assertEqual(get_type_hints(struct)['rotation'], sim_contract.Rotation)
        self.assertIn('euler', get_type_hints(sim_contract.RotationEuler))

        # Per D-024, every simulation builder with dt accepts numeric seconds or rational strings.
        for struct in (sim_contract.SmokeOptions, sim_contract.RigidOptions, sim_contract.ParticleOptions):
            self.assertEqual(get_type_hints(struct)['dt'], str | float, struct.__name__)

        # Std helper defaults match the Rust-emitted builders.schema.json.
        builders = json.loads((Path(__file__).resolve().parent / '../ts/builders.schema.json').read_text())
        sky_sig = inspect.signature(vork.sky)
        for key, prop in builders['std']['helpers']['sky']['schema']['properties'].items():
            self.assertEqual(sky_sig.parameters[key].default, prop['default'], key)
        env_sig = inspect.signature(vork.environment_image)
        env_props = builders['std']['helpers']['environment']['schema']['properties']
        self.assertEqual(env_sig.parameters['threshold'].default, env_props['threshold']['default'])
        self.assertEqual(env_sig.parameters['fps'].default, env_props['fps']['x-sdk-default'])


if __name__ == '__main__':
    unittest.main()
