import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from vork import Session, SessionError, render


class RenderExposure(unittest.TestCase):
    def test_open_ended_chunk_reads_the_record_this_render_wrote(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = Path(directory, 'frames')
            frames.mkdir()
            current = frames / '000003-000009.meta.json'
            other = frames / '000003-000011.meta.json'

            def renderer(arguments, check):
                self.assertEqual(arguments[-4:-2], ['--frame-start', '3'])
                self.assertEqual(arguments[-2], '--report-file')
                self.assertTrue(check)
                current.write_text(json.dumps({'warnings': [{'code': 'this render'}]}))
                other.write_text(json.dumps({'warnings': [{'code': 'other render'}]}))
                Path(arguments[-1]).write_text(json.dumps({
                    'sidecars': [str(current)], 'warnings': [{'code': 'this render'}],
                }))

            with patch('vork._run_engine', renderer):
                result = render('scene.json', str(frames) + '/', frame_start=3)
            self.assertEqual(result['warnings'], [{'code': 'this render'}])

    @unittest.skipUnless(os.environ.get('VORK_BIN'), 'requires a real VORK_BIN')
    def test_session_profile_path_uses_working_directory(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory).relative_to(Path.cwd())
            scene = root / 'scene.json'
            scene.write_text(json.dumps({'version': 2, 'render': {'duration': 1},
                                         'nodes': [{'type': 'camera'}]}))
            profile = root / f'{root.name}.json'
            profile.write_text(json.dumps({'version': 1, 'base': 'std/previs'}))
            out = root / 'render.wav'
            with Session() as session:
                session.open(scene)
                with self.assertRaises(SessionError) as refused:
                    session.render(str(out), profile=profile.name)
                self.assertIn(f'read profile {profile.name} (relative to working directory {Path.cwd()})',
                              str(refused.exception))
                session.render(str(out), profile=str(profile))
                self.assertTrue(out.is_file())

    @unittest.skipUnless(os.environ.get('VORK_BIN') and os.environ.get('VORK_GPU_TESTS'),
                         'requires a real renderer and GPU')
    def test_session_reopens_after_clip_duration_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = root / 'scene.json'
            document = {
                'version': 2, 'render': {'resolution': [32, 32], 'fps': 4, 'duration': 1},
                'nodes': [
                    {'type': 'camera', 'translation': [0, 0, 4]},
                    {'type': 'mesh', 'geometry': {'std': 'sphere', 'radius': 1}},
                    {'type': 'light', 'shape': 'point', 'translation': [1, 2, 3], 'energy': 100},
                ],
            }
            options = dict(profile='std/previs', set={'samples': 1, 'denoise': False})
            scene.write_text(json.dumps(document))
            with Session() as session:
                session.open(str(scene))
                session.render(str(root / 'long'), frame_start=0, frame_end=3, **options)
                self.assertEqual(len(list((root / 'long').glob('*.png'))), 4)

                document['render']['duration'] = 0.5
                scene.write_text(json.dumps(document))
                self.assertEqual(session.open(str(scene))['revision'], 2)
                session.render(str(root / 'kept.png'), frame_start=1, frame_end=1, **options)
                with self.assertRaisesRegex(SessionError, r"frame range 0\.\.3.*frames 0\.\.1"):
                    session.render(str(root / 'invalid'), frame_start=0, frame_end=3, **options)
                session.render(str(root / 'short'), **options)

                # The omitted end initially selects the same frame as the start.
                session.render(str(root / 'last.png'), frame_start=1, **options)
                document['render']['duration'] = 2
                scene.write_text(json.dumps(document))
                self.assertEqual(session.open(str(scene))['revision'], 3)
                session.render(str(root / 'extended.png'), frame_start=7, **options)
                session.render(str(root / 'extended'), frame_start=1, **options)

            self.assertEqual(len(list((root / 'short').glob('*.png'))), 2)
            self.assertEqual(len(list((root / 'extended').glob('*.png'))), 7)
            render(str(scene), str(root / 'fresh-extended.png'), frame_start=7, **options)
            self.assertEqual((root / 'extended.png').read_bytes(), (root / 'fresh-extended.png').read_bytes())
            document['render']['duration'] = 0.5
            scene.write_text(json.dumps(document))
            render(str(scene), str(root / 'fresh-short.png'), frame_start=1, frame_end=1, **options)
            self.assertEqual((root / 'kept.png').read_bytes(), (root / 'fresh-short.png').read_bytes())

    @unittest.skipUnless(os.environ.get('VORK_BIN'), 'requires a real VORK_BIN')
    def test_wav_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory, 'scene.json')
            scene.write_text(json.dumps({'version': 2, 'render': {'fps': 4, 'duration': 1}, 'nodes': []}))
            for first, last, options in [(0, 3, {}), (1, 2, dict(frame_start=1, frame_end=2)),
                                         (2, 3, dict(frame_start=2))]:
                with self.subTest(options=options):
                    output = str(Path(directory, f'{first}.wav'))
                    result = render(str(scene), output, **options)
                    record = json.loads(Path(output + '.meta.json').read_text())
                    self.assertEqual((record['kind'], record['frame_start'], record['frame_end']),
                                     ('audio', first, last))
                    self.assertEqual(result, {'warnings': record['warnings'], 'exposure': []})

    @unittest.skipUnless(os.environ.get('VORK_BIN') and os.environ.get('VORK_GPU_TESTS'),
                         'requires a real renderer and GPU')
    def test_start_only_preserves_range_shaped_whole_exr(self):
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory, 'scene.json')
            scene.write_text(json.dumps({'version': 2, 'render': {'resolution': [32, 32], 'fps': 4, 'duration': 1},
                                         'nodes': [{'type': 'camera'}]}))
            render(str(scene), str(Path(directory, 'shot_000000-000009_%06d.exr')))
            whole = Path(directory, 'shot_000000-000009.exr.meta.json')
            before = whole.read_bytes()
            result = render(str(scene), str(Path(directory, 'shot_%06d.exr')), frame_start=0)
            chunk = json.loads(Path(directory, 'shot_000000-000003.exr.meta.json').read_text())
            self.assertEqual(result['warnings'], chunk['warnings'])
            self.assertEqual(whole.read_bytes(), before)

    @unittest.skipUnless(os.environ.get('VORK_BIN') and os.environ.get('VORK_GPU_TESTS'),
                         'requires a real renderer and GPU')
    def test_camera_override_takes_precedence_over_cuts_for_one_render(self):
        document = {
            'version': 2,
            'render': {'camera': 'front', 'resolution': [64, 48], 'duration': 2},
            'nodes': [
                {'type': 'camera', 'name': 'front', 'translation': [0, 0, 4]},
                {'type': 'camera', 'name': 'side', 'translation': [1, 0, 4]},
                {'type': 'mesh', 'name': 'ball', 'geometry': {'std': 'sphere', 'radius': 1}},
                {'type': 'light', 'shape': 'point', 'translation': [1, 3, 3], 'energy': 100},
            ],
            'animation': [{'loop': True, 'tracks': [
                {'path': ['nodes', 'ball', 'translation'], 'keys': [[0, [0, 0, 0]], [1, [0.5, 0, 0]]]},
                {'path': ['render', 'camera'], 'keys': [[0, 'front'], [0.5, 'side'], [1.5, 'side']]},
            ]}],
        }
        settings = {'samples': 1, 'denoise': False}
        options = {'at': 1.25, 'profile': 'std/previs'}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene, fixed_scene = root / 'scene.json', root / 'fixed.json'
            scene.write_text(json.dumps(document))
            cut = document['animation'][0]['tracks'][1]
            cut['keys'] = [[time, 'front'] for time, _ in cut['keys']]
            fixed_scene.write_text(json.dumps(document))

            def picture(name, camera):
                image = root / f'{name}.png'
                meta = json.loads(image.with_suffix('.png.meta.json').read_text())
                self.assertEqual(meta['frames'][0]['camera'], camera)
                return image.read_bytes()

            render(str(fixed_scene), str(root / 'fixed.png'), set=settings, **options)
            render(str(scene), str(root / 'cut.png'), set=settings, **options)
            fixed = picture('fixed', 'front')
            cut = picture('cut', 'side')
            self.assertNotEqual(fixed, cut)
            override = dict(settings, camera='front')
            with self.subTest(entry='one-shot'):
                render(str(scene), str(root / 'override.png'), set=override, **options)
                self.assertEqual(picture('override', 'front'), fixed)
            with self.subTest(entry='kept session'), Session() as session:
                session.open(str(scene))
                for name, settings_for_call, camera, expected in [
                    ('before', settings, 'side', cut),
                    ('held', override, 'front', fixed),
                    ('after', settings, 'side', cut),
                ]:
                    session.render(str(root / f'{name}.png'), set=settings_for_call, **options)
                    self.assertEqual(picture(name, camera), expected)

    def test_rational_output_rates_reach_the_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            output = os.path.join(directory, 'frame.png')
            def renderer(arguments, **_):
                Path(arguments[-1]).write_text('{"warnings": []}')
                return subprocess.CompletedProcess(arguments, 0)

            with patch('vork._engine.engine', return_value='vork'), patch('subprocess.run', side_effect=renderer) as run:
                render('shot.json', output, gpu_memory_mib=768, at=0.5, set={'fps': '30000/1001'})
            self.assertEqual(run.call_args.args[0][1:-1],
                             ['render', 'shot.json', '--gpu-memory-mib', '768', '--out', output, '--at', '0.5',
                              '--set', 'fps="30000/1001"', '--report-file'])

    def test_returns_full_precision_per_output_and_keeps_cli_stdout_visible(self):
        summary = {'frames': 2, 'coverage': 0.5, 'clipped': 0.123456789, 'near_black': 0.2, 'mean': 0.41,
                   'worst_clipped': {'share': 0.25, 'frame': 7},
                   'worst_near_black': {'share': 0.3, 'frame': 8}}
        empty = dict(frames=1, coverage=0, clipped=None, near_black=None, mean=None,
                     worst_clipped=None, worst_near_black=None)
        summaries = [summary, empty, summary]
        degradation = dict(code="nonfinite_path_samples", requested={"frame": 795, "dropped_path_samples": 4294967299}, dropped="zero samples remain in average; check inputs and rerender")
        warning = dict(code="additional_environment", requested={"node": {"name": "second", "energy": 2}}, dropped="second environment; retaining first")
        with tempfile.TemporaryDirectory() as directory:
            outputs = [os.path.join(directory, p) for p in ['still.png', 'clip.MOV', 'frames.png/', 'controls', 'exr/%06d.exr']]
            exposures = [{'output': out, 'exposure': summaries[i]} for i, out in enumerate(outputs[:3])]

            def renderer(arguments, **_):
                Path(arguments[-1]).write_text(json.dumps({
                    'exposure': exposures, 'warnings': [warning, degradation, warning],
                }))
                return subprocess.CompletedProcess(arguments, 0)

            with patch('vork._engine.engine', return_value='vork'), patch('subprocess.run', side_effect=renderer) as run:
                result = render('shot.json', outputs)
                self.assertEqual(run.call_args.kwargs, {'check': True})
            self.assertEqual(result, {'exposure': exposures, 'warnings': [warning, degradation]})


if __name__ == '__main__':
    unittest.main()
