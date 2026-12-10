import sys
from pathlib import Path
import json
import os
import subprocess
import tempfile
import threading
from textwrap import dedent
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch
from vork import Session, SessionError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from test_support import write_executable

WORKER = '''#!/usr/bin/env python3
import json, os, sys
from vork._version import VERSION
if '--version' in sys.argv:
    print(f'vork {VERSION} (commit abcdef123456; API v2)'); sys.exit(0)
requests, revision = [], 0
for line in sys.stdin:
    r = json.loads(line); requests.append(r)
    if r['op'] == 'open':
        if r.get('document', {}).get('nodes', [{}])[0].get('energy') == 'bright':
            reply = {'id': r['id'], 'ok': False, 'kind': 'scene', 'error': 'load scene (document): nodes.key.energy: invalid type: string'}
        else:
            revision += 1
            reply = {'id': r['id'], 'ok': True, 'revision': revision, 'reuse': 'reinstalled' if revision == 1 else 'updated',
                     'changed': [] if revision == 1 else [['nodes', 'key', 'energy']]}
    elif r['op'] == 'render':
        if r['out'][0] == 'lost.png':
            print(json.dumps({'id': r['id'], 'ok': False, 'kind': 'device', 'error': 'injected frame timeout',
                              'terminal_error': 'the GPU was lost; restart the session'}), flush=True)
            sys.exit(4)
        if r['out'][0].endswith('.jpg'):
            reply = {'id': r['id'], 'ok': False, 'kind': 'usage', 'error': 'unrecognized extension'}
        else:
            renders = sum(1 for q in requests if q['op'] == 'render')
            reply = {'id': r['id'], 'ok': True, 'revision': revision, 'reuse': 'reinstalled' if renders == 1 else 'updated', 'installs': 1,
                     'provisional': r.get('provisional') is True, 'result': {'warnings': [{'code': 'x', 'requested': {}, 'dropped': 'y'}], 'exposure': [{'output': r['out'][0], 'exposure': {'frames': 1}}], 'frames': 1}}
    else:
        reply = {'id': r['id'], 'ok': True}
    if reply['ok'] and r['op'] == 'open':
        reply['_internal'] = dict(revision=revision, install_count=0, install_ms=0, wall_ms=1)
    if reply['ok'] and r['op'] == 'render':
        reply['_internal'] = dict(revision=revision, reuse=reply['reuse'], install_count=int(reply['reuse'] == 'reinstalled'), install_ms=0)
    sys.stdout.write(json.dumps(reply) + '\\n'); sys.stdout.flush()
    if r['op'] == 'close':
        with open(os.environ['VORK_ARGS_CAPTURE'], 'w') as f:
            json.dump({'argv': sys.argv[1:], 'requests': requests}, f)
        break
'''


class SessionProtocol(unittest.TestCase):
    def test_help_example_renders_clip_before_close(self):
        root = Path(__file__).resolve().parents[2]
        help_text = (root / "docs/help/sdk.md").read_text()
        start = help_text.index("    import json")
        end = help_text.index("\nAs with", start)
        # Extract the printed code, including the separately printed range call
        # if the example regresses to presenting it outside the session block.
        example = dedent("\n".join(line for line in help_text[start:end].splitlines()
                                   if not line or line.startswith("    ")))
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            executable = cwd / "vork"
            capture = cwd / "requests.json"
            write_executable(executable, WORKER)
            starter = root / "crates/vork-scene/src/starter.json"
            (cwd / "scene.json").write_bytes(starter.read_bytes())
            read_text = Path.read_text
            with patch.dict(os.environ, {"VORK_BIN": str(executable), "VORK_ARGS_CAPTURE": str(capture)}):
                with patch.object(Path, "read_text",
                                  lambda path: read_text(cwd / path) if path == Path("scene.json") else read_text(path)):
                    exec(example, {})
            requests = json.loads(capture.read_text())["requests"]
            self.assertEqual([r["op"] for r in requests], ["open", "render", "open", "render", "render", "close"])
            self.assertEqual(requests[-2]["out"], ["clip.mp4"])
            self.assertEqual((requests[-2]["frame_start"], requests[-2]["frame_end"]), (0, 1))
            self.assertGreaterEqual(requests[0]["document"]["render"]["duration"], 1)

    def test_binary_destinations_are_refused_before_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / 'vork'
            capture = Path(directory) / 'requests.json'
            write_executable(executable, WORKER)
            with patch.dict(os.environ, {'VORK_BIN': str(executable), 'VORK_ARGS_CAPTURE': str(capture)}):
                with Session() as session:
                    session.open('scene.json')
                    for out in ({'reply': 'rgba8'}, {'reply': 'object_index'},
                                [{'file': 'frame.png'}, {'reply': 'rgba8'}],
                                [{'reply': 'rgba8'}, {'reply': 'object_index'}]):
                        with self.assertRaisesRegex(TypeError, 'file destinations'):
                            session.render(out)
                    self.assertEqual(session.render('still.png', at='1/24')['revision'], 1)
            requests = json.loads(capture.read_text())['requests']
            self.assertEqual([r['op'] for r in requests], ['open', 'render', 'close'])
            self.assertEqual(requests[1]['out'], ['still.png'])
            self.assertEqual(requests[1]['at'], '1/24')

    def test_invalid_json_input_preserves_error_and_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = os.path.join(directory, 'vork')
            capture = os.path.join(directory, 'requests.json')
            write_executable(executable, WORKER)
            with patch.dict(os.environ, {'VORK_BIN': executable, 'VORK_ARGS_CAPTURE': capture}):
                with Session() as session:
                    cycle = {}
                    cycle['cycle'] = cycle
                    for invalid in (float('nan'), float('inf'), -float('inf')):
                        with self.assertRaisesRegex(ValueError, 'Out of range float'):
                            session.render('frame.png', at=invalid)
                    with self.assertRaisesRegex(ValueError, 'Circular reference'):
                        session.open(cycle)
                    with self.assertRaises(TypeError):
                        session.open({'value': object()})
                    self.assertIsNone(session._process.poll())
                    self.assertEqual(session.open('valid.json')['revision'], 1)
            with open(capture) as stream:
                requests = json.load(stream)['requests']
            self.assertEqual([r['op'] for r in requests], ['open', 'close'])
            self.assertEqual([r['id'] for r in requests], [1, 2])

    def test_requests_and_replies(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = os.path.join(directory, 'vork')
            capture = os.path.join(directory, 'requests.json')
            write_executable(executable, WORKER)
            with patch.dict(os.environ, {'VORK_BIN': executable, 'VORK_ARGS_CAPTURE': capture}):
                with Session(gpu='cpu', gpu_memory_mib=768) as s:
                    self.assertEqual(s.open('shot.json'), {'revision': 1, 'reuse': 'reinstalled', 'changed': []})
                    first = s.render('a.png', at=0.5, profile='std/draft', set={'samples': 4, 'denoise': False, 'camera': 'side view'})
                    self.assertEqual(first, {'warnings': [{'code': 'x', 'requested': {}, 'dropped': 'y'}],
                                             'exposure': [{'output': 'a.png', 'exposure': {'frames': 1}}],
                                             'revision': 1, 'reuse': 'reinstalled', 'installs': 1, 'provisional': False})
                    self.assertEqual(s.open({'version': 2, 'nodes': [{'name': 'key', 'type': 'light', 'energy': 1400}]}, base='shots'),
                                     {'revision': 2, 'reuse': 'updated', 'changed': [['nodes', 'key', 'energy']]})
                    self.assertEqual(s.render(['b.png', 'c.mov'], frame_start=2, frame_end=5, channels=['all'])['reuse'], 'updated')
                    # The first picture available is labelled; the full render after it is not.
                    self.assertTrue(s.render('early.png', provisional=True)['provisional'])
                    self.assertFalse(s.render('final.png')['provisional'])
                    with self.assertRaises(SessionError) as refused:
                        s.open({'version': 2, 'nodes': [{'name': 'key', 'type': 'light', 'energy': 'bright'}]})
                    self.assertEqual(refused.exception.kind, 'scene')
                    self.assertIn('nodes.key.energy', str(refused.exception))
                    with self.assertRaises(TypeError):
                        s.open('shot.json', base='shots')
                    with self.assertRaises(SessionError) as usage:
                        s.render('x.jpg')
                    self.assertEqual(usage.exception.kind, 'usage')
                    with self.assertRaises(TypeError):
                        s.render('x.png', set={'sample': 1})
                    for key in ('set.camera', 'render.camera'):
                        with self.assertRaisesRegex(TypeError, r"use set=\{'camera': 'NAME'\}"):
                            s.render('x.png', set={key: 'side view'})
                s.close()
                with self.assertRaises(RuntimeError):
                    s.open('again.json')
            with open(capture) as f:
                captured = json.load(f)
            self.assertEqual(captured['argv'], ['session', '--gpu', 'cpu', '--gpu-memory-mib', '768'])
            self.assertEqual(captured['requests'], [
                {'id': 1, 'op': 'open', 'scene': 'shot.json'},
                {'id': 2, 'op': 'render', 'out': ['a.png'], 'at': 0.5, 'profile': 'std/draft', 'set': {'samples': 4, 'denoise': False, 'camera': 'side view'}},
                {'id': 3, 'op': 'open', 'document': {'version': 2, 'nodes': [{'name': 'key', 'type': 'light', 'energy': 1400}]}, 'base': 'shots'},
                {'id': 4, 'op': 'render', 'out': ['b.png', 'c.mov'], 'frame_start': 2, 'frame_end': 5, 'channels': ['all']},
                {'id': 5, 'op': 'render', 'out': ['early.png'], 'provisional': True},
                {'id': 6, 'op': 'render', 'out': ['final.png']},
                {'id': 7, 'op': 'open', 'document': {'version': 2, 'nodes': [{'name': 'key', 'type': 'light', 'energy': 'bright'}]}},
                {'id': 8, 'op': 'render', 'out': ['x.jpg']},
                {'id': 9, 'op': 'close'},
            ])

    def test_close_releases_both_pipes_while_sessions_remain_reachable(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = os.path.join(directory, 'vork')
            write_executable(executable, WORKER)
            capture = os.path.join(directory, 'requests.json')
            with patch.dict(os.environ, {'VORK_BIN': executable, 'VORK_ARGS_CAPTURE': capture}):
                sessions = []
                for failure in (False, True):
                    session = Session()
                    sessions.append(session)
                    if failure:
                        session._process.terminate()
                        session._process.wait()
                        with self.assertRaisesRegex(RuntimeError, 'ended'):
                            session.close()
                    else:
                        session.close()
                    session.close()
                    self.assertTrue(session._process.stdout.closed)
                for session in sessions:
                    self.assertIsNotNone(session._process.returncode)
                    self.assertTrue(session._process.stdin.closed)
                    self.assertTrue(session._process.stdout.closed)

    def test_loss_survives_worker_exit_and_context_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = os.path.join(directory, 'vork')
            write_executable(executable, WORKER)
            with patch.dict(os.environ, {'VORK_BIN': executable}):
                with self.assertRaisesRegex(SessionError, 'injected frame timeout'):
                    with Session() as session:
                        session.render('lost.png')
                self.assertEqual(session._process.returncode, 4)
                with self.assertRaisesRegex(SessionError, 'the GPU was lost; restart the session'):
                    session.render('again.png')

    def test_call_waiting_for_a_terminal_reply_gets_the_restart_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = os.path.join(directory, 'vork')
            write_executable(executable, WORKER)
            with patch.dict(os.environ, {'VORK_BIN': executable}), Session() as session:
                first_read, second_call = threading.Event(), threading.Event()
                readline = session._process.stdout.readline

                def pause_before_read():
                    first_read.set()
                    self.assertTrue(second_call.wait(5))
                    return readline()

                def second():
                    self.assertTrue(first_read.wait(5))
                    second_call.set()
                    return session.render('again.png')

                with patch.object(session._process.stdout, 'readline', pause_before_read), ThreadPoolExecutor(2) as pool:
                    first = pool.submit(session.render, 'lost.png')
                    queued = pool.submit(second)
                    with self.assertRaisesRegex(SessionError, 'injected frame timeout'):
                        first.result(timeout=10)
                    with self.assertRaisesRegex(SessionError, 'restart the session'):
                        queued.result(timeout=10)

    def test_dead_worker_is_an_error_not_a_hang(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = os.path.join(directory, 'vork')
            write_executable(executable, "#!/usr/bin/env python3\nimport sys\nfrom vork._version import VERSION\nif '--version' in sys.argv: print(f'vork {VERSION} (commit abcdef123456; API v2)'); sys.exit(0)\nsys.stdin.readline()\nsys.exit(3)\n")
            with patch.dict(os.environ, {'VORK_BIN': executable}):
                with self.assertRaisesRegex(RuntimeError, 'ended .*before replying to open'):
                    with Session() as session:
                        session.open('shot.json')
                self.assertEqual(session._process.returncode, 3)
                self.assertTrue(session._process.stdin.closed)
                self.assertTrue(session._process.stdout.closed)
                session.close()

    def test_from_process_shares_state_and_protocol(self):
        with subprocess.Popen([sys.executable, '-c', 'pass']) as bare:
            with self.assertRaisesRegex(ValueError, 'stdin and stdout pipes'):
                Session._from_process(bare)
        with tempfile.TemporaryDirectory() as directory:
            executable = os.path.join(directory, 'vork')
            capture = os.path.join(directory, 'requests.json')
            stderr_path = os.path.join(directory, 'worker.stderr')
            write_executable(executable, WORKER)
            env = {**os.environ, 'VORK_BIN': executable, 'VORK_ARGS_CAPTURE': capture}
            with patch.dict(os.environ, {'VORK_BIN': executable, 'VORK_ARGS_CAPTURE': capture}):
                with Session() as regular:
                    regular_attrs = set(regular.__dict__)
            with open(stderr_path, 'w', encoding='utf-8') as log:
                process = subprocess.Popen(
                    [executable, 'session'],
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    text=True,
                    encoding='utf-8',
                )
                with Session._from_process(process) as attached:
                    self.assertEqual(set(attached.__dict__), regular_attrs)
                    self.assertEqual(attached.open('shot.json')['revision'], 1)
                    self.assertEqual(attached.render('a.png')['revision'], 1)
                    self.assertEqual(attached.open({'version': 2, 'nodes': [{'energy': 2}]})['revision'], 2)
                    self.assertEqual(attached.render('b.png')['revision'], 2)
            with open(capture) as stream:
                requests = json.load(stream)['requests']
            self.assertEqual([r['id'] for r in requests], [1, 2, 3, 4, 5])
            self.assertEqual([r['op'] for r in requests], ['open', 'render', 'open', 'render', 'close'])

            failing = subprocess.Popen(
                [executable, 'session'],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding='utf-8',
            )
            with self.assertRaisesRegex(SessionError, 'injected frame timeout'):
                with Session._from_process(failing) as attached:
                    attached.render('lost.png')
            self.assertEqual(attached._process.returncode, 4)
            with self.assertRaisesRegex(SessionError, 'the GPU was lost; restart the session'):
                attached.render('again.png')


if __name__ == '__main__':
    unittest.main()
