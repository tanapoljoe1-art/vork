"""Cache integrity tests; real compiler checks opt in with VORK_SLANGC."""
import importlib.util
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
import zipfile
from types import SimpleNamespace
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('slang_cache', Path(__file__).with_name('slang-cache.py'))
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


class CacheTests(unittest.TestCase):
    def test_windows_identity_does_not_query_wmi(self):
        with (patch.object(cache.sys, 'platform', 'win32'),
              patch.object(cache.sys, 'getwindowsversion', create=True,
                           return_value=SimpleNamespace(platform_version=(10, 0, 26100))),
              patch.object(cache.sysconfig, 'get_platform', return_value='win-amd64'),
              patch.object(cache.platform, 'platform', side_effect=AssertionError('WMI lookup'))):
            self.assertEqual(cache.host_identity(), ((10, 0, 26100), 'win-amd64'))

    def test_log_failure_after_compile_keeps_outputs_and_reports_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = root/'store'
            store.mkdir()
            (store/'events.jsonl').mkdir()
            outputs = [root/'code', root/'reflection']
            args = ['main.slang', '-target', 'spirv', '-o', str(outputs[0]),
                    '-reflection-json', str(outputs[1])]

            def compile_shader(command):
                for path in outputs:
                    path.write_bytes(b'compiled')
                return 0

            with (patch.object(cache, 'snapshot', return_value=('inputs', [])),
                  patch.object(cache, 'toolchain', return_value='compiler'),
                  patch.object(cache, 'native_libraries', return_value=[]),
                  patch.object(subprocess, 'call', side_effect=compile_shader) as compile_call,
                  redirect_stderr(io.StringIO()) as stderr):
                self.assertEqual(cache.run(store, Path('slangc'), args), 0)
                compile_call.assert_called_once()
            self.assertEqual([p.read_bytes() for p in outputs], [b'compiled', b'compiled'])
            self.assertEqual(stderr.getvalue().count('Slang shared cache: '), 1)

    def test_contended_lock_serializes_processes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            counter = root / 'counter'
            counter.write_text('0')
            code = """
import importlib.util, pathlib, sys, time
sys.path.insert(0, sys.argv[1])
spec = importlib.util.spec_from_file_location('cache', pathlib.Path(sys.argv[1])/'slang-cache.py')
cache = importlib.util.module_from_spec(spec); spec.loader.exec_module(cache)
root = pathlib.Path(sys.argv[2])
for _ in range(20):
    with cache.locked(root/'contended.lock'):
        value = int((root/'counter').read_text())
        time.sleep(.002)
        (root/'counter').write_text(str(value + 1))
"""
            children = [subprocess.Popen([sys.executable, '-c', code, str(Path(__file__).parent), str(root)],
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(6)]
            results = [child.communicate(timeout=60) for child in children]
            self.assertEqual([(child.returncode, err.decode()) for child, (_, err) in zip(children, results)],
                             [(0, '')] * 6)
            self.assertEqual(counter.read_text(), '120')

    def test_restore_validates_all_outputs_before_publishing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); entry = root / 'entry.zip'
            outputs = [root / 'code', root / 'reflection']
            manifest = dict(key='request', files=[cache.digest(b'code'), cache.digest(b'layout')])
            def write_entry(layout):
                with zipfile.ZipFile(entry, 'w') as archive:
                    archive.writestr('0', b'code')
                    archive.writestr('1', layout)
                    archive.writestr('manifest.json', json.dumps(manifest))
            write_entry(b'layout')
            self.assertTrue(cache.restore(entry, outputs, 'request'))
            self.assertEqual([p.read_bytes() for p in outputs], [b'code', b'layout'])
            outputs[0].write_bytes(b'previous')
            write_entry(b'corrupt')
            self.assertFalse(cache.restore(entry, outputs, 'request'))
            self.assertEqual(outputs[0].read_bytes(), b'previous')
            self.assertFalse(cache.restore(entry, outputs, 'different-request'))

    def test_prune_counts_legacy_entries_and_preserves_unrecognized_directories(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy = root / ('a' * 64)
            legacy.mkdir()
            payloads = [b'shader', b'reflection']
            for index, payload in enumerate(payloads):
                (legacy / str(index)).write_bytes(payload)
            manifest = legacy / 'manifest.json'
            manifest.write_text(json.dumps(dict(key=legacy.name, files=list(map(cache.digest, payloads)))))
            os.utime(manifest, (1, 1))
            zipped = root / ('b' * 64 + '.zip')
            zipped.write_bytes(b'newer archive')
            os.utime(zipped, (2, 2))
            unrelated = root / ('c' * 64)
            unrelated.mkdir()
            for name in ('0', '1', 'manifest.json'):
                (unrelated / name).write_bytes((legacy / name).read_bytes())

            budget = manifest.stat().st_size + sum(map(len, payloads))
            cache.prune(root, limit=budget)
            self.assertFalse(legacy.exists())
            self.assertTrue((root / (legacy.name + '.lock')).is_file())
            self.assertTrue(zipped.is_file())
            self.assertTrue(unrelated.is_dir())

    def test_compiler_identity_includes_libraries_and_executable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / 'bin').mkdir(); (root / 'lib').mkdir()
            compiler = root / 'bin/slangc'; compiler.write_bytes(b'compiler')
            library = root / 'lib/libslang.so'; library.write_bytes(b'version one')
            before = cache.toolchain(compiler)
            library.write_bytes(b'version two')
            self.assertNotEqual(before, cache.toolchain(compiler))
            before = cache.toolchain(compiler)
            compiler.write_bytes(b'different compiler')
            self.assertNotEqual(before, cache.toolchain(compiler))

    def test_wrapped_and_plain_installations_share_compiler_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plain, wrapped = root / 'plain', root / 'wrapped'
            for install in (plain, wrapped):
                (install / 'bin').mkdir(parents=True)
                (install / 'lib').mkdir()
                (install / 'bin/gfx.slang').write_bytes(b'module gfx;')
                (install / 'lib/libslang.so').write_bytes(b'slang-lib')
            (plain / 'bin/slangc').write_bytes(b'native-slangc')
            (plain / 'bin/slangd').write_bytes(b'language-server')
            (wrapped / 'bin/slangc').write_bytes(b'#!/usr/bin/python3\nwrapper\n')
            (wrapped / 'bin/slangc.real').write_bytes(b'native-slangc')
            os.link(wrapped / 'bin/slangc.real', wrapped / 'bin/slang-codegen')

            plain_id = cache.toolchain(cache.identity_compiler(plain / 'bin/slangc'))
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop('VORK_BUILD_REAL_SLANGC', None)
                wrapped_no_env_id = cache.toolchain(cache.identity_compiler(wrapped / 'bin/slangc'))
            with patch.dict(os.environ, {'VORK_BUILD_REAL_SLANGC': str(wrapped / 'bin/slangc.real')}):
                wrapped_env_id = cache.toolchain(cache.identity_compiler(wrapped / 'bin/slangc'))
            self.assertEqual(plain_id, wrapped_no_env_id)
            self.assertEqual(plain_id, wrapped_env_id)

    def test_native_library_key_ignores_rustc_only_libraries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.dict(os.environ, {'LD_LIBRARY_PATH': str(root)}, clear=True):
                for name in ('libLLVM.so.22.1-rust-1.96.1-stable',
                             'libLLVM-22-rust-1.96.1-stable.so', 'libstd-01abcdef01234567.so'):
                    (root / name).write_bytes(b'rust')
                self.assertEqual(cache.native_libraries(), [])
                (root / 'libslang-compiler.so').write_bytes(b'override')
                self.assertEqual(cache.native_libraries(), [
                    (str(root.resolve()), [('libslang-compiler.so', cache.digest(b'override'))]),
                ])

    @unittest.skipUnless(os.environ.get('VORK_SLANGC'), 'requires pinned Slang')
    def test_real_capture_shadowing_relocation_flags_and_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); store = root / 'store'; compiler = Path(os.environ['VORK_SLANGC'])
            roots = [root / name for name in ('one', 'two spaces')]
            for work in roots:
                work.mkdir(); (work / 'include').mkdir(); (work / 'src').mkdir()
                (work / 'src/main.slang').write_text('import value;\nRWStructuredBuffer<uint> result;\n[numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID) { result[id.x]=answer(); }\n')
                (work / 'include/value.slang').write_text('uint answer() { return 7; }\n')
            def args(work, optimize='-O2'):
                return [str(work/'src/main.slang'), '-I', str(work/'src'), '-I', str(work/'include'), '-target', 'spirv', '-entry', 'main', '-stage', 'compute', optimize, '-o', str(work/'code.spv'), '-reflection-json', str(work/'layout.json'), '-depfile', str(work/'code.d')]
            one, two = roots
            self.assertEqual(cache.run(store, compiler, args(one)), 0)
            clean = (one/'code.spv').read_bytes()
            self.assertEqual(cache.run(store, compiler, args(two)), 0)
            events = lambda: [json.loads(line) for line in (store/'events.jsonl').read_text().splitlines()]
            self.assertEqual([e['event'] for e in events()], ['miss', 'hit'])
            self.assertEqual(clean, (two/'code.spv').read_bytes())
            deps = (two/'code.d').read_text().replace('\\ ', ' ')
            self.assertIn(str(two/'include/value.slang'), deps)
            self.assertNotIn(str(one), deps)
            cached_reflection = (two/'layout.json').read_bytes()
            subprocess.run([str(compiler), *args(two)], check=True)
            self.assertEqual(clean, (two/'code.spv').read_bytes())
            self.assertEqual(cached_reflection, (two/'layout.json').read_bytes())
            (store / (events()[-1]['key'] + '.zip')).write_bytes(b'bad')
            self.assertEqual(cache.run(store, compiler, args(two)), 0)
            self.assertEqual(events()[-1]['event'], 'miss')
            self.assertEqual(clean, (two/'code.spv').read_bytes())
            (two/'src/value.slang').write_text('uint answer() { return 9; }\n')
            self.assertEqual(cache.run(store, compiler, args(two)), 0)
            self.assertEqual(events()[-1]['event'], 'miss')
            self.assertNotEqual(clean, (two/'code.spv').read_bytes())
            self.assertEqual(cache.run(store, compiler, args(two, '-O0')), 0)
            self.assertEqual(events()[-1]['event'], 'miss')
            metal = args(two)
            metal[metal.index('spirv')] = 'metal'
            metal += ['-line-directive-mode', 'none']
            self.assertEqual(cache.run(store, compiler, metal), 0)
            expected = [(two/name).read_bytes() for name in ('code.spv','layout.json')]
            self.assertEqual(cache.run(store, compiler, metal), 0)
            self.assertEqual(events()[-1]['event'], 'hit')
            subprocess.run([str(compiler), *metal], check=True)
            self.assertEqual(expected, [(two/name).read_bytes() for name in ('code.spv','layout.json')])


if __name__ == '__main__':
    unittest.main()
