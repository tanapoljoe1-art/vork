#!/usr/bin/env python3
"""Exercise the real POSIX and PowerShell installers against local release fixtures."""
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
import platform
from pathlib import Path
import subprocess
import tarfile
import tempfile
from threading import Event, Thread
import time
import shutil
import unittest
import zipfile

from test_support import write_executable

INSTALLER = Path(__file__).resolve().parents[1] / 'install.sh'
TAR_READS_XZ = os.name != 'nt' and 'liblzma' in subprocess.run(['tar', '--version'], capture_output=True, text=True).stdout
PS_INSTALLER = INSTALLER.with_name('install.ps1')


class InstallerDownloadTests(unittest.TestCase):
    def check_download(self, shell, language, installer, url, complete_probe, parse_error):
        readme = INSTALLER.with_name('README.md').read_text(encoding='utf-8')
        command = readme.split(f'```{language}\n', 1)[1].split('\n```', 1)[0]
        skill = (INSTALLER.parent / 'skills/vork/SKILL.md').read_text(encoding='utf-8')
        self.assertIn(f'`{command}`', skill)
        script = installer.read_bytes()
        if language == 'sh':
            # The complete function definition must be inert without the final call.
            definition = script.rstrip().rsplit(b'\n', 1)[0]
            truncated = definition.rstrip()[:-1]
        else:
            truncated = script.rstrip()[:-1]

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                status, body, length = responses[self.path]
                self.send_response(status)
                self.send_header('Content-Type', 'text/plain; charset=utf-8')
                self.send_header('Content-Length', str(length))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        responses = {
            '/empty': (200, b'', 0),
            '/truncated': (200, truncated, len(truncated)),
            '/interrupted': (200, truncated, len(script)),
            '/missing': (404, b'', 0),
            '/complete': (200, complete_probe, len(complete_probe)),
        }
        if language == 'sh':
            responses['/definition'] = (200, definition, len(definition))
        with HTTPServer(('127.0.0.1', 0), Handler) as server, tempfile.TemporaryDirectory() as tmp:
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                prefix = Path(tmp) / 'prefix'
                for path in responses:
                    with self.subTest(path=path):
                        local_url = f'http://127.0.0.1:{server.server_port}{path}'
                        result = subprocess.run(
                            [*shell, command.replace(url, local_url)], cwd=tmp,
                            env={**os.environ, 'PREFIX': str(prefix), 'NO_PROXY': '127.0.0.1'},
                            capture_output=True, text=True, timeout=15)
                        if path == '/complete':
                            self.assertEqual(result.returncode, 0, result.stderr)
                            self.assertEqual(result.stdout.strip(), 'Installer ran')
                        elif language == 'sh' and path in ('/empty', '/definition', '/missing'):
                            self.assertEqual(result.returncode, 0, result.stderr)
                            self.assertEqual(result.stdout, '')
                            if path == '/missing':
                                self.assertIn('404', result.stderr)
                            else:
                                self.assertEqual(result.stderr, '')
                        else:
                            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                            self.assertEqual(result.stdout, '')
                            self.assertTrue(result.stderr)
                            if path == '/missing':
                                self.assertIn('404', result.stderr)
                            if path == '/truncated':
                                self.assertIn(parse_error.casefold(), result.stderr.casefold())
                        self.assertFalse(prefix.exists())
            finally:
                server.shutdown()
                worker.join()

    @unittest.skipIf(os.name == 'nt', 'POSIX installer')
    def test_posix_documented_download_treats_empty_input_as_a_noop_and_curl_reports_404(self):
        self.check_download(['sh', '-c'], 'sh', INSTALLER, 'https://vork.world/install',
                            b'echo Installer ran\n', 'Syntax error')

    @unittest.skipUnless(shutil.which('pwsh') or (os.name == 'nt' and shutil.which('powershell')), 'needs PowerShell')
    def test_powershell_documented_download(self):
        shell = shutil.which('pwsh') or 'powershell'
        self.check_download([shell, '-NoProfile', '-NonInteractive', '-Command'], 'powershell',
                            PS_INSTALLER, 'https://vork.world/install.ps1', b"Write-Output 'Installer ran'\n",
                            'Missing closing')


@unittest.skipIf(os.name == 'nt', 'POSIX installer')
class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        # macOS may report the temporary directory through the /var symlink.
        self.root = Path(self.tmp.name).resolve()
        self.env = dict(os.environ, PREFIX=str(self.root / 'prefix'), HOME=str(self.root / 'home'),
                        VERSION='test', VORK_DOWNLOAD_BASE=self.root.as_uri())
        self.archive = self.root / ('vork-test-darwin-arm64.tar.gz' if platform.system() == 'Darwin' else 'vork-test-linux-x64.tar.gz')
        self.fixture()

    def tearDown(self):
        self.tmp.cleanup()

    def fixture(self, member='vork', binary=b'#!/bin/sh\necho fixture "$@"\n', *, extra=None, notice=b'notices', symlinks=()):
        with tarfile.open(self.archive, 'w:gz') as tar:
            for name, data, mode in [(member, binary, 0o755),
                                     ('examples/scene.json', b'{}', 0o644), # export-example-generated: synthetic tar member
                                     ('slang/bin/slangc', b'compiler', 0o755),
                                     ('oidn/lib/model', b'model', 0o644),
                                     ('sdk/package.json', json.dumps({
                                         'name': '@voyager-so/vork', 'version': self.env['VERSION'],
                                         'type': 'module'}, indent=2).encode(), 0o644),
                                     ('NOTICE', notice, 0o644)]:
                info = tarfile.TarInfo(name); info.size = len(data); info.mode = mode
                tar.addfile(info, io.BytesIO(data))
            for link_name, link_target in symlinks:
                info = tarfile.TarInfo(link_name)
                info.type = tarfile.SYMTYPE
                info.linkname = link_target
                tar.addfile(info)
            if extra:
                data = b'old'
                info = tarfile.TarInfo(extra)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        self.checksum()

    def checksum(self):
        (self.root / 'SHA256SUMS').write_text(hashlib.sha256(self.archive.read_bytes()).hexdigest() +
                                            '  ' + self.archive.name + '\n')

    def run_installer(self, *args):
        return subprocess.run(['sh', str(INSTALLER), *args], cwd=self.root, env=self.env,
                              capture_output=True, text=True)

    def test_global_install_and_setup(self):
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / 'prefix/lib/vork/NOTICE').exists())
        self.assertIn('fixture setup', result.stdout)
        self.assertTrue((self.root / 'prefix/bin/vork').is_symlink())
        self.assertTrue((self.root / 'prefix/lib/vork/slang/bin/slangc').exists())
        self.assertTrue((self.root / 'prefix/lib/vork/oidn/lib/model').exists())

    def bundled_installer(self):
        installer = self.root / 'install.sh'
        shutil.copyfile(INSTALLER, installer)
        self.env['VORK_DOWNLOAD_BASE'] = 'file:///no-downloads-allowed'
        return subprocess.run(['sh', str(installer)], cwd='/', env=self.env,
                              capture_output=True, text=True)

    def test_bundled_archive_from_another_directory(self):
        result = self.bundled_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Using bundled archive:', result.stdout)
        self.assertIn('fixture setup', result.stdout)

    def test_bundled_archive_requires_checksum(self):
        (self.root / 'SHA256SUMS').unlink()
        result = self.bundled_installer()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('requires SHA256SUMS', result.stderr)
        self.assertFalse((self.root / 'prefix').exists())

    def test_bundled_corruption_fails(self):
        self.archive.write_bytes(self.archive.read_bytes() + b'corruption')
        self.assertNotEqual(self.bundled_installer().returncode, 0)
        self.assertFalse((self.root / 'prefix').exists())

    def test_bundled_upgrade_replaces_tree_and_preserves_it_on_corruption(self):
        self.fixture(extra='dropped-by-new-release')
        self.assertEqual(self.bundled_installer().returncode, 0)
        installed = self.root / 'prefix/lib/vork'
        stale = installed / 'dropped-by-new-release'
        self.assertTrue(stale.exists())
        self.fixture()
        result = self.bundled_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(stale.exists())
        notice = (installed / 'NOTICE').read_bytes()
        self.archive.write_bytes(self.archive.read_bytes() + b'corruption')
        result = self.bundled_installer()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Nothing was installed', result.stderr)
        self.assertEqual((installed / 'NOTICE').read_bytes(), notice)
        self.assertTrue((self.root / 'prefix/bin/vork').resolve().is_file())

    def test_skip_setup(self):
        self.env['VORK_SKIP_SETUP'] = '1'
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('fixture setup', result.stdout)
        self.assertIn('fixture --version', result.stdout)

    def test_relative_prefix(self):
        self.env['PREFIX'] = 'relative-prefix'
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / 'relative-prefix/bin/vork').resolve().is_file())

    def test_default_install_preserves_shared_prefix(self):
        del self.env['PREFIX']
        prefix = self.root / 'home/.local'
        unrelated = {
            prefix / 'bin/my-tool': 'my tool',
            prefix / 'share/my-app/config': 'my settings',
            prefix / 'lib/my-library': 'my library',
            prefix / '\n': 'my file',
        }
        for path, contents in unrelated.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((prefix / 'bin/vork').resolve(), prefix / 'lib/vork/vork')
        self.assertIn('fixture setup', result.stdout)
        for path, contents in unrelated.items():
            self.assertEqual(path.read_text(), contents)

    def test_refuses_occupied_paths_before_fetching(self):
        prefix = self.root / 'prefix'
        tools = self.root / 'tools'
        tools.mkdir()
        write_executable(tools / 'curl', '#!/bin/sh\ntouch "$HOME/download-attempted"\nexit 1\n')
        (self.root / 'home').mkdir()
        self.env['PATH'] = str(tools) + os.pathsep + os.environ['PATH']
        for name in ('lib/vork', 'bin/vork'):
            with self.subTest(name=name):
                unrelated = prefix / name
                unrelated.parent.mkdir(parents=True, exist_ok=True)
                unrelated.write_text('my file')
                result = self.run_installer()
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(str(unrelated), result.stderr)
                self.assertIn('Choose another PREFIX', result.stderr)
                self.assertFalse((self.root / 'home/download-attempted').exists())
                self.assertEqual(unrelated.read_text(), 'my file')
                unrelated.unlink()

    def refuse_downloads(self):
        tools = self.root / 'tools'
        tools.mkdir()
        attempted = self.root / 'download-attempted'
        write_executable(tools / 'curl', f'#!/bin/sh\ntouch "{attempted}"\nexit 1\n')
        self.env['PATH'] = str(tools) + os.pathsep + os.environ['PATH']
        return attempted

    @unittest.skipIf(os.name != 'nt' and os.geteuid() == 0, 'root can write to a read-only directory')
    def test_read_only_prefix_with_writable_bin_and_lib(self):
        prefix = self.root / 'prefix'
        (prefix / 'bin').mkdir(parents=True)
        (prefix / 'lib').mkdir()
        prefix.chmod(0o555)
        try:
            result = self.run_installer()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual((prefix / 'lib/vork/NOTICE').read_bytes(), b'notices')
            self.assertEqual((prefix / 'bin/vork').resolve(), prefix / 'lib/vork/vork')
        finally:
            prefix.chmod(0o755)

    @unittest.skipIf(os.name != 'nt' and os.geteuid() == 0, 'root can write to a read-only directory')
    def test_read_only_bin_is_refused_before_download(self):
        prefix = self.root / 'prefix'
        (prefix / 'lib').mkdir(parents=True)
        bin_dir = prefix / 'bin'
        bin_dir.mkdir(mode=0o555)
        attempted = self.refuse_downloads()
        try:
            result = self.run_installer()
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(str(bin_dir), result.stderr)
            self.assertFalse(attempted.exists())
            self.assertEqual(list((prefix / 'lib').iterdir()), [])
        finally:
            bin_dir.chmod(0o755)

    def test_newline_prefix_cannot_upgrade_the_shortened_sibling(self):
        self.assertEqual(self.run_installer().returncode, 0)
        sibling = self.root / 'prefix/lib/vork/NOTICE'
        prefix = self.root / 'prefix\n'
        self.env['PREFIX'] = str(prefix)
        self.fixture(notice=b'different release')
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('newline', result.stderr)
        self.assertFalse(prefix.exists())
        self.assertEqual(sibling.read_bytes(), b'notices')

        # The newline can also appear only after following a directory symlink.
        prefix.mkdir()
        alias = self.root / 'alias'
        alias.symlink_to(prefix, target_is_directory=True)
        self.env['PREFIX'] = str(alias)
        attempted = self.refuse_downloads()
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('newline', result.stderr)
        self.assertFalse(attempted.exists())
        self.assertEqual(sibling.read_bytes(), b'notices')

    def test_refuses_non_directory_parents_before_download(self):
        prefix = self.root / 'prefix'
        attempted = self.refuse_downloads()
        for path in (prefix, prefix / 'lib', prefix / 'bin'):
            with self.subTest(path=path):
                path.parent.mkdir(parents=True, exist_ok=True)
                for dangling in (False, True):
                    with self.subTest(dangling=dangling):
                        if dangling:
                            path.symlink_to(self.root / 'missing')
                        else:
                            path.write_text('my file')
                        try:
                            result = self.run_installer()
                            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                            self.assertIn(str(path), result.stderr)
                            self.assertIn('directory', result.stderr)
                            self.assertFalse(attempted.exists())
                            self.assertTrue(path.is_symlink() if dangling else path.is_file())
                        finally:
                            path.unlink()
                            attempted.unlink(missing_ok=True)

    def test_live_retirement_cannot_be_recovered_by_another_installer(self):
        self.assertEqual(self.run_installer().returncode, 0)
        self.fixture(notice=b'new release')
        tools = self.root / 'tools'
        tools.mkdir()
        ready = self.root / 'retired'
        resume = self.root / 'resume'
        write_executable(tools / 'mv', f'''#!/bin/sh
"{shutil.which('mv')}" "$@" || exit $?
case "$2" in */.vork-previous/vork)
    touch "{ready}"
    while [ ! -f "{resume}" ]; do sleep 0.05; done
    ;;
esac
''')
        env = dict(self.env, PATH=str(tools) + os.pathsep + os.environ['PATH'])
        with subprocess.Popen(['sh', str(INSTALLER)], cwd=self.root, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as first:
            try:
                deadline = time.monotonic() + 10
                while not ready.exists() and first.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(ready.exists(), 'first installer did not retire its old runtime')
                alias = self.root / 'alias'
                alias.symlink_to(self.root / 'prefix', target_is_directory=True)
                env = dict(self.env, PREFIX=str(alias), VORK_DOWNLOAD_BASE=(self.root / 'absent').as_uri())
                second = subprocess.run(['sh', str(INSTALLER)], cwd=self.root, env=env,
                                        capture_output=True, text=True, timeout=10)
                self.assertFalse((alias / 'lib/vork').exists(), second.stdout + second.stderr)
                self.assertEqual((alias / 'lib/.vork-previous/vork/NOTICE').read_bytes(), b'notices')
                self.assertNotEqual(second.returncode, 0, second.stdout + second.stderr)
                self.assertIn('another vork installer', second.stderr)
            finally:
                resume.touch()
                stdout, stderr = first.communicate(timeout=15)
        self.assertEqual(first.returncode, 0, stdout + stderr)
        self.assertEqual((self.root / 'prefix/lib/vork/NOTICE').read_bytes(), b'new release')

    def test_failed_launcher_creation_leaves_no_fresh_runtime(self):
        tools = self.root / 'tools'
        tools.mkdir()
        write_executable(tools / 'ln', '#!/bin/sh\necho "injected link failure" >&2\nexit 1\n')
        self.env['PATH'] = str(tools) + os.pathsep + os.environ['PATH']
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('injected link failure', result.stderr)
        self.assertFalse((self.root / 'prefix/lib/vork').exists())

    def test_failed_runtime_publication_removes_fresh_launcher(self):
        tools = self.root / 'tools'
        tools.mkdir()
        write_executable(tools / 'mv', f'''#!/bin/sh
case "$2" in */.vork-new.*/vork)
    test -L "$PREFIX/bin/vork" || exit 2
    echo "injected second publication failure" >&2
    exit 1
    ;;
esac
exec "{shutil.which('mv')}" "$@"
''')
        self.env['PATH'] = str(tools) + os.pathsep + os.environ['PATH']
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('injected second publication failure', result.stderr)
        self.assertFalse((self.root / 'prefix/bin/vork').is_symlink())
        self.assertFalse((self.root / 'prefix/lib/vork').exists())

    def test_refuses_unrelated_empty_retirement_slot(self):
        self.assertEqual(self.run_installer().returncode, 0)
        slot = self.root / 'prefix/lib/.vork-previous'
        slot.mkdir()
        self.env['VORK_DOWNLOAD_BASE'] = (self.root / 'absent').as_uri()
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(str(slot), result.stderr)
        self.assertTrue(slot.is_dir())
        self.assertEqual(list(slot.iterdir()), [])

    def test_preserves_retirement_slot_contents_before_fetching(self):
        self.assertEqual(self.run_installer().returncode, 0)
        library = self.root / 'prefix/lib'
        slot = library / '.vork-previous'
        slot.mkdir()
        contents = b'Project ownership notes\nvork\nKeep the original scene files.\n'
        (slot / 'owner').write_bytes(contents)
        self.env['VORK_DOWNLOAD_BASE'] = (self.root / 'absent').as_uri()
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('Could not download', result.stderr)
        self.assertFalse(slot.exists())
        self.assertEqual((library / 'vork/NOTICE').read_bytes(), b'notices')
        saved = library.glob('.vork-slot.*/.vork-previous/owner')
        self.assertEqual([path.read_bytes() for path in saved], [contents])

    def test_refuses_unrelated_runtime_directory(self):
        unrelated = self.root / 'prefix/lib/vork/scene.vork'
        unrelated.parent.mkdir(parents=True)
        unrelated.write_text('my file')
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(str(unrelated.parent), result.stderr)
        self.assertEqual(unrelated.read_text(), 'my file')

    def test_corruption_fails_before_install(self):
        self.archive.write_bytes(self.archive.read_bytes() + b'corruption')
        self.assertNotEqual(self.run_installer().returncode, 0)
        self.assertFalse((self.root / 'prefix/bin/vork').exists())

    def test_missing_checksum_fails(self):
        (self.root / 'SHA256SUMS').write_text('')
        self.assertNotEqual(self.run_installer().returncode, 0)

    def test_duplicate_checksum_fails(self):
        sums = self.root / 'SHA256SUMS'; sums.write_text(sums.read_text() * 2)
        self.assertNotEqual(self.run_installer().returncode, 0)

    def test_traversal_fails(self):
        self.fixture('../vork')
        self.assertNotEqual(self.run_installer().returncode, 0)
        self.assertFalse((self.root / 'prefix/bin/vork').exists())

    def test_fresh_install_and_two_upgrades(self):
        prefix = self.root / 'prefix'
        prefix.mkdir()
        self.fixture(extra='dropped-by-new-release',
                     symlinks=[('oidn/lib/liboidn.so', 'model')])
        self.assertEqual(self.run_installer().returncode, 0)
        stale = prefix / 'lib/vork/dropped-by-new-release'
        self.assertTrue(stale.exists())
        for version in ('next', 'latest'):
            with self.subTest(version=version):
                self.archive = self.archive.with_name(self.archive.name.replace(
                    '-' + self.env['VERSION'] + '-', '-' + version + '-'))
                self.env['VERSION'] = version
                self.fixture(notice=version.encode(),
                             symlinks=[('oidn/lib/liboidn.so', 'model')])
                result = self.run_installer()
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(stale.exists())
                self.assertEqual((prefix / 'lib/vork/NOTICE').read_text(), version)
                self.assertEqual(list((prefix / 'lib').rglob('NOTICE')), [prefix / 'lib/vork/NOTICE'])
                self.assertEqual([p.name for p in (prefix / 'lib').iterdir()], ['vork'])
                self.assertNotIn('Previous vork installation kept at', result.stdout)
                self.assertTrue((prefix / 'bin/vork').resolve().is_file())

    def test_upgrade_keeps_files_added_to_the_installed_tree(self):
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        library = self.root / 'prefix/lib'
        runtime = library / 'vork'
        scene = runtime / 'my scene.vork'
        scene.write_text('my scene')
        component_file = runtime / 'usd/test/my layer.usda'
        component_file.parent.mkdir(parents=True)
        component_file.write_text('my layer')
        for index, release in enumerate((b'next', b'latest')):
            self.fixture(notice=release)
            result = self.run_installer()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual((runtime / 'NOTICE').read_bytes(), release)
            if index == 0:
                self.assertIn('Previous vork installation kept at', result.stdout)
            else:
                self.assertNotIn('Previous vork installation kept at', result.stdout)
        saved_roots = list(library.glob('.vork-saved.*'))
        self.assertEqual(len(saved_roots), 1, saved_roots)
        saved = saved_roots[0] / '.vork-previous/vork'
        self.assertEqual((saved / 'my scene.vork').read_text(), 'my scene')
        self.assertEqual((saved / 'usd/test/my layer.usda').read_text(), 'my layer')
        # Unmodified shipped files were reclaimed rather than copied into the backup.
        self.assertFalse((saved / 'NOTICE').exists())
        self.assertFalse((saved / 'vork').exists())
        self.assertFalse((saved / 'slang').exists())
        self.assertFalse((saved / 'oidn').exists())
        self.assertFalse((saved / '.vork-installed').exists())

    def test_upgrade_preserves_modified_shipped_files_and_retargeted_symlinks(self):
        self.fixture(symlinks=[('oidn/lib/libkeep.so', 'model'), ('oidn/lib/libedit.so', 'model')])
        self.assertEqual(self.run_installer().returncode, 0)
        library = self.root / 'prefix/lib'
        runtime = library / 'vork'
        (runtime / 'examples/scene.json').write_text('{"edited": true}')  # export-example-generated: synthetic tar member
        (runtime / 'oidn/lib/libedit.so').unlink()
        (runtime / 'oidn/lib/libedit.so').symlink_to('custom-target')
        self.fixture(notice=b'next')
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        saved_roots = list(library.glob('.vork-saved.*'))
        self.assertEqual(len(saved_roots), 1, saved_roots)
        saved = saved_roots[0] / '.vork-previous/vork'
        self.assertEqual((saved / 'examples/scene.json').read_text(), '{"edited": true}')  # export-example-generated: synthetic tar member
        self.assertEqual(os.readlink(saved / 'oidn/lib/libedit.so'), 'custom-target')
        self.assertFalse((saved / 'oidn/lib/libkeep.so').exists())
        self.assertFalse((saved / 'NOTICE').exists())
        self.assertFalse((saved / 'vork').exists())

    def test_upgrade_does_not_follow_symlink_ancestor_during_retirement(self):
        self.assertEqual(self.run_installer().returncode, 0)
        library = self.root / 'prefix/lib'
        runtime = library / 'vork'
        outside = self.root / 'outside'
        outside.mkdir()
        outside_file = outside / 'scene.json'
        outside_file.write_bytes(b'{}')
        shutil.rmtree(runtime / 'examples')
        (runtime / 'examples').symlink_to(outside, target_is_directory=True)
        self.fixture(notice=b'next')
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(outside_file.read_bytes(), b'{}')
        saved_roots = list(library.glob('.vork-saved.*'))
        self.assertEqual(len(saved_roots), 1, saved_roots)
        self.assertTrue((saved_roots[0] / '.vork-previous/vork/examples').is_symlink())

    def test_upgrade_reclaims_manifested_setup_components_and_preserves_additions(self):
        self.assertEqual(self.run_installer().returncode, 0)
        library = self.root / 'prefix/lib'
        runtime = library / 'vork'
        vdb = runtime / 'vdb'
        (vdb / '0.9.0/key').mkdir(parents=True)
        lock = vdb / '0.9.0.setup-lock'
        state = vdb / '0.9.0.setup-state'
        helper = vdb / '0.9.0/key/vork-vdb'
        state_bytes = b'{"ready":"key"}'
        lock.write_bytes(b'')
        state.write_bytes(state_bytes)
        helper.write_bytes(b'helper')
        manifest_lines = [
            'vork',
            'vork-manifest 1',
            f'F {hashlib.sha256(b"").hexdigest()} 0.9.0.setup-lock',
            f'F {hashlib.sha256(state_bytes).hexdigest()} 0.9.0.setup-state',
            f'F {hashlib.sha256(b"helper").hexdigest()} 0.9.0/key/vork-vdb',
            'D - 0.9.0/key',
            'D - 0.9.0',
        ]
        (vdb / '.vork-installed').write_text('\n'.join(manifest_lines) + '\n', encoding='utf-8')
        self.fixture(notice=b'next')
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([p.name for p in library.iterdir()], ['vork'])

        # A user file inside a manifested component directory is kept while the component files are reclaimed.
        vdb = runtime / 'vdb'
        (vdb / '0.9.0/key').mkdir(parents=True)
        (vdb / '0.9.0.setup-lock').write_bytes(b'')
        (vdb / '0.9.0.setup-state').write_bytes(b'{"ready":"key"}')
        (vdb / '0.9.0/key/vork-vdb').write_bytes(b'helper')
        (vdb / 'my scene.vork').write_text('keep me')
        (vdb / '.vork-installed').write_text('\n'.join(manifest_lines) + '\n', encoding='utf-8')
        self.fixture(notice=b'latest')
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        saved_roots = list(library.glob('.vork-saved.*'))
        self.assertEqual(len(saved_roots), 1, saved_roots)
        saved = saved_roots[0] / '.vork-previous/vork'
        self.assertEqual((saved / 'vdb/my scene.vork').read_text(), 'keep me')
        self.assertFalse((saved / 'vdb/0.9.0').exists())
        self.assertFalse((saved / 'vdb/.vork-installed').exists())

    def test_resumes_interrupted_manifest_retirement_and_preserves_unmanifested_legacy(self):
        self.assertEqual(self.run_installer().returncode, 0)
        library = self.root / 'prefix/lib'
        runtime = library / 'vork'
        # Simulate a crash mid-reclamation after publication: vork is already removed from .vork-previous/vork.
        pending = library / '.vork-previous'
        pending.mkdir()
        (pending / 'owner').write_text('vork\n', encoding='utf-8')
        shutil.copytree(runtime, pending / 'vork')
        (pending / 'vork/vork').unlink()
        self.env['VORK_DOWNLOAD_BASE'] = (self.root / 'absent').as_uri()
        offline = self.run_installer()
        self.assertNotEqual(offline.returncode, 0)
        self.assertIn('Could not download', offline.stderr)
        self.assertEqual([p.name for p in library.iterdir()], ['vork'])

        # Unmanifested legacy trees without a digest manifest are kept safely, and the next upgrade reclaims.
        self.env['VORK_DOWNLOAD_BASE'] = self.root.as_uri()
        (runtime / '.vork-installed').write_text('vork\n', encoding='utf-8')
        self.fixture(notice=b'next')
        first = self.run_installer()
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertIn('Previous vork installation kept at', first.stdout)
        self.assertEqual(len(list(library.glob('.vork-saved.*'))), 1)
        self.fixture(notice=b'latest')
        second = self.run_installer()
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertNotIn('Previous vork installation kept at', second.stdout)
        self.assertEqual(len(list(library.glob('.vork-saved.*'))), 1)

    def test_upgrades_legacy_manifest_variants_and_equivalent_launcher_links(self):
        tools = self.root / 'tools'
        tools.mkdir()
        home = self.root / 'home'
        home.mkdir()
        for name in ('python', 'python3'):
            write_executable(tools / name, '#!/bin/sh\ntouch "$HOME/python-attempted"\nexit 1\n')
        self.env['PATH'] = str(tools) + os.pathsep + os.environ['PATH']
        self.env['VORK_SKIP_SETUP'] = '1'

        cases = [
            ('minified-relative', '{"name":"@voyager-so/vork","version":"0.8.0"}', 'relative'),
            ('multiline-normalized', '{\n  "version": "0.8.0",\n  "name"\n  :\n  "@voyager-so/vork"\n}\n', 'relative-dot'),
            ('escaped-alias', r'{"\u006eame":"\u0040voyager-so\/vork","meta":{"n":-1.5e+2,"ok":true,"arr":[false,null,"caf\u00e9"]}}', 'alias'),
            ('symlinked-lib', '{"name":"@voyager-so/vork"}', 'symlinked-lib'),
        ]
        for label, manifest_text, link_mode in cases:
            with self.subTest(case=label):
                prefix = self.root / f'prefix-{label}'
                bin_dir = prefix / 'bin'
                bin_dir.mkdir(parents=True)
                if link_mode == 'symlinked-lib':
                    real_lib = self.root / f'real-lib-{label}'
                    real_lib.mkdir()
                    (prefix / 'lib').symlink_to(real_lib, target_is_directory=True)
                    library = real_lib
                else:
                    library = prefix / 'lib'
                    library.mkdir()
                runtime = library / 'vork'
                (runtime / 'sdk').mkdir(parents=True)
                write_executable(runtime / 'vork', '#!/bin/sh\necho old-vork "$@"\n')
                (runtime / 'sdk/package.json').write_text(manifest_text, encoding='utf-8')
                (runtime / 'my scene.vork').write_text('keep me', encoding='utf-8')
                sibling = bin_dir / 'my-tool'
                sibling.write_text('my tool', encoding='utf-8')
                launcher = bin_dir / 'vork'
                if link_mode in ('relative', 'symlinked-lib'):
                    launcher.symlink_to('../lib/vork/vork')
                elif link_mode == 'relative-dot':
                    launcher.symlink_to('./../lib//vork/./vork')
                else:
                    alias = self.root / f'alias-{label}'
                    alias.symlink_to(prefix, target_is_directory=True)
                    launcher.symlink_to(alias / 'lib/vork/vork')

                self.env['PREFIX'] = str(prefix)
                result = self.run_installer()
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('fixture --version', result.stdout)
                self.assertEqual((runtime / 'NOTICE').read_bytes(), b'notices')
                self.assertEqual(sibling.read_text(encoding='utf-8'), 'my tool')
                self.assertFalse((home / 'python-attempted').exists())
                saved = list(library.glob('.vork-saved.*/.vork-previous/vork/my scene.vork'))
                self.assertEqual([p.read_text(encoding='utf-8') for p in saved], ['keep me'])

    def test_recovers_interrupted_legacy_install_with_reformatted_manifest_and_equivalent_links(self):
        self.env['VORK_SKIP_SETUP'] = '1'
        cases = [
            ('pending-relative', '.vork-previous', True, 'relative'),
            ('old-alias', '.vork-old.123', False, 'alias'),
        ]
        for label, slot_name, with_owner, link_mode in cases:
            with self.subTest(case=label):
                prefix = self.root / f'recover-{label}'
                bin_dir = prefix / 'bin'
                library = prefix / 'lib'
                slot = library / slot_name
                legacy = slot / 'vork'
                (legacy / 'sdk').mkdir(parents=True)
                bin_dir.mkdir(parents=True)
                if with_owner:
                    (slot / 'owner').write_text('vork\n', encoding='utf-8')
                write_executable(legacy / 'vork', '#!/bin/sh\necho old-vork "$@"\n')
                (legacy / 'NOTICE').write_bytes(b'old notice')
                (legacy / 'sdk/package.json').write_text('{"name":"@voyager-so/vork","version":"0.8.0"}', encoding='utf-8')
                (legacy / 'my scene.vork').write_text('keep me', encoding='utf-8')
                sibling = bin_dir / 'my-tool'
                sibling.write_text('my tool', encoding='utf-8')
                launcher = bin_dir / 'vork'
                if link_mode == 'relative':
                    launcher.symlink_to('../lib/vork/vork')
                else:
                    alias = self.root / f'recover-alias-{label}'
                    alias.symlink_to(prefix, target_is_directory=True)
                    launcher.symlink_to(alias / 'lib/vork/vork')

                self.env['PREFIX'] = str(prefix)
                self.env['VORK_DOWNLOAD_BASE'] = (self.root / 'absent').as_uri()
                offline = self.run_installer()
                self.assertNotEqual(offline.returncode, 0, offline.stdout + offline.stderr)
                self.assertIn('Could not download', offline.stderr)
                self.assertEqual((library / 'vork/NOTICE').read_bytes(), b'old notice')
                self.assertEqual((library / 'vork/my scene.vork').read_text(encoding='utf-8'), 'keep me')
                self.assertEqual(sibling.read_text(encoding='utf-8'), 'my tool')
                self.assertFalse(slot.exists())

                self.env['VORK_DOWNLOAD_BASE'] = self.root.as_uri()
                upgraded = self.run_installer()
                self.assertEqual(upgraded.returncode, 0, upgraded.stdout + upgraded.stderr)
                self.assertEqual((library / 'vork/NOTICE').read_bytes(), b'notices')
                self.assertEqual(sibling.read_text(encoding='utf-8'), 'my tool')
                saved = list(library.glob('.vork-saved.*/.vork-previous/vork/my scene.vork'))
                self.assertEqual([p.read_text(encoding='utf-8') for p in saved], ['keep me'])

    def test_refuses_non_top_level_or_invalid_manifests_and_non_matching_launcher_links(self):
        attempted = self.refuse_downloads()
        bad_manifests = [
            ('nested-object', '{\n  "name": "other",\n  "dependencies": {\n    "name": "@voyager-so/vork"\n  }\n}\n'),
            ('nested-array', '{"items": [{"name": "@voyager-so/vork"}]}'),
            ('string-body', '{"desc": "example\\n  \\"name\\": \\"@voyager-so/vork\\"\\n"}'),
            ('non-string-name', '{"name": ["@voyager-so/vork"]}'),
            ('overwritten-name', '{"name": "@voyager-so/vork", "name": "other"}'),
            ('trailing-comma', '{"name": "@voyager-so/vork",}'),
            ('trailing-garbage', '{"name": "@voyager-so/vork"} extra'),
        ]
        for label, text in bad_manifests:
            with self.subTest(manifest=label):
                prefix = self.root / f'bad-manifest-{label}'
                runtime = prefix / 'lib/vork'
                (runtime / 'sdk').mkdir(parents=True)
                write_executable(runtime / 'vork', '#!/bin/sh\necho unrelated\n')
                (runtime / 'sdk/package.json').write_text(text, encoding='utf-8')
                keep = runtime / 'my scene.vork'
                keep.write_text('keep me', encoding='utf-8')
                self.env['PREFIX'] = str(prefix)
                result = self.run_installer()
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(str(runtime), result.stderr)
                self.assertFalse(attempted.exists())
                self.assertEqual(keep.read_text(encoding='utf-8'), 'keep me')

        with self.subTest(marker='extra-line'):
            prefix = self.root / 'bad-marker'
            runtime = prefix / 'lib/vork'
            runtime.mkdir(parents=True)
            write_executable(runtime / 'vork', '#!/bin/sh\necho unrelated\n')
            (runtime / '.vork-installed').write_text('vork\nunrelated\n', encoding='utf-8')
            keep = runtime / 'my scene.vork'
            keep.write_text('keep me', encoding='utf-8')
            self.env['PREFIX'] = str(prefix)
            result = self.run_installer()
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(str(runtime), result.stderr)
            self.assertFalse(attempted.exists())
            self.assertEqual(keep.read_text(encoding='utf-8'), 'keep me')

        bad_links = [
            ('other-dir', '../lib/other/vork'),
            ('wrong-basename', '../lib/vork/other'),
            ('directory-target', '../lib/vork'),
            ('trailing-slash', '../lib/vork/vork/'),
            ('missing-dotdot', '../missing/../lib/vork/vork'),
            ('indirect-link', 'other-vork'),
        ]
        for label, target in bad_links:
            with self.subTest(link=label):
                prefix = self.root / f'bad-link-{label}'
                (prefix / 'bin').mkdir(parents=True)
                runtime = prefix / 'lib/vork'
                runtime.mkdir(parents=True)
                write_executable(runtime / 'vork', '#!/bin/sh\necho old\n')
                (runtime / '.vork-installed').write_text('vork\n', encoding='utf-8')
                if label == 'indirect-link':
                    (prefix / 'bin/other-vork').symlink_to('../lib/vork/vork')
                launcher = prefix / 'bin/vork'
                launcher.symlink_to(target)
                self.env['PREFIX'] = str(prefix)
                result = self.run_installer()
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(str(launcher), result.stderr)
                self.assertFalse(attempted.exists())
                self.assertEqual(os.readlink(launcher), target)

    @unittest.skipUnless(os.environ.get('VORK_TEST_080_RELEASE'), 'needs published v0.8.0 assets')
    def test_upgrade_from_shipped_080(self):
        release = Path(os.environ['VORK_TEST_080_RELEASE']).resolve()
        home = self.root / 'home'
        home.mkdir()
        self.env.pop('PREFIX')
        env = dict(self.env, VERSION='0.8.0', VORK_DOWNLOAD_BASE=release.as_uri(),
                   VORK_SKIP_SETUP='1', VORK_NO_MODIFY_PATH='1')
        result = subprocess.run(['sh', str(release / 'install.sh')], cwd=self.root, env=env,
                                capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('0.8.0', result.stdout)
        launcher = home / '.local/bin/vork'
        self.assertTrue(launcher.is_symlink())
        # The shipped Unix layout can share its bin directory with other tools.
        sibling = launcher.with_name('my-tool')
        sibling.write_text('my tool')
        tools = self.root / 'tools'
        tools.mkdir()
        for name in ('python', 'python3'):
            write_executable(tools / name, '#!/bin/sh\ntouch "$HOME/python-attempted"\nexit 1\n')
        self.env['PATH'] = str(tools) + os.pathsep + os.environ['PATH']
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('fixture --version', result.stdout)
        self.assertFalse((home / 'python-attempted').exists())
        self.assertEqual(sibling.read_text(), 'my tool')

    def test_failed_download_names_the_url_and_keeps_the_install(self):
        self.assertEqual(self.run_installer().returncode, 0)
        self.env['VORK_DOWNLOAD_BASE'] = (self.root / 'absent').as_uri()
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Could not download', result.stderr)
        self.assertIn('absent/SHA256SUMS', result.stderr)
        self.assertTrue((self.root / 'prefix/lib/vork/NOTICE').exists())

    def test_default_prefix_adds_path_once_for_a_new_shell(self):
        home = self.root / 'home'; home.mkdir()
        del self.env['PREFIX']
        self.env.update(SHELL='/bin/zsh', PATH='/usr/bin:/bin:/usr/sbin:/sbin')
        for _ in range(2):
            result = self.run_installer()
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((home / '.zshenv').read_text().count('export PATH="$HOME/.local/bin:$PATH"'), 1)
        self.assertIn('New shells that read', result.stdout)
        self.assertIn(str(home / '.local/bin/vork'), result.stdout)

    def test_prefix_containing_path_separator_with_path_opt_in_is_refused_before_download(self):
        attempted = self.refuse_downloads()
        home = self.root / 'home'
        home.mkdir()
        prefix = self.root / 'Studio:Archive'
        self.env.update(HOME=str(home), PREFIX=str(prefix), SHELL='/bin/zsh', VORK_MODIFY_PATH='1')
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("':' is a PATH separator", result.stderr)
        self.assertFalse(attempted.exists())
        self.assertFalse(prefix.exists())
        self.assertFalse((home / '.zshenv').exists())

    def test_prefix_containing_path_separator_installs_without_path_updates(self):
        home = self.root / 'home'
        home.mkdir()
        physical = self.root / "Rendus:O'Neil"
        physical.mkdir()
        alias = self.root / 'alias'
        alias.symlink_to(physical, target_is_directory=True)
        for prefix, opt_in, opt_out in [(physical, '0', '0'), (alias, '1', '1')]:
            with self.subTest(prefix=prefix):
                self.env.update(HOME=str(home), PREFIX=str(prefix), SHELL='/bin/zsh',
                                VORK_MODIFY_PATH=opt_in, VORK_NO_MODIFY_PATH=opt_out)
                result = self.run_installer()
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                command = result.stdout.split("Call vork directly: ", 1)[1].splitlines()[0]
                probe = subprocess.run(['sh', '-c', command + ' --version'],
                                       capture_output=True, text=True, check=True)
                self.assertEqual(probe.stdout.strip(), 'fixture --version')
                self.assertNotIn('export PATH=', result.stdout)
                self.assertFalse((home / '.zshenv').exists())

    def test_default_home_alias_with_path_separator_is_refused_before_download(self):
        del self.env['PREFIX']
        attempted = self.refuse_downloads()
        for logical_name, physical_name in [('home:alias', 'home'), ('alias', 'home:physical')]:
            with self.subTest(logical_name=logical_name, physical_name=physical_name):
                home = self.root / physical_name
                home.mkdir()
                alias = self.root / logical_name
                alias.symlink_to(home, target_is_directory=True)
                self.env.update(HOME=str(alias), SHELL='/bin/zsh')
                result = self.run_installer()
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertFalse(attempted.exists())
                self.assertEqual(list(home.iterdir()), [])
                self.assertIn("':' is a PATH separator", result.stderr)

    def test_custom_prefix_path_opt_in_and_no_modify_precedence(self):
        home = self.root / 'home'; home.mkdir()
        self.env.update(SHELL='/bin/zsh', PREFIX=str(self.root / "Zoë O'Neil $(touch injected) `touch injected2`"))
        rc = home / '.zshenv'
        for opt_in, opt_out, modifies in [('0', '0', False), ('1', '0', True), ('1', '1', False), ('0', '1', False)]:
            with self.subTest(opt_in=opt_in, opt_out=opt_out):
                if rc.exists(): rc.unlink()
                self.env.update(VORK_MODIFY_PATH=opt_in, VORK_NO_MODIFY_PATH=opt_out)
                for _ in range(2):
                    result = self.run_installer()
                    self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(rc.exists(), modifies)
                if modifies:
                    self.assertEqual(rc.read_text().count('# Added by the vork installer'), 1)
                    result = subprocess.run(['sh', '-c', '. "$HOME/.zshenv"; command -v vork'],
                                            env=self.env, cwd=self.root, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), self.env['PREFIX'] + '/bin/vork')
                self.assertFalse((self.root / 'injected').exists())
                self.assertFalse((self.root / 'injected2').exists())

    @unittest.skipUnless(shutil.which('bash'), 'needs bash')
    def test_bash_login_shell_finds_vork_past_a_stock_early_return(self):
        home = self.root / 'home'; home.mkdir()
        (home / '.bashrc').write_text('[ -z "$PS1" ] && return\nalias ll="ls -l"\n')
        (home / '.profile').write_text('if [ -f ~/.bashrc ]; then . ~/.bashrc; fi\nmesg n 2>/dev/null || true\n')
        del self.env['PREFIX']
        self.env.update(SHELL='/bin/bash', PATH='/usr/bin:/bin:/usr/sbin:/sbin')
        for _ in range(2):
            self.assertEqual(self.run_installer().returncode, 0)
        for name in ('.bashrc', '.profile'):
            self.assertEqual((home / name).read_text().count('export PATH="$HOME/.local/bin:$PATH"'), 1)
        env = {'HOME': str(home), 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin'}
        login = subprocess.run(['bash', '-lc', 'vork --version'], env=env, capture_output=True, text=True)
        self.assertEqual(login.returncode, 0, login.stderr)
        self.assertIn('fixture --version', login.stdout)

    def test_bash_keeps_an_existing_bash_profile_as_the_login_file(self):
        home = self.root / 'home'; home.mkdir()
        (home / '.bash_profile').write_text('# mine\n')
        del self.env['PREFIX']
        self.env.update(SHELL='/bin/bash', PATH='/usr/bin:/bin')
        self.assertEqual(self.run_installer().returncode, 0)
        self.assertIn('.local/bin', (home / '.bash_profile').read_text())
        self.assertFalse((home / '.profile').exists())

    @unittest.skipUnless(shutil.which('bash'), 'needs bash')
    def test_bundled_default_install_is_found_by_a_login_shell(self):
        home = self.root / 'home'; home.mkdir()
        (home / '.bashrc').write_text('[ -z "$PS1" ] && return\n')
        (home / '.profile').write_text('if [ -f ~/.bashrc ]; then . ~/.bashrc; fi\n')
        del self.env['PREFIX']
        self.env.update(SHELL='/bin/bash', PATH='/usr/bin:/bin:/usr/sbin:/sbin')
        result = self.bundled_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Using bundled archive:', result.stdout)
        login = subprocess.run(['bash', '-lc', 'vork --version'], cwd='/',
                               env={'HOME': str(home), 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin'},
                               capture_output=True, text=True)
        self.assertEqual(login.returncode, 0, login.stderr)
        self.assertIn('fixture --version', login.stdout)

    def test_custom_prefix_and_opt_out_leave_startup_files_alone(self):
        home = self.root / 'home'; home.mkdir()
        self.env.update(SHELL='/bin/zsh', PATH='/usr/bin:/bin:/usr/sbin:/sbin')
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("prefix/bin':\"$PATH\"", result.stdout)
        del self.env['PREFIX']
        self.env['VORK_NO_MODIFY_PATH'] = '1'
        self.assertEqual(self.run_installer().returncode, 0)
        self.assertFalse((home / '.zshenv').exists())

    def compact_fixture(self):
        """A .tar.xz beside the .tar.gz, both in SHA256SUMS; its binary says which archive was installed."""
        compact = self.archive.with_name(self.archive.name.removesuffix('.gz') + '.xz')
        data = b'#!/bin/sh\necho fixture-xz "$@"\n'
        with tarfile.open(compact, 'w:xz') as tar:
            info = tarfile.TarInfo('vork'); info.size = len(data); info.mode = 0o755
            tar.addfile(info, io.BytesIO(data))
        (self.root / 'SHA256SUMS').write_text(''.join(
            hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + path.name + '\n' for path in (self.archive, compact)))
        return compact

    def path_without_xz(self, tar_reads_xz):
        """PATH with every command but xz. `tar_reads_xz` False also makes tar report no xz support of its own."""
        tools = self.root / 'tools'; tools.mkdir()
        for folder in os.environ['PATH'].split(os.pathsep):
            for entry in (sorted(Path(folder).iterdir()) if Path(folder).is_dir() else []):
                if entry.name != 'xz' and not (tools / entry.name).exists() and not (tools / entry.name).is_symlink():
                    (tools / entry.name).symlink_to(entry)
        if not tar_reads_xz:
            (tools / 'tar').unlink()
            write_executable(tools / 'tar', '#!/bin/sh\nif [ "$1" = --version ]; then echo "tar (fixture)"; exit 0; fi\nexec "' + shutil.which('tar') + '" "$@"\n')
        self.env['PATH'] = str(tools)

    @unittest.skipUnless(shutil.which('xz'), 'needs the xz program')
    def test_xz_program_installs_the_tar_xz(self):
        self.compact_fixture()
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('fixture-xz setup', result.stdout)
        dry = self.run_installer('--dry-run')
        self.assertIn(self.archive.name.removesuffix('.gz') + '.xz', dry.stdout)

    @unittest.skipUnless(TAR_READS_XZ, 'needs a tar with its own xz support (bsdtar with liblzma)')
    def test_tar_with_xz_support_installs_the_tar_xz_without_the_xz_program(self):
        self.compact_fixture()
        self.path_without_xz(tar_reads_xz=True)
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('fixture-xz setup', result.stdout)

    def test_without_xz_the_tar_gz_is_installed(self):
        self.compact_fixture()
        self.path_without_xz(tar_reads_xz=False)
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('fixture setup', result.stdout)
        self.assertNotIn('fixture-xz', result.stdout)
        dry = self.run_installer('--dry-run')
        self.assertIn(self.archive.name, dry.stdout)
        self.assertNotIn('.tar.xz', dry.stdout)

    @unittest.skipUnless(shutil.which('xz') or TAR_READS_XZ, 'needs xz support')
    def test_tar_xz_checksum_is_verified(self):
        compact = self.compact_fixture()
        compact.write_bytes(compact.read_bytes() + b'corruption')
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Checksum mismatch for ' + compact.name, result.stderr)
        self.assertFalse((self.root / 'prefix/bin/vork').exists())

    @unittest.skipUnless(shutil.which('xz') or TAR_READS_XZ, 'needs xz support')
    def test_bundled_tar_xz_is_preferred(self):
        self.compact_fixture()
        result = self.bundled_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Using bundled archive:', result.stdout)
        self.assertIn('fixture-xz setup', result.stdout)

    def test_macos_floor_is_checked_before_download(self):
        tools = self.root / 'tools'; tools.mkdir()
        for name, content in [('uname', '#!/bin/sh\ncase "$1" in -s) echo Darwin;; -m) echo arm64;; esac\n'),
                              ('sw_vers', '#!/bin/sh\necho "$TEST_MACOS_VERSION"\n')]:
            path = tools / name; write_executable(path, content)
        self.env['PATH'] = str(tools) + os.pathsep + os.environ['PATH']
        # The installer is a standalone download, so it spells the floor itself; dist/macos-minimum.txt owns it.
        major, minor = map(int, INSTALLER.with_name('dist').joinpath('macos-minimum.txt').read_text().strip().split('.'))
        self.assertEqual(minor, 0, 'install.sh compares the major version only')
        for version in [f'{major - 1}.7', '11.0', 'unknown', '']:
            self.env['TEST_MACOS_VERSION'] = version
            result = self.run_installer('--dry-run')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(f'macOS {major}+', result.stderr)
            self.assertIn('Nothing was downloaded', result.stderr)
        for version in [f'{major}.0', f'{major}.7', '26.0', '26.1', '27.0']:
            self.env['TEST_MACOS_VERSION'] = version
            self.assertEqual(self.run_installer('--dry-run').returncode, 0)
        self.assertFalse((self.root / 'prefix').exists())

    def test_extraction_failure_is_bounded_and_preserves_old_tree(self):
        self.assertEqual(self.run_installer().returncode, 0)
        notice = (self.root / 'prefix/lib/vork/NOTICE').read_bytes()
        tools = self.root / 'tools'; tools.mkdir()
        real_tar = shutil.which('tar')
        fake = tools / 'tar'
        write_executable(fake, f'''#!/bin/sh
if [ "$1" = -xzf ]; then
    for target do :; done
    printf 'my scene' > "$target/my scene.vork"
    i=0
    while [ "$i" -lt 2000 ]; do
        echo "tar: No space left on device" >&2
        i=$((i+1))
    done
    exit 2
fi
exec "{real_tar}" "$@"
''')
        self.env['PATH'] = str(tools) + os.pathsep + os.environ['PATH']
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Could not extract', result.stderr)
        self.assertIn('No space left on device', result.stderr)
        self.assertEqual(result.stderr.count('tar: No space left on device'), 8)
        self.assertEqual((self.root / 'prefix/lib/vork/NOTICE').read_bytes(), notice)
        library = self.root / 'prefix/lib'
        saved = library.glob('.vork-new.*/vork/my scene.vork')
        self.assertEqual([p.read_text() for p in saved], ['my scene'])
        self.assertIn('Unpublished vork staging tree kept at', result.stderr)

    def tar_calls(self, refuse=()):
        # A tar that records its arguments and refuses the given flags, like a tar that lacks them.
        tools = self.root / 'tools'; tools.mkdir()
        log = self.root / 'tar-calls'
        checks = ''.join(f'[ "$a" = {flag} ] && exit 2; ' for flag in refuse)
        write_executable(tools / 'tar', '#!/bin/sh\nprintf "%s\\n" "$*" >> "' + str(log) + '"\nfor a in "$@"; do ' +
                         (checks or ':; ') + 'done\nexec "' + shutil.which('tar') + '" "$@"\n')
        self.env['PATH'] = str(tools) + os.pathsep + os.environ['PATH']
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = log.read_text().splitlines()
        extract = [c for c in calls if c.startswith('-xzf')]
        listing = [c for c in calls if c.startswith('-tzf')]
        self.assertEqual((len(extract), len(listing)), (1, 1), calls)
        return extract[0].split(), listing[0].split()

    def test_extraction_keeps_the_installing_user_as_owner(self):
        extract, listing = self.tar_calls()
        self.assertIn('--no-same-owner', extract)
        self.assertNotIn('--no-same-owner', listing)

    def test_owner_flag_falls_back_to_the_short_form_then_to_none(self):
        extract, listing = self.tar_calls(refuse=('--no-same-owner',))
        self.assertIn('-o', extract)
        self.assertNotIn('-o', listing)
        shutil.rmtree(self.root / 'tools'); (self.root / 'tar-calls').unlink()
        extract, _ = self.tar_calls(refuse=('--no-same-owner', '-o'))
        self.assertFalse({'--no-same-owner', '-o'} & set(extract), extract)
        self.assertTrue((self.root / 'prefix/lib/vork/NOTICE').exists())

    def test_failed_publication_restores_previous_tree(self):
        self.assertEqual(self.run_installer().returncode, 0)
        tools = self.root / 'tools'; tools.mkdir()
        real_mv = shutil.which('mv')
        fake = tools / 'mv'
        write_executable(fake, f'''#!/bin/sh
case "$*" in *'/.vork-new.'*'/vork '*) echo "injected rename failure" >&2; exit 1;; esac
exec "{real_mv}" "$@"
''')
        self.env['PATH'] = str(tools) + os.pathsep + os.environ['PATH']
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((self.root / 'prefix/bin/vork').resolve().is_file())
        library = self.root / 'prefix/lib'
        self.assertFalse((library / '.vork-previous').exists())
        self.assertIn('Unpublished vork staging tree kept at', result.stderr)

    def test_interrupted_publication_restores_previous_tree(self):
        self.assertEqual(self.run_installer().returncode, 0)
        tools = self.root / 'tools'
        tools.mkdir()
        real_mv = shutil.which('mv')
        write_executable(tools / 'mv', f'''#!/bin/sh
"{real_mv}" "$@" || exit $?
case "$2" in */.vork-previous/vork) kill -KILL "$PPID";; esac
''')
        self.env['PATH'] = str(tools) + os.pathsep + os.environ['PATH']
        self.fixture(notice=b'new release')
        interrupted = self.run_installer()
        self.assertNotEqual(interrupted.returncode, 0, interrupted.stdout + interrupted.stderr)
        runtime = self.root / 'prefix/lib/vork'
        self.assertFalse(runtime.exists())
        (tools / 'mv').unlink()
        original_base = self.env['VORK_DOWNLOAD_BASE']
        self.env['VORK_DOWNLOAD_BASE'] = (self.root / 'absent').as_uri()
        offline = self.run_installer()
        self.assertNotEqual(offline.returncode, 0, offline.stdout + offline.stderr)
        self.assertEqual((runtime / 'NOTICE').read_bytes(), b'notices')
        self.env['VORK_DOWNLOAD_BASE'] = original_base
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((runtime / 'NOTICE').read_bytes(), b'new release')

    def test_publication_collision_preserves_retired_runtime(self):
        self.assertEqual(self.run_installer().returncode, 0)
        tools = self.root / 'tools'
        tools.mkdir()
        real_mv = shutil.which('mv')
        write_executable(tools / 'mv', f'''#!/bin/sh
case "$*" in
    *'/.vork-new.'*'/vork '*)
        mkdir "$PREFIX/lib/vork"
        printf 'my scene' > "$PREFIX/lib/vork/my scene.vork"
        ;;
esac
exec "{real_mv}" "$@"
''')
        self.env['PATH'] = str(tools) + os.pathsep + os.environ['PATH']
        self.fixture(notice=b'new release')
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        library = self.root / 'prefix/lib'
        self.assertEqual((library / 'vork/my scene.vork').read_text(), 'my scene')
        self.assertEqual([path.read_bytes() for path in library.glob('.vork-previous/vork/NOTICE')],
                         [b'notices'])

    def test_printed_commands_are_shell_literals(self):
        self.env['PREFIX'] = str(self.root / "Zoë O'Neil $(touch injected) `touch injected2`")
        self.fixture(binary=b'#!/bin/sh\n[ "$1" != setup ] || [ "${FIXTURE_FAIL_SETUP:-}" != 1 ]\n')
        self.env['FIXTURE_FAIL_SETUP'] = '1'
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0)
        retry = result.stderr.split('then run: ', 1)[1].splitlines()[0]
        env = {**self.env, 'FIXTURE_FAIL_SETUP': '0'}
        pasted = subprocess.run(['sh', '-c', retry], cwd=self.root, env=env, capture_output=True)
        self.assertEqual(pasted.returncode, 0, pasted.stderr)
        path_line = next(line.strip() for line in result.stderr.splitlines() if line.strip().startswith('export PATH='))
        pasted = subprocess.run(['sh', '-c', path_line + '; command -v vork'], cwd=self.root,
                                env=env, capture_output=True, text=True)
        self.assertEqual(pasted.stdout.strip(), self.env['PREFIX'] + '/bin/vork')
        self.assertFalse((self.root / 'injected').exists())
        self.assertFalse((self.root / 'injected2').exists())

    def test_dry_run_downloads_and_writes_nothing(self):
        self.env['VORK_DOWNLOAD_BASE'] = 'https://github.com/voyager-so/vork/releases/download/vtest'
        result = self.run_installer('--dry-run')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('SHA256SUMS', result.stdout)
        self.assertFalse((self.root / 'prefix').exists())

    def test_piped_dry_run_waits_for_the_complete_final_line(self):
        script = INSTALLER.read_bytes()
        final_line = script.splitlines(keepends=True)[-1]
        start = len(script) - len(final_line)
        end = start + len(final_line.rstrip(b'\r\n'))
        for cut in range(start, len(script) + 1):
            with self.subTest(final_line_bytes=cut - start):
                prefix = self.root / f'prefix-{cut - start}'
                result = subprocess.run(['sh', '-s', '--', '--dry-run'], input=script[:cut],
                                        cwd=self.root, env={**self.env, 'PREFIX': str(prefix)},
                                        capture_output=True, timeout=15)
                self.assertFalse(prefix.exists(), result.stdout + result.stderr)
                if cut < end:
                    self.assertEqual(result.stdout, b'')
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(b'Checksums:', result.stdout)

@unittest.skipUnless(shutil.which('pwsh') or (os.name == 'nt' and shutil.which('powershell')), 'needs PowerShell')
class PowerShellLiteralTests(unittest.TestCase):
    def test_dry_run_waits_for_the_complete_final_line(self):
        script = PS_INSTALLER.read_bytes()
        final_line = script.splitlines(keepends=True)[-1]
        start = len(script) - len(final_line)
        end = start + len(final_line.rstrip(b'\r\n'))
        shell = shutil.which('pwsh') or 'powershell'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            installer = root / 'install.ps1'
            prefix = root / 'prefix'
            env = dict(os.environ, PREFIX=str(prefix), PROCESSOR_ARCHITEW6432='AMD64',
                       VERSION='test', VORK_DOWNLOAD_BASE=root.as_uri())
            for cut in range(start, len(script) + 1):
                with self.subTest(final_line_bytes=cut - start):
                    installer.write_bytes(script[:cut])
                    result = subprocess.run([shell, '-NoProfile', '-NonInteractive', '-File', str(installer), '-DryRun'],
                                            cwd=root, env=env, capture_output=True, timeout=15)
                    self.assertFalse(prefix.exists(), result.stdout + result.stderr)
                    if cut < end:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertEqual(result.stdout, b'')
                        self.assertIn(b'ParserError', result.stderr)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn(b'Checksums:', result.stdout)

    def test_prefix_form_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            location = root / 'PowerShell location'
            location.mkdir()
            script = root / 'prefix-matrix.ps1'
            script.write_text(
                "$ErrorActionPreference = 'Stop'\n"
                "[Environment]::CurrentDirectory = $env:TEST_PROCESS_DIRECTORY\n"
                "Set-Location -LiteralPath $env:TEST_LOCATION\n"
                "if ((Get-Location).ProviderPath -eq [Environment]::CurrentDirectory) { throw 'Test needs distinct directories' }\n"
                "& $env:TEST_INSTALLER -DryRun\n", encoding='utf-8-sig')
            shell = shutil.which('pwsh') or 'powershell'
            cases = [('vork', str(location / 'vork')),
                     ('./missing/../vork/', str(location / 'vork')),
                     (str(root / 'absolute') + os.sep, str(root / 'absolute')),
                     (root.anchor, None),
                     ('\\', None), ('/', None), ('\\\\', None)]
            if os.name == 'nt':
                cases += [('C:\\vork', 'C:\\vork'),
                          ('.\\vork', str(location / 'vork')),
                          ('C:vork', str(location / 'vork')),
                          ('\\vork', str(Path(root.anchor) / 'vork')),
                          ('/vork', str(Path(root.anchor) / 'vork')),
                          ('C:\\', None), ('C:/', None),
                          ('C:\\missing\\..\\', None),
                          ('\\missing\\..', None),
                          ('C:\\vork\\', 'C:\\vork'),
                          ('\\\\server\\share\\vork', '\\\\server\\share\\vork'),
                          ('\\\\server\\share\\vork\\', '\\\\server\\share\\vork'),
                          ('\\\\server\\share\\', None),
                          ('./missing/../', str(location))]
            for prefix, expected in cases:
                with self.subTest(prefix=prefix):
                    result = subprocess.run([shell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(script)],
                        cwd=root, env={**os.environ, 'PREFIX': prefix,
                            'TEST_PROCESS_DIRECTORY': str(root), 'TEST_LOCATION': str(location),
                            'TEST_INSTALLER': str(PS_INSTALLER), 'VERSION': 'test',
                            'VORK_DOWNLOAD_BASE': 'file:///no-downloads-allowed',
                            'PROCESSOR_ARCHITECTURE': 'AMD64', 'PROCESSOR_ARCHITEW6432': 'AMD64'},
                        capture_output=True, text=True, timeout=15)
                    if expected is None:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn('PREFIX must name an install directory', result.stderr)
                        self.assertNotIn('Archive:', result.stdout)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn('Destination: ' + expected, result.stdout.splitlines())
                        self.assertIn('Binary: ' + expected + '\\vork.exe', result.stdout.splitlines())
            self.assertEqual(sorted(p.name for p in root.iterdir()),
                             ['PowerShell location', 'prefix-matrix.ps1'])
            self.assertEqual(list(location.iterdir()), [])

    def test_empty_prefix_is_refused(self):
        # Windows PowerShell 5.1 removes empty environment variables, so exercise
        # the resolver directly to test its empty-string contract on every host.
        source = PS_INSTALLER.read_text()
        resolver = source[source.index('function Resolve-InstallPrefix'):source.index('$prefix = if')]
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / 'empty-prefix.ps1'
            script.write_text("$ErrorActionPreference = 'Stop'\n" + resolver +
                              "Resolve-InstallPrefix ''\n", encoding='utf-8-sig')
            result = subprocess.run([shutil.which('pwsh') or 'powershell', '-NoProfile', '-File', str(script)],
                                    capture_output=True, text=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('PREFIX must name an install directory', result.stderr)

    def test_retry_path_is_not_evaluated_as_shell_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "Zoë O'Neil $(throw 'injected') `x`"
            folder.mkdir()
            native = folder / 'native.ps1'
            native.write_text("param([string]$action)\nif ($action -ne 'setup') { exit 1 }; 'native setup'\n", encoding='utf-8-sig')
            source = PS_INSTALLER.read_text()
            quote = source[source.index('function Quote-ShellLiteral'):source.index('$bin = $prefix')]
            script = root / 'test.ps1'
            script.write_text("$ErrorActionPreference = 'Stop'\n" + quote + "\n$exe = @'\n" + str(native) + "\n'@\n" +
                              '$quotedExe = Quote-ShellLiteral $exe\nInvoke-Expression "& $quotedExe setup"\n', encoding='utf-8-sig')
            shell = shutil.which('pwsh') or 'powershell'
            result = subprocess.run([shell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(script)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), 'native setup')

class PowerShellArchiveFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.name != 'nt':
            cls.fixture_binary = b'#!/bin/sh\necho fixture version\n'
            return
        cls.tools = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tools.cleanup)
        compiler = Path(cls.tools.name) / 'fixture.ps1'
        compiler.write_text(
            "param([string]$OutputPath)\n"
            "$ErrorActionPreference = 'Stop'\n"
            "Add-Type -OutputAssembly $OutputPath -OutputType ConsoleApplication -TypeDefinition @'\n"
            "public class Fixture { public static void Main(string[] args) {\n"
            "    if (args[0] == \"--wait\") System.Threading.Thread.Sleep(30000);\n"
            "    if (args[0] == \"setup\") {\n"
            "      System.IO.Directory.SetCurrentDirectory(System.AppDomain.CurrentDomain.BaseDirectory);\n"
            "      System.IO.Directory.CreateDirectory(\"vdb/test\");\n"
            "      System.IO.File.WriteAllText(\"vdb/test.setup-lock\", \"\");\n"
            "      System.IO.File.WriteAllText(\"vdb/test.setup-error\", \"missing asset\");\n"
            "      System.IO.File.WriteAllText(\"vdb/test/vork-vdb.exe\", \"helper\");\n"
            "      System.IO.Directory.CreateDirectory(\"usd/test/lib\");\n"
            "      System.IO.File.WriteAllText(\"usd/test/lib/reader.dll\", \"reader\");\n"
            "    }\n"
            "    System.Console.WriteLine(\"fixture version\");\n"
            "    var stageReady = System.Environment.GetEnvironmentVariable(\"VORK_TEST_STAGE_READY\");\n"
            "    if (args[0] == \"--version\" && stageReady != null) {\n"
            "      System.IO.File.WriteAllText(stageReady, \"ready\");\n"
            "      System.Threading.Thread.Sleep(30000);\n"
            "    }\n"
            "    var probeExit = System.Environment.GetEnvironmentVariable(\"VORK_TEST_PROBE_EXIT\");\n"
            "    if (args[0] == \"--version\" && probeExit != null) System.Environment.Exit(int.Parse(probeExit));\n"
            "} }\n"
            "'@\n")
        executable = compiler.with_name('fixture.exe')
        subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                        str(compiler), str(executable)], check=True, timeout=30)
        cls.fixture_binary = executable.read_bytes()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env = dict(os.environ, PREFIX=str(self.root / 'prefix'), USERPROFILE=str(self.root / 'home'),
                        HOME=str(self.root / 'home'), VERSION='test', VORK_DOWNLOAD_BASE=self.root.as_uri())
        self.archive = self.root / 'vork-test-windows-x64.zip'
        binary = os.environ.get('VORK_TEST_BINARY')
        self.fixture('vork.exe', Path(binary).read_bytes() if binary else b'not an executable')

    def tearDown(self):
        self.tmp.cleanup()

    def fixture(self, member, binary=b'not an executable', *, notice='notices', extra=None):
        with zipfile.ZipFile(self.archive, 'w') as z:
            executable = zipfile.ZipInfo(member)
            executable.external_attr = 0o100755 << 16
            z.writestr(executable, binary)
            z.writestr('examples/scene.json', '{}') # export-example-generated: synthetic zip member
            z.writestr('NOTICE', notice)
            z.writestr('sdk/package.json', json.dumps({'name': '@voyager-so/vork',
                                                     'version': self.env['VERSION']}))
            if extra:
                z.writestr(extra, 'previous release')
            for name, variable in [('slang', 'VORK_TEST_SLANG'), ('oidn', 'VORK_TEST_OIDN')]:
                if os.environ.get(variable):
                    tool = Path(os.environ[variable])
                    for path in tool.rglob('*'):
                        if path.is_file():
                            z.write(path, name + '/' + path.relative_to(tool).as_posix())
        (self.root / 'SHA256SUMS').write_text(hashlib.sha256(self.archive.read_bytes()).hexdigest() +
                                            '  ' + self.archive.name + '\n')

    def run_installer(self, *args, installer=PS_INSTALLER, encoding=None):
        shell = shutil.which('pwsh') or 'powershell'
        return subprocess.run([shell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(installer), *args],
                              cwd=self.root, env=self.env, capture_output=True, text=True, encoding=encoding, timeout=120)

    def install_fixture(self, **kwargs):
        self.env['VORK_SKIP_SETUP'] = '1'
        self.env['VORK_NO_MODIFY_PATH'] = '1'
        self.fixture('vork.exe', self.fixture_binary, **kwargs)
        return self.run_installer()

@unittest.skipUnless(shutil.which('pwsh') or os.name == 'nt', 'needs PowerShell')
class PowerShellPathTests(PowerShellArchiveFixture):
    def test_semicolon_prefix_and_path_opt_out(self):
        self.fixture('vork.exe', self.fixture_binary)
        runner = self.root / 'check-path.ps1'
        runner.write_text(
            "$ErrorActionPreference = 'Stop'\n"
            "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)\n"
            "$processPath = $env:Path\n"
            "$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')\n"
            "& $env:TEST_INSTALLER\n"
            "if ($env:Path -cne $processPath -or "
            "[Environment]::GetEnvironmentVariable('Path', 'User') -cne $userPath) { "
            "throw 'The installer changed PATH' }\n",
            encoding='utf-8-sig',
        )
        self.env.update(VORK_SKIP_SETUP='1', TEST_INSTALLER=str(PS_INSTALLER),
                        PROCESSOR_ARCHITEW6432='AMD64')
        cases = [
            ("Projects;Archive", '1', '0'),
            ("Zoë O'Neil;old `bins`", '1', '0'),
            ("Custom opt-in required", '0', '0'),
            ("Explicit opt-out", '1', '1'),
        ]
        for folder, opt_in, opt_out in cases:
            with self.subTest(folder=folder):
                prefix = self.root / folder
                self.env.update(PREFIX=str(prefix), VORK_MODIFY_PATH=opt_in,
                                VORK_NO_MODIFY_PATH=opt_out)
                result = self.run_installer(installer=runner, encoding='utf-8')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                exe = prefix / 'vork.exe'
                self.assertTrue(exe.is_file())
                self.assertIn(f'Installed to {exe}.', result.stdout)
                if ';' in folder:
                    quoted_exe = str(exe).replace("'", "''")
                    self.assertIn(f"Run vork with: & '{quoted_exe}'", result.stdout)
                else:
                    quoted_prefix = str(prefix).replace("'", "''")
                    self.assertIn(f"'Path', '{quoted_prefix}' + ';'", result.stdout)

@unittest.skipUnless(os.name == 'nt', 'PowerShell installer is Windows-only')
class PowerShellInstallerTests(PowerShellArchiveFixture):
    """VORK_TEST_BINARY (a real vork.exe on a GPU host) enables the full install and warm-up."""

    def test_refuses_unrelated_prefix_before_fetching(self):
        prefix = self.root / 'prefix'
        prefix.mkdir()
        scene = prefix / 'my scene.vork'
        scene.write_text('my scene')
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append(self.path)
                body = (self.server.fixture / self.path.lstrip('/')).read_bytes()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with HTTPServer(('127.0.0.1', 0), Handler) as server:
            server.fixture = self.root
            self.env['VORK_DOWNLOAD_BASE'] = f'http://127.0.0.1:{server.server_port}'
            self.env['NO_PROXY'] = '127.0.0.1'
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                result = self.install_fixture()
            finally:
                server.shutdown()
                worker.join()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(str(prefix), result.stderr)
        self.assertIn('Choose another PREFIX', result.stderr)
        self.assertEqual(requests, [])
        self.assertEqual(list(prefix.iterdir()), [scene])
        self.assertEqual(scene.read_text(), 'my scene')
        self.assertFalse(prefix.with_name(prefix.name + '.vork-lock').exists())

    def test_refuses_unrelated_empty_swap_directories(self):
        self.env['VORK_DOWNLOAD_BASE'] = (self.root / 'absent').as_uri()
        for name in ('prefix.vork-stage', 'prefix.vork-previous'):
            with self.subTest(name=name):
                path = self.root / name
                path.mkdir()
                result = self.run_installer()
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(str(path), result.stderr)
                self.assertTrue(path.is_dir())
                self.assertEqual(list(path.iterdir()), [])
                path.rmdir()

    def test_fresh_install_and_two_upgrades(self):
        prefix = self.root / 'prefix'
        prefix.mkdir()
        retired_example = 'examples/retired.vork'  # export-example-generated: synthetic entry in the previous release archive
        result = self.install_fixture(extra=retired_example)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((prefix / retired_example).is_file())
        self.assertFalse(prefix.with_name('prefix.vork-stage').exists())
        self.assertEqual(list(self.root.glob('prefix.vork-stage-*')), [])
        self.assertEqual(list(self.root.glob('prefix.vork-abandoned-*')), [])
        self.assertEqual(list(self.root.glob('prefix.vork-saved-*')), [])
        self.assertNotIn('Abandoned vork staging tree', result.stdout)
        self.assertNotIn('Previous PREFIX directory kept at', result.stdout)
        for version in ('next', 'latest'):
            with self.subTest(version=version):
                self.env['VERSION'] = version
                self.archive = self.archive.with_name(f'vork-{version}-windows-x64.zip')
                result = self.install_fixture(notice=version)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual((prefix / 'NOTICE').read_text(), version)
                notices = [path for tree in self.root.glob('prefix*') for path in tree.rglob('NOTICE')]
                self.assertEqual(notices, [prefix / 'NOTICE'])
                self.assertEqual(list(self.root.glob('prefix.vork-saved-*')), [])
                self.assertNotIn('Previous vork installation kept at', result.stdout)
                self.assertFalse((prefix / retired_example).exists())
                self.assertIn('fixture version', result.stdout)

    def test_preserves_stream_on_empty_prefix(self):
        prefix = self.root / 'prefix'
        prefix.mkdir()
        document = b'my scene\x00\r\n'
        Path(f'{prefix}:scene').write_bytes(document)

        result = self.install_fixture()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((prefix / 'vork.exe').is_file())
        saved = list(self.root.glob('prefix.vork-saved-*'))
        self.assertEqual(len(saved), 1, result.stdout + result.stderr)
        self.assertEqual(Path(f'{saved[0]}:scene').read_bytes(), document)

    def test_upgrade_keeps_files_added_to_the_installed_tree(self):
        result = self.install_fixture()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        prefix = self.root / 'prefix'
        scene = prefix / 'my scene.vork'
        scene.write_text('my scene')
        component_file = prefix / 'usd/test/my layer.usda'
        component_file.parent.mkdir(parents=True)
        component_file.write_text('my layer')
        for index, release in enumerate(('next', 'latest')):
            result = self.install_fixture(notice=release)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual((prefix / 'NOTICE').read_text(), release)
            if index == 0:
                self.assertIn('Previous vork installation kept at', result.stdout)
            else:
                self.assertNotIn('Previous vork installation kept at', result.stdout)
        saved_roots = list(self.root.glob('prefix.vork-saved-*'))
        self.assertEqual(len(saved_roots), 1, saved_roots)
        saved = saved_roots[0]
        self.assertEqual((saved / 'my scene.vork').read_text(), 'my scene')
        self.assertEqual((saved / 'usd/test/my layer.usda').read_text(), 'my layer')
        self.assertFalse((saved / 'NOTICE').exists())
        self.assertFalse((saved / 'vork.exe').exists())
        self.assertFalse((saved / '.vork-installed').exists())

    def test_upgrade_preserves_modified_shipped_file_and_stream(self):
        result = self.install_fixture()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        prefix = self.root / 'prefix'
        (prefix / 'examples/scene.json').write_text('{"edited": true}')  # export-example-generated: synthetic zip member
        document = b'my stream\x00\r\n'
        Path(f'{prefix / "NOTICE"}:scene').write_bytes(document)
        result = self.install_fixture(notice='next')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        saved_roots = list(self.root.glob('prefix.vork-saved-*'))
        self.assertEqual(len(saved_roots), 1, saved_roots)
        saved = saved_roots[0]
        self.assertEqual((saved / 'examples/scene.json').read_text(), '{"edited": true}')  # export-example-generated: synthetic zip member
        self.assertEqual(Path(f'{saved / "NOTICE"}:scene').read_bytes(), document)
        self.assertFalse((saved / 'vork.exe').exists())
        self.assertFalse((saved / 'sdk').exists())

    def test_resumes_interrupted_manifest_retirement_and_reclaims_components(self):
        result = self.install_fixture()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        prefix = self.root / 'prefix'
        vdb = prefix / 'vdb'
        (vdb / '0.9.0/key').mkdir(parents=True)
        (vdb / '0.9.0.setup-lock').write_bytes(b'')
        (vdb / '0.9.0/key/vork-vdb.exe').write_bytes(b'helper')
        manifest_lines = [
            'vork',
            'vork-manifest 1',
            f'F {hashlib.sha256(b"").hexdigest()} 0.9.0.setup-lock',
            f'F {hashlib.sha256(b"helper").hexdigest()} 0.9.0/key/vork-vdb.exe',
            'D - 0.9.0/key',
            'D - 0.9.0',
        ]
        (vdb / '.vork-installed').write_text('\n'.join(manifest_lines) + '\n', encoding='utf-8')
        result = self.install_fixture(notice='next')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(list(self.root.glob('prefix.vork-saved-*')), [])

        # Resume a partial retirement after publication where vork.exe was already deleted.
        retired = self.root / 'prefix.vork-previous'
        shutil.copytree(prefix, retired)
        (retired / 'vork.exe').unlink()
        self.archive.unlink()
        offline = self.run_installer()
        self.assertNotEqual(offline.returncode, 0)
        self.assertFalse(retired.exists())
        self.assertEqual(list(self.root.glob('prefix.vork-saved-*')), [])

    def test_staged_version_is_silent_and_failures_keep_output(self):
        result = self.install_fixture(notice='old release')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.count('fixture version'), 1)
        prefix = self.root / 'prefix'
        self.env['VORK_TEST_PROBE_EXIT'] = '7'
        result = self.install_fixture(notice='new release')
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('Staged vork --version failed (exit 7)', result.stderr)
        self.assertIn('fixture version', result.stderr)
        self.assertNotIn('fixture version', result.stdout)
        self.assertEqual((prefix / 'NOTICE').read_text(), 'old release')

    def test_interrupted_upgrade_restores_previous_tree_before_fetching(self):
        result = self.install_fixture(notice='old release')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        prefix = self.root / 'prefix'
        # A stop after retirement leaves the previous tree beside an absent prefix.
        retired = self.root / 'prefix.vork-previous'
        prefix.rename(retired)
        self.archive.unlink()
        offline = self.run_installer()
        self.assertNotEqual(offline.returncode, 0, offline.stdout + offline.stderr)
        self.assertEqual((prefix / 'NOTICE').read_text(), 'old release')
        self.assertFalse(retired.exists())
        result = self.install_fixture(notice='new release')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((prefix / 'NOTICE').read_text(), 'new release')

    def test_preserves_abandoned_stage_before_fetching(self):
        result = self.install_fixture(notice='old release')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        prefix = self.root / 'prefix'
        # A stop before publication leaves the owned stage and live tree together.
        staging = self.root / 'prefix.vork-stage'
        scene = staging / 'vork/examples/my scene.vork'
        scene.parent.mkdir(parents=True)
        scene.write_text('my scene')
        (staging / 'owner').write_text(self.env['PREFIX'], encoding='utf-8')
        (staging / 'vork/vork.exe').write_bytes(self.fixture_binary)
        self.archive.unlink()
        offline = self.run_installer()
        self.assertNotEqual(offline.returncode, 0, offline.stdout + offline.stderr)
        self.assertEqual((prefix / 'NOTICE').read_text(), 'old release')
        self.assertFalse(staging.exists())
        self.assertIn('Abandoned vork staging tree kept at', offline.stdout)
        saved = self.root.glob('prefix.vork-abandoned-*/vork/examples/my scene.vork')
        self.assertEqual([p.read_text() for p in saved], ['my scene'])

    def test_preserves_stream_on_abandoned_stage_receipt(self):
        self.env['VORK_DOWNLOAD_BASE'] = (self.root / 'absent').as_uri()
        staging = self.root / 'prefix.vork-stage'
        staging.mkdir()
        owner = staging / 'owner'
        owner.write_text(self.env['PREFIX'], encoding='utf-8')
        document = b'my scene\x00\r\n'
        Path(f'{owner}:scene').write_bytes(document)

        offline = self.run_installer()
        self.assertNotEqual(offline.returncode, 0, offline.stdout + offline.stderr)
        self.assertIn('Could not copy', offline.stderr)
        self.assertFalse(staging.exists())
        saved = list(self.root.glob('prefix.vork-abandoned-*/owner'))
        self.assertEqual(len(saved), 1, offline.stdout + offline.stderr)
        self.assertEqual(Path(f'{saved[0]}:scene').read_bytes(), document)

    def test_preserves_stream_on_stage_directory(self):
        self.env['VORK_DOWNLOAD_BASE'] = (self.root / 'absent').as_uri()
        staging = self.root / 'prefix.vork-stage'
        staging.mkdir()
        (staging / 'owner').write_text(self.env['PREFIX'], encoding='utf-8')
        document = b'dir stream\x00\r\n'
        Path(f'{staging}:scene').write_bytes(document)

        offline = self.run_installer()
        self.assertNotEqual(offline.returncode, 0, offline.stdout + offline.stderr)
        self.assertIn('Could not copy', offline.stderr)
        self.assertFalse(staging.exists())
        saved = list(self.root.glob('prefix.vork-abandoned-*'))
        self.assertEqual(len(saved), 1, offline.stdout + offline.stderr)
        self.assertEqual(Path(f'{saved[0]}:scene').read_bytes(), document)

    def test_recovers_interrupted_upgrade_across_parent_junction_aliases(self):
        parent = self.root / 'parent'
        alias = self.root / 'alias'
        other = self.root / 'other'
        other_alias = self.root / 'other-alias'
        parent.mkdir()
        other.mkdir()
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(alias), str(parent)],
                       capture_output=True, text=True, check=True)
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(other_alias), str(other)],
                       capture_output=True, text=True, check=True)
        self.addCleanup(lambda: alias.rmdir() if alias.exists() else None)
        self.addCleanup(lambda: other_alias.rmdir() if other_alias.exists() else None)

        physical_prefix = parent / 'prefix'
        alias_prefix = alias / 'prefix'
        self.env.update(PREFIX=str(physical_prefix), VORK_SKIP_SETUP='1', VORK_NO_MODIFY_PATH='1')
        result = self.install_fixture(notice='v1')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        # Interrupt a real upgrade started through the parent junction after the
        # stage directory and owner receipt are published, before swap/finally.
        self.fixture('vork.exe', self.fixture_binary, notice='v2')
        ready = self.root / 'stage-ready'
        shell = shutil.which('pwsh') or 'powershell'
        interrupted_env = dict(self.env, PREFIX=str(alias_prefix), VORK_TEST_STAGE_READY=str(ready))
        with subprocess.Popen([shell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(PS_INSTALLER)],
                              cwd=self.root, env=interrupted_env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
            try:
                deadline = time.monotonic() + 30
                while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(ready.exists(), 'interrupted upgrade never reached staged vork --version')
            finally:
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)],
                               capture_output=True, text=True)
                proc.communicate(timeout=15)

        staging = parent / 'prefix.vork-stage'
        self.assertTrue(staging.is_dir())
        # Stage receipt records the resolved physical parent + leaf, not the junction spelling.
        recorded_owner = (staging / 'owner').read_text(encoding='utf-8')
        self.assertEqual(recorded_owner.casefold(), str(physical_prefix.resolve()).casefold())
        # Remove the junction before recovery to verify the canonical receipt is self-sufficient.
        alias.rmdir()

        # Recover through the physical path and finish the upgrade.
        self.env['PREFIX'] = str(physical_prefix)
        recovered = self.install_fixture(notice='v2')
        self.assertEqual(recovered.returncode, 0, recovered.stdout + recovered.stderr)
        self.assertFalse(staging.exists())
        self.assertEqual((physical_prefix / 'NOTICE').read_text(), 'v2')
        self.assertEqual(len(list(parent.glob('prefix.vork-abandoned-*'))), 1)
        for abandoned in parent.glob('prefix.vork-abandoned-*'):
            shutil.rmtree(abandoned)

        # Recreate the junction and verify legacy lexical junction receipts in both
        # .vork-stage\owner and .vork-transaction\owner recover through the physical path.
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(alias), str(parent)],
                       capture_output=True, text=True, check=True)
        staging.mkdir()
        (staging / 'owner').write_text(str(alias_prefix), encoding='utf-8')
        legacy_stage = self.install_fixture(notice='v3')
        self.assertEqual(legacy_stage.returncode, 0, legacy_stage.stdout + legacy_stage.stderr)
        self.assertFalse(staging.exists())
        self.assertEqual(list(parent.glob('prefix.vork-abandoned-*')), [])
        self.assertEqual((physical_prefix / 'NOTICE').read_text(), 'v3')

        transaction = parent / 'prefix.vork-transaction'
        transaction.mkdir()
        (transaction / 'owner').write_text(str(alias_prefix), encoding='utf-8')
        physical_prefix.rename(transaction / 'previous')
        self.archive.unlink()
        offline = self.run_installer()
        self.assertNotEqual(offline.returncode, 0, offline.stdout + offline.stderr)
        self.assertEqual((physical_prefix / 'NOTICE').read_text(), 'v3')
        shutil.rmtree(transaction)

        # Refuse stages owned by a different installation (different parent, leaf, or junction target).
        for foreign_owner in (
            str(other / 'prefix'),
            str(parent / 'other-prefix'),
            str(other_alias / 'prefix'),
        ):
            with self.subTest(foreign_owner=foreign_owner):
                staging.mkdir()
                (staging / 'owner').write_text(foreign_owner, encoding='utf-8')
                refused = self.install_fixture(notice='v4')
                self.assertNotEqual(refused.returncode, 0, refused.stdout + refused.stderr)
                self.assertIn('Unrecognized installer staging directory', refused.stderr)
                self.assertTrue(staging.is_dir())
                self.assertEqual((staging / 'owner').read_text(encoding='utf-8'), foreign_owner)
                shutil.rmtree(staging)

        # Do not restore a legacy .vork-transaction owned by a different installation.
        transaction.mkdir()
        (transaction / 'owner').write_text(str(other / 'prefix'), encoding='utf-8')
        physical_prefix.rename(transaction / 'previous')
        self.archive.unlink()
        foreign_tx = self.run_installer()
        self.assertNotEqual(foreign_tx.returncode, 0, foreign_tx.stdout + foreign_tx.stderr)
        self.assertFalse(physical_prefix.exists())
        self.assertTrue((transaction / 'previous' / 'vork.exe').is_file())
        shutil.rmtree(transaction)

    def test_non_ntfs_volume_clears_stage_without_abandoned_leak(self):
        import ctypes
        if not ctypes.windll.shell32.IsUserAnAdmin():
            self.skipTest('needs Administrator rights to mount a temporary FAT32/exFAT VHD')
        for fs in ('fat32', 'exfat'):
            with self.subTest(fs=fs):
                vhd = self.root / f'{fs}.vhd'
                used = {f'{letter}:' for letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
                        if Path(f'{letter}:\\').exists()}
                letter = next((c for c in 'VWXYZTU' if f'{c}:' not in used), None)
                if letter is None:
                    self.skipTest('no free drive letter for temporary VHD')
                attach_script = self.root / f'attach-{fs}.txt'
                detach_script = self.root / f'detach-{fs}.txt'
                attach_script.write_text(
                    f'create vdisk file="{vhd}" maximum=64 type=expandable\n'
                    f'select vdisk file="{vhd}"\n'
                    f'attach vdisk\n'
                    f'create partition primary\n'
                    f'format fs={fs} quick\n'
                    f'assign letter={letter}\n',
                    encoding='ascii',
                )
                detach_script.write_text(
                    f'select vdisk file="{vhd}"\n'
                    f'detach vdisk\n',
                    encoding='ascii',
                )
                try:
                    dp = subprocess.run(['diskpart', '/s', str(attach_script)],
                                        capture_output=True, text=True, timeout=60)
                    self.assertEqual(dp.returncode, 0, dp.stdout + dp.stderr)
                    drive = Path(f'{letter}:\\')
                    prefix = drive / 'vork'
                    self.env['PREFIX'] = str(prefix)
                    for release in ('v1', 'v2'):
                        result = self.install_fixture(notice=release)
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        self.assertNotIn('WARNING:', result.stdout + result.stderr)
                        self.assertNotIn('Abandoned vork staging tree', result.stdout + result.stderr)
                        self.assertEqual((prefix / 'NOTICE').read_text(), release)
                        self.assertFalse((drive / 'vork.vork-stage').exists())
                        self.assertEqual(list(drive.glob('vork.vork-abandoned-*')), [])
                        self.assertEqual(list(drive.glob('vork.vork-saved-*')), [])
                finally:
                    subprocess.run(['diskpart', '/s', str(detach_script)],
                                   capture_output=True, text=True, timeout=60)
                    vhd.unlink(missing_ok=True)

    def test_recovers_previous_installers_retired_prefix(self):
        prefix = self.root / 'prefix'
        for name in ('prefix.vork-old', 'prefix.old-123'):
            with self.subTest(name=name):
                result = self.install_fixture(notice='old release')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                (prefix / '.vork-installed').unlink()
                retired = self.root / name
                prefix.rename(retired)
                self.archive.unlink()
                offline = self.run_installer()
                self.assertNotEqual(offline.returncode, 0, offline.stdout + offline.stderr)
                self.assertEqual((prefix / 'NOTICE').read_text(), 'old release')
                self.assertFalse(retired.exists())

    @unittest.skipUnless(os.environ.get('VORK_TEST_080_RELEASE'), 'needs published v0.8.0 assets')
    def test_upgrade_from_shipped_080(self):
        release = Path(os.environ['VORK_TEST_080_RELEASE']).resolve()
        env = dict(self.env, VERSION='0.8.0', VORK_DOWNLOAD_BASE=release.as_uri(),
                   VORK_SKIP_SETUP='1', VORK_NO_MODIFY_PATH='1')
        shell = shutil.which('pwsh') or 'powershell'
        result = subprocess.run([shell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                                 str(release / 'install.ps1')], cwd=self.root, env=env,
                                capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('0.8.0', result.stdout)
        result = self.install_fixture(notice='new release')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('fixture version', result.stdout)
        self.assertEqual((self.root / 'prefix/NOTICE').read_text(), 'new release')

    def test_concurrent_install_through_parent_junction_is_refused(self):
        parent = self.root / 'parent'
        alias = self.root / 'alias'
        parent.mkdir()
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(alias), str(parent)],
                       capture_output=True, text=True, check=True)
        self.addCleanup(lambda: alias.rmdir() if alias.exists() else None)
        self.fixture('vork.exe', self.fixture_binary)
        self.env.update(PREFIX=str(alias / 'prefix'), VORK_SKIP_SETUP='1', VORK_NO_MODIFY_PATH='1')
        started = Event()
        release = Event()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                started.set()
                if not release.wait(60):
                    self.send_error(504)
                    return
                body = (self.server.fixture / self.path.lstrip('/')).read_bytes()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with HTTPServer(('127.0.0.1', 0), Handler) as server:
            server.fixture = self.root
            worker = Thread(target=server.serve_forever)
            worker.start()
            shell = shutil.which('pwsh') or 'powershell'
            env = dict(self.env, PREFIX=str(parent / 'prefix'),
                       VORK_DOWNLOAD_BASE=f'http://127.0.0.1:{server.server_port}')
            try:
                with subprocess.Popen([shell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                                       str(PS_INSTALLER)], cwd=self.root, env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as first:
                    try:
                        self.assertTrue(started.wait(30), 'first installer never started downloading')
                        second = self.run_installer()
                        self.assertNotEqual(second.returncode, 0, second.stdout + second.stderr)
                        self.assertIn('Another vork installer', second.stderr)
                    finally:
                        release.set()
                        stdout, stderr = first.communicate(timeout=45)
                    self.assertEqual(first.returncode, 0, stdout + stderr)
                    self.assertTrue((parent / 'prefix/vork.exe').is_file())
            finally:
                server.shutdown()
                worker.join()

    def test_running_install_is_refused(self):
        result = self.install_fixture(notice='old release')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        prefix = self.root / 'prefix'
        with subprocess.Popen([str(prefix / 'vork.exe'), '--wait']) as running:
            try:
                result = self.install_fixture(notice='new release')
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('vork is still running', result.stderr)
                self.assertEqual((prefix / 'NOTICE').read_text(), 'old release')
            finally:
                running.terminate()

    @unittest.skipUnless(all(os.environ.get(k) for k in ('VORK_TEST_BINARY', 'VORK_TEST_SLANG', 'VORK_TEST_OIDN')), 'needs vork.exe, pinned toolchains and GPU')
    def test_global_install_and_setup(self):
        result = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.root / 'prefix/NOTICE').exists())
        self.assertTrue((self.root / 'prefix/vork.exe').exists())

    def test_corruption_fails_before_install(self):
        self.archive.write_bytes(self.archive.read_bytes() + b'corruption')
        self.assertNotEqual(self.run_installer().returncode, 0)
        self.assertFalse((self.root / 'prefix/vork.exe').exists())

    def test_missing_checksum_fails(self):
        (self.root / 'SHA256SUMS').write_text('')
        self.assertNotEqual(self.run_installer().returncode, 0)

    def test_duplicate_checksum_fails(self):
        sums = self.root / 'SHA256SUMS'; sums.write_text(sums.read_text() * 2)
        self.assertNotEqual(self.run_installer().returncode, 0)

    def test_traversal_fails(self):
        self.fixture('../vork.exe')
        self.assertNotEqual(self.run_installer().returncode, 0)
        self.assertFalse((self.root / 'prefix/vork.exe').exists())

    def test_dry_run_downloads_and_writes_nothing(self):
        self.env['VORK_DOWNLOAD_BASE'] = 'https://github.com/voyager-so/vork/releases/download/vtest'
        result = self.run_installer('-DryRun')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('SHA256SUMS', result.stdout)
        self.assertFalse((self.root / 'prefix').exists())

if __name__ == '__main__':
    unittest.main()
