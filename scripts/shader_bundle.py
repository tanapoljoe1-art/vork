"""Release assets from the renderer's portable, content-addressed shader entries.

A bundle holds each entry as one XZ stream, `<entry name>.xz` (disk_cache.rs
reads it): a render expands only the few entries it needs.
"""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
import lzma
import mmap
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

PORTABLE_KINDS = r'path-engine-v1|path-stage-v[12]|slang-variant-v1|slang-program-v2|slang-resolve-v2|aov-resolve-v1|slang-closed-input-v1'
PORTABLE_ENTRY = re.compile(rf'[0-9a-f]{{64}}\.(?:{PORTABLE_KINDS})\.entry')
ENTRY = re.compile(rf'[0-9a-f]{{64}}\.(?:{PORTABLE_KINDS}|metal-library-v1)\.entry')
PACKED = re.compile(ENTRY.pattern + r'\.xz')


PORTABLE_CATALOGUE = re.compile(rb'vork-portable-catalogue-v1/[0-9a-f]{64}/')


def portable_catalogue(binary):
    tags = set()
    with Path(binary).open('rb') as source:
        if os.fstat(source.fileno()).st_size:
            with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
                tags.update(PORTABLE_CATALOGUE.findall(mapped))
    if len(tags) != 1:
        raise ValueError(f'expected one portable catalogue identity in {binary}')
    return tags.pop().decode('ascii')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def cache_entry_prefix(name):
    """The filename binding that precedes the payload in the cache digest."""
    return b'vork-cache-entry-v2\0' + name.encode() + b'\0'


def compile_metal_libraries(sources, cache, minimum):
    """Compile package-only MSL while leaving GPU-specific PSOs to setup."""
    from blake3 import blake3

    commands = (['xcrun', '--sdk', 'macosx', 'metal'], ['xcrun', '--sdk', 'macosx', 'metallib'])
    inputs = sorted(sources.glob('*/*.metal-library-v1.entry.metal'))
    if not inputs:
        raise ValueError('shader preparation produced no fixed Metal sources')

    def compile_entry(source):
        name = source.stem
        mode = source.parent.name
        fp32 = 'precise' if mode == 'safe' else 'fast'
        with tempfile.TemporaryDirectory(dir=sources) as temp:
            air = Path(temp) / 'module.air'
            library = Path(temp) / 'module.metallib'
            for command in (
                [*commands[0], '-c', '-std=metal3.2',
                 '-fpreserve-invariance', f'-mmacosx-version-min={minimum}',
                 f'-fmetal-math-mode={mode}', f'-fmetal-math-fp32-functions={fp32}',
                 str(source), '-o', str(air)],
                [*commands[1], str(air), '-o', str(library)],
            ):
                result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise ValueError(f'{source.name}: {result.stdout.decode(errors="replace").strip()}')
            data = library.read_bytes()
        (cache / name).write_bytes(blake3(cache_entry_prefix(name) + data).digest() + data)

    with ThreadPoolExecutor(max_workers=min(4, len(inputs))) as workers:
        for _ in workers.map(compile_entry, inputs):
            pass


def _encoder_count(entry_count, resident_bytes, *, proc_self=Path('/proc/self')):
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    try:
        pages = os.sysconf('SC_AVPHYS_PAGES')
        page_size = os.sysconf('SC_PAGE_SIZE')
        if pages <= 0 or page_size <= 0:
            return 1
        available = pages * page_size
        if sys.platform == 'linux':
            memberships = (proc_self / 'cgroup').read_text().splitlines()
            mounts = [line.split(' - ', 1) for line in (proc_self / 'mountinfo').read_text().splitlines()]
            for membership in memberships:
                _, controllers, member = membership.split(':', 2)
                if not controllers:
                    kind, limit_file, usage_file = 'cgroup2', 'memory.max', 'memory.current'
                elif 'memory' in controllers.split(','):
                    kind, limit_file, usage_file = 'cgroup', 'memory.limit_in_bytes', 'memory.usage_in_bytes'
                else:
                    continue
                found_mount = False
                for fields, filesystem in mounts:
                    fs_type, _, options = filesystem.split()
                    if fs_type != kind or (kind == 'cgroup' and 'memory' not in options.split(',')):
                        continue
                    found_mount = True
                    root, mount = (
                        re.sub(r'\\(040|011|012|134)', lambda match: chr(int(match[1], 8)), field)
                        for field in fields.split()[3:5]
                    )
                    root, mount = PurePosixPath(root), Path(mount)
                    # Match host_memory.rs: membership can be relative to the
                    # namespace root. Keep parent traversals inside the mount.
                    relative = PurePosixPath(member)
                    if relative.is_relative_to(root):
                        relative = relative.relative_to(root)
                    elif relative.is_absolute():
                        relative = relative.relative_to('/')
                    group = mount if '..' in relative.parts else mount.joinpath(*relative.parts)
                    for directory in (group, *group.parents):
                        if not directory.is_relative_to(mount):
                            break
                        try:
                            limit = (directory / limit_file).read_text().strip()
                        except FileNotFoundError:
                            # The controller files can be absent at the root.
                            continue
                        if limit == 'max':
                            continue
                        limit = int(limit)
                        if not 0 <= limit < 2**64:
                            return 1
                        if limit >= 2**62:
                            # v1 represents unlimited as LONG_MAX rounded to a page.
                            continue
                        used = int((directory / usage_file).read_text())
                        if not 0 <= used < 2**64:
                            return 1
                        available = min(available, max(0, limit - used))
                if not found_mount:
                    return 1
    except (AttributeError, OSError, ValueError):
        # Always allow one encoder to make progress if headroom is unknown.
        return 1

    # Reserve the uncompressed entries and spend at most half the rest on
    # preset-6 encoders, which each use roughly 94 MiB.
    encoders = max(1, (available - resident_bytes) // (2 * 94 * 1024**2))
    return min(cpus, encoders, entry_count)


def export(binary, caches, output, *, metal_compiler=None):
    # Preparation needs BLAKE3 to verify the renderer's existing cache envelope.
    # Packaging remains stdlib-only: its SHA-256 manifest binds these verified bytes.
    try:
        from blake3 import blake3
    except ImportError as error:
        raise RuntimeError('shader preparation requires blake3; run with uv run --with blake3==1.0.8 python scripts/prepare-shaders') from error
    entries = {}
    corrupt = {}
    for cache in caches:
        # A store holds entries as they are; a bundle beside a packaged binary holds them packed.
        for entry in sorted([*Path(cache).glob('*.entry'), *Path(cache).glob('*.entry.xz')]):
            packed = entry.suffix == '.xz'
            name = entry.name.removesuffix('.xz')
            if not ENTRY.fullmatch(name):
                continue
            data = entry.read_bytes()
            if packed:
                try:
                    data = lzma.decompress(data, format=lzma.FORMAT_XZ)
                except lzma.LZMAError:
                    data = b''
            checked = blake3(cache_entry_prefix(name))
            checked.update(memoryview(data)[32:])
            if len(data) <= 32 or data[:32] != checked.digest():
                corrupt.setdefault(name, entry)
                continue
            entries[name] = data
    # A valid duplicate wins in either store order; a corrupt unique entry fails
    # preparation before any output is published, rather than silently losing it.
    for name, entry in corrupt.items():
        if name not in entries:
            raise ValueError(f'corrupt shader artifact: {entry}')
    if not entries:
        raise ValueError('setup produced no portable shader artifacts')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    def pack_entry(item):
        name, data = item
        # CRC64 and LZMA2 alone: what the renderer's decoder reads.
        packed = lzma.compress(data, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=6)
        (output / (name + '.xz')).write_bytes(packed)
        return name + '.xz', hashlib.sha256(packed).hexdigest()

    encoders = _encoder_count(len(entries), sum(map(len, entries.values())))
    # Consume results in input order to preserve the serial manifest bytes.
    with ThreadPoolExecutor(max_workers=encoders) as workers:
        files = dict(workers.map(pack_entry, entries.items()))
    manifest = {
        'version': 3, 'portable_catalogue': portable_catalogue(binary), 'files': files,
    }
    if metal_compiler is not None:
        manifest['metal_compiler'] = metal_compiler
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def package(binary, source, output, *, require_seeds=True):
    source = Path(source)
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest.get('version') != 3 or manifest.get('portable_catalogue') != portable_catalogue(binary):
        raise ValueError('shader bundle has a different portable catalogue')
    files = manifest['files']
    if not files:
        raise ValueError('empty shader bundle')
    for name, expected in files.items():
        if not PACKED.fullmatch(name) or digest(source / name) != expected:
            raise ValueError(f'invalid shader bundle entry: {name}')
    output = Path(output)
    output.mkdir()
    for name in [*files, 'manifest.json']:
        shutil.copy2(source / name, output / name)
    package_pipeline_seeds(source, output, required=require_seeds)


def package_release_shaders(binary, source, output):
    package(binary, source, output, require_seeds=False)


# Native entries never enter the portable catalogue. The renderer selects one
# snapshot by its own exact native cache key before opening its contents.
NATIVE = re.compile(r'([0-9a-f]{64}(?:\.queued-path)?)\.pipeline-v3\.vorkseed')
RENDER_SEGMENT = re.compile(r'([0-9a-f]{64}(?:\.queued-path)?)\.pipeline-v3\.segment-([0-9a-f]{64})\.entry')
_ARCHIVE_SEGMENT = re.compile(r'([0-9a-f]{64}(?:\.queued-path)?)/segment-([0-9a-f]{64})\.entry')
# The Rust importer accepts either case in the hex portion of portable names.
SEED_PORTABLE = re.compile(PORTABLE_ENTRY.pattern.replace('[0-9a-f]', '[0-9a-fA-F]', 1))
_JSON_SEED_TOKENS = re.compile(r'\\.|["\[\]{}]')


def _seed_manifest(header_bytes, name, ledger, blob):
    """Validate the seed_members inventory and its filename binding."""
    def unique_fields(pairs):
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f'duplicate manifest field {key!r}')
            fields[key] = value
        return fields

    try:
        source = header_bytes.decode('utf-8')
    except UnicodeError as error:
        raise ValueError(f'invalid UTF-8 in pipeline seed manifest: {name}') from error
    # The only containers in the format are the object, entries, and each row.
    # Check before decoding so nesting never depends on Python's recursion limit.
    depth = 0
    in_string = False
    escaped_entry = False
    for match in _JSON_SEED_TOKENS.finditer(source):
        token = match[0]
        if token == '"':
            in_string = not in_string
        elif in_string:
            if depth == 3 and token.startswith('\\'):
                escaped_entry = True
        elif token in ('{', '['):
            depth += 1
            if depth > 3:
                raise ValueError(f'pipeline seed manifest nesting is too deep: {name}')
        elif token in ('}', ']'):
            depth -= 1
            if depth < 0:
                raise ValueError(f'unbalanced pipeline seed manifest: {name}')
    try:
        header = json.loads(source, object_pairs_hook=unique_fields)
    except (ValueError, RecursionError) as error:
        raise ValueError(f'invalid pipeline seed manifest in {name}: {error}') from error
    if not isinstance(header, dict):
        raise ValueError(f'pipeline seed manifest must be a JSON object: {name}')
    fields = {'version', 'entries', 'portable_catalogue'}
    missing = fields - header.keys()
    if missing:
        raise ValueError(f'pipeline seed manifest missing {", ".join(sorted(missing))}: {name}')
    unknown = header.keys() - fields
    if unknown:
        raise ValueError(f'unknown pipeline seed manifest fields in {name}: {sorted(unknown)!r}')
    if type(header['version']) is not int or header['version'] != 3:
        raise ValueError(f'pipeline seed manifest version must be the integer 3: {name}')
    catalogue = header['portable_catalogue']
    if catalogue is not None and (not isinstance(catalogue, str)
            or not PORTABLE_CATALOGUE.fullmatch(catalogue.encode())):
        raise ValueError(f'invalid portable catalogue identity: {name}')
    inventory = header['entries']
    if not isinstance(inventory, list):
        raise ValueError(f'invalid pipeline seed inventory: {name}')
    # Serde deserializes entry names as borrowed strings and rejects escapes.
    if escaped_entry:
        raise ValueError(f'invalid escape in pipeline seed inventory: {name}')
    names = []
    for index, row in enumerate(inventory, start=1):
        if not isinstance(row, list) or len(row) != 2 or not isinstance(row[0], str):
            raise ValueError(f'invalid pipeline seed inventory row {index} in {name}')
        entry, count = row
        # usize is 64-bit on the supported targets, and the envelope is 32 bytes.
        if type(count) is not int or not 32 < count < 2**64:
            raise ValueError(f'invalid pipeline seed entry size: {entry!r} in {name}')
        names.append(entry)
    if (len(names) < 2 or len(set(names)) != len(names) or names[-2:] != [ledger, blob]
            or any(not SEED_PORTABLE.fullmatch(n) for n in names[:-2])):
        raise ValueError(f'pipeline seed name and inventory disagree: {name}')
    return inventory


def validate_seed(stream, name, *, require_keys=False):
    """Validate the seed in one pass and return its whole-file SHA-256."""
    from blake3 import blake3

    match = NATIVE.fullmatch(name)
    if not match:
        raise ValueError(f'invalid pipeline seed name: {name}')
    blob = name.removesuffix('.vorkseed') + '.entry'
    ledger = match[1] + '.pipeline-keys-v3.entry'
    expected_body_digest = stream.read(32)
    length = stream.read(4)
    size = int.from_bytes(length, 'little')
    if len(length) != 4 or not 0 < size <= 1024 * 1024:
        raise ValueError(f'invalid pipeline seed manifest size: {name}')
    header_bytes = stream.read(size)
    if len(header_bytes) != size:
        raise ValueError(f'truncated pipeline seed manifest: {name}')
    inventory = _seed_manifest(header_bytes, name, ledger, blob)
    body_prefix = length + header_bytes
    body_hash = hashlib.sha256(body_prefix)
    seed_hash = hashlib.sha256(expected_body_digest + body_prefix)
    for entry, count in inventory:
        # Bound reads by the actual file, including for a damaged size field.
        checked = blake3(cache_entry_prefix(entry))
        envelope = stream.read(32)
        body_hash.update(envelope)
        seed_hash.update(envelope)
        remaining = count - 32
        if entry == ledger:
            if remaining < 32 or remaining % 32:
                raise ValueError(f'invalid pipeline key ledger: {entry}')
            if require_keys and remaining == 32:
                raise ValueError(f'empty pipeline key ledger: {entry}')
            binding = stream.read(32)
            body_hash.update(binding)
            seed_hash.update(binding)
            checked.update(binding)
            remaining -= 32
        if entry == blob and binding != envelope:
            raise ValueError('ledger belongs to a different driver blob')
        while remaining:
            chunk = stream.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError(f'truncated pipeline seed entry: {entry}')
            checked.update(chunk)
            body_hash.update(chunk)
            seed_hash.update(chunk)
            remaining -= len(chunk)
        if checked.digest() != envelope:
            raise ValueError(f'damaged pipeline seed entry: {entry}')
    if stream.read(1) or body_hash.digest() != expected_body_digest:
        raise ValueError(f'damaged pipeline seed: {name}')
    return seed_hash.hexdigest()


def _seed_identity_and_family(name):
    match = NATIVE.fullmatch(name)
    if not match:
        raise ValueError(f'invalid pipeline seed name: {name}')
    identity, _, family = match[1].partition('.')
    return identity, family or 'general'


def require_seed_pairs(names, *, single=False):
    """Require both Vulkan families for each identity in a seed inventory."""
    general = set()
    queued = set()
    for name in names:
        identity, family = _seed_identity_and_family(name)
        identities = queued if family == 'queued-path' else general
        if single and identity in identities:
            raise ValueError(f'duplicate render seed pair member: {name}')
        identities.add(identity)
    for missing, family in ((general - queued, 'queued-path'), (queued - general, 'general')):
        if missing:
            raise ValueError(f'Linux pipeline seed missing {family} for identity {", ".join(sorted(missing))}')
    if single and len(general) != 1:
        raise ValueError('expected one render seed pair')


MAX_RENDER_SEED_BYTES = 2 * 1024**3


class _RenderSeedMember(tarfile.TarInfo):
    @classmethod
    def frombuf(cls, buf, encoding, errors):
        member = super().frombuf(buf, encoding, errors)
        # Reject extension headers before tarfile reads an advertised payload.
        if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
            raise ValueError(f'unexpected render archive member {member.name!r}')
        return member


def validate_render_segment(stream, name, size):
    from blake3 import blake3

    digest = stream.read(32)
    count = stream.read(8)
    if len(count) != 8 or 40 + 32 * int.from_bytes(count, 'little') >= size:
        raise ValueError(f'invalid render cache segment: {name}')
    checked = blake3(cache_entry_prefix(name))
    checked.update(count)
    actual_size = len(digest) + len(count)
    while chunk := stream.read(1024 * 1024):
        checked.update(chunk)
        actual_size += len(chunk)
    if actual_size != size or checked.digest() != digest:
        raise ValueError(f'damaged render cache segment: {name}')


def read_render_seed_archive(archive, *, staging=None):
    """Verify a prepared pair and its optional render cache segments."""
    seeds = []
    members = set()
    segments = set()
    expanded = 0
    with tarfile.open(archive, 'r|gz', tarinfo=_RenderSeedMember) as bundle:
        for member in bundle:
            segment = _ARCHIVE_SEGMENT.fullmatch(member.name)
            name = f'{segment[1]}.pipeline-v3.segment-{segment[2]}.entry' if segment else member.name
            if name in members or (not segment and (len(seeds) == 2 or not NATIVE.fullmatch(name))):
                raise ValueError(f'unexpected render seed pair member {name!r}')
            expanded += member.size
            if member.size <= 0 or expanded > MAX_RENDER_SEED_BYTES:
                raise ValueError('render archive exceeds its size bound')
            members.add(name)
            if segment:
                segments.add(segment[1])
                def validate(source):
                    validate_render_segment(source, name, member.size)
            else:
                seeds.append(name)
                def validate(source):
                    validate_seed(source, name)
            with bundle.extractfile(member) as source:
                if staging is None:
                    validate(source)
                else:
                    with (staging/name).open('w+b') as entry:
                        shutil.copyfileobj(source, entry, 1024**2)
                        entry.seek(0)
                        validate(entry)
    require_seed_pairs(seeds, single=True)
    if segments - {NATIVE.fullmatch(name)[1] for name in seeds}:
        raise ValueError('render cache segment belongs to a different driver')
    return sorted(members)


def write_pipeline_seeds(binary, cache, directory, *, include_portable=True, require_pair=False, allow_partial=False):
    path_blobs = sorted(cache.glob('*.queued-path.pipeline-v3.entry'))
    if len(path_blobs) > 1:
        raise ValueError('expected at most one queued-path native cache from the GPU workload')
    general_blobs = sorted(set(cache.glob('*.pipeline-v3.entry')) - set(path_blobs))
    if len(general_blobs) != 1 and not (allow_partial and not general_blobs and path_blobs):
        raise ValueError(f'expected one general native cache from the GPU workload, found {len(general_blobs)}')
    blobs = [*general_blobs, *path_blobs]
    if require_pair:
        require_seed_pairs([blob.with_suffix('.vorkseed').name for blob in blobs])
    # The packaged library catalogue is already beside this executable. The
    # seed holds its PSOs and any additional portable entries from the warmup.
    portable = sorted(p for p in cache.glob('*.entry')
                      if PORTABLE_ENTRY.fullmatch(p.name)) if include_portable else []
    # A partial render can update a single family. Carry portable entries once.
    catalogue = portable_catalogue(binary) if portable else None
    return [_write_pipeline_seed(catalogue if i == 0 else None, blob, directory, portable if i == 0 else [], require_pair)
            for i, blob in enumerate(blobs)]


def _write_pipeline_seed(catalogue, blob, directory, portable, require_keys):
    ledger = blob.with_name(blob.name.replace('.pipeline-v3.', '.pipeline-keys-v3.'))
    entries = [*portable, ledger, blob]
    manifest = json.dumps({
        'version': 3, 'portable_catalogue': catalogue,
        'entries': [(p.name, p.stat().st_size) for p in entries],
    }, separators=(',', ':')).encode()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / blob.with_suffix('.vorkseed').name
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open('w+b') as stream:
            stream.write(bytes(32))
            stream.write(len(manifest).to_bytes(4, 'little'))
            stream.write(manifest)
            for entry in entries:
                with entry.open('rb') as source:
                    shutil.copyfileobj(source, stream)
            stream.seek(32)
            checksum = hashlib.file_digest(stream, 'sha256').digest()
            stream.seek(0)
            stream.write(checksum)
            stream.seek(0)
            validate_seed(stream, target.name, require_keys=require_keys)
        temporary.chmod(0o644)
        temporary.replace(target)
        return target
    finally:
        temporary.unlink(missing_ok=True)


def package_pipeline_seeds(source, output, *, required=True):
    directory = source / 'pipeline-seeds'
    seeds = sorted(directory.glob('*.vorkseed'))
    if seeds:
        target = output / 'pipeline-seeds'
        target.mkdir()
        rejected = set()
        for artifact in seeds:
            path = target / artifact.name
            shutil.copyfile(artifact, path)
            try:
                with path.open('rb') as staged:
                    validate_seed(staged, artifact.name)
            except ValueError as error:
                path.unlink()
                if required:
                    raise
                print(f'warning: skipping optional pipeline seed {artifact.name}: {error}', file=sys.stderr)
                if NATIVE.fullmatch(artifact.name):
                    rejected.add(_seed_identity_and_family(artifact.name)[0])
                continue
            path.chmod(0o644)
        # A rejected optional member must not leave a partial Linux pair or
        # a queued-only Metal seed. Omit that identity from the package.
        if rejected:
            for path in target.iterdir():
                if _seed_identity_and_family(path.name)[0] in rejected:
                    path.unlink()
        if not any(target.iterdir()):
            target.rmdir()


def verify_archive_seeds(archive, expected):
    """Check final tar members, regular-file type, inventory and content."""
    prefix = 'shaders/pipeline-seeds/'
    seen = set()
    with tarfile.open(archive, 'r|*') as package:
        for member in package:
            if not member.name.startswith(prefix):
                continue
            name = member.name[len(prefix):]
            if (not member.isfile() or name not in expected or name in seen
                    or hashlib.file_digest(package.extractfile(member), 'sha256').hexdigest() != expected[name]):
                raise ValueError(f'invalid pipeline seed member in {archive.name}: {member.name}')
            seen.add(name)
    if seen != expected.keys() or not seen:
        raise ValueError(f'missing expected pipeline seed in {archive.name}')


def dist_native_inventory(package, *, require_pairs=False):
    """Return digests of verified seeds bound to the one packaged executable."""
    prefix = 'shaders/pipeline-seeds/'
    members = package.getmembers()
    seeds = [m for m in members if m.name.startswith(prefix)]
    binaries = [m for m in members if posixpath.normpath(m.name).lstrip('/') == 'vork']
    if len(binaries) != 1 or binaries[0].name != 'vork' or not binaries[0].isfile():
        raise ValueError('expected one regular vork executable in dist archive')
    with package.extractfile(binaries[0]) as binary:
        binary_hash = hashlib.file_digest(binary, 'sha256').hexdigest()
    if require_pairs:
        require_seed_pairs([m.name[len(prefix):] for m in seeds])
    inventory = {}
    for member in seeds:
        name = member.name[len(prefix):]
        if not member.isfile() or name in inventory:
            raise ValueError(f'invalid or duplicate seed member {member.name}')
        with package.extractfile(member) as src:
            inventory[name] = validate_seed(src, name, require_keys=require_pairs)
    return binary_hash, inventory


# Kept with the operator bundle as evidence, outside the published assets.
NOTARISED_DIST = 'notarised-dist.tar.gz'


def check_notary_receipt(receipt, archive):
    result = json.loads(receipt.read_text())
    with archive.open('rb') as stream:
        expected = hashlib.file_digest(stream, 'sha256').hexdigest()
    if (not isinstance(result, dict) or result.get('status') != 'Accepted'
            or not result.get('submission_id') or result.get('archive_sha256') != expected):
        raise ValueError('expected an Accepted receipt for the original dist gzip')
    return expected


def seed_member(name, size):
    member = tarfile.TarInfo('shaders/pipeline-seeds/' + name)
    member.size = size
    return member


def check_tar_padding(stream, minimum):
    """The append may replace only the original tar end marker and zero padding."""
    size = 0
    while chunk := stream.read(1024 * 1024):
        if chunk.strip(b'\0'):
            raise ValueError('unexpected data after the last tar member')
        size += len(chunk)
    if size < minimum or stream.tell() % tarfile.BLOCKSIZE:
        raise ValueError('incomplete tar end marker')


def require_mac_seeds(names, *, single=False):
    general = set()
    queued = set()
    for name in names:
        identity, family = _seed_identity_and_family(name)
        identities = general if family == 'general' else queued
        if identity in identities:
            raise ValueError(f'duplicate Mac {family} seed for {identity}')
        identities.add(identity)
    if not general or (single and len(general) != 1):
        raise ValueError('expected a Mac general seed for each donor')
    if queued - general:
        raise ValueError('Mac queued-path seed is missing a general seed for the same identity')


def notarised_inventory(receipt, original, final, assets=None):
    """Verify the Accepted original and the exact bytes of its appended seeds."""
    original_hash = check_notary_receipt(receipt, original)
    with tarfile.open(final, 'r:gz') as package:
        binary_hash, inventory = dist_native_inventory(package)
        if SEED_INDEX in package.getnames():
            version = final.name.removeprefix('vork-').removesuffix('-darwin-arm64.tar.gz')
            _, inventory, _ = native_release_inventory(package, assets or final.parent, version, 'darwin-arm64')
            require_mac_seeds(inventory)
            members = package.getmembers()[-1:]
            if members[0].name != SEED_INDEX:
                raise ValueError('expected the Mac seed index to be the final member')
        else:
            if inventory or digest(final) != original_hash:
                raise ValueError('seedless Mac archive differs from the notarised original')
            return binary_hash, inventory
        # Compare even the raw tar headers, including modes, link targets and PAX
        # metadata. Only the validated seed members can follow the original bytes.
        candidate = package.fileobj
        candidate.seek(0)
        with gzip.open(original, 'rb') as signed:
            remaining = members[0].offset
            while remaining:
                length = min(remaining, 1024 * 1024)
                block = signed.read(length)
                if len(block) != length or candidate.read(length) != block:
                    raise ValueError('original notarised tar members changed')
                remaining -= length
            check_tar_padding(signed, 2 * tarfile.BLOCKSIZE)
        for member in members:
            canonical = tarfile.TarInfo(SEED_INDEX)
            canonical.size = member.size
            header = canonical.tobuf()
            if candidate.read(len(header)) != header or candidate.tell() != member.offset_data:
                raise ValueError('unexpected metadata on an appended seed')
            candidate.seek(member.size, os.SEEK_CUR)
            padding = -member.size % tarfile.BLOCKSIZE
            if candidate.read(padding) != bytes(padding):
                raise ValueError('unexpected data in appended seed padding')
        check_tar_padding(candidate, 2 * tarfile.BLOCKSIZE)
    return binary_hash, inventory


def append_dist_seeds(raw, donors, *, require_pairs=False):
    """Append the regular seed members to the dist workflow's original tar stream."""
    with tarfile.open(raw, 'a:') as tar:
        if any(m.name == 'shaders/pipeline-seeds' or m.name.startswith('shaders/pipeline-seeds/')
               for m in tar.getmembers()):
            raise ValueError('dist input already contains a native seed directory')
        for donor in donors:
            with donor.open('rb') as src:
                tar.addfile(seed_member(donor.name, os.fstat(src.fileno()).st_size), src)
    # Validate the bytes sealed into this private tar even if the supplied
    # sidecar was replaced or edited while the operator was staging it.
    with tarfile.open(raw, 'r:') as tar:
        _, inventory = dist_native_inventory(tar, require_pairs=require_pairs)
        return inventory


def seal_dist_gzip(archive, donors, raw, gz):
    """Reconstruct the final gzip from the hosted archive and verified donor seeds."""
    with gzip.open(archive, 'rb') as src, raw.open('wb') as dst:
        shutil.copyfileobj(src, dst, 1024 * 1024)
    if archive.name.endswith(('-linux-x64.tar.gz', '-darwin-arm64.tar.gz')):
        platform = 'darwin-arm64' if archive.name.endswith('-darwin-arm64.tar.gz') else 'linux-x64'
        version = archive.name.removeprefix('vork-').removesuffix(f'-{platform}.tar.gz')
        with tarfile.open(raw, 'r:') as tar:
            _, embedded = dist_native_inventory(tar)
            if embedded or any(m.name == SEED_INDEX for m in tar):
                raise ValueError('dist input already contains pipeline seeds or index')
        with tarfile.open(raw, 'a:') as tar:
            index = native_seed_assets(donors, version, gz.parent, platform)
            member = tarfile.TarInfo(SEED_INDEX)
            member.size = len(index)
            tar.addfile(member, io.BytesIO(index))
        expected = {}
    else:
        expected = append_dist_seeds(raw, donors)
    with raw.open('rb') as src, gz.open('wb') as dst:
        with gzip.GzipFile(filename='', fileobj=dst, mode='wb', compresslevel=9, mtime=0) as compressed:
            shutil.copyfileobj(src, compressed, 1024 * 1024)
    return expected


def seal_dist_archive(archive, seeds, output):
    """Append a validated operator donor to the hosted tar, preserving its members.
    Fixed seed metadata and gzip header allow prepare to reproduce the tested bytes.
    """
    donors = sorted(seeds.iterdir())
    if any(p.is_symlink() or not p.is_file() or not NATIVE.fullmatch(p.name) for p in donors):
        raise ValueError(f'invalid release seed under {seeds}')
    general = [p for p in donors if '.queued-path.' not in p.name]
    if not general:
        raise ValueError(f'expected at least one general seed under {seeds}')
    if archive.name.endswith('-linux-x64.tar.gz'):
        require_seed_pairs([donor.name for donor in donors])
    if archive.name.endswith('-darwin-arm64.tar.gz'):
        require_mac_seeds([donor.name for donor in donors])
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        raw = stage / 'dist.tar'
        gz = stage / archive.name
        xz = gz.with_suffix('.xz')
        expected = seal_dist_gzip(archive, donors, raw, gz)
        with raw.open('rb') as src, lzma.open(xz, 'wb', preset=9) as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        for path in (gz, xz):
            if expected:
                verify_archive_seeds(path, expected)
        for path in stage.glob('vork-seed-*.tar.gz'):
            path.replace(output / path.name)
        for path in (gz, xz):
            path.replace(output / path.name)


SEED_INDEX = 'shaders/pipeline-seed-index.json'


def seed_download_limit():
    return int((Path(__file__).resolve().parents[1] / 'crates/vork-cli/seed-download-limit').read_text())


def check_seed_download_size(asset):
    size = asset.stat().st_size
    limit = seed_download_limit()
    if size > limit:
        raise ValueError(f'{asset.name}: {size} bytes exceeds the download size limit of {limit} bytes')


def native_seed_assets(donors, version, output, platform="linux-x64"):
    """One reproducible download per native driver and device identity."""
    validate = require_mac_seeds if platform == "darwin-arm64" else require_seed_pairs
    validate([p.name for p in donors])
    index = {}
    for key in sorted({p.name.split('.')[0] for p in donors}):
        asset = output / f'vork-seed-{version}-{platform}-{key}.tar.gz'
        with asset.open('wb') as file, gzip.GzipFile(filename='', fileobj=file, mode='wb', mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w|') as tar:
                for donor in sorted(p for p in donors if p.name.split('.')[0] == key):
                    with donor.open('rb') as src:
                        member = tarfile.TarInfo(donor.name)
                        member.size = os.fstat(src.fileno()).st_size
                        tar.addfile(member, src)
        verify_native_seed_asset(asset, key, platform)
        index[key] = {'name': asset.name, 'sha256': digest(asset)}
    return (json.dumps({'version': 1, 'seeds': index}, sort_keys=True) + '\n').encode()


def verify_native_seed_asset(asset, key, platform="linux-x64"):
    check_seed_download_size(asset)
    expected = {key + suffix for suffix in ('.pipeline-v3.vorkseed', '.queued-path.pipeline-v3.vorkseed')}
    inventory = {}
    with tarfile.open(asset, 'r:gz') as tar:
        for member in tar:
            if not member.isfile() or member.name not in expected or member.name in inventory:
                raise ValueError(f'{asset.name}: invalid seed archive member')
            with tar.extractfile(member) as src:
                # Metal can populate a native archive without reporting individual
                # pipeline keys. The release ledger requirement is Vulkan-specific.
                inventory[member.name] = validate_seed(src, member.name, require_keys=platform == "linux-x64")
    if platform == "darwin-arm64":
        require_mac_seeds(inventory, single=True)
    elif inventory.keys() != expected:
        raise ValueError(f'{asset.name}: incomplete seed pair')
    return inventory


def native_seed_index(package, version, platform="linux-x64"):
    members = [m for m in package.getmembers() if posixpath.normpath(m.name).lstrip('/') == SEED_INDEX]
    if not members:
        return None, {}
    member = members[0]
    if len(members) != 1 or member.name != SEED_INDEX or not member.isfile() or member.size > 1024 * 1024:
        raise ValueError('invalid seed index member')
    raw = package.extractfile(member).read()
    return hashlib.sha256(raw).hexdigest(), parse_native_seed_index(raw, version, platform)


def parse_native_seed_index(raw, version, platform):
    index = json.loads(raw)
    if not isinstance(index, dict) or index.get('version') != 1 or not isinstance(index.get('seeds'), dict):
        raise ValueError('invalid seed index')
    for key, row in index['seeds'].items():
        name = f'vork-seed-{version}-{platform}-{key}.tar.gz'
        if (not re.fullmatch('[0-9a-f]{64}', key) or not isinstance(row, dict) or row.get('name') != name
                or not isinstance(row.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', row['sha256'])):
            raise ValueError('invalid seed index entry')
    return index['seeds']


def native_release_inventory(package, assets, version, platform="linux-x64"):
    binary_hash, embedded = dist_native_inventory(package)
    if embedded:
        raise ValueError('Linux release archive contains embedded pipeline seeds')
    inventory = {}
    indexed = set()
    index_hash, seeds = native_seed_index(package, version, platform)
    for key, row in seeds.items():
        asset = assets / row['name']
        check_seed_download_size(asset)
        if digest(asset) != row['sha256']:
            raise ValueError('invalid seed index digest')
        indexed.add(asset.name)
        inventory.update(verify_native_seed_asset(asset, key, platform))
    if indexed != {p.name for p in assets.glob(f'vork-seed-*-{platform}-*.tar.gz')}:
        raise ValueError('release seed assets differ from the index')
    return binary_hash, inventory, index_hash

# Existing Linux release and qualification callers use the Linux platform default.
linux_seed_assets = native_seed_assets
linux_seed_index = native_seed_index
linux_release_inventory = native_release_inventory
verify_linux_seed_asset = verify_native_seed_asset
