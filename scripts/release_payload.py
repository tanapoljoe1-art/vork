"""Stage the unpacked release archive payload."""
import json
import shutil

from release_inventory import RELEASE_MANIFEST, archive_inputs, example_payload, stage_library_inputs


def stage_archive_payload(binary, source_root, stage):
    """Stage the source and SDK payload shared by release and store packages."""
    sdk = source_root / 'packages/ts'
    if not (sdk / 'dist/index.js').exists():
        raise ValueError('Build the vendored SDK first: cd packages/ts && npm ci && npm run build')
    # This manifest also owns release carry-over's shipped source inventory.
    stage_sources(binary, source_root, stage)
    # Match the public source payload, never sweep the private checkout or downloads.
    for relative in example_payload():
        source = source_root / relative
        if source.is_symlink() or not source.is_file():
            raise ValueError(f'missing or symlink example payload input: {relative}')
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    metadata = json.loads((sdk / 'package.json').read_text(encoding='utf-8'))
    # Archives flatten dist/ into sdk/; keep the canonical public entry points.
    def archive_exports(value):
        if isinstance(value, dict):
            return {key: archive_exports(entry) for key, entry in value.items()}
        if isinstance(value, list):
            return [archive_exports(entry) for entry in value]
        return './' + value[len('./dist/'):] if isinstance(value, str) and value.startswith('./dist/') else value
    archive_metadata = {key: metadata[key] for key in ('name', 'version', 'type', 'license', 'engines')}
    archive_metadata['exports'] = archive_exports(metadata['exports'])
    (stage / 'sdk/package.json').write_text(json.dumps(archive_metadata, indent=2) + '\n', encoding='utf-8')
    # Separately licensed integrations stay out of release archives.
    if any('integrations' in f.relative_to(stage).parts for f in stage.rglob('*')):
        raise ValueError('release archive must not include integrations/')


def stage_sources(binary, source_root, stage, *, runtime_only=False):
    for entry in archive_inputs(source_root / 'dist'):
        if runtime_only and not entry.get('registry_runtime'):
            continue
        source = source_root / entry['source']
        target = stage / entry['destination']
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target,
                            ignore=shutil.ignore_patterns(*entry.get('ignore', [])))
        else:
            shutil.copy2(source, target)
    library_inputs = stage_library_inputs(binary, source_root, stage)
    manifest = stage / RELEASE_MANIFEST
    release_metadata = json.loads(manifest.read_text(encoding='utf-8'))
    release_metadata['library_inputs'] = library_inputs
    manifest.write_text(json.dumps(release_metadata, indent=2) + '\n', encoding='utf-8')
