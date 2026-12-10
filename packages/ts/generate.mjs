import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { generateSchemaTypes } from './generate-schema.mjs';

const checkArgs = process.argv.includes('--check') ? ['--check'] : [];
const repoRoot = new URL('../..', import.meta.url);

execFileSync(process.platform === 'win32' ? 'python' : 'python3', ['scripts/sync-version', ...checkArgs], {
  cwd: repoRoot, stdio: 'inherit',
});

// Rust is the single writer of scene.schema.json, builders.schema.json, and scene documentation.
execFileSync('cargo', ['run', '--quiet', '-p', 'vork-scene', '--example', 'generate-docs', ...(checkArgs.length ? ['--', ...checkArgs] : [])], {
  cwd: repoRoot, stdio: 'inherit',
});

// Regenerate sim, std, and geo contracts, wrappers, defaults, and HELP.txt from builders.schema.json.
execFileSync(process.execPath, ['packages/ts/generate-sim.mjs', ...process.argv.slice(2)], {
  cwd: repoRoot, stdio: 'inherit',
});
execFileSync(process.execPath, ['packages/ts/generate-std.mjs', ...checkArgs], {
  cwd: repoRoot, stdio: 'inherit',
});
execFileSync(process.execPath, ['packages/ts/generate-geo.mjs', ...process.argv.slice(2)], {
  cwd: repoRoot, stdio: 'inherit',
});

const schemaText = readFileSync(new URL('scene.schema.json', import.meta.url), 'utf8');
const types = await generateSchemaTypes(JSON.parse(schemaText));
const schemaOutput = new URL('src/schema.ts', import.meta.url);
if (process.argv.includes('--check')) {
  if (readFileSync(schemaOutput, 'utf8') !== types) {
    throw new Error('src/schema.ts is stale; run npm run generate');
  }
} else {
  writeFileSync(schemaOutput, types);
}

execFileSync(process.execPath, ['packages/ts/generate-resource-slots.mjs', ...checkArgs], {
  cwd: repoRoot, stdio: 'inherit',
});

execFileSync(process.platform === 'win32' ? 'python' : 'python3', ['packages/python/generate.py', ...checkArgs], {
  cwd: repoRoot, stdio: 'inherit',
});
