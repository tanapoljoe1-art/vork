// Generate TypeScript/Python simulation contracts, wrappers, and libraries/sim/HELP.txt
// from the Rust-emitted packages/ts/builders.schema.json.
import { readFileSync, writeFileSync } from 'node:fs';

const checkMode = process.argv.includes('--check');
const buildersDoc = JSON.parse(readFileSync(new URL('builders.schema.json', import.meta.url), 'utf8'));
const sim = buildersDoc.sim;

// Legacy TypeScript camelCase keys preserved for API compatibility with builder.ts.
const LEGACY_TS_KEYS = {
  RigidBody: { angular_velocity: 'angularVelocity' },
};

function stripNull(schema) {
  if (!schema || typeof schema !== 'object') return schema;
  if (Array.isArray(schema.type)) {
    const nonNull = schema.type.filter(t => t !== 'null');
    if (nonNull.length === 1) return { ...schema, type: nonNull[0] };
    return { ...schema, type: nonNull };
  }
  if (Array.isArray(schema.anyOf)) {
    const nonNull = schema.anyOf.filter(s => s.type !== 'null');
    if (nonNull.length === 1) return nonNull[0];
    return { ...schema, anyOf: nonNull };
  }
  return schema;
}

function refName(ref) {
  return ref.slice('#/$defs/'.length);
}

// Collect all $defs across all sim builder schemas + rigid_result in a deterministic order.
const allDefs = new Map();
const rootSchemas = [
  ...sim.help_order.map(name => ({
    name: sim.builders[name].options_type,
    schema: sim.builders[name].schema,
    fields: sim.builders[name].fields,
  })),
  { name: 'RigidResult', schema: sim.rigid_result, fields: null },
];
for (const root of rootSchemas) {
  for (const [defName, defSchema] of Object.entries(root.schema.$defs ?? {})) {
    if (defName === 'Clock') continue; // imported from ../schema.js in TS; str | float in Python
    if (!allDefs.has(defName)) allDefs.set(defName, defSchema);
  }
}

// Inline single-value tag enums (e.g. RigidBoxTag -> 'box') so generated interfaces stay crisp.
function isSingleLiteralEnum(schema) {
  return schema && typeof schema === 'object' && Array.isArray(schema.enum) && schema.enum.length === 1;
}

function tsType(raw, defs = allDefs) {
  const s = stripNull(raw);
  if (!s || typeof s !== 'object') return 'unknown';
  if (s.$ref) {
    const name = refName(s.$ref);
    if (name === 'Clock') return 'Clock';
    const target = defs.get(name);
    if (target && isSingleLiteralEnum(target)) return JSON.stringify(target.enum[0]).replaceAll('"', "'");
    return name;
  }
  if ('const' in s) return JSON.stringify(s.const).replaceAll('"', "'");
  if (Array.isArray(s.enum)) {
    return s.enum.map(v => JSON.stringify(v).replaceAll('"', "'")).join(' | ');
  }
  for (const key of ['anyOf', 'oneOf']) {
    if (Array.isArray(s[key])) {
      return s[key].map(branch => tsType(branch, defs)).join(' | ');
    }
  }
  if (s.type === 'array') {
    const item = tsType(s.items, defs);
    if (s.minItems !== undefined && s.minItems === s.maxItems) {
      if (s.minItems === 3 && item === 'number') return 'Vector';
      return `[${Array(s.minItems).fill(item).join(', ')}]`;
    }
    return item.includes(' | ') ? `Array<${item}>` : `${item}[]`;
  }
  if (s.type === 'object') {
    if (s.properties) {
      const req = new Set(s.required ?? []);
      const fields = Object.entries(s.properties).map(([k, v]) => `${k}${req.has(k) ? '' : '?'}: ${tsType(v, defs)}`);
      return `{ ${fields.join('; ')} }`;
    }
    if (s.additionalProperties === true) return 'Record<string, unknown>';
    if (s.additionalProperties && typeof s.additionalProperties === 'object') {
      return `Record<string, ${tsType(s.additionalProperties, defs)}>`;
    }
    return 'Record<string, unknown>';
  }
  if (s.type === 'string') return 'string';
  if (s.type === 'number' || s.type === 'integer') return 'number';
  if (s.type === 'boolean') return 'boolean';
  if (s.type === 'null') return 'null';
  return 'unknown';
}

function pyType(raw, defs = allDefs) {
  const s = stripNull(raw);
  if (!s || typeof s !== 'object') return 'object';
  if (s.$ref) {
    const name = refName(s.$ref);
    if (name === 'Clock') return 'str | float';
    const target = defs.get(name);
    if (target && isSingleLiteralEnum(target)) return `Literal[${JSON.stringify(target.enum[0])}]`;
    return name;
  }
  if ('const' in s) return `Literal[${JSON.stringify(s.const)}]`;
  if (Array.isArray(s.enum)) {
    return `Literal[${s.enum.map(v => JSON.stringify(v)).join(', ')}]`;
  }
  for (const key of ['anyOf', 'oneOf']) {
    if (Array.isArray(s[key])) {
      return s[key].map(branch => pyType(branch, defs)).join(' | ');
    }
  }
  if (s.type === 'array') {
    const item = pyType(s.items, defs);
    if (s.minItems !== undefined && s.minItems === s.maxItems) {
      if (s.minItems === 3 && item === 'float') return 'Vector';
      return `list[${item}] | tuple[${Array(s.minItems).fill(item).join(', ')}]`;
    }
    return `list[${item}]`;
  }
  if (s.type === 'object') {
    if (s.additionalProperties === true) return 'dict[str, object]';
    if (s.additionalProperties && typeof s.additionalProperties === 'object') {
      return `dict[str, ${pyType(s.additionalProperties, defs)}]`;
    }
    return 'dict[str, object]';
  }
  if (s.type === 'string') return 'str';
  if (s.type === 'number') return 'float';
  if (s.type === 'integer') return 'int';
  if (s.type === 'boolean') return 'bool';
  if (s.type === 'null') return 'None';
  return 'object';
}

// Topological sort of defs so Python TypedDicts / type aliases are defined before use.
function collectRefs(schema, out = new Set()) {
  if (!schema || typeof schema !== 'object') return out;
  if (schema.$ref) {
    const name = refName(schema.$ref);
    if (name !== 'Clock') out.add(name);
  }
  for (const v of Object.values(schema)) {
    if (Array.isArray(v)) v.forEach(item => collectRefs(item, out));
    else if (v && typeof v === 'object') collectRefs(v, out);
  }
  return out;
}

const orderedDefs = [];
const visited = new Set();
function visitDef(name) {
  if (visited.has(name) || !allDefs.has(name)) return;
  const schema = allDefs.get(name);
  if (isSingleLiteralEnum(schema)) return;
  visited.add(name);
  for (const dep of collectRefs(schema)) visitDef(dep);
  orderedDefs.push([name, schema]);
}
for (const root of rootSchemas) {
  for (const dep of collectRefs(root.schema)) visitDef(dep);
}

// Emit TypeScript contract.ts
function emitTsDecl(name, schema, fieldOrder = null) {
  if (schema.type === 'object' && schema.properties) {
    const req = new Set(schema.required ?? []);
    const keys = fieldOrder ?? Object.keys(schema.properties);
    const renames = LEGACY_TS_KEYS[name] ?? {};
    const lines = [`export interface ${name} {`];
    for (const key of keys) {
      const tsKey = renames[key] ?? key;
      const opt = req.has(key) ? '' : '?';
      lines.push(`  ${tsKey}${opt}: ${tsType(schema.properties[key])};`);
    }
    lines.push('}');
    return lines.join('\n');
  }
  return `export type ${name} = ${tsType(schema)};`;
}

const tsContractLines = [
  '// Generated by packages/ts/generate-sim.mjs from packages/ts/builders.schema.json; do not edit.',
  "import type { Clock } from '../schema.js';",
  '',
  'type Vector = [number, number, number];',
  `export const GRID_NAMES = [${sim.grid_names.map(g => `'${g}'`).join(', ')}] as const;`,
  '',
];
for (const [name, schema] of orderedDefs) {
  tsContractLines.push(emitTsDecl(name, schema));
}
for (const root of rootSchemas) {
  tsContractLines.push(emitTsDecl(root.name, root.schema, root.fields));
}

// Emit Python contract.py
function pascal(name) {
  return name.split('_').map(part => part[0].toUpperCase() + part.slice(1)).join('');
}

function emitPyDecl(name, schema, fieldOrder = null) {
  if (schema.type === 'object' && schema.properties) {
    const req = new Set(schema.required ?? []);
    const keys = fieldOrder ?? Object.keys(schema.properties);
    const allRequired = keys.every(k => req.has(k));
    const header = allRequired
      ? `class ${name}(TypedDict):`
      : `class ${name}(TypedDict, total=False):`;
    const lines = [header];
    for (const key of keys) {
      let ann = pyType(schema.properties[key]);
      if (!allRequired && req.has(key)) ann = `Required[${ann}]`;
      lines.push(`    ${key}: ${ann}`);
    }
    return lines.join('\n');
  }
  const branches = schema.anyOf ?? schema.oneOf;
  if (Array.isArray(branches) && branches.some(b => b && b.type === 'object' && b.properties)) {
    const helpers = [];
    const members = branches.map((branch, idx) => {
      if (branch && branch.type === 'object' && branch.properties) {
        const suffix = Object.keys(branch.properties).map(pascal).join('') || `Option${idx}`;
        const helperName = `${name}${suffix}`;
        helpers.push(emitPyDecl(helperName, branch));
        return helperName;
      }
      return pyType(branch);
    });
    return [...helpers, `${name} = ${members.join(' | ')}`].join('\n\n\n');
  }
  return `${name} = ${pyType(schema)}`;
}

const pyContractLines = [
  '"""Generated by packages/ts/generate-sim.mjs from packages/ts/builders.schema.json; do not edit."""',
  'from typing import Literal, Required, TypedDict',
  '',
  '',
  'Vector = list[float] | tuple[float, float, float]',
  `GRID_NAMES = (${sim.grid_names.map(g => `'${g}'`).join(', ')})`,
];
for (const [name, schema] of orderedDefs) {
  pyContractLines.push('', '', emitPyDecl(name, schema));
}
for (const root of rootSchemas) {
  pyContractLines.push('', '', emitPyDecl(root.name, root.schema, root.fields));
}

const exportedTypes = [
  ...orderedDefs.map(([name]) => name),
  ...rootSchemas.map(root => root.name),
];

// Emit libraries/sim/HELP.txt directly from each builder's Rust schema fields & required set.
const helpLines = [
  'sim advances state in fixed ticks. Each builder returns the names it adds.',
  ...sim.help_order.map(name => {
    const entry = sim.builders[name];
    const req = new Set(entry.schema.required ?? []);
    const params = entry.fields.map(f => (req.has(f) ? f : `${f}?`)).join(', ');
    return `vork sim ${name} JSON|FILE|-    vork.sim.${name}(scene, ${params})`;
  }),
  'Relative resource paths resolve against the request FILE\'s folder, or the current folder for stdin (-) and inline JSON; --output FILE rebases once to FILE\'s folder.',
  `Use ${sim.help_order.map((n, i) => `${i === sim.help_order.length - 1 ? 'or ' : ''}vork help sim ${n}`).join(', ').replace(', or ', ' or ')} for options, units and solver limits.`,
];

const files = {
  'packages/ts/src/sim/contract.ts': tsContractLines,
  'packages/python/vork/sim/contract.py': pyContractLines,
  'packages/python/vork/sim/__init__.py': [
    '"""Generated by packages/ts/generate-sim.mjs."""',
    'from typing import Unpack',
    'from .._assembly import BuildResult',
    'from ..types import Scene',
    `from .contract import GRID_NAMES, ${exportedTypes.join(', ')}`,
    'from ._builder import build',
    ...sim.order.flatMap(name => {
      const entry = sim.builders[name];
      return [
        '',
        '',
        `def ${name}(scene: Scene, **options: Unpack[${entry.options_type}]) -> ${entry.result_type}:`,
        `    return build('${name}', scene, options)`,
      ];
    }),
  ],
  'packages/ts/src/sim/index.ts': [
    '// Generated by packages/ts/generate-sim.mjs.',
    "import type { Scene } from '../schema.js';",
    `import type { ${sim.order.map(n => sim.builders[n].options_type).join(', ')} } from './contract.js';`,
    "import { build } from './builder.js';",
    "export { GRID_NAMES } from './contract.js';",
    `export type { ${exportedTypes.join(', ')} } from './contract.js';`,
    ...sim.order.flatMap(name => {
      const entry = sim.builders[name];
      return [
        '',
        `export function ${name}(scene: Scene, options: ${entry.options_type}) {`,
        `  return build('${name}', scene, options);`,
        '}',
      ];
    }),
  ],
  'libraries/sim/HELP.txt': helpLines,
};

for (const [path, lines] of Object.entries(files)) {
  const content = lines.join('\n') + '\n';
  if (checkMode) {
    if (readFileSync(path, 'utf8') !== content) throw new Error(path + ' is stale');
  } else {
    writeFileSync(path, content);
  }
}
