// Generate the authored-document traversal graph from the scene schema.
import { readFileSync, writeFileSync } from 'node:fs';
const schemaRoot = JSON.parse(readFileSync(new URL('scene.schema.json', import.meta.url)));
function graph(schema, filename = false) {
  if (!schema || typeof schema !== 'object') return {};
  // Filename values can be unions, references or lists (text's FontFiles is all three).
  // Carry the property's path meaning to its string leaves, without marking opaque strings.
  if (filename && schema.$ref) return graph(schemaRoot.$defs[schema.$ref.split('/').at(-1)], true);
  const node = {};
  if (filename && [schema.type].flat().includes('string')) node.file = true;
  if (schema.$ref) node.ref = schema.$ref.split('/').at(-1);
  const branches = ['allOf', 'anyOf', 'oneOf'].flatMap(key => (schema[key] ?? []).map(branch => graph(branch, filename)));
  if (branches.length) node.branches = branches;
  if (schema.items) node.items = graph(schema.items, filename);
  if (schema.additionalProperties && typeof schema.additionalProperties === 'object') node.values = graph(schema.additionalProperties);
  // Only schema-declared filename properties are paths (`file`, `source_origin`, `font`);
  // opaque input/table names are visited through their value schema, never interpreted as field names.
  if (schema.properties) node.properties = Object.fromEntries(Object.entries(schema.properties).map(([key, value]) =>
    [key, graph(value, ['file', 'source_origin', 'font', 'take'].includes(key))]));
  return node;
}
const defs = Object.fromEntries(Object.entries(schemaRoot.$defs).map(([key, value]) => [key, graph(value)]));
// Inline keys take the type of their target. Use the same schemas as the
// corresponding static text/run properties, including all nested resources.
const run = schemaRoot.$defs.Run.properties;
const textPieces = ['glyphs', 'words', 'lines'];
// A null matches one selector segment (a node name or an index).
defs.Track.keyPrefixes = [
  {path: ['nodes', null], repeat: false},
  {path: ['children', null], repeat: true},
];
defs.Track.keyValues = ['fill', 'stroke', 'font', 'content'].map(field => ({
  paths: [[field], ...(['fill', 'stroke'].includes(field)
    ? textPieces.map(unit => [unit, null, field])
    : [])],
  value: field === 'content' ? {ref: 'Content'} : graph(run[field], field === 'font'),
}));
const root = graph(schemaRoot);
// Remove branches that cannot lead to a file, including dead reference cycles.
const live = new Set();
function useful(node) {
  return (node.keyValues ?? []).some(({value}) => useful(value)) || node.file || (node.ref && live.has(node.ref)) || (node.branches ?? []).some(useful)
    || Object.values(node.properties ?? {}).some(useful) || (node.items && useful(node.items)) || (node.values && useful(node.values));
}
let count;
do { count = live.size; for (const [key, value] of Object.entries(defs)) if (useful(value)) live.add(key); } while (live.size !== count);
function prune(node) {
  if (!useful(node)) return undefined;
  return Object.fromEntries(Object.entries(node).flatMap(([key, value]) => {
    if (key === 'properties') return [[key, Object.fromEntries(Object.entries(value).filter(([, v]) => useful(v)).map(([k,v]) => [k, prune(v)]))]];
    if (key === 'keyValues') return [[key, value.filter(entry => useful(entry.value)).map(entry => ({...entry, value: prune(entry.value)}))]];
    if (key === 'branches') return [[key, value.filter(useful).map(prune)]];
    if (key === 'items' || key === 'values') return useful(value) ? [[key, prune(value)]] : [];
    return [[key, value]];
  }));
}
const result = {root: prune(root), defs: Object.fromEntries(Object.entries(defs).filter(([key]) => live.has(key)).map(([key,value]) => [key,prune(value)]))};
const json = JSON.stringify(result, null, 2) + '\n';
const url = new URL('../../crates/vork-scene/src/resource_slots.json', import.meta.url);
if (process.argv.includes('--check')) {
  if (readFileSync(url, 'utf8') !== json) throw new Error('resource slot graph is stale');
} else writeFileSync(url, json);
