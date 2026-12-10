import test from 'node:test';
import assert from 'node:assert/strict';
import {geo, sim, writeScene} from '../dist/index.js';
import {readFileSync} from 'node:fs';
import {mkdtemp, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import Ajv2020 from 'ajv/dist/2020.js';
import {assemble, resourceName} from '../dist/assembly.js';

test('geo reads saved operands and adds to the live scene', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'vork-geo-snapshot-'));
  try {
    const scene = {version: 2, nodes: [], geometry: {box: {std: 'box'}}};
    const scenePath = await writeScene(scene, join(directory, 'snapshot.json'));
    // This resource belongs to the live scene and cannot be sent as JSON.
    const unrelated = {data: 1n};
    scene.buffers = {unrelated};
    const result = geo.bevel(scene, 'soft', {input: 'box', width: 0.1, scenePath});
    assert.deepEqual(result.added.geometry, ['soft_mesh']);
    assert.ok(scene.geometry.soft_mesh);
    assert.equal(scene.buffers.unrelated, unrelated);
    assert.ok(geo.terrain(scene, 'hill', {height: [[0, 0], [0, 1]], spacing: 1})
      .added.geometry.includes('hill_mesh'));
  } finally {
    await rm(directory, {recursive: true, force: true});
  }
});

test('two builders coexist and a late collision rolls back the whole addition', () => {
  assert.ok(geo);
  assert.equal('validate' in sim || 'resolveInputs' in sim, false);
  for (const bad of ['a.b', 'a/b']) {
    assert.throws(() => resourceName(bad, 'height'));
    assert.throws(() => resourceName('hill', bad));
    assert.throws(() => assemble({nodes:[]}, 'hill', {nodes:[{name:'hill_' + bad}]}));
  }
  const scene = {version: 2, nodes: []};
  for (const name of ['hill', 'island']) {
    const key = resourceName(name, 'height');
    assert.equal(key, name + '_height');
    assert.deepEqual(assemble(scene, name, {buffers: {[key]: {type:'f32', data:[1]}},
      nodes: [{name:key, type:'node'}]}).added, {buffers:[key], nodes:[key]});
  }
  const before = structuredClone(scene);
  assert.throws(() => assemble(scene, 'island', {buffers:{'island_new':{}},
    nodes:[{name:'island_height'}]}), /island: duplicate nodes/);
  assert.deepEqual(scene, before);
});

test('smoke contract', () => {
  const cases = JSON.parse(readFileSync(new URL('../../../libraries/sim/smoke/contract-cases.json', import.meta.url)));
  for (const item of cases) {
    const scene = {version:2, nodes:[], ...item.scene};
    const call = () => sim.smoke(scene, {name:'gas', ...item.options});
    if (item.error) assert.throws(call, error => error.message.includes(item.error));
    else {
      assert.ok(call().added.buffers.includes('gas_density'));
      assert.equal(scene.simulation.t0, 0);
      if (item.steps) assert.deepEqual(scene.simulation.steps.slice(0, item.steps.length),
        item.steps.map(step => 'gas_' + step));
    }
  }
});

test('TypeScript look controls lower to the source material', () => {
  const scene = { version: 2, nodes: [] };
  sim.smoke(scene, {
    name: 'gas',
    cooling_rate: 2.5,
    burn_rate: 3,
    sources: [
      {shape: 'sphere', center: [0, 0.25, 0], radius: 0.2, field: 'density', operation: 'add', value: 1},
      {shape: 'sphere', center: [0, 0.25, 0], radius: 0.2, field: 'temperature', operation: 'add', value: 500},
      {shape: 'sphere', center: [0, 0.25, 0], radius: 0.2, field: 'fuel', operation: 'add', value: 2},
    ],
  });
  const inputs = scene.materials.gas_sources.inputs;
  assert.equal(inputs.cooling_rate, 2.5);
  assert.equal(inputs.burn_rate, 3);
  assert.equal(inputs.sphere_count, 3);
  const schema = JSON.parse(readFileSync(new URL("../scene.schema.json", import.meta.url)));
  const validate = new Ajv2020({strict: false, validateFormats: false}).compile(schema);
  assert.ok(validate(scene), JSON.stringify(validate.errors));
});

test('smoke preserves existing inline geometry larger than 64 MiB', () => {
  // JSON whitespace is immaterial, so use numeric elements that survive the CLI round trip.
  const data = Array(Math.ceil(64 * 1024 * 1024 / 11)).fill(1234567890);
  const scene = {version: 2, nodes: [], buffers: {indices: {type: 'u32', data}}};
  const result = sim.smoke(scene, {name: 'gas',
    domain: {center: [0.5, 0.5, 0.5], size: [1, 1, 1], voxel_size: 0.5}});
  assert.ok(result.added.buffers.includes('gas_density'));
  assert.equal(scene.buffers.indices.data.length, data.length);
  assert.equal(scene.buffers.indices.data.at(-1), 1234567890);
});

test('volume scatter feeds fracture and fracture rejects pieces', () => {
  const scene = {version: 2, nodes: [], geometry: {box: {std: 'box', size: [0.6, 0.28, 0.24]}}};
  const sites = geo.scatter(scene, 'sites', {geometry: 'box', volumeCount: 6, seed: 7});
  assert.equal(sites.length, 6);
  assert.deepEqual(sites, geo.scatter(scene, 'sites', {geometry: 'box', volumeCount: 6, seed: 7}));
  const cut = geo.fracture(scene, 'brick', {input: 'box', sites});
  assert.equal(cut.pieces.length, 6);
  assert.ok(cut.adjacency.length > 0);
  const rough = geo.fracture(scene, 'rough', {
    input: 'box',
    sites,
    seed: 3,
    noise: {amplitude: 0.01, wavelength: 0.06, detail: 0.015, octaves: 3},
  });
  assert.equal(rough.pieces.length, 6);
  assert.ok(rough.adjacency.length > 0);
  assert.ok(scene.geometry[rough.pieces[0].name].attributes.POSITION.data.length > 120);
  assert.throws(() => geo.fracture(scene, 'bad', {input: 'box', pieces: 6}));
});

test('generated sim HELP.txt and contracts stay aligned with Rust builder schemas', () => {
  const builders = JSON.parse(readFileSync(new URL('../builders.schema.json', import.meta.url), 'utf8'));
  const simHelp = readFileSync(new URL('../../../libraries/sim/HELP.txt', import.meta.url), 'utf8');
  const smokeLine = simHelp.split('\n').find(line => line.startsWith('vork sim smoke '));
  assert.ok(smokeLine, 'libraries/sim/HELP.txt missing vork sim smoke line');
  for (const field of ['sources?', 'shaping?', 'look?', 'buoyancy?', 'cooling_rate?', 'burn_rate?']) {
    assert.ok(smokeLine.includes(field), `vork sim smoke help missing ${field}`);
  }
  for (const retired of ['buoyancy_scale?', 'source?', 'radius?', 'turbulence?', 'extinction?', 'emission?']) {
    assert.equal(smokeLine.includes(retired), false, `vork sim smoke help still has retired ${retired}`);
  }
  const rigidColliderDefs = builders.sim.builders.rigid.schema.$defs;
  assert.ok('mass' in rigidColliderDefs.RigidPrimitiveCollider.properties, 'missing mass on RigidPrimitiveCollider');
  assert.equal('mass' in rigidColliderDefs.RigidMeshCollider.properties, false);
  for (const field of ['translation', 'rotation', 'velocity', 'angular_velocity']) {
    assert.equal(field in rigidColliderDefs.RigidPrimitiveCollider.properties, false, `unexpected ${field} on RigidPrimitiveCollider`);
    assert.equal(field in rigidColliderDefs.RigidMeshCollider.properties, false, `unexpected ${field} on RigidMeshCollider`);
  }
  for (const name of ['smoke', 'rigid', 'particles']) {
    const dtSchema = builders.sim.builders[name].schema.properties.dt;
    assert.equal(dtSchema.anyOf?.[0]?.$ref, '#/$defs/Clock', `${name}.dt should use Clock`);
  }
});
