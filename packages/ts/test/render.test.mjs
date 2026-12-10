import {writeExecutable} from './executable-fixture.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, mkdir, writeFile, readFile, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';

test('render preserves exposure and warnings', async () => {
 const directory=await mkdtemp(join(tmpdir(),'vork-sdk-report-'));
 const summary={frames:2,coverage:0.5,clipped:0.123456789,near_black:0.2,mean:0.41,worst_clipped:{share:0.25,frame:7},worst_near_black:{share:0.3,frame:8}};
 const empty={frames:1,coverage:0,clipped:null,near_black:null,mean:null,worst_clipped:null,worst_near_black:null};
 const summaries=[summary,empty,summary];
 const degradation={code:"fog_watchdog",requested:{frame:795,terminated_medium_paths:2,discarded_medium_radiance:1.25},dropped:"ended fog paths; continuation energy unknown; simplify fog and rerender"};
 const warning={code:"additional_environment",requested:{node:{name:"second",energy:2}},dropped:"second environment; retaining first"};
 try {
  const outputs=['still.png','clip.MOV','frames.png/','controls','exr/%06d.exr'].map(p=>directory+'/'+p);
  const report={exposure:outputs.slice(0,3).map((output,i)=>({output,exposure:summaries[i]})),
    warnings:[warning,degradation,warning]};
  const executable=join(directory,'vork');
  writeExecutable(executable,`#!/usr/bin/env node
require('fs').writeFileSync(process.argv.at(-1), JSON.stringify(${JSON.stringify(report)}));
console.log("exposure: 12% clipped, 20% near-black, mean 0.41");
`);
  const module=new URL('../dist/index.js',import.meta.url).href;
  const source=`import {render} from ${JSON.stringify(module)}; console.log(JSON.stringify(render('shot.json',{out:${JSON.stringify(outputs)}})));`;
  const output=execFileSync(process.execPath,['--input-type=module','-e',source],{env:{...process.env,VORK_BIN:executable},encoding:'utf8'});
  assert.match(output,/exposure: 12% clipped/);
  assert.deepEqual(JSON.parse(output.trim().split('\n').at(-1)),{exposure:outputs.slice(0,3).map((output,i)=>({output,exposure:summaries[i]})),warnings:[warning, degradation]});
 } finally {await rm(directory,{recursive:true,force:true});}
});

test('render preserves rational output rates in the child arguments', async () => {
 const directory=await mkdtemp(join(tmpdir(),'vork-sdk-clocks-'));
 try {
  const output=join(directory,'frame.png'),capture=join(directory,'args.json'),executable=join(directory,'vork');
  writeExecutable(executable,`#!/usr/bin/env node
const fs=require('fs');
fs.writeFileSync(process.env.VORK_ARGS_CAPTURE, JSON.stringify(process.argv.slice(2, -1)));
fs.writeFileSync(process.argv.at(-1), '{"warnings":[]}');
`);
  const module=new URL('../dist/index.js',import.meta.url).href;
  const source=`import {render} from ${JSON.stringify(module)}; render('shot.json',{out:${JSON.stringify(output)},gpuMemoryMiB:768,at:'1/24',set:{fps:'30000/1001'}});`;
  execFileSync(process.execPath,['--input-type=module','-e',source],{env:{...process.env,VORK_BIN:executable,VORK_ARGS_CAPTURE:capture}});
  assert.deepEqual(JSON.parse(await readFile(capture,'utf8')),
   ['render','shot.json','--gpu-memory-mib','768','--out',output,'--at','1/24','--set','fps="30000/1001"','--report-file']);
 } finally {await rm(directory,{recursive:true,force:true});}
});

test('render, session and export types accept numeric and rational string at-times', async () => {
 const directory=await mkdtemp(join(tmpdir(),'vork-sdk-at-types-'));
 try {
  const source=join(directory,'at-times.mts');
  const entry=JSON.stringify(fileURLToPath(new URL('../dist/index.js',import.meta.url)));
  await writeFile(source,`import type {RenderOptions, SessionRenderOptions, ExportOptions} from ${entry};
const renderNumeric: RenderOptions = {out:'a.png', at:0.5};
const renderRational: RenderOptions = {out:'a.png', at:'1/24'};
const sessionNumeric: SessionRenderOptions = {out:'a.png', at:0.5};
const sessionRational: SessionRenderOptions = {out:'a.png', at:'1/24'};
const exportNumeric: ExportOptions = {out:'a.glb', at:0.5};
const exportRational: ExportOptions = {out:'a.glb', at:'1/24'};
// @ts-expect-error at accepts number or string only
const badRender: RenderOptions = {out:'a.png', at:true};
// @ts-expect-error at accepts number or string only
const badSession: SessionRenderOptions = {out:'a.png', at:true};
// @ts-expect-error at accepts number or string only
const badExport: ExportOptions = {out:'a.glb', at:true};
void [renderNumeric, renderRational, sessionNumeric, sessionRational, exportNumeric, exportRational, badRender, badSession, badExport];
`);
  execFileSync(process.execPath,[fileURLToPath(new URL('../node_modules/typescript/bin/tsc',import.meta.url)),
   '--noEmit','--strict','--skipLibCheck','--target','ES2022','--module','NodeNext',source],{stdio:'pipe'});
 } finally {await rm(directory,{recursive:true,force:true});}
});

test('an open-ended chunk uses its invocation report even if another range completes', async () => {
 const directory=await mkdtemp(join(tmpdir(),'vork-sdk-open-chunk-'));
 try {
  const frames=join(directory,'frames');
  await mkdir(frames);
  const executable=join(directory,'vork');
  writeExecutable(executable,`#!/usr/bin/env node
const fs=require('fs'),path=require('path'),frames=${JSON.stringify(frames)};
const current=path.join(frames,'000003-000009.meta.json');
const other=path.join(frames,'000003-000011.meta.json');
const warnings=[{code:'this render'}];
fs.writeFileSync(current, JSON.stringify({warnings}));
fs.writeFileSync(other, JSON.stringify({warnings:[{code:'other render'}]}));
fs.writeFileSync(process.argv.at(-1), JSON.stringify({sidecars:[current], warnings}));
`);
  const module=new URL('../dist/index.js',import.meta.url).href;
  const source=`import {render} from ${JSON.stringify(module)}; console.log(JSON.stringify(render('shot.json',{out:${JSON.stringify(frames+'/')},frameStart:3})));`;
  const output=execFileSync(process.execPath,['--input-type=module','-e',source],{env:{...process.env,VORK_BIN:executable},encoding:'utf8'});
  assert.deepEqual(JSON.parse(output.trim().split('\n').at(-1)).warnings,[{code:'this render'}]);
 } finally {await rm(directory,{recursive:true,force:true});}
});

for (const [first, last, options] of [[0, 3, {}], [1, 2, {frameStart: 1, frameEnd: 2}], [2, 3, {frameStart: 2}]]) {
  test(`real WAV completion for frames ${first} through ${last}`, {skip: !process.env.VORK_BIN}, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'vork-sdk-wav-'));
    try {
      const scene = join(directory, 'scene.json');
      const out = join(directory, 'clip.wav');
      await writeFile(scene, JSON.stringify({version: 2, render: {fps: 4, duration: 1}, nodes: []}));
      const {render} = await import('../dist/index.js');
      const result = render(scene, {out, ...options});
      const record = JSON.parse(await readFile(out + '.meta.json', 'utf8'));
      assert.deepEqual([record.kind, record.frame_start, record.frame_end], ['audio', first, last]);
      assert.deepEqual(result, {warnings: record.warnings, exposure: []});
    } finally {
      await rm(directory, {recursive: true, force: true});
    }
  });
}

test('start-only render preserves the range-shaped whole EXR record',
  {skip: !process.env.VORK_BIN || !process.env.VORK_GPU_TESTS}, async () => {
    const directory = await mkdtemp(join(tmpdir(), 'vork-sdk-exr-'));
    try {
      const scene = join(directory, 'scene.json');
      await writeFile(scene, JSON.stringify({version: 2, render: {resolution: [32, 32], fps: 4, duration: 1},
        nodes: [{type: 'camera'}]}));
      const {render} = await import('../dist/index.js');
      render(scene, {out: join(directory, 'shot_000000-000009_%06d.exr')});
      const whole = join(directory, 'shot_000000-000009.exr.meta.json');
      const before = await readFile(whole);
      const result = render(scene, {out: join(directory, 'shot_%06d.exr'), frameStart: 0});
      const chunk = JSON.parse(await readFile(join(directory, 'shot_000000-000003.exr.meta.json'), 'utf8'));
      assert.deepEqual(result.warnings, chunk.warnings);
      assert.deepEqual(await readFile(whole), before);
    } finally {
      await rm(directory, {recursive: true, force: true});
    }
  });
