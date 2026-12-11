import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fixtures, oracle, packFixture, sentinel } from './fixtures.mjs';

const require = createRequire(path.join(process.cwd(), 'web/package.json'));
const readShader = (name) => fs.readFileSync(path.join('web/src/shaders/photometric', name), 'utf8');
const production = readShader('tile-prefix-scatter.wgsl');
const needle = 'fn scatter_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {\n  let idx = gid.x;';
assert.equal(production.split(needle).length, 2, 'Production scatter signature changed');
const source = [
  readShader('splat-types.wgsl'),
  '@group(0) @binding(12) var<storage, read> fixture_invocations: array<u32>;',
  production.replace(needle, needle.replace('gid.x;', 'fixture_invocations[gid.x];')),
  fs.readFileSync(new URL('./tail-selection.wgsl', import.meta.url), 'utf8'),
].join('\n');
const sourceSha256 = createHash('sha256').update(source).digest('hex');
const bindings = {
  scatter_tiles: [0, 1, 2, 3, 4, 5, 6, 12],
  init_tail_selector: [0, 2, 4, 13, 14],
  count_tail_ranks: [0, 1, 4, 12, 13, 14],
  resolve_tail_cutoff: [0, 4, 13, 14],
  scatter_tail_coherent: [0, 1, 3, 4, 5, 6, 12, 14],
};
const shaKeys = (keys) => createHash('sha256').update(new Uint8Array(Uint32Array.from(keys).buffer)).digest('hex');
const expected = fixtures.map(oracle);

if (process.argv.includes('--check')) {
  const { WgslReflect } = await import(require.resolve('wgsl_reflect/wgsl_reflect.module.js'));
  const parsed = new WgslReflect(source);
  for (const [name, wanted] of Object.entries(bindings)) {
    const entry = parsed.entry.compute.find((e) => e.name === name);
    assert(entry, 'missing entrypoint ' + name);
    assert.deepEqual(entry.resources.map((resource) => resource.binding).toSorted((a, b) => a - b), wanted);
  }
  console.log(JSON.stringify({
    executed: 'CPU oracle + WGSL reflection', sourceSha256,
    fixtures: expected.map((result, i) => ({
      name: fixtures[i].name, budgets: result.metadata.map((meta) => meta[1]),
      localRetained: result.metadata.map((meta) => meta[3]), coherentRetained: result.retained.map((keys) => keys.length),
      stockEligible: result.stockEligible, coherentPackedSha256: result.retained.map(shaKeys),
    })),
  }, null, 2));
  process.exit(0);
}

const { chromium } = require('@playwright/test');
const server = http.createServer((_request, response) => {
  response.setHeader('Content-Type', 'text/html');
  response.end('<!DOCTYPE html><title>Galaxy Splat tail histogram fixture</title>');
});
await new Promise((resolve, reject) => {
  server.once('error', reject);
  server.listen(0, '127.0.0.1', resolve);
});

let browser;
try {
  browser = await chromium.launch({
    channel: 'chrome', headless: true,
    args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--ignore-gpu-blocklist'],
  });
  const page = await browser.newPage();
  await page.goto('http://127.0.0.1:' + server.address().port);
  const measured = await page.evaluate(async ({ source, fixtures, bindings, sentinel, fixturePacker }) => {
    const pack = new Function('return (' + fixturePacker + ')')();
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU adapter unavailable');
    const device = await adapter.requestDevice();
    device.pushErrorScope('validation');
    const module = device.createShaderModule({ code: source });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    if (errors.length) throw new Error(errors.map((e) => e.lineNum + ' ' + e.message).join('\n'));
    const pipelines = Object.fromEntries(await Promise.all(Object.keys(bindings).map(async (entryPoint) => [
      entryPoint, await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint } }),
    ])));

    function dispatch(encoder, name, shared, workgroupCount, invocation) {
      const pipeline = pipelines[name];
      const entries = bindings[name].map((binding) => ({
        binding, resource: { buffer: binding === 12 ? invocation : shared[binding] },
      }));
      const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(workgroupCount);
      pass.end();
    }

    async function run(fixture, packed, reverse, coherent) {
      const { n, bounds, counts } = packed;
      const caps = fixture.caps;
      const offsets = caps.map((_, t) => caps.slice(0, t).reduce((a, b) => a + b, 0));
      const slots = caps.reduce((a, b) => a + b, 0);
      const allocated = [];
      const storage = GPUBufferUsage.STORAGE;
      const copySrc = GPUBufferUsage.COPY_SRC;
      const cpuStart = performance.now();
      const make = (size, flags) => {
        const buffer = device.createBuffer({ size, usage: flags });
        allocated.push(buffer);
        return buffer;
      };
      const write = (values, flags) => {
        const buf = make(values.byteLength, flags | GPUBufferUsage.COPY_DST);
        device.queue.writeBuffer(buf, 0, values);
        return buf;
      };
      try {
        const obs = new ArrayBuffer(256);
        new Float32Array(obs).set([caps.length, 1, caps.length, slots], 32);
        new Uint32Array(obs)[60] = n;
        const shared = {
          0: write(new Uint8Array(obs), GPUBufferUsage.UNIFORM),
          1: write(bounds, storage),
          2: write(counts, storage),
          3: write(Uint32Array.from(offsets), storage),
          4: write(Uint32Array.from(caps), storage),
          5: write(new Uint32Array(caps.length), storage | copySrc),
          6: write(new Uint32Array(slots).fill(sentinel), storage | copySrc),
        };
        if (coherent) {
          shared[13] = make(counts.length * 32 * 4, storage);
          shared[14] = make(counts.length * 16, storage | copySrc);
        }
        const batches = [];
        if (fixture.staged) {
          // Separate compute passes force the intended first writer for cap-one.
          for (let i = 0; i < n; i++) {
            const invocation = new Uint32Array(64).fill(sentinel);
            invocation[0] = reverse ? n - i - 1 : i;
            batches.push([write(invocation, storage), 1]);
          }
        } else {
          const groups = Math.ceil(n / 64);
          const invocation = new Uint32Array(groups * 64).fill(sentinel);
          for (let i = 0; i < n; i++) invocation[i] = reverse ? n - i - 1 : i;
          batches.push([write(invocation, storage), groups]);
        }
        const metadataWords = coherent ? counts.length * 4 : 0;
        const readback = make((slots + caps.length + metadataWords) * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        const encoder = device.createCommandEncoder();
        const pools = Math.ceil(counts.length / 64);
        if (coherent) {
          dispatch(encoder, 'init_tail_selector', shared, pools);
          for (const [invocations, groups] of batches) dispatch(encoder, 'count_tail_ranks', shared, groups, invocations);
          dispatch(encoder, 'resolve_tail_cutoff', shared, pools);
        }
        const scatter = coherent ? 'scatter_tail_coherent' : 'scatter_tiles';
        for (const [invocations, groups] of batches) dispatch(encoder, scatter, shared, groups, invocations);
        encoder.copyBufferToBuffer(shared[6], 0, readback, 0, slots * 4);
        encoder.copyBufferToBuffer(shared[5], 0, readback, slots * 4, caps.length * 4);
        if (coherent) {
          encoder.copyBufferToBuffer(shared[14], 0, readback, (slots + caps.length) * 4, metadataWords * 4);
        }
        device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const data = new Uint32Array(readback.getMappedRange());
        const tiles = caps.map((cap, tile) => ({
          packed: Array.from(data.subarray(offsets[tile], offsets[tile] + cap))
            .filter((key) => key !== sentinel).sort((a, b) => a - b),
          cursor: data[slots + tile],
        }));
        const metadata = coherent ? Array.from({ length: counts.length }, (_el, i) => {
          const start = slots + caps.length + i * 4;
          return Array.from(data.subarray(start, start + 4));
        }) : null;
        readback.unmap();
        return { tiles, metadata, setupAndReadbackMs: performance.now() - cpuStart };
      } finally {
        for (const buffer of allocated) buffer.destroy();
      }
    }

    const fixturesMeasured = [];
    for (const fixture of fixtures) {
      const packed = pack(fixture);
      const runs = [];
      for (const reverse of [false, true]) {
        runs.push({
          order: reverse ? 'reverse' : 'forward',
          stock: await run(fixture, packed, reverse, false),
          coherent: await run(fixture, packed, reverse, true),
        });
      }
      fixturesMeasured.push({ name: fixture.name, runs });
    }
    const error = await device.popErrorScope();
    if (error) throw new Error(error.message);
    device.destroy();
    return {
      adapter: { vendor: adapter.info.vendor, architecture: adapter.info.architecture, description: adapter.info.description },
      fixtures: fixturesMeasured,
    };
  }, { source, fixtures, bindings, sentinel, fixturePacker: packFixture.toString() });

  for (const [i, result] of measured.fixtures.entries()) {
    const fixture = fixtures[i];
    const oracleResult = expected[i];
    const ids = (tile) => tile.packed.map((key) => key & 0x7ffff);
    result.counts = oracleResult.counts;
    result.localUnderfill = oracleResult.metadata.map((meta) => meta[1] - meta[3]);
    result.coherenceDrops = fixture.caps.map((_cap, t) => (
      oracleResult.metadata[2 * t][3] + oracleResult.metadata[2 * t + 1][3] - oracleResult.retained[t].length
    ));
    for (const [j, run] of result.runs.entries()) {
      assert.deepEqual(run.coherent.metadata, oracleResult.metadata, fixture.name + ' decisions');
      assert.deepEqual(run.coherent.tiles.map((tile) => tile.packed), oracleResult.retained, fixture.name + ' keys');
      assert.deepEqual(run.coherent.tiles.map((tile) => tile.cursor), oracleResult.retained.map((keys) => keys.length));
      assert.deepEqual(run.stock.tiles.map((tile) => tile.cursor), fixture.caps.map((_cap, t) => (
        oracleResult.stockEligible[2 * t] + oracleResult.stockEligible[2 * t + 1]
      )), fixture.name + ' stock eligible');
      if (fixture.stockWinners) assert.deepEqual(ids(run.stock.tiles[0]), [fixture.stockWinners[j]]);
      if (fixture.parity) assert.deepEqual(run.coherent.tiles, run.stock.tiles);
      if (fixture.crossing !== undefined) {
        const stock = run.stock.tiles.map((tile) => ids(tile).includes(fixture.crossing));
        const coherent = run.coherent.tiles.map((tile) => ids(tile).includes(fixture.crossing));
        if (fixture.stockCrossing) assert.deepEqual(stock, fixture.stockCrossing);
        assert(coherent.every((present) => present === coherent[0]));
        run.crossing = { slot: fixture.crossing, stock, coherent };
      }
      for (const arm of [run.stock, run.coherent]) {
        arm.tiles = arm.tiles.map((tile) => ({
          cursor: tile.cursor, retained: tile.packed.length, packedSha256: shaKeys(tile.packed),
          ...(fixture.rows ? { packed: tile.packed, slots: ids(tile) } : {}),
        }));
      }
    }
  }
  console.log(JSON.stringify({ executed: 'WebGPU', browser: browser.version(), sourceSha256, ...measured }, null, 2));
} finally {
  await browser?.close();
  await new Promise((resolve) => server.close(resolve));
}
