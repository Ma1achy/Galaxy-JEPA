import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';

const web = path.resolve(process.argv[2] ?? 'web');
const require = createRequire(path.join(web, 'package.json'));
const { chromium } = require('@playwright/test');
const source = [
  'shaders/photometric/splat-types.wgsl',
  'rosse-core/rng.wgsl',
  'shaders/photometric/splat-lod.wgsl',
].map((name) => fs.readFileSync(path.join(web, 'src', name), 'utf8')).join('\n');

const server = http.createServer((_request, response) => {
  response.setHeader('Content-Type', 'text/html');
  response.end('<!DOCTYPE html><title>GS-19 carrier fixture</title>');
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
  const keys = [0x7f800001, 0xff802342];
  const actual = await page.evaluate(async ({ source, keys }) => {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) throw new Error('WebGPU adapter unavailable');
    const device = await adapter.requestDevice();
    device.pushErrorScope('validation');
    const shader = device.createShaderModule({ code: source });
    const errors = (await shader.getCompilationInfo()).messages.filter((m) => m.type === 'error');
    if (errors.length) throw new Error(errors.map((m) => m.lineNum + ': ' + m.message).join('\n'));
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: shader, entryPoint: 'main' } });
    const packed = new ArrayBuffer((2 + 8) * 64);
    const numeric = new Float32Array(packed);
    const integer = new Uint32Array(packed);
    for (const [i, key] of keys.entries()) {
      numeric.set([0.5, -0.3, 0.1, 0, 0.12, 0.12, 0.12, 0, 0, 0, 0, 1, 0], 16 * i);
      integer[16 * i + 3] = 0x0409;
      integer[16 * i + 13] = 0xb8004800;
      integer[16 * i + 14] = 0x34008000;
      integer[16 * i + 15] = key;
    }
    const uniforms = new ArrayBuffer(32);
    new Uint32Array(uniforms).set([42, 2, 2, 8]);
    new Float32Array(uniforms)[4] = 0.3;
    const tasks = Uint32Array.from(keys.flatMap((key, i) => [i, 4 * i, key, 1]));
    const upload = (data, usage) => {
      const b = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.COPY_DST | usage });
      device.queue.writeBuffer(b, 0, data);
      return b;
    };
    const storage = GPUBufferUsage.STORAGE;
    const splats = upload(packed, storage | GPUBufferUsage.COPY_SRC);
    const cfg = upload(uniforms, GPUBufferUsage.UNIFORM);
    const queue = upload(tasks.buffer, storage);
    const readback = device.createBuffer({ size: packed.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [cfg, queue, splats].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(splats, 0, readback, 0, packed.byteLength);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(readback.getMappedRange());
    const result = {
      adapter: adapter.info.architecture,
      seeds: Array.from({ length: 10 }, (_unused, i) => words[16 * i + 15]),
      spectra: Array.from({ length: 10 }, (_unused, i) => [words[16 * i + 13], words[16 * i + 14]]),
    };
    readback.unmap();
    const error = await device.popErrorScope();
    if (error) throw new Error(error.message);
    device.destroy();
    return result;
  }, { source, keys });
  const expected = keys.concat(keys.flatMap((key) =>
    [0, 1, 2, 3].map((j) => (key ^ Math.imul(j, 2654435761)) >>> 0),
  ));
  assert.deepEqual(actual.seeds, expected);
  assert.deepEqual(actual.spectra, Array.from({ length: 10 }, () => [0xb8004800, 0x34008000]));
  console.log(JSON.stringify({
    executed: 'WebGPU LOD write + raw buffer readback',
    browser: browser.version(), sourceSha256: createHash('sha256').update(source).digest('hex'),
    expected, ...actual,
  }, null, 2));
} finally {
  await browser?.close();
  await new Promise((resolve) => server.close(resolve));
}
