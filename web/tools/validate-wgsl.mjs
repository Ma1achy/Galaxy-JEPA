import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { WgslReflect } from 'wgsl_reflect/wgsl_reflect.module.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const shadersRoot = path.resolve(__dirname, '../src/shaders');

function resolveImports(filePath, seen = new Set()) {
  const abs = path.resolve(filePath);
  if (seen.has(abs)) return '';
  seen.add(abs);
  const src = fs.readFileSync(abs, 'utf8');
  return src.replace(/^\/\/\s*#import\s+(.+)$/gm, (_m, rel) => {
    const target = path.resolve(path.dirname(abs), rel.trim());
    return resolveImports(target, seen);
  });
}

function collectWgsl(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...collectWgsl(p));
    else if (entry.name.endsWith('.wgsl')) out.push(p);
  }
  return out.sort();
}

const EXPECTED_STRUCT_SIZES = {
  RadiativeSplat3D: 64,
  SplatResidual: 64,
  ProjectedSplat2D: 64,
  ObsUniform: 256,
  RosseSample: 32,
};

const args = process.argv.slice(2);
if (args.some((arg) => arg.startsWith('-') && arg !== '--native')) {
  console.error('Usage: node tools/validate-wgsl.mjs [--native] [shader.wgsl ...]');
  process.exit(2);
}
const requestedFiles = args.filter((arg) => arg !== '--native');
const files = requestedFiles.length ? requestedFiles.map((file) => path.resolve(file)) : collectWgsl(shadersRoot);
const native = args.includes('--native');
const modules = [];
let failed = 0;
for (const f of files) {
  const rel = path.relative(shadersRoot, f);
  try {
    const code = resolveImports(f);
    const reflect = new WgslReflect(code);
    for (const s of reflect.structs) {
      if (s.name in EXPECTED_STRUCT_SIZES && s.size !== EXPECTED_STRUCT_SIZES[s.name]) {
        throw new Error(
          `Struct ${s.name} size mismatch: WGSL=${s.size}B, expected=${EXPECTED_STRUCT_SIZES[s.name]}B`,
        );
      }
    }
    const eps = [
      ...reflect.entry.compute.map((e) => `compute:${e.name}`),
      ...reflect.entry.vertex.map((e) => `vertex:${e.name}`),
      ...reflect.entry.fragment.map((e) => `fragment:${e.name}`),
    ];
    if (native) modules.push({ label: rel, code });
    console.log(`OK  ${rel}  [${eps.join(', ') || 'library'}]`);
  } catch (err) {
    failed++;
    console.error(`ERR ${rel}: ${err instanceof Error ? err.message : String(err)}`);
  }
}

if (native && modules.length) {
  const { chromium } = await import('@playwright/test');
  const browser = await chromium.launch({
    channel: 'chrome',
    headless: true,
    timeout: 30_000,
    args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
  });
  let deadline;
  try {
    const page = await browser.newPage();
    const url = 'http://localhost/shader-validation';
    await page.route(url, (route) => route.fulfill({ contentType: 'text/html', body: '<!doctype html>' }));
    await page.goto(url);
    const compilationCheck = page.evaluate(async (sources) => {
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) throw new Error('No WebGPU adapter available for native shader validation');
      const device = await adapter.requestDevice();
      try {
        const results = [];
        for (const { label, code } of sources) {
          device.pushErrorScope('validation');
          const module = device.createShaderModule({ label, code });
          const compilation = await module.getCompilationInfo();
          const validationError = await device.popErrorScope();
          const errors = compilation.messages
            .filter((message) => message.type === 'error')
            .map((message) => `${message.lineNum}:${message.linePos} ${message.message}`);
          if (!errors.length && validationError) errors.push(validationError.message);
          results.push({ label, errors });
        }
        return results;
      } finally {
        device.destroy();
      }
    }, modules);
    const timeout = new Promise((_, reject) => {
      deadline = setTimeout(() => reject(new Error('Native shader validation timed out after 30 seconds')), 30_000);
    });
    const report = await Promise.race([compilationCheck, timeout]);
    for (const { label, errors } of report) {
      if (errors.length) {
        failed++;
        for (const error of errors) console.error(`ERR native ${label}: ${error}`);
      } else {
        console.log(`OK  native ${label}`);
      }
    }
  } finally {
    clearTimeout(deadline);
    await browser.close();
  }
}

if (failed > 0) {
  process.exit(1);
}
console.log(`Validated ${files.length} WGSL files with 0 errors.`);
