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
  ProjectedSplat2D: 48,
  ObsUniform: 256,
  RosseSample: 32,
};

const files = collectWgsl(shadersRoot);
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
    console.log(`OK  ${rel}  [${eps.join(', ') || 'library'}]`);
  } catch (err) {
    failed++;
    console.error(`ERR ${rel}: ${err instanceof Error ? err.message : String(err)}`);
  }
}

if (failed > 0) {
  process.exit(1);
}
console.log(`Validated ${files.length} WGSL files with 0 errors.`);
