import { createHash } from 'node:crypto';
import { findScenario } from '../../web/src/photometric/presets';
import { generateProceduralSplats } from '../../web/src/photometric/procedural';
import { spiralArmAngleAtR } from '../../web/src/photometric/subsystems/galaxy-field';
import { hubBySeedId } from '../../web/src/photometric/subsystems/centroid-trace';
import { RADIATIVE_SPLAT_3D_FLOATS as stride, SplatArchetype, SplatComponent } from '../../web/src/photometric/types';
import table from '../../web/src/photometric/default_sed_v2.json';

const standard = findScenario('spiral').params;
const halpha = table.bands['hst.wfc3.f657n'].star_neb_delta_by_z[0]!;
const ages = table.grids.log10_age_yr;
const metall = table.grids.log10_z_solar;

function half(word: number): number {
  const exp = (word >>> 10) & 31;
  const m = word & 1023;
  if (exp === 31) throw new Error('Non-finite packed spectrum');
  return (word & 0x8000 ? -1 : 1) * (exp ? (1024 + m) * 2 ** (exp - 25) : m * 2 ** -24);
}
function interval(grid: number[], x: number): [number, number] {
  let i = 0;
  while (i < grid.length - 2 && x > grid[i + 1]!) i++;
  return [i, Math.max(0, Math.min(1, (x - grid[i]!) / (grid[i + 1]! - grid[i]!)))];
}
function halphaProxy(age: number, z: number): number {
  const [i, f] = interval(metall, z);
  const [j, t] = interval(ages, age);
  return (1-f) * ((1-t) * halpha[i]![j]! + t * halpha[i]![j+1]!) +
    f * ((1-t) * halpha[i+1]![j]! + t * halpha[i+1]![j+1]!);
}

for (const seed of [628,7,941]) {
  hubBySeedId.clear();
  const model = generateProceduralSplats({ ...standard, seed });
  const c = model.structureCtx;
  const values = model.splats;
  const words = new Uint32Array(values.buffer, values.byteOffset, values.length);
  const rows = [];
  const excludedByComponent: Record<string, number> = {};
  for (let i = 0; i < values.length; i += stride) {
    const pop = words[i + 3]!;
    const archetype = (pop >>> 20) & 7;
    const component = (pop >>> 8) & 15;
    const id = words[i + 15]!;
    if (component === SplatComponent.CLUMP && archetype !== SplatArchetype.STAR_CLUSTER && archetype !== SplatArchetype.HII_NEBULA) {
      const key = `clump_archetype_${archetype}`;
      excludedByComponent[key] = (excludedByComponent[key] ?? 0) + 1;
    }
    const kind = archetype === SplatArchetype.HII_NEBULA && component === SplatComponent.CLUMP
      ? 'hii' : archetype === SplatArchetype.STAR_CLUSTER && component === SplatComponent.CLUMP && id >= 80000
        ? 'ob' : archetype === SplatArchetype.STAR_CLUSTER ? 'other_cluster' : null;
    if (kind === null) continue;
    const x = values[i]!, y = values[i+1]!;
    const r = Math.hypot(x, y);
    const phi = Math.atan2(y,x);
    const params = words[i + 13]!;
    const age = half(params & 65535), z = half(params >>> 16);
    const logAmp = values[i+12]!;
    const lr = logAmp > 20 ? logAmp : Math.log1p(Math.exp(logAmp));
    const halo = Math.max(values[i+4]!, values[i+5]!);
    rows.push({ kind, id, x, y, z: values[i+2]!, r, phi, age, lr, halo,
      sigmas: Array.from(values.subarray(i+4, i+7)), q: Array.from(values.subarray(i+8, i+12)), hub: hubBySeedId.get(id) ?? null,
      nebularF657N: lr * Math.max(0, Math.min(1, values[i+7]!)) * halphaProxy(age, z) });
  }
  const armSamples = c.arms.map((_, k) => Array.from({length: 801}, (_, i) => {
    const r = 0.70 + 1.74 * i / 800;
    return [r, spiralArmAngleAtR(c, k, r)];
  }));
  const hubs = c.sfComplexes.map(h => ({ r: h.rShock, phi: h.phiShock, sx: h.radius }));
  console.log(JSON.stringify({ seed, packedHash: createHash('sha256').update(new Uint8Array(values.buffer, values.byteOffset, values.byteLength)).digest('hex'), rows, armSamples, hubs, excludedByComponent }));
}
