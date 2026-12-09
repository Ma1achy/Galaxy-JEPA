import {
  RADIATIVE_SPLAT_3D_FLOATS,
  type PersistentGalaxyState,
} from './types';

/** Serialise persistent 6-tuple galaxy state cleanly to compact JSON. */
export function serializeGalaxyState(state: PersistentGalaxyState): string {
  return JSON.stringify(state, null, 2);
}

/** Encode state into a shareable URL hash string. */
export function encodeStateToHash(state: PersistentGalaxyState): string {
  const bytes = new TextEncoder().encode(JSON.stringify(state));
  let bin = '';
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i] ?? 0);
  }
  return '#state=' + btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

/** Decode state from a URL hash string (returns null if invalid/absent). */
export function decodeStateFromHash(hash: string): PersistentGalaxyState | null {
  if (!hash.startsWith('#state=')) return null;
  try {
    const b64 = hash.slice(7).replace(/-/g, '+').replace(/_/g, '/');
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const parsed = JSON.parse(new TextDecoder().decode(bytes)) as PersistentGalaxyState;
    return parsed?.version === 'galaxy-jepa-s0-v1' ? parsed : null;
  } catch {
    return null;
  }
}

/**
 * Export standard binary little-endian 3DGS `.ply` file (compatible with Blender / SuperSplat /
 * antimatter15 / standard 3D Gaussian Splatting viewers).
 */
export function exportSplatsToPly(splats: Float32Array, count: number): Uint8Array<ArrayBuffer> {
  const header = [
    'ply',
    'format binary_little_endian 1.0',
    `element vertex ${count}`,
    'property float x',
    'property float y',
    'property float z',
    'property float f_dc_0',
    'property float f_dc_1',
    'property float f_dc_2',
    'property float opacity',
    'property float scale_0',
    'property float scale_1',
    'property float scale_2',
    'property float rot_0',
    'property float rot_1',
    'property float rot_2',
    'property float rot_3',
    'end_header\n',
  ].join('\n');

  const headerBytes = new TextEncoder().encode(header);
  const floatsPerVertex = 14;
  const bodyBytes = count * floatsPerVertex * 4;
  const out = new Uint8Array(new ArrayBuffer(headerBytes.length + bodyBytes));
  out.set(headerBytes, 0);
  const view = new DataView(out.buffer, headerBytes.length);

  for (let i = 0; i < count; i++) {
    const s = i * RADIATIVE_SPLAT_3D_FLOATS;
    const off = i * floatsPerVertex * 4;
    const x = splats[s + 0] ?? 0;
    const y = splats[s + 1] ?? 0;
    const z = splats[s + 2] ?? 0;
    const sx = Math.log(Math.max(splats[s + 4] ?? 0.05, 1e-4));
    const sy = Math.log(Math.max(splats[s + 5] ?? 0.05, 1e-4));
    const sz = Math.log(Math.max(splats[s + 6] ?? 0.05, 1e-4));
    const qx = splats[s + 8] ?? 0;
    const qy = splats[s + 9] ?? 0;
    const qz = splats[s + 10] ?? 0;
    const qw = splats[s + 11] ?? 1;
    const logAmp = splats[s + 12] ?? 0;
    const lum = Math.min(Math.max(logAmp > 20 ? logAmp : Math.log1p(Math.exp(logAmp)), 0.01), 10);
    const dc = (Math.min(lum * 0.35, 1.0) - 0.5) / 0.28209479;

    view.setFloat32(off + 0, x, true);
    view.setFloat32(off + 4, y, true);
    view.setFloat32(off + 8, z, true);
    view.setFloat32(off + 12, dc, true);
    view.setFloat32(off + 16, dc, true);
    view.setFloat32(off + 20, dc, true);
    view.setFloat32(off + 24, 0.5, true); // logit opacity
    view.setFloat32(off + 28, sx, true);
    view.setFloat32(off + 32, sy, true);
    view.setFloat32(off + 36, sz, true);
    view.setFloat32(off + 40, qw, true); // standard 3DGS PLY orders rot as (w, x, y, z)
    view.setFloat32(off + 44, qx, true);
    view.setFloat32(off + 48, qy, true);
    view.setFloat32(off + 52, qz, true);
  }
  return out;
}

/**
 * Export compact 32-byte-per-splat `.splat` format (popularised by antimatter15/splat).
 */
export function exportSplatsToDotSplat(splats: Float32Array, count: number): Uint8Array<ArrayBuffer> {
  const bytesPerSplat = 32;
  const out = new Uint8Array(new ArrayBuffer(count * bytesPerSplat));
  const dv = new DataView(out.buffer);
  for (let i = 0; i < count; i++) {
    const s = i * RADIATIVE_SPLAT_3D_FLOATS;
    const o = i * bytesPerSplat;
    dv.setFloat32(o + 0, splats[s + 0] ?? 0, true);
    dv.setFloat32(o + 4, splats[s + 1] ?? 0, true);
    dv.setFloat32(o + 8, splats[s + 2] ?? 0, true);
    dv.setFloat32(o + 12, splats[s + 4] ?? 0.05, true);
    dv.setFloat32(o + 16, splats[s + 5] ?? 0.05, true);
    dv.setFloat32(o + 20, splats[s + 6] ?? 0.05, true);
    out[o + 24] = 220;
    out[o + 25] = 210;
    out[o + 26] = 240;
    out[o + 27] = 160;
    // Quantised quaternion (w, x, y, z) in [0, 255]
    out[o + 28] = Math.round(((splats[s + 11] ?? 1) * 0.5 + 0.5) * 255);
    out[o + 29] = Math.round(((splats[s + 8] ?? 0) * 0.5 + 0.5) * 255);
    out[o + 30] = Math.round(((splats[s + 9] ?? 0) * 0.5 + 0.5) * 255);
    out[o + 31] = Math.round(((splats[s + 10] ?? 0) * 0.5 + 0.5) * 255);
  }
  return out;
}
