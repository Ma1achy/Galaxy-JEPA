/**
 * L0 -> L2 (and configurable L3) 4-Ary Tetrahedral Splat Hierarchy + Morton 64-Splat AABB Bricks.
 *
 * - Naming: 4-ary splat hierarchy (4 tetrahedral children per split; NOT an 8-child octree).
 * - Node keys: single 24-bit `u32` `((rootIdx & 0xffff) << 8) | ((level & 0x3) << 6) | path6`.
 * - Hash table: pre-allocated `Uint32Array` power-of-two linear-probing table (zero `BigInt`,
 *   zero per-frame JS `Map` or string allocations).
 * - Pool: `16,384` child splats (`4,096` blocks of 4 children = `1.00 MiB` at `64 B/splat`),
 *   with `blockPinFrame` preventing eviction of active parents during `L0 -> L1 -> L2/L3` traversal.
 */

import {
  cameraFocalPx,
  cameraRefOrigin,
  cameraRotationMatrix,
  cameraScalePx,
  type CameraState,
} from '../rosse-core/camera';
import { randF32 } from '../rosse-core/rng';
import { STREAM_PHOTO_LOD } from '../rosse-core/streams';
import {
  RADIATIVE_SPLAT_3D_FLOATS,
  SplatComponent,
  SplatFlags,
  SplatProvenance,
  u32BitsAsF32,
} from './types';

const EMPTY_KEY = 0xffffffff;
const TOMBSTONE_KEY = 0xfffffffe;
const INV_SQRT3 = 0.5773502691896258;
const ORTHO_TET: readonly [number, number, number][] = [
  [INV_SQRT3, INV_SQRT3, INV_SQRT3],
  [INV_SQRT3, -INV_SQRT3, -INV_SQRT3],
  [-INV_SQRT3, INV_SQRT3, -INV_SQRT3],
  [-INV_SQRT3, -INV_SQRT3, INV_SQRT3],
];

export interface HierarchyStats {
  activeL0: number;
  activeL1: number;
  activeL2: number;
  activeL3?: number;
  residentBlocks: number;
  maxBlocks: number;
  cacheHits: number;
  cacheMisses: number;
  spawnsThisFrame: number;
  visibleBricks: number;
  culledBricks: number;
}

/** Matches WGSL `SpawnTask` (16 bytes = 4 x u32). */
export interface SpawnTaskGpu {
  parentGlobalIndex: number;
  childSlotBase: number;
  key32: number;
  childLevel: number;
}

export interface MortonBrick {
  indices: Uint32Array;
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  maxScale3D: number;
}

export interface BrickDebugEntry {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  visible: boolean;
  subdivided: boolean;
}

export interface HierarchyLinkDebug {
  px: number;
  py: number;
  pz: number;
  cx: number;
  cy: number;
  cz: number;
  childLevel: number;
  weight: number;
}

export interface ActiveSplatDebug {
  x: number;
  y: number;
  z: number;
  sx: number;
  sy: number;
  sz: number;
  qx: number;
  qy: number;
  qz: number;
  qw: number;
  component: number;
  level: number;
  isDustEmit: boolean;
  isFgStar: boolean;
  weight: number;
}

export interface HierarchyDebugSnapshot {
  bricks: BrickDebugEntry[];
  links: HierarchyLinkDebug[];
  activeSplats: ActiveSplatDebug[];
}

/** 10-bit per-axis 30-bit 3D Morton spatial code for grouping L0 splats into locality bricks. */
export function morton3D(x: number, y: number, z: number, boundsXy = 4.5, boundsZ = 0.6): number {
  const qx = Math.min(Math.max(Math.floor(((x / boundsXy) * 0.5 + 0.5) * 1023), 0), 1023);
  const qy = Math.min(Math.max(Math.floor(((y / boundsXy) * 0.5 + 0.5) * 1023), 0), 1023);
  const qz = Math.min(Math.max(Math.floor(((z / boundsZ) * 0.5 + 0.5) * 1023), 0), 1023);
  const expand = (v: number): number => {
    let n = v & 0x3ff;
    n = (n | (n << 16)) & 0x30000ff;
    n = (n | (n << 8)) & 0x300f00f;
    n = (n | (n << 4)) & 0x30c30c3;
    n = (n | (n << 2)) & 0x9249249;
    return n >>> 0;
  };
  return (expand(qx) | (expand(qy) << 1) | (expand(qz) << 2)) >>> 0;
}

export function encodeNodeKey32(rootIdx: number, parentLevel: number, path6: number): number {
  return (((rootIdx & 0xffff) << 8) | ((parentLevel & 0x3) << 6) | (path6 & 0x3f)) >>> 0;
}

function hashU32(k: number, mask: number): number {
  let x = Math.imul(k ^ (k >>> 16), 0x7feb352d) >>> 0;
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b) >>> 0;
  return (x ^ (x >>> 16)) & mask;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.min(Math.max((x - e0) / Math.max(e1 - e0, 1e-6), 0), 1);
  return t * t * (3 - 2 * t);
}

function softplus(x: number): number {
  return x > 20 ? x : Math.log1p(Math.exp(x));
}

function invSoftplus(y: number): number {
  const ys = Math.max(y, 1e-6);
  return ys > 20 ? ys : Math.log(Math.expm1(ys));
}

function f32BitsToU32(v: number): number {
  const f = new Float32Array(1);
  const u = new Uint32Array(f.buffer);
  f[0] = v;
  return u[0] ?? 0;
}

export class FourArySplatHierarchy {
  maxLevel: number;
  readonly childPoolCapacity: number; // in child splats (multiple of 4)
  readonly maxBlocks: number;
  readonly hashCapacity: number; // power of two >= 2 * maxBlocks
  maxSpawnsPerFrame: number;
  rSplitPx: number;
  rFadePx: number;
  etaSpread: number;

  private readonly hashKeys: Uint32Array;
  private readonly hashBlocks: Uint32Array;
  private readonly blockKeys: Uint32Array;
  private readonly blockLastFrame: Uint32Array;
  private readonly blockPinFrame: Uint32Array;

  /** CPU geometry mirror of child_pool (16 floats per child splat) so L1 -> L2/L3 needs zero GPU readback. */
  private readonly cpuChildPool: Float32Array;

  private bricks: MortonBrick[] = [];
  private baseSplats: Float32Array = new Float32Array(0);
  private baseCount = 0;
  private seed = 7;
  private usedBlocks = 0;
  private highWaterBlock = 0;
  private frameCounter = 1;
  private lastDebugSnapshot: HierarchyDebugSnapshot | null = null;

  constructor(opts?: {
    maxLevel?: number;
    childPoolCapacity?: number;
    hashCapacity?: number;
    maxSpawnsPerFrame?: number;
    rSplitPx?: number;
    rFadePx?: number;
    etaSpread?: number;
  }) {
    this.maxLevel = Math.min(Math.max(opts?.maxLevel ?? 2, 0), 3);
    this.childPoolCapacity = Math.max(64, ((opts?.childPoolCapacity ?? 16384) >> 2) << 2);
    this.maxBlocks = this.childPoolCapacity >> 2;
    let hc = 16;
    const minHc = Math.max(opts?.hashCapacity ?? 8192, this.maxBlocks * 2);
    while (hc < minHc) hc <<= 1;
    this.hashCapacity = hc;
    this.maxSpawnsPerFrame = opts?.maxSpawnsPerFrame ?? 128;
    this.rSplitPx = opts?.rSplitPx ?? 6.0;
    this.rFadePx = opts?.rFadePx ?? 14.0;
    this.etaSpread = Math.min(Math.max(opts?.etaSpread ?? 0.58, 0.2), 0.8);

    this.hashKeys = new Uint32Array(this.hashCapacity);
    this.hashBlocks = new Uint32Array(this.hashCapacity);
    this.blockKeys = new Uint32Array(this.maxBlocks);
    this.blockLastFrame = new Uint32Array(this.maxBlocks);
    this.blockPinFrame = new Uint32Array(this.maxBlocks);
    this.cpuChildPool = new Float32Array(this.childPoolCapacity * RADIATIVE_SPLAT_3D_FLOATS);
    this.clearCache();
  }

  /** Update hierarchy runtime parameters from the Dev GUI; flushes cache if `etaSpread` changes. */
  setRuntimeConfig(cfg: {
    maxLevel?: number;
    rSplitPx?: number;
    rFadePx?: number;
    etaSpread?: number;
    maxSpawnsPerFrame?: number;
  }): void {
    if (cfg.maxLevel !== undefined) {
      this.maxLevel = Math.min(Math.max(Math.round(cfg.maxLevel), 0), 3);
    }
    if (cfg.rSplitPx !== undefined) {
      this.rSplitPx = Math.max(cfg.rSplitPx, 1.5);
    }
    if (cfg.rFadePx !== undefined) {
      this.rFadePx = Math.max(cfg.rFadePx, this.rSplitPx + 1.0);
    }
    if (cfg.maxSpawnsPerFrame !== undefined) {
      this.maxSpawnsPerFrame = Math.max(16, Math.round(cfg.maxSpawnsPerFrame));
    }
    if (cfg.etaSpread !== undefined) {
      const nextEta = Math.min(Math.max(cfg.etaSpread, 0.2), 0.8);
      if (Math.abs(nextEta - this.etaSpread) > 1e-4) {
        this.etaSpread = nextEta;
        this.clearCache();
      }
    }
  }

  getDebugSnapshot(): HierarchyDebugSnapshot | null {
    return this.lastDebugSnapshot;
  }

  clearCache(): void {
    this.hashKeys.fill(EMPTY_KEY);
    this.hashBlocks.fill(0);
    this.blockKeys.fill(EMPTY_KEY);
    this.blockLastFrame.fill(0);
    this.blockPinFrame.fill(0);
    this.usedBlocks = 0;
    this.highWaterBlock = 0;
    this.lastDebugSnapshot = null;
  }

  /** Build Morton-ordered 64-splat AABB bricks once whenever the L0 galaxy model rebuilds. */
  setBaseScene(splats: Float32Array, count: number, seed: number, brickSize = 64): void {
    this.clearCache();
    this.baseSplats = splats;
    this.baseCount = count;
    this.seed = seed >>> 0;
    this.bricks = [];
    if (count <= 0) return;

    const pairs = new Array<{ idx: number; code: number }>(count);
    for (let i = 0; i < count; i++) {
      const o = i * 16;
      pairs[i] = {
        idx: i,
        code: morton3D(splats[o] ?? 0, splats[o + 1] ?? 0, splats[o + 2] ?? 0),
      };
    }
    pairs.sort((a, b) => a.code - b.code);

    for (let start = 0; start < count; start += brickSize) {
      const end = Math.min(start + brickSize, count);
      const indices = new Uint32Array(end - start);
      let minX = Infinity;
      let minY = Infinity;
      let minZ = Infinity;
      let maxX = -Infinity;
      let maxY = -Infinity;
      let maxZ = -Infinity;
      let maxS = 0;
      for (let k = start; k < end; k++) {
        const idx = pairs[k]!.idx;
        indices[k - start] = idx;
        const o = idx * 16;
        const x = splats[o] ?? 0;
        const y = splats[o + 1] ?? 0;
        const z = splats[o + 2] ?? 0;
        const sx = splats[o + 4] ?? 0;
        const sy = splats[o + 5] ?? 0;
        const sz = splats[o + 6] ?? 0;
        const sMax = Math.max(sx, sy, sz);
        if (sMax > maxS) maxS = sMax;
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (z < minZ) minZ = z;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
        if (z > maxZ) maxZ = z;
      }
      this.bricks.push({ indices, minX, minY, minZ, maxX, maxY, maxZ, maxScale3D: maxS });
    }
  }

  private lookupBlock(key32: number): number {
    const mask = this.hashCapacity - 1;
    let slot = hashU32(key32, mask);
    for (let probe = 0; probe < this.hashCapacity; probe++) {
      const k = this.hashKeys[slot] ?? EMPTY_KEY;
      if (k === EMPTY_KEY) return -1;
      if (k === key32) return this.hashBlocks[slot] ?? 0;
      slot = (slot + 1) & mask;
    }
    return -1;
  }

  private insertHash(key32: number, blockIdx: number): void {
    const mask = this.hashCapacity - 1;
    let slot = hashU32(key32, mask);
    let firstTomb = -1;
    for (let probe = 0; probe < this.hashCapacity; probe++) {
      const k = this.hashKeys[slot] ?? EMPTY_KEY;
      if (k === EMPTY_KEY) {
        const target = firstTomb >= 0 ? firstTomb : slot;
        this.hashKeys[target] = key32;
        this.hashBlocks[target] = blockIdx;
        return;
      }
      if (k === TOMBSTONE_KEY && firstTomb < 0) firstTomb = slot;
      if (k === key32) {
        this.hashBlocks[slot] = blockIdx;
        return;
      }
      slot = (slot + 1) & mask;
    }
  }

  private removeHash(key32: number): void {
    const mask = this.hashCapacity - 1;
    let slot = hashU32(key32, mask);
    for (let probe = 0; probe < this.hashCapacity; probe++) {
      const k = this.hashKeys[slot] ?? EMPTY_KEY;
      if (k === EMPTY_KEY) return;
      if (k === key32) {
        this.hashKeys[slot] = TOMBSTONE_KEY;
        return;
      }
      slot = (slot + 1) & mask;
    }
  }

  private allocateBlock(key32: number, frameId: number): number {
    if (this.highWaterBlock < this.maxBlocks) {
      const b = this.highWaterBlock++;
      this.usedBlocks++;
      this.blockKeys[b] = key32;
      this.blockLastFrame[b] = frameId;
      this.blockPinFrame[b] = frameId;
      this.insertHash(key32, b);
      return b;
    }

    let bestBlock = -1;
    let oldestFrame = 0xffffffff;
    for (let b = 0; b < this.maxBlocks; b++) {
      if (this.blockPinFrame[b] === frameId) continue;
      const lf = this.blockLastFrame[b] ?? 0;
      if (lf < oldestFrame) {
        oldestFrame = lf;
        bestBlock = b;
      }
    }
    if (bestBlock < 0) return -1;

    const oldKey = this.blockKeys[bestBlock] ?? EMPTY_KEY;
    if (oldKey !== EMPTY_KEY) this.removeHash(oldKey);
    this.blockKeys[bestBlock] = key32;
    this.blockLastFrame[bestBlock] = frameId;
    this.blockPinFrame[bestBlock] = frameId;
    this.insertHash(key32, bestBlock);
    return bestBlock;
  }

  /** CPU mirror of WGSL `synthesize_child_splat` so L1 -> L2/L3 needs zero GPU->CPU readback. */
  private synthesizeCpuMirror(
    parentBuf: Float32Array,
    parentOffsetFloats: number,
    parentGlobalIdx: number,
    childSlotBase: number,
    key32: number,
    childLevel: number,
  ): void {
    const px = parentBuf[parentOffsetFloats + 0] ?? 0;
    const py = parentBuf[parentOffsetFloats + 1] ?? 0;
    const pz = parentBuf[parentOffsetFloats + 2] ?? 0;
    const popU = f32BitsToU32(parentBuf[parentOffsetFloats + 3] ?? 0);
    const sx = parentBuf[parentOffsetFloats + 4] ?? 0.05;
    const sy = parentBuf[parentOffsetFloats + 5] ?? 0.05;
    const sz = parentBuf[parentOffsetFloats + 6] ?? 0.05;
    const dn = parentBuf[parentOffsetFloats + 7] ?? 0;
    const qx = parentBuf[parentOffsetFloats + 8] ?? 0;
    const qy = parentBuf[parentOffsetFloats + 9] ?? 0;
    const qz = parentBuf[parentOffsetFloats + 10] ?? 0;
    const qw = parentBuf[parentOffsetFloats + 11] ?? 1;
    const logAmp = parentBuf[parentOffsetFloats + 12] ?? 0;
    const uPack0 = parentBuf[parentOffsetFloats + 13] ?? 0;
    const uPack1 = parentBuf[parentOffsetFloats + 14] ?? 0;

    const clsId = popU & 0xff;
    const comp = (popU >>> 8) & 0xf;
    const lvlBits = (Math.min(childLevel, 3) & 0x3) << 18;
    const childPopBits =
      ((popU & ~((0x3 << 12) | (0x3 << 18))) |
        (SplatProvenance.PROCEDURAL_SUB_PSF_LOD << 12) |
        lvlBits) >>>
      0;
    const childPopF32 = u32BitsAsF32(childPopBits);

    const qNorm = Math.max(Math.hypot(qx, qy, qz, qw), 1e-8);
    const x = qx / qNorm;
    const y = qy / qNorm;
    const z = qz / qNorm;
    const w = qw / qNorm;
    const r00 = 1 - 2 * (y * y + z * z);
    const r01 = 2 * (x * y - w * z);
    const r02 = 2 * (x * z + w * y);
    const r10 = 2 * (x * y + w * z);
    const r11 = 1 - 2 * (x * x + z * z);
    const r12 = 2 * (y * z - w * x);
    const r20 = 2 * (x * z - w * y);
    const r21 = 2 * (y * z + w * x);
    const r22 = 1 - 2 * (x * x + y * y);

    const phi = 2 * Math.PI * randF32(this.seed, STREAM_PHOTO_LOD, key32, 0);
    const cp = Math.cos(phi);
    const sp = Math.sin(phi);
    const sqEta = Math.sqrt(this.etaSpread);
    const sqRem = Math.sqrt(1 - this.etaSpread);

    const cVar =
      comp === SplatComponent.CLUMP
        ? 0.85
        : comp === SplatComponent.DISC || comp === SplatComponent.RING
          ? clsId === 1
            ? 0.4
            : 0.15
          : 0.0;

    const shares = [0, 0, 0, 0];
    let wSum = 0;
    for (let j = 0; j < 4; j++) {
      const rw = 1 + cVar * (randF32(this.seed, STREAM_PHOTO_LOD, key32, 1 + j) - 0.5);
      shares[j] = rw;
      wSum += rw;
    }
    for (let j = 0; j < 4; j++) shares[j] = (shares[j] ?? 0.25) / wSum;

    const dGalX = [0, 0, 0, 0];
    const dGalY = [0, 0, 0, 0];
    const dGalZ = [0, 0, 0, 0];
    let meanX = 0;
    let meanY = 0;
    let meanZ = 0;

    for (let j = 0; j < 4; j++) {
      const t = ORTHO_TET[j]!;
      const lx = (t[0] * cp - t[1] * sp) * sx * sqEta;
      const ly = (t[0] * sp + t[1] * cp) * sy * sqEta;
      const lz = t[2] * sz * sqEta;
      const gx = r00 * lx + r01 * ly + r02 * lz;
      const gy = r10 * lx + r11 * ly + r12 * lz;
      const gz = r20 * lx + r21 * ly + r22 * lz;
      dGalX[j] = gx;
      dGalY[j] = gy;
      dGalZ[j] = gz;
      const sh = shares[j] ?? 0.25;
      meanX += sh * gx;
      meanY += sh * gy;
      meanZ += sh * gz;
    }

    const lParent = softplus(logAmp);
    for (let j = 0; j < 4; j++) {
      const dst = (childSlotBase + j) * 16;
      this.cpuChildPool[dst + 0] = px + (dGalX[j] ?? 0) - meanX;
      this.cpuChildPool[dst + 1] = py + (dGalY[j] ?? 0) - meanY;
      this.cpuChildPool[dst + 2] = pz + (dGalZ[j] ?? 0) - meanZ;
      this.cpuChildPool[dst + 3] = childPopF32;
      this.cpuChildPool[dst + 4] = sx * sqRem;
      this.cpuChildPool[dst + 5] = sy * sqRem;
      this.cpuChildPool[dst + 6] = sz * sqRem;
      this.cpuChildPool[dst + 7] = dn;
      this.cpuChildPool[dst + 8] = qx;
      this.cpuChildPool[dst + 9] = qy;
      this.cpuChildPool[dst + 10] = qz;
      this.cpuChildPool[dst + 11] = qw;
      this.cpuChildPool[dst + 12] = invSoftplus(lParent * (shares[j] ?? 0.25));
      this.cpuChildPool[dst + 13] = uPack0;
      this.cpuChildPool[dst + 14] = uPack1;
      this.cpuChildPool[dst + 15] = u32BitsAsF32(parentGlobalIdx);
    }
  }

  /**
   * Evaluate active L0 -> L2/L3 weights and enqueue GPU child-synthesis tasks for `cam`.
   * Writes directly into caller-provided `lodWeightsOut` (`length >= baseCount + childPoolCapacity`).
   */
  update(
    cam: CameraState,
    lodWeightsOut: Float32Array,
    collectDebug = false,
  ): { tasks: SpawnTaskGpu[]; activeTotalSlots: number; stats: HierarchyStats } {
    const frameId = ++this.frameCounter;
    const nBase = this.baseCount;
    const totalCap = nBase + this.childPoolCapacity;
    lodWeightsOut.fill(0, 0, Math.min(lodWeightsOut.length, totalCap));

    const tasks: SpawnTaskGpu[] = [];
    let hits = 0;
    let misses = 0;
    let activeL0 = 0;
    let activeL1 = 0;
    let activeL2 = 0;
    let activeL3 = 0;
    let visibleBricks = 0;
    let culledBricks = 0;

    const dbgBricks: BrickDebugEntry[] = [];
    const dbgLinks: HierarchyLinkDebug[] = [];
    const dbgSplats: ActiveSplatDebug[] = [];

    if (nBase === 0) {
      this.lastDebugSnapshot = collectDebug
        ? { bricks: dbgBricks, links: dbgLinks, activeSplats: dbgSplats }
        : null;
      return {
        tasks,
        activeTotalSlots: 0,
        stats: {
          activeL0: 0,
          activeL1: 0,
          activeL2: 0,
          activeL3: 0,
          residentBlocks: 0,
          maxBlocks: this.maxBlocks,
          cacheHits: 0,
          cacheMisses: 0,
          spawnsThisFrame: 0,
          visibleBricks: 0,
          culledBricks: 0,
        },
      };
    }

    const recordDebugSplat = (buf: Float32Array, off: number, level: number, wVal: number): void => {
      if (!collectDebug || wVal <= 1e-4) return;
      const popU = f32BitsToU32(buf[off + 3] ?? 0);
      const comp = (popU >>> 8) & 0xf;
      const flags = (popU >>> 14) & 0x3ffff;
      dbgSplats.push({
        x: buf[off] ?? 0,
        y: buf[off + 1] ?? 0,
        z: buf[off + 2] ?? 0,
        sx: buf[off + 4] ?? 0.05,
        sy: buf[off + 5] ?? 0.05,
        sz: buf[off + 6] ?? 0.05,
        qx: buf[off + 8] ?? 0,
        qy: buf[off + 9] ?? 0,
        qz: buf[off + 10] ?? 0,
        qw: buf[off + 11] ?? 1,
        component: comp,
        level,
        isDustEmit: (flags & SplatFlags.IS_DUST_EMISSION) !== 0,
        isFgStar: (flags & SplatFlags.IS_FOREGROUND_STAR) !== 0,
        weight: wVal,
      });
    };

    if (this.maxLevel === 0) {
      lodWeightsOut.fill(1, 0, nBase);
      if (collectDebug) {
        for (const br of this.bricks) {
          dbgBricks.push({
            minX: br.minX,
            minY: br.minY,
            minZ: br.minZ,
            maxX: br.maxX,
            maxY: br.maxY,
            maxZ: br.maxZ,
            visible: true,
            subdivided: false,
          });
        }
        for (let i = 0; i < nBase; i++) {
          recordDebugSplat(this.baseSplats, i * 16, 0, 1.0);
        }
        this.lastDebugSnapshot = { bricks: dbgBricks, links: dbgLinks, activeSplats: dbgSplats };
      } else {
        this.lastDebugSnapshot = null;
      }
      return {
        tasks,
        activeTotalSlots: nBase,
        stats: {
          activeL0: nBase,
          activeL1: 0,
          activeL2: 0,
          activeL3: 0,
          residentBlocks: this.usedBlocks,
          maxBlocks: this.maxBlocks,
          cacheHits: 0,
          cacheMisses: 0,
          spawnsThisFrame: 0,
          visibleBricks: this.bricks.length,
          culledBricks: 0,
        },
      };
    }

    const rCam = cameraRotationMatrix(cam);
    const r00 = rCam[0] ?? 1;
    const r01 = rCam[1] ?? 0;
    const r02 = rCam[2] ?? 0;
    const r10 = rCam[3] ?? 0;
    const r11 = rCam[4] ?? 1;
    const r12 = rCam[5] ?? 0;
    const r20 = rCam[6] ?? 0;
    const r21 = rCam[7] ?? 0;
    const r22 = rCam[8] ?? 1;

    const isFly = cam.mode === 'fly';
    const refOrig = cameraRefOrigin(cam);
    const panX = refOrig[0] ?? 0;
    const panY = refOrig[1] ?? 0;
    const panZ = refOrig[2] ?? 0;
    const scalePx = cameraScalePx(cam);
    const focalPx = cameraFocalPx(cam);
    const nearClip = Math.max(cam.nearClip ?? 0.035, 0.02);
    const perspAbs = Math.abs(cam.persp);
    const cx = 0.5 * cam.width;
    const cy = 0.5 * cam.height;

    const effScaleAtZView = (zv: number): number => {
      if (isFly) {
        const depth = -zv;
        if (depth <= nearClip) return 0;
        return focalPx / depth;
      }
      const kp = perspAbs === 0 ? 1 : 1 / Math.max(1 - zv * perspAbs, 0.25);
      return scalePx * kp;
    };

    const projMajorRadiusPx = (buf: Float32Array, off: number): number => {
      const px = (buf[off] ?? 0) - panX;
      const py = (buf[off + 1] ?? 0) - panY;
      const pz = (buf[off + 2] ?? 0) - panZ;
      const zv = r20 * px + r21 * py + r22 * pz;
      const sEff = effScaleAtZView(zv);
      if (sEff <= 0) return 0;

      const sx = buf[off + 4] ?? 0.05;
      const sy = buf[off + 5] ?? 0.05;
      const sz = buf[off + 6] ?? 0.05;
      const qx = buf[off + 8] ?? 0;
      const qy = buf[off + 9] ?? 0;
      const qz = buf[off + 10] ?? 0;
      const qw = buf[off + 11] ?? 1;
      const qn = Math.max(Math.hypot(qx, qy, qz, qw), 1e-8);
      const x = qx / qn;
      const y = qy / qn;
      const z = qz / qn;
      const w = qw / qn;

      const q00 = 1 - 2 * (y * y + z * z);
      const q01 = 2 * (x * y - w * z);
      const q02 = 2 * (x * z + w * y);
      const q10 = 2 * (x * y + w * z);
      const q11 = 1 - 2 * (x * x + z * z);
      const q12 = 2 * (y * z - w * x);
      const q20 = 2 * (x * z - w * y);
      const q21 = 2 * (y * z + w * x);
      const q22 = 1 - 2 * (x * x + y * y);

      const m00 = (r00 * q00 + r01 * q10 + r02 * q20) * sx;
      const m01 = (r00 * q01 + r01 * q11 + r02 * q21) * sy;
      const m02 = (r00 * q02 + r01 * q12 + r02 * q22) * sz;
      const m10 = (r10 * q00 + r11 * q10 + r12 * q20) * sx;
      const m11 = (r10 * q01 + r11 * q11 + r12 * q21) * sy;
      const m12 = (r10 * q02 + r11 * q12 + r12 * q22) * sz;

      const s2 = sEff * sEff;
      const c00 = (m00 * m00 + m01 * m01 + m02 * m02) * s2;
      const c01 = (m00 * m10 + m01 * m11 + m02 * m12) * s2;
      const c11 = (m10 * m10 + m11 * m11 + m12 * m12) * s2;
      const tr = c00 + c11;
      const det = c00 * c11 - c01 * c01;
      const disc = Math.sqrt(Math.max(0.25 * tr * tr - det, 0));
      return Math.sqrt(Math.max(0.5 * tr + disc, 0));
    };

    const addLevelCount = (level: number): void => {
      if (level === 0) activeL0++;
      else if (level === 1) activeL1++;
      else if (level === 2) activeL2++;
      else activeL3++;
    };

    const visitNode = (
      rootIdx: number,
      level: number,
      path6: number,
      globalIdx: number,
      buf: Float32Array,
      off: number,
      wIn: number,
    ): void => {
      const popU = f32BitsToU32(buf[off + 3] ?? 0);
      const clsId = popU & 0xff;
      const comp = (popU >>> 8) & 0xf;
      const flags = (popU >>> 14) & 0x3ffff;
      const isFg = (flags & SplatFlags.IS_FOREGROUND_STAR) !== 0;
      const arch = (flags >>> 6) & 0x7;
      // In full-scale scenes (nBase >= 1000), skip splitting smooth zero-variance background envelopes
      // (Bulge, Halo, Bar, Shells, and old smooth clsId==0 disc sheets) so 100% of the 4-ary child pool
      // refines structured spiral arms, fractal dust clouds, H II nebulae, and star clusters without core pile-up.
      const isSmoothEnvelope =
        nBase >= 1000 &&
        arch === 0 &&
        (clsId === 0 ||
          comp === SplatComponent.BULGE ||
          comp === SplatComponent.HALO ||
          comp === SplatComponent.BAR);
      const rPx = isSmoothEnvelope ? 0 : projMajorRadiusPx(buf, off);

      if (
        isFg ||
        arch === 4 ||
        isSmoothEnvelope ||
        rootIdx >= 65535 ||
        level >= this.maxLevel ||
        rPx <= this.rSplitPx
      ) {
        lodWeightsOut[globalIdx] = wIn;
        if (wIn > 1e-6) {
          addLevelCount(level);
          recordDebugSplat(buf, off, level, wIn);
        }
        return;
      }

      const key32 = encodeNodeKey32(rootIdx, level, path6);
      let blockIdx = this.lookupBlock(key32);
      if (blockIdx >= 0) {
        hits++;
        this.blockLastFrame[blockIdx] = frameId;
        this.blockPinFrame[blockIdx] = frameId;
      } else {
        misses++;
        if (tasks.length < this.maxSpawnsPerFrame) {
          blockIdx = this.allocateBlock(key32, frameId);
          if (blockIdx >= 0) {
            const childSlotBase = blockIdx * 4;
            this.synthesizeCpuMirror(buf, off, globalIdx, childSlotBase, key32, level + 1);
            tasks.push({
              parentGlobalIndex: globalIdx,
              childSlotBase,
              key32,
              childLevel: level + 1,
            });
          }
        }
      }

      if (blockIdx < 0) {
        lodWeightsOut[globalIdx] = wIn;
        if (wIn > 1e-6) {
          addLevelCount(level);
          recordDebugSplat(buf, off, level, wIn);
        }
        return;
      }

      const alpha = smoothstep(this.rSplitPx, this.rFadePx, rPx);
      const wSelf = wIn * (1 - alpha);
      const wChild = wIn * alpha;
      lodWeightsOut[globalIdx] = wSelf;
      if (wSelf > 1e-6) {
        addLevelCount(level);
        recordDebugSplat(buf, off, level, wSelf);
      }

      const slotBase = blockIdx * 4;
      const px0 = buf[off] ?? 0;
      const py0 = buf[off + 1] ?? 0;
      const pz0 = buf[off + 2] ?? 0;
      for (let j = 0; j < 4; j++) {
        const childSlot = slotBase + j;
        const childGlobal = nBase + childSlot;
        const cOff = childSlot * 16;
        if (collectDebug && dbgLinks.length < 3200) {
          dbgLinks.push({
            px: px0,
            py: py0,
            pz: pz0,
            cx: this.cpuChildPool[cOff] ?? 0,
            cy: this.cpuChildPool[cOff + 1] ?? 0,
            cz: this.cpuChildPool[cOff + 2] ?? 0,
            childLevel: level + 1,
            weight: wChild,
          });
        }
        const nextPath = level > 0 ? (path6 << 2) | j : j;
        visitNode(
          rootIdx,
          level + 1,
          nextPath,
          childGlobal,
          this.cpuChildPool,
          cOff,
          wChild,
        );
      }
    };

    for (const br of this.bricks) {
      let sMinX = Infinity;
      let sMinY = Infinity;
      let sMaxX = -Infinity;
      let sMaxY = -Infinity;
      let zFront = -Infinity;
      let zBack = Infinity;
      let anyInFront = false;
      let anyBehind = false;

      const xs = [br.minX, br.maxX];
      const ys = [br.minY, br.maxY];
      const zs = [br.minZ, br.maxZ];
      for (const bx of xs) {
        for (const by of ys) {
          for (const bz of zs) {
            const dx = bx - panX;
            const dy = by - panY;
            const dz = bz - panZ;
            const xv = r00 * dx + r01 * dy + r02 * dz;
            const yv = r10 * dx + r11 * dy + r12 * dz;
            const zv = r20 * dx + r21 * dy + r22 * dz;
            if (zv > zFront) zFront = zv;
            if (zv < zBack) zBack = zv;
            if (isFly) {
              const depth = -zv;
              if (depth > nearClip) {
                anyInFront = true;
                const sEff = focalPx / depth;
                const sx = cx + xv * sEff;
                const sy = cy + yv * sEff;
                if (sx < sMinX) sMinX = sx;
                if (sy < sMinY) sMinY = sy;
                if (sx > sMaxX) sMaxX = sx;
                if (sy > sMaxY) sMaxY = sy;
              } else {
                anyBehind = true;
              }
            } else {
              anyInFront = true;
              const sEff = effScaleAtZView(zv);
              const sx = cx + xv * sEff;
              const sy = cy + yv * sEff;
              if (sx < sMinX) sMinX = sx;
              if (sy < sMinY) sMinY = sy;
              if (sx > sMaxX) sMaxX = sx;
              if (sy > sMaxY) sMaxY = sy;
            }
          }
        }
      }

      if (isFly && !anyInFront) {
        culledBricks++;
        if (collectDebug) {
          dbgBricks.push({
            minX: br.minX,
            minY: br.minY,
            minZ: br.minZ,
            maxX: br.maxX,
            maxY: br.maxY,
            maxZ: br.maxZ,
            visible: false,
            subdivided: false,
          });
        }
        continue;
      }

      // If brick straddles near plane in Fly Mode, treat as visible and candidate for subdivision
      const straddlesNear = isFly && anyBehind && anyInFront;
      const closestZView = isFly ? Math.min(zFront, -nearClip) : zFront;
      const sEffMax = effScaleAtZView(closestZView);
      const brickMaxRadPx = br.maxScale3D * sEffMax;
      const pad = Math.max(4.5 * brickMaxRadPx, 24);

      if (
        !straddlesNear &&
        (sMaxX + pad < 0 || sMinX - pad > cam.width || sMaxY + pad < 0 || sMinY - pad > cam.height)
      ) {
        culledBricks++;
        if (collectDebug) {
          dbgBricks.push({
            minX: br.minX,
            minY: br.minY,
            minZ: br.minZ,
            maxX: br.maxX,
            maxY: br.maxY,
            maxZ: br.maxZ,
            visible: false,
            subdivided: false,
          });
        }
        continue;
      }
      visibleBricks++;

      const canSkipSubdiv = !straddlesNear && brickMaxRadPx <= this.rSplitPx;
      if (collectDebug) {
        dbgBricks.push({
          minX: br.minX,
          minY: br.minY,
          minZ: br.minZ,
          maxX: br.maxX,
          maxY: br.maxY,
          maxZ: br.maxZ,
          visible: true,
          subdivided: !canSkipSubdiv,
        });
      }

      if (canSkipSubdiv) {
        for (let k = 0; k < br.indices.length; k++) {
          const idx = br.indices[k]!;
          lodWeightsOut[idx] = 1.0;
          activeL0++;
          recordDebugSplat(this.baseSplats, idx * 16, 0, 1.0);
        }
        continue;
      }

      for (let k = 0; k < br.indices.length; k++) {
        const idx = br.indices[k]!;
        visitNode(idx, 0, 0, idx, this.baseSplats, idx * 16, 1.0);
      }
    }

    this.lastDebugSnapshot = collectDebug
      ? { bricks: dbgBricks, links: dbgLinks, activeSplats: dbgSplats }
      : null;

    return {
      tasks,
      activeTotalSlots: nBase + this.highWaterBlock * 4,
      stats: {
        activeL0,
        activeL1,
        activeL2,
        activeL3,
        residentBlocks: this.usedBlocks,
        maxBlocks: this.maxBlocks,
        cacheHits: hits,
        cacheMisses: misses,
        spawnsThisFrame: tasks.length,
        visibleBricks,
        culledBricks,
      },
    };
  }
}
