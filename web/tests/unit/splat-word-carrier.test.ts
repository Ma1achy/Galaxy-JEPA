import { describe, expect, it } from 'vitest';
import { FourArySplatHierarchy } from '../../src/photometric/lod-cache';
import { generateProceduralSplats, PRESETS } from '../../src/photometric/procedural';
import { CameraStarfieldRefiner } from '../../src/photometric/subsystems/camera-starfield';
import { SplatBufferWriter, type EmitPrimitiveArgs } from '../../src/photometric/subsystems/writer';
import { RADIATIVE_SPLAT_3D_FLOATS, SplatArchetype, SplatComponent } from '../../src/photometric/types';
import { defaultCamera } from '../../src/rosse-core/camera';

const seedWitnesses = [0, 0x80000000, 0x7f800000, 0xff800000, 0x7f800001, 0xff802342, 0x7fc08302];
const stride = RADIATIVE_SPLAT_3D_FLOATS;
const primitive: EmitPrimitiveArgs = {
  x: 0.5, y: -0.3, z: 0.1,
  sx: 0.12, sy: 0.12, sz: 0.12,
  qx: 0, qy: 0, qz: 0, qw: 1,
  lum1e6Lsun: 1, u0: 8, u1: -0.5, tauV0: 0, microDetail: 0.25, dustOrNeb: 0,
  clsId: 9, component: SplatComponent.DISC, archetype: SplatArchetype.DIFFUSE_STELLAR,
  seedId: 7,
};

describe('64-byte splat integer carriers', () => {
  it('writes sign, payload and binary16 lane order without crossing a floating Number', () => {
    const writer = new SplatBufferWriter(seedWitnesses.length);
    for (const seedId of seedWitnesses) {
      writer.emit({ ...primitive, seedId, u0: -0, u1: 0.124999, tauV0: Infinity, microDetail: NaN });
    }
    expect(writer.buf.byteLength).toBe(64 * seedWitnesses.length);
    expect(writer.words.buffer).toBe(writer.buf.buffer);
    for (const [i, seed] of seedWitnesses.entries()) {
      const off = i * stride;
      expect(writer.words[off + 3]).toBe(0x409);
      expect(writer.words[off + 13]).toBe(0x30008000);
      expect(writer.words[off + 14]).toBe(0x7e007c00);
      expect(writer.words[off + 15]).toBe(seed);
    }
  });

  it('preserves CPU LOD metadata through child placement and ordinary spawn tasks', () => {
    const writer = new SplatBufferWriter(1);
    writer.emit(primitive);
    // Synthetic payload words exercise the carrier even though ordinary early
    // LOD keys do not produce signaling NaNs with the current hierarchy limits.
    writer.words[13] = 0x7f800234;
    writer.words[14] = 0xff808000;
    const hier = new FourArySplatHierarchy({ maxLevel: 1, childPoolCapacity: 16, rSplitPx: 2, rFadePx: 4 });
    hier.setBaseScene(writer.buf, 1, 42, 8);
    const camera = defaultCamera(512, 512);
    camera.zoom = 32;
    camera.panGal = [primitive.x, primitive.y, primitive.z];
    const weights = new Float32Array(1 + hier.childPoolCapacity);
    const [task] = hier.update(camera, weights, true).tasks;
    expect(task).toBeDefined();
    const cpu = hier as unknown as {
      cpuChildPoolU32: Uint32Array;
      synthesizeCpuMirror(
        parent: Float32Array, words: Uint32Array, offset: number, slot: number, key: number, level: number,
      ): void;
    };
    for (let j = 0; j < 4; j++) {
      const off = (task!.childSlotBase + j) * stride;
      expect(cpu.cpuChildPoolU32[off + 13]).toBe(writer.words[13]);
      expect(cpu.cpuChildPoolU32[off + 14]).toBe(writer.words[14]);
      expect(cpu.cpuChildPoolU32[off + 15]).toBe((task!.key32 ^ Math.imul(j, 2654435761)) >>> 0);
    }
    for (const key of [0x7f800123, 0xff802342]) {
      cpu.synthesizeCpuMirror(writer.buf, writer.words, 0, 4, key, 1);
      expect(cpu.cpuChildPoolU32[4 * stride + 15]).toBe(key);
    }
  });

  it('carries seed bytes through cell prefetch copies, worker transfer and upload staging', () => {
    const scene = generateProceduralSplats({
      ...PRESETS.spiral, qualityTier: 'laptop_32k', nStellar: 2400, nDustEmit: 600,
    });
    const camera = defaultCamera(512, 512);
    camera.zoom = 2048;
    camera.panGal = [0.94, 0.38, 0];
    const worker = new CameraStarfieldRefiner();
    worker.setWorkerContext('word-witness', scene.structureCtx);
    const cellCache = (worker as unknown as {
      cellCache: Map<number, Float32Array | { block: Float32Array }>;
    }).cellCache;
    const blockFor = (key: number): Float32Array => {
      const entry = cellCache.get(key)!;
      return entry instanceof Float32Array ? entry : entry.block;
    };
    const generated = worker.generatePrefetchCellsForPoses([camera], new Set(), 120);
    const nonempty = generated.filter(({ key53 }) => blockFor(key53).length >= stride);
    expect(nonempty.length).toBeGreaterThan(0);

    // Place witness words directly in the cached cells before the real prefetch-copy operation.
    for (const { key53 } of nonempty) {
      const cached = blockFor(key53);
      const words = new Uint32Array(cached.buffer, cached.byteOffset, cached.length);
      words[15] = 0x7f800001;
      if (words.length >= 2 * stride) words[stride + 15] = 0xff802342;
    }
    const prefetched = worker.generatePrefetchCellsForPoses([camera], new Set(), 120);
    const delivered = structuredClone(prefetched, { transfer: prefetched.map(({ buffer }) => buffer) });
    expect(prefetched.every(({ buffer }) => buffer.byteLength === 0)).toBe(true);
    expect(delivered.some(({ buffer }) => buffer.byteLength >= 2 * stride * 4 &&
      new Uint32Array(buffer)[stride + 15] === 0xff802342)).toBe(true);

    const main = new CameraStarfieldRefiner();
    main.setModel('word-witness', scene.structureCtx, scene.resolvedStarLum1e6LsunR);
    expect(main.ingestPrefetchedCells('word-witness', delivered)).toBe(delivered.length);
    const staging = new Float32Array(12000 * stride);
    const weights = new Float32Array(12000);
    for (const pose of [camera, { ...camera, panGal: [0.945, 0.38, 0] as [number, number, number] }, camera]) {
      const { dynamicPrimCount } = main.updateDynamicOctree(pose, staging, weights, 0, 12000);
      const upload = new Uint32Array(staging.buffer, staging.byteOffset, dynamicPrimCount * stride);
      const ids = new Set<number>();
      for (let off = 15; off < upload.length; off += stride) ids.add(upload[off]!);
      expect(ids.has(0x7f800001)).toBe(true);
      expect(ids.has(0xff802342)).toBe(true);
    }
  });
});
