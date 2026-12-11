import {
  RADIATIVE_SPLAT_3D_FLOATS,
  SplatProvenance,
  packHalf2x16AsU32,
  packPopulationBits,
  packSplatFlags,
} from '../types';

export function invSoftplusF32(yIn: number): number {
  const y = Math.max(yIn, 1e-8);
  return y > 20.0 ? y : Math.log(Math.expm1(y));
}

export interface EmitPrimitiveArgs {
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
  lum1e6Lsun: number; // intrinsic 10^6 L_{sun,r} (stellar) or 10^6 L_{sun,bol} (dust), 0 for pure dark dust
  u0: number; // log10_age_yr or q_pah
  u1: number; // log10_Z_solar or log10_Umin
  tauV0: number; // peak V-band optical depth
  microDetail: number; // 3DGRT micro-structure intensity in [0, 1.5]
  dustOrNeb: number; // f_neb or gamma_pdr in [0, 1]
  clsId: number;
  component: number;
  archetype: number;
  isDustEmission?: boolean;
  isDustExtinction?: boolean;
  isForegroundStar?: boolean;
  provenance?: number;
  hierarchyLevel?: number;
  seedId: number;
}

export class SplatBufferWriter {
  readonly buf: Float32Array<ArrayBuffer>;
  readonly words: Uint32Array<ArrayBuffer>;
  readonly capacity: number;
  count = 0;

  constructor(capacity: number) {
    this.capacity = Math.max(capacity, 1);
    this.buf = new Float32Array(new ArrayBuffer(this.capacity * RADIATIVE_SPLAT_3D_FLOATS * 4));
    this.words = new Uint32Array(this.buf.buffer);
  }

  emit(a: EmitPrimitiveArgs): number {
    if (this.count >= this.capacity) return -1;
    const idx = this.count++;
    const o = idx * RADIATIVE_SPLAT_3D_FLOATS;

    const flags = packSplatFlags({
      isDustEmission: a.isDustEmission,
      isDustExtinction: a.isDustExtinction,
      isForegroundStar: a.isForegroundStar,
      hierarchyLevel: a.hierarchyLevel ?? 0,
      archetype: a.archetype,
    });
    const popWord = packPopulationBits(
      a.clsId,
      a.component,
      a.provenance ?? SplatProvenance.PROCEDURAL_SCAFFOLD,
      flags,
    );

    const logAmp = a.lum1e6Lsun <= 1e-9 ? -22.0 : invSoftplusF32(a.lum1e6Lsun);

    this.buf[o + 0] = a.x;
    this.buf[o + 1] = a.y;
    this.buf[o + 2] = a.z;
    this.words[o + 3] = popWord;

    this.buf[o + 4] = Math.max(a.sx, 1e-4);
    this.buf[o + 5] = Math.max(a.sy, 1e-4);
    this.buf[o + 6] = Math.max(a.sz, 1e-4);
    this.buf[o + 7] = a.dustOrNeb;

    this.buf[o + 8] = a.qx;
    this.buf[o + 9] = a.qy;
    this.buf[o + 10] = a.qz;
    this.buf[o + 11] = a.qw;

    this.buf[o + 12] = logAmp;
    this.words[o + 13] = packHalf2x16AsU32(a.u0, a.u1);
    this.words[o + 14] = packHalf2x16AsU32(a.tauV0, a.microDetail);
    this.words[o + 15] = a.seedId;
    return idx;
  }
}
