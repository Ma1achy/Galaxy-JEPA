import {
  cameraFocalPx,
  cameraRotationMatrix,
  type CameraState,
} from '../../rosse-core/camera';
import { pcg4d } from '../../rosse-core/rng';
import {
  RADIATIVE_SPLAT_3D_FLOATS,
  SplatArchetype,
  SplatComponent,
  SplatProvenance,
} from '../types';
import {
  boxMullerF32,
  evalDiscWarpZ,
  evalSpiralResponse,
  evalTngStellarPopulation,
  spiralArmAngleAtR,
  tierBudgets,
  type GalaxyStructureContext,
} from './galaxy-field';
import { SplatBufferWriter } from './writer';

const STREAM_OCTREE_BASE = 72;

export interface OctreeCellDebugBox {
  level: number;
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  primCount: number;
  weight: number;
}

export interface CameraStarfieldStats {
  baseStarCount: number;
  dynamicPrimCount: number;
  activeOctreeLevels: number;
  cachedCells: number;
  cellHits: number;
  cellMisses: number;
}

function u32ToF01(u: number): number {
  return ((u >>> 8) >>> 0) * (1.0 / 16777216.0);
}

function hashCellKey(level: number, ix: number, iy: number, iz: number): number {
  const hx = (ix + 32768) & 0xffff;
  const hy = (iy + 32768) & 0xffff;
  const hz = (iz + 512) & 0x3ff;
  // Combine into 32-bit unsigned hash key
  let h = (level * 0x9e3779b1) ^ (hx * 0x85ebca6b) ^ (hy * 0xc2b2ae35) ^ (hz * 0x27d4eb2f);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 0;
}

/** Local 3D galaxy structural density & star-forming fraction at an arbitrary 3D cell centre. */
function evalLocalGalaxyDensity3D(
  ctx: GalaxyStructureContext,
  x: number,
  y: number,
  z: number,
): { totalDens: number; sfFrac: number; dustDens: number } {
  const p = ctx.params;
  const rCyl = Math.hypot(x, y);
  const phi = Math.atan2(y, x);
  const zWarp = evalDiscWarpZ(ctx, rCyl, phi);
  const dz = z - zWarp;

  // Bulge 3D density
  const rEff = Math.max(p.bulgeSize, 0.15);
  const rSph = Math.hypot(x, y, z / Math.max(p.bulgeFlat, 0.4));
  const bulgeD = p.bulge * 2.2 * Math.exp(-2.1 * Math.pow(rSph / rEff, 0.55));

  // Disc + spiral arm 3D density
  let discD = 0;
  let sfFrac = 0;
  let dustD = 0;
  if (p.bulge < 0.92 && rCyl < 5.2) {
    const hz = Math.max(p.thick * 0.75, 0.045);
    const vert = Math.exp(-Math.abs(dz) / hz);
    const radial = Math.exp(-rCyl / 1.08);
    const sp = evalSpiralResponse(ctx, rCyl, phi, 0);
    const armMod = 1.0 - 0.55 * p.armStrength + p.armStrength * (2.6 * sp.ridge + 0.85 * sp.spurRidge);
    discD = (1.0 - p.bulge) * radial * vert * Math.max(armMod, 0.18);

    const qRad = p.quenchRadius ?? 0;
    const qGate = qRad > 0.02 ? 1.0 / (1.0 + Math.exp(-(rCyl - qRad) / 0.16)) : 1.0;
    sfFrac = Math.min(1.0, (0.18 + 0.82 * Math.max(sp.ridge, sp.spurRidge * 0.7)) * p.knots * qGate);

    const hzDust = Math.max(p.thick * 0.34, 0.022);
    const spDust = evalSpiralResponse(ctx, rCyl, phi, -0.05);
    dustD =
      p.dust *
      radial *
      Math.exp(-Math.abs(dz) / hzDust) *
      (0.35 + 1.85 * Math.max(spDust.ridge, spDust.spurRidge * 0.85));
  }

  // Collisional ring / Polar ring / Companion / Jellyfish boosts
  if ((p.collisionalRing ?? 0) > 0.15) {
    const dRim = Math.exp(-Math.pow((rCyl - 2.38) / 0.16, 2)) * Math.exp(-Math.abs(z) / 0.06);
    discD += dRim * 1.6 * (p.collisionalRing ?? 0);
    sfFrac = Math.max(sfFrac, dRim * 0.9);
  }
  if ((p.mergerSep ?? 0) > 0.15) {
    const sep = p.mergerSep ?? 1.9;
    const mAng = ((p.mergerAngleDeg ?? 38) * Math.PI) / 180;
    const cx = sep * Math.cos(mAng);
    const cy = sep * Math.sin(mAng);
    const cz = sep * 0.16 * Math.sin(mAng * 1.5);
    const dComp = Math.hypot(x - cx, y - cy, (z - cz) * 2.2);
    if (dComp < 2.2) {
      discD += 1.15 * Math.exp(-dComp / 0.75);
      sfFrac = Math.max(sfFrac, 0.55 * Math.exp(-dComp / 0.9));
      dustD += p.dust * 0.85 * Math.exp(-dComp / 0.8);
    }
  }
  if ((p.ramPressure ?? 0) > 0.15) {
    const cRam = Math.cos(ctx.ramAngleRad);
    const sRam = Math.sin(ctx.ramAngleRad);
    const along = x * cRam + y * sRam;
    const lat = Math.abs(-x * sRam + y * cRam);
    if (along > 0.4 && along < 4.5 && lat < 1.25 && Math.abs(z + 0.14 * along) < 0.25) {
      const wWake = (p.ramPressure ?? 0) * Math.exp(-0.35 * along) * Math.exp(-lat * 1.2);
      discD += 0.65 * wWake;
      sfFrac = Math.max(sfFrac, 0.85 * wWake);
    }
  }

  return {
    totalDens: Math.min(bulgeD + discD, 4.0),
    sfFrac: Math.min(Math.max(sfFrac, 0), 1),
    dustDens: Math.min(dustD, 3.0),
  };
}

export class CameraStarfieldRefiner {
  private modelKey = '';
  private ctx: GalaxyStructureContext | null = null;
  private baseStarsBuf: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(0));
  private baseStarCount = 0;

  private readonly cellCache = new Map<string, Float32Array>();
  private readonly maxCachedCells = 1600;
  private lastDebugBoxes: OctreeCellDebugBox[] = [];

  /** Build persistent Level-0 galaxy-wide resolved star granulation once per model change. */
  setModel(
    modelKey: string,
    ctx: GalaxyStructureContext,
    resolvedStarLum1e6LsunR: number,
  ): { baseStars: Float32Array<ArrayBuffer>; baseCount: number } {
    if (modelKey === this.modelKey && this.ctx) {
      return { baseStars: this.baseStarsBuf, baseCount: this.baseStarCount };
    }
    this.modelKey = modelKey;
    this.ctx = ctx;
    this.cellCache.clear();

    const p = ctx.params;
    if (p.enableCameraStars === false || p.scaffoldOnly || resolvedStarLum1e6LsunR <= 0) {
      this.baseStarsBuf = new Float32Array(new ArrayBuffer(0));
      this.baseStarCount = 0;
      return { baseStars: this.baseStarsBuf, baseCount: 0 };
    }

    const budgets = tierBudgets(p.qualityTier);
    // Scale gracefully if caller passed a tiny unit-test nStellar (e.g. nStellar=64..256)
    const nStars = p.nStellar < 1000 ? 0 : budgets.baseResolvedStars;
    if (nStars <= 0) {
      this.baseStarsBuf = new Float32Array(new ArrayBuffer(0));
      this.baseStarCount = 0;
      return { baseStars: this.baseStarsBuf, baseCount: 0 };
    }

    const writer = new SplatBufferWriter(nStars);
    const seed = p.seed >>> 0;
    const isElliptical = p.bulge > 0.82 && p.arms === 0;

    // Sample resolved supergiants, OB stars, red giants, and companion/ring stars
    const starRecs: {
      x: number;
      y: number;
      z: number;
      w: number;
      age: number;
      logZ: number;
      comp: number;
      id: number;
    }[] = [];
    let wSum = 0;

    const sep = p.mergerSep ?? 0;
    const coll = p.collisionalRing ?? 0;
    const ram = p.ramPressure ?? 0;
    const polar = p.polarRing ?? 0;

    for (let i = 0; i < nStars; i++) {
      const [h0, h1, h2, h3] = pcg4d(seed, STREAM_OCTREE_BASE, i, 0);
      const [h4, h5, h6, h7] = pcg4d(seed, STREAM_OCTREE_BASE, i, 1);
      const u0 = u32ToF01(h0);
      const u1 = Math.max(u32ToF01(h1), 1e-6);
      const u2 = Math.max(u32ToF01(h2), 1e-6);
      const u3 = u32ToF01(h3);
      const g1 = boxMullerF32(Math.max(u32ToF01(h4), 1e-6), u32ToF01(h5));
      const g2 = boxMullerF32(Math.max(u32ToF01(h6), 1e-6), u32ToF01(h7));

      let x = 0;
      let y = 0;
      let z = 0;
      let w = 1.0;
      let age = 8.5;
      let logZ = 0.0;
      let comp: number = SplatComponent.DISC;

      if (isElliptical || u0 < p.bulge * 0.32) {
        // Bulge / elliptical RGB & AGB giant granulation
        const rEff = Math.max(p.bulgeSize, 0.18);
        const r3 = rEff * (0.18 + 2.8 * Math.pow(u1, 0.72));
        const uCos = 2 * u2 - 1;
        const sinTh = Math.sqrt(Math.max(1 - uCos * uCos, 0));
        const phi = 2 * Math.PI * u3;
        x = r3 * sinTh * Math.cos(phi);
        y = r3 * sinTh * Math.sin(phi) * 0.9;
        z = r3 * uCos * Math.max(p.bulgeFlat, 0.5);
        age = 9.75 + 0.35 * u3;
        logZ = 0.1 - 0.25 * Math.min(r3, 2.0);
        w = 0.45 + 1.25 * Math.pow(u0, 2.4);
        comp = SplatComponent.BULGE;
      } else if (coll > 0.2 && u0 < 0.45 * coll) {
        const phi = 2 * Math.PI * u1;
        const r = u2 < 0.72 ? 2.38 + g1 * 0.09 : 0.6 + u3 * 1.75;
        x = r * Math.cos(phi);
        y = r * Math.sin(phi);
        z = g2 * 0.032;
        age = u2 < 0.72 ? 6.5 + 0.9 * u3 : 8.6 + 0.9 * u3;
        logZ = -0.25;
        w = 0.75 + 2.4 * Math.pow(u3, 2.8);
        comp = SplatComponent.RING;
      } else if (sep > 0.15 && u0 < 0.34) {
        const mAng = ((p.mergerAngleDeg ?? 38) * Math.PI) / 180;
        const cx = sep * Math.cos(mAng);
        const cy = sep * Math.sin(mAng);
        const cz = sep * 0.16 * Math.sin(mAng * 1.5);
        const compScale = Math.sqrt(Math.min(Math.max(p.mergerMassRatio ?? 0.55, 0.15), 1.0)) * 0.78;
        if (u3 < 0.32) {
          // Resolved blue stars along sweeping tidal tails
          const isT1 = i % 2 === 0;
          const s = u1;
          const launch = isT1 ? mAng + Math.PI * 0.85 : mAng - 0.22;
          const sweep = launch + (isT1 ? 1.55 : -1.45) * Math.pow(s, 0.85);
          const rad = (0.65 + 3.8 * Math.pow(s, 1.08)) * (isT1 ? 1 : 0.92);
          x = (isT1 ? 0 : cx) + rad * Math.cos(sweep) + g1 * 0.12;
          y = (isT1 ? 0 : cy) + rad * Math.sin(sweep) + g2 * 0.12;
          z = (isT1 ? 0 : cz) + (isT1 ? 0.55 : -0.62) * s * (1.2 - 0.5 * s);
          age = 7.4 + 1.4 * s;
        } else {
          const r = Math.min(-(Math.log(u1) + Math.log(u2)) * 0.46 * compScale, 2.3 * compScale);
          const phi = 2 * Math.PI * u3;
          const tiltC = 0.58;
          const ly = r * Math.sin(phi);
          const lz = g2 * 0.03 * compScale;
          x = cx + r * Math.cos(phi);
          y = cy + Math.cos(tiltC) * ly - Math.sin(tiltC) * lz;
          z = cz + Math.sin(tiltC) * ly + Math.cos(tiltC) * lz;
          age = 6.7 + 2.6 * u2;
        }
        w = 0.65 + 2.2 * Math.pow(u2, 2.8);
      } else if (polar > 0.15 && u0 < 0.28 * polar) {
        const tilt = ((p.polarTiltDeg ?? 84) * Math.PI) / 180;
        const phi = 2 * Math.PI * u1;
        const r = 1.48 + 0.88 * u2;
        const ly = r * Math.sin(phi);
        const lz = g2 * 0.035;
        x = r * Math.cos(phi);
        y = Math.cos(tilt) * ly - Math.sin(tilt) * lz;
        z = Math.sin(tilt) * ly + Math.cos(tilt) * lz;
        age = 6.9 + 1.8 * u3;
        logZ = -0.35;
        w = 0.6 + 1.8 * Math.pow(u3, 2.5);
        comp = SplatComponent.RING;
      } else {
        // Main galaxy disc interior + spiral arms + bar + optional jellyfish streamers!
        let r = Math.min(-(Math.log(u1) + Math.log(u2)) * 0.56, 4.4);
        let phi = 2 * Math.PI * u3;

        // 55% of resolved supergiants concentrate along spiral arms & spurs when armed;
        // 45% populate the full inter-arm disc interior so the disc interior is richly granulated!
        let inArm = false;
        if (ctx.armsEff > 0 && p.armStrength > 0.12 && (i % 100) < Math.round(58 * p.armStrength)) {
          const rMin = p.bar > 0.35 ? p.barLen * 0.8 : 0.22;
          r = Math.max(rMin, Math.min(r * 1.05, 3.65));
          const armK = i % ctx.armsEff;
          const drift = 0.04 + 0.16 * u0;
          const scatter = (0.065 + 0.16 * p.flocc) / Math.max(ctx.armsEff * 0.5, 1);
          phi = spiralArmAngleAtR(ctx, armK, r, drift) + g1 * scatter;
          inArm = true;
        } else if (p.bar > 0.35 && u0 < 0.22 * p.bar) {
          const bLen = Math.max(p.barLen, 0.5);
          const lx = (2 * u1 - 1) * bLen;
          const ly = g1 * 0.14 * bLen;
          x = Math.cos(ctx.barAngleRad) * lx - Math.sin(ctx.barAngleRad) * ly;
          y = Math.sin(ctx.barAngleRad) * lx + Math.cos(ctx.barAngleRad) * ly;
          r = Math.hypot(x, y);
          phi = Math.atan2(y, x);
          comp = SplatComponent.BAR;
        }

        if ((p.lopsidedM1 ?? 0) > 1e-3 && comp === SplatComponent.DISC) {
          r *= 1.0 + (p.lopsidedM1 ?? 0) * 0.38 * Math.tanh(r) * Math.cos(phi - 0.6);
        }

        if (comp !== SplatComponent.BAR) {
          x = r * Math.cos(phi);
          y = r * Math.sin(phi);
        }
        const zScale = inArm ? Math.max(p.thick * 0.38, 0.024) : Math.max(p.thick * 0.65, 0.038);
        z = evalDiscWarpZ(ctx, r, phi) + g2 * zScale;

        if (ram > 0.12 && r > 1.05) {
          const windDot = Math.cos(phi - ctx.ramAngleRad);
          if (windDot > 0) {
            const tail = ram * 0.9 * Math.pow(r - 1.0, 1.2) * windDot;
            x += Math.cos(ctx.ramAngleRad) * tail;
            y += Math.sin(ctx.ramAngleRad) * tail;
            z -= 0.14 * tail;
          }
        }

        const [baseAge, baseZ, qGate] = evalTngStellarPopulation(
          ctx,
          r,
          Math.abs(g2) * zScale,
          inArm ? 0.85 : 0.15,
          u0,
        );
        logZ = baseZ;
        // Sample upper HR-diagram stellar luminosity function (blue OB supergiants, white A/F, golden/red K/M supergiants)
        const uHr = u32ToF01(h0 ^ h5);
        if (inArm && qGate > 0.45 && uHr < 0.68) {
          age = 6.38 + 0.95 * uHr; // Brilliant sapphire-blue OB supergiant
        } else if (uHr < 0.28 && qGate > 0.5) {
          age = 7.2 + 1.1 * uHr; // Crisp blue-white B/A supergiant in disc interior
        } else if (uHr < 0.65) {
          age = Math.min(baseAge, 8.65 + 0.8 * uHr); // Creamy F/G yellow-white supergiant
        } else {
          age = 9.65 + 0.42 * (uHr - 0.65); // Warm golden-orange K/M red supergiant / RGB tip
        }
        // Power-law stellar luminosity draw so some bright supergiants stand out crisply above faint powder!
        const lumPow = Math.pow(u32ToF01(h2 ^ h6), 3.2);
        w = (0.28 + 3.4 * lumPow) * (inArm ? 1.25 : 0.85);
      }

      starRecs.push({ x, y, z, w, age, logZ, comp, id: i });
      wSum += w;
    }

    if (wSum > 1e-9) {
      for (const s of starRecs) {
        writer.emit({
          x: s.x,
          y: s.y,
          z: s.z,
          sx: 0.0015,
          sy: 0.0015,
          sz: 0.0015,
          qx: 0,
          qy: 0,
          qz: 0,
          qw: 1,
          lum1e6Lsun: (resolvedStarLum1e6LsunR * s.w) / wSum,
          u0: s.age,
          u1: s.logZ,
          tauV0: 0,
          microDetail: 0,
          dustOrNeb: 0,
          clsId: s.age < 7.5 ? 1 : 0,
          component: s.comp,
          archetype: SplatArchetype.POINT_STAR,
          provenance: SplatProvenance.PROCEDURAL_SUB_PSF_LOD,
          hierarchyLevel: 0,
          seedId: 200000 + s.id,
        });
      }
    }

    this.baseStarsBuf = writer.buf.subarray(0, writer.count * RADIATIVE_SPLAT_3D_FLOATS) as Float32Array<ArrayBuffer>;
    this.baseStarCount = writer.count;
    return { baseStars: this.baseStarsBuf, baseCount: this.baseStarCount };
  }

  private getOrGenerateOctreeCell(
    level: number,
    ix: number,
    iy: number,
    iz: number,
    cellSize: number,
  ): { block: Float32Array; hit: boolean } {
    const cacheId = `${level}:${ix}:${iy}:${iz}`;
    const existing = this.cellCache.get(cacheId);
    if (existing) {
      // Refresh LRU order
      this.cellCache.delete(cacheId);
      this.cellCache.set(cacheId, existing);
      return { block: existing, hit: true };
    }

    const ctx = this.ctx!;
    const p = ctx.params;
    const seed = p.seed >>> 0;
    const cx = (ix + 0.5) * cellSize;
    const cy = (iy + 0.5) * cellSize;
    const cz = (iz + 0.5) * cellSize;

    const dens = evalLocalGalaxyDensity3D(ctx, cx, cy, cz);
    if (dens.totalDens < 0.025 && dens.dustDens < 0.03) {
      const empty = new Float32Array(0);
      this.insertCache(cacheId, empty);
      return { block: empty, hit: false };
    }

    const cellHash = hashCellKey(level, ix, iy, iz);
    const maxStarsInCell = Math.min(32, Math.max(0, Math.round(dens.totalDens * 22)));
    const maxDustInCell =
      p.enableFractalDust !== false && p.dust > 0.05
        ? Math.min(6, Math.max(0, Math.round(dens.dustDens * 3.8)))
        : 0;
    const maxHiiInCell =
      p.enableHiiNebulae !== false && dens.sfFrac > 0.22
        ? Math.min(4, Math.round(dens.sfFrac * 3.2))
        : 0;

    const totalInCell = maxStarsInCell + maxDustInCell + maxHiiInCell;
    if (totalInCell <= 0) {
      const empty = new Float32Array(0);
      this.insertCache(cacheId, empty);
      return { block: empty, hit: false };
    }

    const writer = new SplatBufferWriter(totalInCell);
    // Deeper levels spawn progressively fainter stars (L ~ 3.4^-level) that emerge naturally with zoom^2!
    const levelLumScale = (p.intrinsicLum1e6LsunR / 18000) * 0.055 * Math.pow(3.25, -level);
    const dispLvl = Math.min(level, 3);

    for (let k = 0; k < maxStarsInCell; k++) {
      const [h0, h1, h2, h3] = pcg4d(seed ^ cellHash, STREAM_OCTREE_BASE + level, k, 0);
      const x = cx + (u32ToF01(h0) - 0.5) * cellSize;
      const y = cy + (u32ToF01(h1) - 0.5) * cellSize;
      const z = cz + (u32ToF01(h2) - 0.5) * cellSize;
      const uPop = u32ToF01(h3);

      const rCyl = Math.hypot(x, y);
      const [baseAge, logZ] = evalTngStellarPopulation(ctx, rCyl, Math.abs(z), dens.sfFrac, uPop);
      let age = baseAge;
      if (uPop < dens.sfFrac * 0.65) {
        age = 6.45 + 1.35 * (uPop / Math.max(dens.sfFrac * 0.65, 1e-3));
      } else if (uPop > 0.72) {
        age = 9.5 + 0.55 * (uPop - 0.72);
      }
      const lum = levelLumScale * (0.25 + 2.9 * Math.pow(u32ToF01(h0 ^ h3), 2.8));

      writer.emit({
        x,
        y,
        z,
        sx: 0.0008,
        sy: 0.0008,
        sz: 0.0008,
        qx: 0,
        qy: 0,
        qz: 0,
        qw: 1,
        lum1e6Lsun: lum,
        u0: age,
        u1: logZ,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0,
        clsId: age < 7.6 ? 1 : 0,
        component: SplatComponent.DISC,
        archetype: SplatArchetype.POINT_STAR,
        provenance: SplatProvenance.PROCEDURAL_SUB_PSF_LOD,
        hierarchyLevel: dispLvl,
        seedId: (cellHash + k) >>> 0,
      });
    }

    // Sub-grid dark Bok globules & fine molecular filaments emerging on deep zoom!
    for (let k = 0; k < maxDustInCell; k++) {
      const [h0, h1, h2, h3] = pcg4d(seed ^ cellHash, STREAM_OCTREE_BASE + 10 + level, k, 0);
      const x = cx + (u32ToF01(h0) - 0.5) * cellSize;
      const y = cy + (u32ToF01(h1) - 0.5) * cellSize;
      const z = cz + (u32ToF01(h2) - 0.5) * cellSize * 0.7;
      const u3 = u32ToF01(h3);
      const sGlob = cellSize * (0.075 + 0.085 * u3);

      writer.emit({
        x,
        y,
        z,
        sx: sGlob * 1.65,
        sy: sGlob * 0.85,
        sz: sGlob * 0.65,
        qx: 0,
        qy: 0,
        qz: 0,
        qw: 1,
        lum1e6Lsun: levelLumScale * 0.15,
        u0: 0.032,
        u1: 0.25,
        tauV0: (0.85 + 1.15 * u3) * Math.min(p.dust, 1.2),
        microDetail: 1.35,
        dustOrNeb: 0.12,
        clsId: 3,
        component: SplatComponent.DUST_EMISSION,
        archetype: SplatArchetype.FRACTAL_DUST,
        isDustEmission: true,
        isDustExtinction: true,
        provenance: SplatProvenance.PROCEDURAL_SUB_PSF_LOD,
        hierarchyLevel: dispLvl,
        seedId: (cellHash + 500 + k) >>> 0,
      });
    }

    // Sub-grid frothy H II pillars / compact ultracompact H II bubbles on deep zoom!
    for (let k = 0; k < maxHiiInCell; k++) {
      const [h0, h1, h2, h3] = pcg4d(seed ^ cellHash, STREAM_OCTREE_BASE + 20 + level, k, 0);
      const x = cx + (u32ToF01(h0) - 0.5) * cellSize;
      const y = cy + (u32ToF01(h1) - 0.5) * cellSize;
      const z = cz + (u32ToF01(h2) - 0.5) * cellSize * 0.65;
      const u3 = u32ToF01(h3);
      const sBubble = cellSize * (0.08 + 0.09 * u3);

      writer.emit({
        x,
        y,
        z,
        sx: sBubble * 1.2,
        sy: sBubble,
        sz: sBubble * 0.85,
        qx: 0,
        qy: 0,
        qz: 0,
        qw: 1,
        lum1e6Lsun: levelLumScale * (1.2 + 2.2 * u3),
        u0: 6.25 + 0.25 * u3,
        u1: 0.0,
        tauV0: 0.12 * p.dust,
        microDetail: 1.25,
        dustOrNeb: 0.98,
        clsId: 2,
        component: SplatComponent.CLUMP,
        archetype: SplatArchetype.HII_NEBULA,
        isDustExtinction: p.dust > 0.05,
        provenance: SplatProvenance.PROCEDURAL_SUB_PSF_LOD,
        hierarchyLevel: dispLvl,
        seedId: (cellHash + 900 + k) >>> 0,
      });
    }

    const block = writer.buf.slice(0, writer.count * RADIATIVE_SPLAT_3D_FLOATS);
    this.insertCache(cacheId, block);
    return { block, hit: false };
  }

  private insertCache(key: string, block: Float32Array): void {
    if (this.cellCache.size >= this.maxCachedCells) {
      const oldest = this.cellCache.keys().next().value;
      if (oldest !== undefined) this.cellCache.delete(oldest);
    }
    this.cellCache.set(key, block);
  }

  getDebugOctreeBoxes(): readonly OctreeCellDebugBox[] {
    return this.lastDebugBoxes;
  }

  /**
   * Gather active dynamic Level 1..5 camera-relative octree primitives into `outSplats` & `outWeights`.
   * Returns number of dynamic primitives written and per-frame octree cache telemetry.
   */
  updateDynamicOctree(
    camera: CameraState,
    outSplats: Float32Array,
    outWeights: Float32Array,
    weightStartIdx: number,
    maxDynamicSlots: number,
    collectDebug = false,
  ): CameraStarfieldStats {
    this.lastDebugBoxes = [];
    if (
      !this.ctx ||
      this.ctx.params.enableCameraStars === false ||
      this.ctx.params.scaffoldOnly ||
      this.baseStarCount === 0 ||
      maxDynamicSlots <= 0
    ) {
      return {
        baseStarCount: this.baseStarCount,
        dynamicPrimCount: 0,
        activeOctreeLevels: 0,
        cachedCells: this.cellCache.size,
        cellHits: 0,
        cellMisses: 0,
      };
    }

    // Determine 3D focus target and effective magnification
    let fx = camera.panGal[0] ?? 0;
    let fy = camera.panGal[1] ?? 0;
    let fz = camera.panGal[2] ?? 0;
    let effZoom = camera.zoom;

    if (camera.mode === 'fly' && camera.flyPos) {
      const rCam = cameraRotationMatrix(camera);
      const fwdX = -(rCam[6] ?? 0);
      const fwdY = -(rCam[7] ?? 0);
      const fwdZ = -(rCam[8] ?? -1);
      const eye = camera.flyPos;
      // Focus point in front of spacecraft (intersecting z=0 disc if close, else 0.9 h_R ahead)
      let lookDist = 0.85;
      if (Math.abs(fwdZ) > 0.12) {
        const tDisc = -eye[2] / fwdZ;
        if (tDisc > 0.08 && tDisc < 3.5) lookDist = tDisc;
      } else {
        const tOrigin = -(eye[0] * fwdX + eye[1] * fwdY + eye[2] * fwdZ);
        if (tOrigin > 0.08 && tOrigin < 3.5) lookDist = tOrigin;
      }
      fx = eye[0] + lookDist * fwdX;
      fy = eye[1] + lookDist * fwdY;
      fz = eye[2] + lookDist * fwdZ;
      const basePx = camera.baseScale256 * (Math.min(camera.width, camera.height) / 256);
      effZoom = cameraFocalPx(camera) / Math.max(lookDist * basePx, 1e-3);
    }

    const levelThresholds = [
      { level: 1, cellSize: 0.8, zOn: 1.45, zFull: 2.3 },
      { level: 2, cellSize: 0.4, zOn: 2.6, zFull: 4.2 },
      { level: 3, cellSize: 0.2, zOn: 4.8, zFull: 8.0 },
      { level: 4, cellSize: 0.1, zOn: 9.2, zFull: 15.5 },
      { level: 5, cellSize: 0.05, zOn: 17.5, zFull: 30.0 },
    ];

    let written = 0;
    let activeLvls = 0;
    let hits = 0;
    let misses = 0;

    for (const lt of levelThresholds) {
      if (effZoom <= lt.zOn || written >= maxDynamicSlots) break;
      activeLvls++;
      const t = Math.min(Math.max((effZoom - lt.zOn) / (lt.zFull - lt.zOn), 0), 1);
      const wLvl = t * t * (3 - 2 * t);
      const cs = lt.cellSize;
      const cix = Math.floor(fx / cs);
      const ciy = Math.floor(fy / cs);
      const ciz = Math.floor(fz / cs);

      for (let dz = -1; dz <= 1; dz++) {
        for (let dy = -2; dy <= 2; dy++) {
          for (let dx = -2; dx <= 2; dx++) {
            if (written >= maxDynamicSlots) break;
            const ix = cix + dx;
            const iy = ciy + dy;
            const iz = ciz + dz;
            const { block, hit } = this.getOrGenerateOctreeCell(lt.level, ix, iy, iz, cs);
            if (hit) hits++;
            else misses++;

            const nPrims = block.length / RADIATIVE_SPLAT_3D_FLOATS;
            if (nPrims <= 0) continue;

            // Smooth distance fade at outer ring of 5x5x3 shell so cells never pop at boundary!
            const cellCx = (ix + 0.5) * cs;
            const cellCy = (iy + 0.5) * cs;
            const cellCz = (iz + 0.5) * cs;
            const dNorm = Math.hypot((cellCx - fx) / (2.6 * cs), (cellCy - fy) / (2.6 * cs), (cellCz - fz) / (1.8 * cs));
            const wShell = 1.0 - Math.min(Math.max((dNorm - 0.68) / 0.35, 0), 1);
            const wFinal = wLvl * wShell;
            if (wFinal <= 1e-4) continue;

            const countToCopy = Math.min(nPrims, maxDynamicSlots - written);
            outSplats.set(
              block.subarray(0, countToCopy * RADIATIVE_SPLAT_3D_FLOATS),
              written * RADIATIVE_SPLAT_3D_FLOATS,
            );
            outWeights.fill(wFinal, weightStartIdx + written, weightStartIdx + written + countToCopy);
            written += countToCopy;

            if (collectDebug) {
              this.lastDebugBoxes.push({
                level: lt.level,
                minX: ix * cs,
                minY: iy * cs,
                minZ: iz * cs,
                maxX: (ix + 1) * cs,
                maxY: (iy + 1) * cs,
                maxZ: (iz + 1) * cs,
                primCount: countToCopy,
                weight: wFinal,
              });
            }
          }
        }
      }
    }

    return {
      baseStarCount: this.baseStarCount,
      dynamicPrimCount: written,
      activeOctreeLevels: activeLvls,
      cachedCells: this.cellCache.size,
      cellHits: hits,
      cellMisses: misses,
    };
  }
}
