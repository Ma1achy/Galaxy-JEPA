import { randF32 } from '../../rosse-core/rng';
import { STREAM_PHOTO_STELLAR } from '../../rosse-core/streams';
import { SplatArchetype, SplatComponent } from '../types';
import {
  boxMullerF32,
  evalDiscWarpZ,
  evalSpiralResponse,
  evalTngStellarPopulation,
  quatFromTangentAndNormal,
  type GalaxyStructureContext,
} from './galaxy-field';
import type { SplatBufferWriter } from './writer';

/** Sample 3D Prugniel-Simien deprojected Sersic radius in units of R_e. */
function sampleSersic3DRadius(u: number, sersicN: number, rEff: number): number {
  const n = Math.min(Math.max(sersicN, 0.7), 6.0);
  // Accurate quantile approximation matching 3D deprojected Sersic mass CDF M(<r)/M_tot = u
  const alpha = 0.58 + 0.34 * n;
  const x = Math.max(-Math.log(Math.max(1.0 - u * 0.996, 1e-4)), 1e-4);
  const rNorm = Math.pow(x, alpha) * (0.42 / Math.pow(1.4, alpha));
  return Math.min(rNorm, 5.2) * rEff;
}

export function emitDiffuseStellarSubsystem(
  writer: SplatBufferWriter,
  ctx: GalaxyStructureContext,
  nBudget: number,
  totalStellarLum1e6LsunR: number,
): void {
  if (nBudget <= 0 || totalStellarLum1e6LsunR <= 0) return;
  const p = ctx.params;
  const seed = p.seed >>> 0;

  // Compute component mass/luminosity fractions cleanly
  const fMergerComp = (p.mergerSep ?? 0) > 0.15 ? 0.32 * Math.min(p.mergerMassRatio ?? 0.55, 1.0) : 0.0;
  const fTidal =
    ((p.tidalShells ?? 0) > 0.02 ? 0.11 * (p.tidalShells ?? 0) : 0) +
    ((p.streamStrength ?? 0) > 0.02 ? 0.08 * (p.streamStrength ?? 0) : 0);
  const fPolar = (p.polarRing ?? 0) > 0.02 ? 0.16 * (p.polarRing ?? 0) : 0;
  const fColl = (p.collisionalRing ?? 0) > 0.02 ? 0.24 * (p.collisionalRing ?? 0) : 0;
  const hostShare = Math.max(1.0 - fMergerComp - fTidal - fPolar - fColl, 0.28);

  const rawBulge = Math.min(Math.max(p.bulge, 0), 0.98);
  const rawHalo = Math.min(Math.max(p.halo, 0), 0.35);
  const rawBar = rawBulge > 0.85 ? 0 : Math.min(Math.max(p.bar, 0), 1) * 0.24 * (1 - rawBulge);
  const rawRing = rawBulge > 0.85 ? 0 : Math.min(Math.max(p.ring, 0), 1) * 0.14 * (1 - rawBulge);
  const rawDisc = Math.max(1.0 - rawBulge - rawHalo - rawBar - rawRing, 0.0);
  const hostNorm = Math.max(rawBulge + rawHalo + rawBar + rawRing + rawDisc, 1e-6);

  const wBulge = hostShare * (rawBulge / hostNorm);
  const wHalo = hostShare * (rawHalo / hostNorm);
  const wBar = hostShare * (rawBar / hostNorm);
  const wRing = hostShare * (rawRing / hostNorm);
  const wDisc = hostShare * (rawDisc / hostNorm);

  const alloc = (w: number): number => Math.max(0, Math.round(nBudget * w));
  // Smooth Sersic bulges & extended halos converge analytically by ~1,200 / ~750 wide Gaussians;
  // capping redundant concentric spheres prevents >2,048 core tile pile-up while preserving 100% of wBulge/wHalo luminosity!
  const rawNBulge = alloc(wBulge);
  const rawNHalo = alloc(wHalo);
  const nBulge = nBudget > 2500 ? Math.min(rawNBulge, 1200) : rawNBulge;
  const nHalo = nBudget > 2500 ? Math.min(rawNHalo, 750) : rawNHalo;
  const nBar = alloc(wBar);
  const nRing = alloc(wRing);
  const nPolar = alloc(fPolar);
  const nColl = alloc(fColl);
  const rawNTidal = alloc(fTidal);
  const nTidal = fTidal > 0 ? Math.min(rawNTidal + (rawNBulge - nBulge), 2800) : 0;
  const nComp = alloc(fMergerComp);
  const remBudget = Math.max(0, nBudget - nBulge - nHalo - nBar - nRing - nPolar - nColl - nTidal - nComp);
  const rawNDisc = Math.max(0, nBudget - rawNBulge - rawNHalo - nBar - nRing - nPolar - nColl - rawNTidal - nComp);
  const nDisc = wDisc > 1e-4 ? Math.min(remBudget, rawNDisc + 1200) : 0;

  let drawIdx = 0;

  // 1. 3D Prugniel-Simien Sersic Bulge + optional B/P X-shaped bar-buckled pseudobulge
  if (nBulge > 0) {
    const lumEach = (totalStellarLum1e6LsunR * wBulge) / nBulge;
    const rEff = Math.max(p.bulgeSize, 0.12);
    const qFlat = Math.min(Math.max(p.bulgeFlat, 0.35), 1.0);
    const bp = p.bpPseudobulge ?? 0;
    const cBar = Math.cos(ctx.barAngleRad);
    const sBar = Math.sin(ctx.barAngleRad);

    for (let i = 0; i < nBulge; i++) {
      const id = drawIdx++;
      const uR = randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
      const uCos = 2.0 * randF32(seed, STREAM_PHOTO_STELLAR, id, 1) - 1.0;
      const phi = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 2);
      const uPop = randF32(seed, STREAM_PHOTO_STELLAR, id, 3);

      const r3 = sampleSersic3DRadius(uR, p.sersicN, rEff);
      const sinTh = Math.sqrt(Math.max(1.0 - uCos * uCos, 0.0));
      // Mild triaxiality (b/a ~ 0.88) for elliptical / bulge realism
      let lx = r3 * sinTh * Math.cos(phi);
      let ly = r3 * sinTh * Math.sin(phi) * 0.9;
      let lz = r3 * uCos * qFlat;

      if (bp > 0.02) {
        const signZ = uCos >= 0 ? 1 : -1;
        const xArm = Math.abs(lx) / Math.max(rEff * 1.3, 0.2);
        lz += bp * signZ * rEff * 0.42 * xArm * Math.exp(-0.45 * xArm * xArm);
        ly *= 1.0 - 0.18 * bp;
      }

      const x = cBar * lx - sBar * ly;
      const y = sBar * lx + cBar * ly;
      const z = lz;

      // Local number-density-scaled Gaussian radius avoids central pinpoint spikes (S0-F invariant!)
      const sBase = Math.min(
        Math.max((0.26 * rEff + 0.38 * r3) * Math.pow(Math.max(nBulge, 64) / 1200, -0.26), 0.024),
        1.15,
      );
      const logAge = Math.min(10.12, 9.88 + 0.22 * (1 - Math.min(r3 / (2 * rEff), 1)) + (uPop - 0.5) * 0.16);
      const logZ = Math.min(0.24, 0.16 - 0.18 * Math.min(r3 / (2 * rEff), 1.5) + (uPop - 0.5) * 0.12);

      writer.emit({
        x,
        y,
        z,
        sx: sBase,
        sy: sBase * 0.92,
        sz: sBase * Math.max(qFlat, 0.55),
        qx: 0,
        qy: 0,
        qz: 0,
        qw: 1,
        lum1e6Lsun: lumEach,
        u0: logAge,
        u1: logZ,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0,
        clsId: 0,
        component: SplatComponent.BULGE,
        archetype: SplatArchetype.DIFFUSE_STELLAR,
        seedId: id,
      });
    }
  }

  // 2. Stellar Halo / cD Intracluster Light (ICL) Envelope
  if (nHalo > 0) {
    const lumEach = (totalStellarLum1e6LsunR * wHalo) / nHalo;
    const isIcl = (p.gcSwarm ?? 0) > 0.25;
    for (let i = 0; i < nHalo; i++) {
      const id = drawIdx++;
      const uR = randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
      const uCos = 2.0 * randF32(seed, STREAM_PHOTO_STELLAR, id, 1) - 1.0;
      const phi = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 2);
      const r3 = (isIcl ? 1.85 : 1.15) * Math.pow(uR / Math.max(1.0 - uR * 0.94, 0.04), 0.52);
      const rClamped = Math.min(r3, isIcl ? 6.5 : 4.6);
      const sinTh = Math.sqrt(Math.max(1.0 - uCos * uCos, 0.0));
      const s = Math.min(Math.max(0.28 + 0.26 * rClamped, 0.18), 1.45);

      writer.emit({
        x: rClamped * sinTh * Math.cos(phi),
        y: rClamped * sinTh * Math.sin(phi) * 0.88,
        z: rClamped * uCos * 0.72,
        sx: s,
        sy: s * 0.9,
        sz: s * 0.78,
        qx: 0,
        qy: 0,
        qz: 0,
        qw: 1,
        lum1e6Lsun: lumEach,
        u0: 10.06,
        u1: -1.05,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0,
        clsId: 0,
        component: SplatComponent.HALO,
        archetype: SplatArchetype.DIFFUSE_STELLAR,
        seedId: id,
      });
    }
  }

  // 3. Quartic Hooked Stellar Bar + Bar-Tip Ansae
  if (nBar > 0) {
    const bLen = Math.max(p.barLen, 0.45);
    const cB = Math.cos(ctx.barAngleRad);
    const sB = Math.sin(ctx.barAngleRad);
    const weights = new Float64Array(nBar);
    const coords = new Float32Array(nBar * 7);
    let wSum = 0;

    for (let i = 0; i < nBar; i++) {
      const id = drawIdx++;
      const u = 2.0 * randF32(seed, STREAM_PHOTO_STELLAR, id, 0) - 1.0;
      const gLat = boxMullerF32(
        randF32(seed, STREAM_PHOTO_STELLAR, id, 1),
        randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
      );
      const gZ = boxMullerF32(
        randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
        randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
      );
      const au = Math.abs(u);
      // Ferrers core + bar-tip ansae enhancement
      const ansae = 1.0 + 0.72 * Math.exp(-Math.pow((au - 0.86) / 0.14, 2));
      const hook = -0.16 * bLen * Math.sign(u) * Math.pow(au, 4);
      const lx = u * bLen;
      const ly = gLat * bLen * 0.16 * (1.0 - 0.35 * au * au) + hook;
      const lz = gZ * Math.max(p.thick * 0.85, 0.05);

      const x = cB * lx - sB * ly;
      const y = sB * lx + cB * ly;
      weights[i] = ansae;
      wSum += ansae;
      const o = i * 7;
      coords[o + 0] = x;
      coords[o + 1] = y;
      coords[o + 2] = lz;
      coords[o + 3] = au;
      coords[o + 4] = randF32(seed, STREAM_PHOTO_STELLAR, id, 5);
      coords[o + 5] = id;
    }

    const qBar = quatFromTangentAndNormal(cB, sB, 0);
    const totBarLum = totalStellarLum1e6LsunR * wBar;
    for (let i = 0; i < nBar; i++) {
      const o = i * 7;
      const au = coords[o + 3] ?? 0;
      const uJit = coords[o + 4] ?? 0.5;
      const lum = (totBarLum * (weights[i] ?? 1)) / Math.max(wSum, 1e-8);
      const sx = Math.max(0.11 * bLen, 0.055);
      const sy = Math.max(0.058 * bLen, 0.032);
      const sz = Math.max(p.thick * 0.65, 0.028);
      // Older stellar bar, slightly younger at star-forming ansae tips
      const logAge = au > 0.78 ? 9.35 + (uJit - 0.5) * 0.35 : 9.82 + (uJit - 0.5) * 0.22;

      writer.emit({
        x: coords[o + 0] ?? 0,
        y: coords[o + 1] ?? 0,
        z: coords[o + 2] ?? 0,
        sx,
        sy,
        sz,
        qx: qBar[0],
        qy: qBar[1],
        qz: qBar[2],
        qw: qBar[3],
        lum1e6Lsun: lum,
        u0: logAge,
        u1: 0.06,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0,
        clsId: 0,
        component: SplatComponent.BAR,
        archetype: SplatArchetype.DIFFUSE_STELLAR,
        seedId: coords[o + 5] ?? i,
      });
    }
  }

  // 4. Inner / Outer Resonance Rings (or multiple concentric rings)
  if (nRing > 0) {
    const lumEach = (totalStellarLum1e6LsunR * wRing) / nRing;
    const nRingsEff = Math.max(1, Math.min(p.unrestricted ? p.nRings : Math.min(p.nRings, 2), 5));
    const r0 = Math.max(p.ringR, 0.35);
    for (let i = 0; i < nRing; i++) {
      const id = drawIdx++;
      const rk = i % nRingsEff;
      const rTarget = r0 * (1.0 + 0.52 * rk);
      const phi = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
      const gR = boxMullerF32(
        randF32(seed, STREAM_PHOTO_STELLAR, id, 1),
        randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
      );
      const gZ = boxMullerF32(
        randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
        randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
      );
      // Slight oval alignment with bar major axis
      const oval = p.bar > 0.3 ? 1.0 + 0.12 * Math.cos(2 * (phi - ctx.barAngleRad)) : 1.0;
      const r = Math.max(0.12, (rTarget + gR * 0.075 * rTarget) * oval);
      const x = r * Math.cos(phi);
      const y = r * Math.sin(phi);
      const z = evalDiscWarpZ(ctx, r, phi) + gZ * Math.max(p.thick * 0.55, 0.025);
      const qT = quatFromTangentAndNormal(-Math.sin(phi), Math.cos(phi), 0);
      const [logAge, logZ] = evalTngStellarPopulation(ctx, r, Math.abs(gZ) * p.thick, 0.65, randF32(seed, STREAM_PHOTO_STELLAR, id, 5));

      writer.emit({
        x,
        y,
        z,
        sx: 0.14 * Math.sqrt(rTarget),
        sy: 0.065 * Math.sqrt(rTarget),
        sz: Math.max(p.thick * 0.5, 0.024),
        qx: qT[0],
        qy: qT[1],
        qz: qT[2],
        qw: qT[3],
        lum1e6Lsun: lumEach,
        u0: logAge,
        u1: logZ,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0,
        clsId: 1,
        component: SplatComponent.RING,
        archetype: SplatArchetype.DIFFUSE_STELLAR,
        seedId: id,
      });
    }
  }

  // 5. Thin + Thick Exponential Stellar Disc with arm_mean(R) Normalisation, 3D S-Warp & Lopsidedness
  if (nDisc > 0) {
    // Precompute azimuthal mean arm weight arm_mean(R) across 32 radial bins so radial profile stays exponential!
    const nRadBins = 32;
    const rMaxTab = 5.0;
    const armMeanTab = new Float64Array(nRadBins);
    const aStr = Math.min(Math.max(p.armStrength, 0), 1.0);
    for (let b = 0; b < nRadBins; b++) {
      const rMid = ((b + 0.5) / nRadBins) * rMaxTab;
      if (ctx.armsEff <= 0 || aStr <= 1e-3) {
        armMeanTab[b] = 1.0;
      } else {
        let sumW = 0;
        const nPhi = 48;
        for (let ip = 0; ip < nPhi; ip++) {
          const ph = (2 * Math.PI * ip) / nPhi;
          const sp = evalSpiralResponse(ctx, rMid, ph, 0);
          sumW += 1.0 - 0.72 * aStr + aStr * (2.65 * sp.ridge + 0.75 * sp.spurRidge);
        }
        armMeanTab[b] = Math.max(sumW / nPhi, 0.15);
      }
    }

    const dWeights = new Float64Array(nDisc);
    const dRec = new Float32Array(nDisc * 12);
    let dWSum = 0;
    const lop = p.lopsidedM1 ?? 0;
    const vdi = p.clumpVdi ?? 0;
    const ram = p.ramPressure ?? 0;

    for (let i = 0; i < nDisc; i++) {
      const id = drawIdx++;
      const isThick = i % 5 === 0; // 20% thick old metal-poor disc, 80% thin disc
      // Gamma(2, 1) exact exponential surface density R * exp(-R/h_R) sampling!
      const u1 = Math.max(randF32(seed, STREAM_PHOTO_STELLAR, id, 0), 1e-6);
      const u2 = Math.max(randF32(seed, STREAM_PHOTO_STELLAR, id, 1), 1e-6);
      const hR = isThick ? 1.18 : 1.0;
      let r = Math.min(-(Math.log(u1) + Math.log(u2)) * 0.55 * hR, 4.75);
      const phi = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 2);

      // m=1 azimuthal lopsidedness (dIrr / asymmetric spirals)
      if (lop > 1e-3) {
        r *= 1.0 + lop * 0.42 * Math.tanh(r) * Math.cos(phi - 0.6);
      }

      const gZ = boxMullerF32(
        randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
        randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
      );
      const zThick = isThick ? Math.max(p.thick * 2.25, 0.14) : Math.max(p.thick * 0.72, 0.042);
      // Flaring outer disc scale height
      const flare = 1.0 + 0.16 * Math.max(r - 1.5, 0);
      let x = r * Math.cos(phi);
      let y = r * Math.sin(phi);
      let z = evalDiscWarpZ(ctx, r, phi) + gZ * zThick * flare;

      // Ram-pressure ("Jellyfish") bow compression + downwind wake drift on outer gas/young stars
      if (ram > 0.02 && !isThick && r > 1.1) {
        const cRam = Math.cos(ctx.ramAngleRad);
        const sRam = Math.sin(ctx.ramAngleRad);
        const windDot = Math.cos(phi - ctx.ramAngleRad);
        if (windDot < 0) {
          // Upwind bow compression
          const comp = 1.0 - 0.24 * ram * Math.min((r - 1.1) * 0.6, 1.0) * (-windDot);
          x *= comp;
          y *= comp;
        } else {
          // Downwind stripped streamer
          const tail = ram * 0.85 * Math.pow(Math.max(r - 1.0, 0), 1.25) * windDot;
          x += cRam * tail;
          y += sRam * tail;
          z -= 0.14 * tail;
        }
      }

      const sp = isThick ? { ridge: 0, spurRidge: 0, nearestArm: 0, tangentAngle: phi + Math.PI * 0.5 } : evalSpiralResponse(ctx, r, phi, 0);
      const bin = Math.min(nRadBins - 1, Math.max(0, Math.floor((r / rMaxTab) * nRadBins)));
      const rawArmW = isThick
        ? 1.0
        : 1.0 - 0.72 * aStr + aStr * (2.65 * sp.ridge + 0.75 * sp.spurRidge);
      const normW = rawArmW / (isThick ? 1.0 : (armMeanTab[bin] ?? 1.0));

      const uPop = randF32(seed, STREAM_PHOTO_STELLAR, id, 5);
      const armBoost = isThick ? 0 : Math.min(sp.ridge + 0.5 * sp.spurRidge, 1.0) * aStr;
      let [logAge, logZ] = evalTngStellarPopulation(ctx, r, isThick ? p.thick * 2.0 : Math.abs(gZ) * zThick, armBoost, uPop);
      if (vdi > 0.1 && !isThick) {
        // High-z turbulent VDI disc is younger & lower metallicity overall
        logAge = Math.max(7.4, logAge - 1.15 * vdi);
        logZ = Math.max(-0.9, logZ - 0.35 * vdi);
      }

      // Anisotropic tangent-aligned semi-axes scaled inversely with arm multiplicity & density
      const densScale = Math.pow(Math.max(nDisc, 256) / 3600, -0.24);
      const mScale = ctx.armsEff > 2 ? 2.0 / Math.sqrt(ctx.armsEff * 2) : 1.0;
      const inArm = sp.ridge > 0.35 && !isThick;
      const sx = Math.min(Math.max((0.15 + 0.085 * r) * densScale, 0.045), 0.55);
      const sy = Math.min(Math.max((inArm ? 0.075 + 0.045 * r : 0.13 + 0.075 * r) * densScale * mScale, 0.032), 0.48);
      const sz = Math.max(zThick * 0.78, 0.025);

      dWeights[i] = normW;
      dWSum += normW;
      const o = i * 12;
      dRec[o + 0] = x;
      dRec[o + 1] = y;
      dRec[o + 2] = z;
      dRec[o + 3] = sx;
      dRec[o + 4] = sy;
      dRec[o + 5] = sz;
      dRec[o + 6] = sp.tangentAngle;
      dRec[o + 7] = logAge;
      dRec[o + 8] = logZ;
      dRec[o + 9] = inArm ? 1 : 0;
      dRec[o + 10] = id;
    }

    const totDiscLum = totalStellarLum1e6LsunR * wDisc;
    for (let i = 0; i < nDisc; i++) {
      const o = i * 12;
      const lum = (totDiscLum * (dWeights[i] ?? 1)) / Math.max(dWSum, 1e-8);
      const ang = dRec[o + 6] ?? 0;
      const q = quatFromTangentAndNormal(Math.cos(ang), Math.sin(ang), 0);

      writer.emit({
        x: dRec[o + 0] ?? 0,
        y: dRec[o + 1] ?? 0,
        z: dRec[o + 2] ?? 0,
        sx: dRec[o + 3] ?? 0.1,
        sy: dRec[o + 4] ?? 0.08,
        sz: dRec[o + 5] ?? 0.04,
        qx: q[0],
        qy: q[1],
        qz: q[2],
        qw: q[3],
        lum1e6Lsun: lum,
        u0: dRec[o + 7] ?? 9.5,
        u1: dRec[o + 8] ?? 0.0,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0,
        clsId: (dRec[o + 9] ?? 0) > 0.5 ? 1 : 0,
        component: SplatComponent.DISC,
        archetype: SplatArchetype.DIFFUSE_STELLAR,
        seedId: dRec[o + 10] ?? i,
      });
    }
  }

  // 6. Collisional Ring + Wagon-Wheel Spokes ("Cartwheel", collisionalRing > 0)
  if (nColl > 0) {
    const lumEach = (totalStellarLum1e6LsunR * fColl) / nColl;
    const rRim = 2.38;
    const rInner = 0.58;
    const nSpokes = 9;
    for (let i = 0; i < nColl; i++) {
      const id = drawIdx++;
      const uType = randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
      const g1 = boxMullerF32(
        randF32(seed, STREAM_PHOTO_STELLAR, id, 1),
        randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
      );
      const gZ = boxMullerF32(
        randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
        randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
      );
      let r = rRim;
      let phi = 2 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 5);
      let logAge = 7.15;
      let sx = 0.18;
      let sy = 0.075;
      let tang = phi + Math.PI * 0.5;

      if (uType < 0.56) {
        // Brilliant expanding outer starburst rim (sharp outer shock edge!)
        r = rRim + (g1 < 0 ? g1 * 0.14 : g1 * 0.055);
        logAge = 6.85 + 0.55 * Math.max(rRim - r, 0) * 3.0;
      } else if (uType < 0.76) {
        // Inner post-starburst ring
        r = rInner + g1 * 0.065;
        logAge = 9.35;
        sx = 0.12;
        sy = 0.06;
      } else {
        // Curved wagon-wheel spokes connecting inner ring to outer rim
        const spIdx = i % nSpokes;
        const frac = randF32(seed, STREAM_PHOTO_STELLAR, id, 5);
        r = rInner + frac * (rRim - rInner);
        phi = (2 * Math.PI * spIdx) / nSpokes + 0.52 * frac + g1 * 0.055;
        tang = phi + 0.45;
        logAge = 8.4 + 0.9 * (1 - frac);
        sx = 0.22;
        sy = 0.07;
      }

      const q = quatFromTangentAndNormal(Math.cos(tang), Math.sin(tang), 0);
      writer.emit({
        x: r * Math.cos(phi),
        y: r * Math.sin(phi),
        z: gZ * 0.045,
        sx,
        sy,
        sz: 0.042,
        qx: q[0],
        qy: q[1],
        qz: q[2],
        qw: q[3],
        lum1e6Lsun: lumEach,
        u0: logAge,
        u1: -0.25,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0.0,
        clsId: 1,
        component: SplatComponent.RING,
        archetype: SplatArchetype.DIFFUSE_STELLAR,
        seedId: id,
      });
    }
  }

  // 7. Orthogonal Polar Ring (Smirnov+23, polarRing > 0, e.g. NGC 4650A)
  if (nPolar > 0) {
    const lumEach = (totalStellarLum1e6LsunR * fPolar) / nPolar;
    const tilt = (((p.polarTiltDeg ?? 84) * Math.PI) / 180);
    const ct = Math.cos(tilt);
    const st = Math.sin(tilt);
    for (let i = 0; i < nPolar; i++) {
      const id = drawIdx++;
      const phi = 2 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
      const r = 1.45 + 0.95 * randF32(seed, STREAM_PHOTO_STELLAR, id, 1);
      const gZ = boxMullerF32(
        randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
        randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
      );
      const lx = r * Math.cos(phi);
      const ly = r * Math.sin(phi);
      const lz = gZ * 0.06;
      // Rotate around X-axis by polarTiltDeg (~84 deg orthogonal to host disc!)
      const x = lx;
      const y = ct * ly - st * lz;
      const z = st * ly + ct * lz;
      const tx = -Math.sin(phi);
      const ty = ct * Math.cos(phi);
      const tz = st * Math.cos(phi);
      const q = quatFromTangentAndNormal(tx, ty, tz, 0, -st, ct);

      writer.emit({
        x,
        y,
        z,
        sx: 0.2,
        sy: 0.09,
        sz: 0.045,
        qx: q[0],
        qy: q[1],
        qz: q[2],
        qw: q[3],
        lum1e6Lsun: lumEach,
        u0: 7.45 + 0.75 * randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
        u1: -0.35,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0.0,
        clsId: 1,
        component: SplatComponent.RING,
        archetype: SplatArchetype.DIFFUSE_STELLAR,
        seedId: id,
      });
    }
  }

  // 8. Phase-Wrapped Tidal Shells (Pop+18) & 3D Rosetta Minor-Merger Streams
  if (nTidal > 0) {
    const lumEach = (totalStellarLum1e6LsunR * fTidal) / nTidal;
    const shStr = p.tidalShells ?? 0;
    const stStr = p.streamStrength ?? 0;
    const fracShell = shStr / Math.max(shStr + stStr, 1e-5);
    const nShellSplats = Math.round(nTidal * fracShell);
    const shellRadii = [1.55, 2.05, 2.62, 3.25, 3.88];

    for (let i = 0; i < nTidal; i++) {
      const id = drawIdx++;
      if (i < nShellSplats) {
        const sIdx = i % shellRadii.length;
        const rApo = shellRadii[sIdx]!;
        const side = sIdx % 2 === 0 ? 1.0 : -1.0;
        const axisPhi = 0.28 * sIdx;
        // Phase-wrapped caustic pile-up near r_apo: r = r_apo * (1 - 0.18 * u^2)
        const uPile = randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
        const r = rApo * (1.0 - 0.16 * uPile * uPile);
        // Angular cap of opening half-angle ~48 deg
        const dAng = (randF32(seed, STREAM_PHOTO_STELLAR, id, 1) - 0.5) * 1.48;
        const dElev = (randF32(seed, STREAM_PHOTO_STELLAR, id, 2) - 0.5) * 0.95;
        const az = axisPhi + (side < 0 ? Math.PI : 0) + dAng;
        const cEl = Math.cos(dElev);
        const nx = cEl * Math.cos(az);
        const ny = cEl * Math.sin(az);
        const nz = Math.sin(dElev) * 0.72;
        const q = quatFromTangentAndNormal(-Math.sin(az), Math.cos(az), 0, nx, ny, nz);

        writer.emit({
          x: r * nx,
          y: r * ny,
          z: r * nz,
          sx: 0.26 * Math.sqrt(rApo),
          sy: 0.22 * Math.sqrt(rApo),
          sz: 0.048,
          qx: q[0],
          qy: q[1],
          qz: q[2],
          qw: q[3],
          lum1e6Lsun: lumEach * (1.15 - 0.5 * uPile),
          u0: 9.85,
          u1: -0.55,
          tauV0: 0,
          microDetail: 0,
          dustOrNeb: 0,
          clsId: 0,
          component: SplatComponent.SHELL,
          archetype: SplatArchetype.DIFFUSE_STELLAR,
          seedId: id,
        });
      } else {
        // 3D Rosetta precessing tidal stream loop (3 petals)
        const t = randF32(seed, STREAM_PHOTO_STELLAR, id, 0) * Math.PI * 3.6;
        const g1 = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, id, 1),
          randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
        );
        const g2 = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
          randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
        );
        const rOrb = 2.45 + 1.25 * Math.cos(1.38 * t);
        const incStream = 0.95;
        const lx = rOrb * Math.cos(t);
        const ly = rOrb * Math.sin(t) * Math.cos(incStream);
        const lz = rOrb * Math.sin(t) * Math.sin(incStream);
        const tx = -Math.sin(t);
        const ty = Math.cos(t) * Math.cos(incStream);
        const tz = Math.cos(t) * Math.sin(incStream);
        const q = quatFromTangentAndNormal(tx, ty, tz);

        writer.emit({
          x: lx + g1 * 0.08,
          y: ly + g2 * 0.08,
          z: lz + g1 * 0.06,
          sx: 0.26,
          sy: 0.085,
          sz: 0.075,
          qx: q[0],
          qy: q[1],
          qz: q[2],
          qw: q[3],
          lum1e6Lsun: lumEach,
          u0: 9.75,
          u1: -0.85,
          tauV0: 0,
          microDetail: 0,
          dustOrNeb: 0,
          clsId: 0,
          component: SplatComponent.STREAM,
          archetype: SplatArchetype.DIFFUSE_STELLAR,
          seedId: id,
        });
      }
    }
  }

  // 9. Interacting Companion Galaxy + Sweeping Toomre Tidal Tails ("Antennae", mergerSep > 0)
  if (nComp > 0) {
    const lumEach = (totalStellarLum1e6LsunR * fMergerComp) / nComp;
    const sep = p.mergerSep ?? 1.9;
    const mAng = ((p.mergerAngleDeg ?? 38) * Math.PI) / 180;
    const cx = sep * Math.cos(mAng);
    const cy = sep * Math.sin(mAng);
    const cz = sep * 0.16 * Math.sin(mAng * 1.5);
    const compScale = Math.sqrt(Math.min(Math.max(p.mergerMassRatio ?? 0.55, 0.15), 1.0)) * 0.78;
    const tiltC = 0.58;
    const cT = Math.cos(tiltC);
    const sT = Math.sin(tiltC);

    for (let i = 0; i < nComp; i++) {
      const id = drawIdx++;
      const uMode = randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
      if (uMode < 0.36) {
        // Two sweeping curved Toomre & Toomre (1972) tidal tails + connecting bridge!
        const isTail1 = i % 2 === 0;
        const s = randF32(seed, STREAM_PHOTO_STELLAR, id, 1);
        const gLat = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
          randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
        );
        const baseX = isTail1 ? 0 : cx;
        const baseY = isTail1 ? 0 : cy;
        const baseZ = isTail1 ? 0 : cz;
        const launch = isTail1 ? mAng + Math.PI * 0.85 : mAng - 0.22;
        const sweep = launch + (isTail1 ? 1.55 : -1.45) * Math.pow(s, 0.85);
        const rad = (0.65 + 3.85 * Math.pow(s, 1.08)) * (isTail1 ? 1.0 : 0.92);
        const tx = -Math.sin(sweep);
        const ty = Math.cos(sweep);
        const tz = (isTail1 ? 0.22 : -0.26) * (1 - 0.5 * s);
        const q = quatFromTangentAndNormal(tx, ty, tz);

        writer.emit({
          x: baseX + rad * Math.cos(sweep) + gLat * 0.12 * (0.4 + s),
          y: baseY + rad * Math.sin(sweep) + gLat * 0.12 * (0.4 + s),
          z: baseZ + (isTail1 ? 0.55 : -0.62) * s * (1.2 - 0.5 * s) + gLat * 0.06,
          sx: 0.22 + 0.16 * s,
          sy: 0.095 + 0.06 * s,
          sz: 0.065,
          qx: q[0],
          qy: q[1],
          qz: q[2],
          qw: q[3],
          lum1e6Lsun: lumEach * (1.15 - 0.55 * s),
          u0: 8.65 + 0.95 * s,
          u1: -0.25,
          tauV0: 0,
          microDetail: 0,
          dustOrNeb: 0,
          clsId: 1,
          component: SplatComponent.TIDAL,
          archetype: SplatArchetype.DIFFUSE_STELLAR,
          seedId: id,
        });
      } else if (uMode < 0.56) {
        // Companion golden bulge
        const uR = randF32(seed, STREAM_PHOTO_STELLAR, id, 1);
        const uCos = 2 * randF32(seed, STREAM_PHOTO_STELLAR, id, 2) - 1;
        const phi = 2 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 3);
        const r3 = sampleSersic3DRadius(uR, 2.6, 0.26 * compScale);
        const sinTh = Math.sqrt(Math.max(1 - uCos * uCos, 0));
        const sb = Math.max(0.045, 0.12 * compScale + 0.35 * r3);
        writer.emit({
          x: cx + r3 * sinTh * Math.cos(phi),
          y: cy + r3 * sinTh * Math.sin(phi),
          z: cz + r3 * uCos * 0.8,
          sx: sb,
          sy: sb,
          sz: sb * 0.82,
          qx: 0,
          qy: 0,
          qz: 0,
          qw: 1,
          lum1e6Lsun: lumEach * 1.35,
          u0: 9.88,
          u1: 0.05,
          tauV0: 0,
          microDetail: 0,
          dustOrNeb: 0,
          clsId: 0,
          component: SplatComponent.BULGE,
          archetype: SplatArchetype.DIFFUSE_STELLAR,
          seedId: id,
        });
      } else {
        // Companion tilted spiral disc
        const u1 = Math.max(randF32(seed, STREAM_PHOTO_STELLAR, id, 1), 1e-5);
        const u2 = Math.max(randF32(seed, STREAM_PHOTO_STELLAR, id, 2), 1e-5);
        const r = Math.min(-(Math.log(u1) + Math.log(u2)) * 0.48 * compScale, 2.4 * compScale);
        const phi = 2 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 3);
        const gZ = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
          randF32(seed, STREAM_PHOTO_STELLAR, id, 5),
        );
        const armW = 0.5 + 0.5 * Math.cos(2 * (phi - 2.6 * Math.log(r + 0.18)));
        const lx = r * Math.cos(phi);
        const ly = r * Math.sin(phi);
        const lz = gZ * 0.045 * compScale;
        const q = quatFromTangentAndNormal(-Math.sin(phi), cT * Math.cos(phi), sT * Math.cos(phi), 0, -sT, cT);

        writer.emit({
          x: cx + lx,
          y: cy + cT * ly - sT * lz,
          z: cz + sT * ly + cT * lz,
          sx: 0.14 * compScale,
          sy: 0.08 * compScale,
          sz: 0.036 * compScale,
          qx: q[0],
          qy: q[1],
          qz: q[2],
          qw: q[3],
          lum1e6Lsun: lumEach * (0.65 + 0.7 * armW),
          u0: 8.55 - 0.9 * armW,
          u1: -0.08,
          tauV0: 0,
          microDetail: 0,
          dustOrNeb: 0,
          clsId: 1,
          component: SplatComponent.DISC,
          archetype: SplatArchetype.DIFFUSE_STELLAR,
          seedId: id,
        });
      }
    }
  }
}
