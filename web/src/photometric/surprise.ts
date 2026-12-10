import { ALL_SCENARIOS, ROSSE_45_SCENARIOS, type GalaxyScenarioSpec } from './presets';
import { MERGER_DEFAULT_MTIME } from './sim/merger-sim';
import type { ArtefactOverlayMode, MergerGalaxyType, ObsState, ProceduralGalaxyParams } from './types';

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

/** Hart et al. (2016) / Rosse ADR 0130 empirical spiral arm multiplicity distribution. */
export function sampleLitArms(u: number, hasCompanion: boolean): number {
  if (u < 0.18) return 0;
  if (hasCompanion) return 2;
  const v = (u - 0.18) / 0.82;
  return v < 0.65 ? 2 : v < 0.83 ? 3 : v < 0.95 ? 4 : 1;
}

/** Comeron et al. (2014, ARRAKIS) / Rosse ADR 0130 empirical resonance ring probability. */
export function sampleLitRingRate(bar: number, bulge: number): number {
  return 0.25 * (bar > 0.05 ? 1.18 : 0.86) * (0.7 + 0.75 * Math.min(1, bulge / 0.4));
}

/** Lambas+92 / Tremblay & Merritt (1996) / Rosse ADR 0131 triangular elliptical apparent b/a law. */
export function sampleEllipticalAxisRatio(u: number): number {
  const lo = 0.45;
  const mode = 0.78;
  const hi = 1.0;
  const fc = (mode - lo) / (hi - lo);
  const q =
    u < fc
      ? lo + Math.sqrt(u * (hi - lo) * (mode - lo))
      : hi - Math.sqrt((1 - u) * (hi - lo) * (hi - mode));
  return round2(Math.min(0.98, q));
}

export function sampleMergerStage(u: number): number {
  return u < 0.24 ? -1.1 + 1.35 * (u / 0.24) : 0.35 + 4.15 * ((u - 0.24) / 0.76);
}

export interface SurpriseGalaxyResult {
  baseScenario: GalaxyScenarioSpec;
  params: ProceduralGalaxyParams;
  camera: {
    inclDeg: number;
    azDeg: number;
    paDeg: number;
    zoom: number;
  };
  obsPatch: Partial<ObsState>;
}

/**
 * Port of Ma1achy/Rosse `src/ui/surprise.ts`: picks from the 45 Rosse + TNG50 astrophysical
 * archetypes and draws fresh physical orientation, chirality, pitch, bar/ring/bulge morphology,
 * KDK dynamical mergers, placed foreground stars, or strong gravitational lenses!
 */
export function generateSurpriseGalaxy(
  r: () => number = Math.random,
): SurpriseGalaxyResult {
  // Exclude pure calibration-only artefact exposures from base draw so Surprise always produces a rich scene
  const pool = (ROSSE_45_SCENARIOS.length > 0 ? ALL_SCENARIOS : ALL_SCENARIOS).filter(
    (s) => s.params.subjectMode !== 'artefact',
  );
  const base = pool[Math.floor(r() * pool.length)] ?? pool[0]!;
  const p: ProceduralGalaxyParams = structuredClone(base.params);
  const cam = { ...base.camera };
  const obsPatch: Partial<ObsState> = { ...(base.obsPatch ?? {}) };

  p.seed = 1 + Math.floor(r() * 99999);
  p.winding = r() < 0.5 ? -1 : 1;
  p.vary = round2(0.32 + 0.68 * r());
  cam.inclDeg = base.params.prolate || base.id === 'edge_on' ? cam.inclDeg : Math.round(12 + r() * 75);
  cam.azDeg = Math.round((r() - 0.5) * 180);
  cam.paDeg = Math.round((r() - 0.5) * 180);

  if (p.subjectMode !== 'star' && !p.mergerActive && !(obsPatch.enableLensing ?? false)) {
    if (r() < 0.18) {
      p.companions = round2(0.4 + 0.55 * r());
    }
    if (p.bulge > 0.82 && p.arms === 0) {
      if (!p.prolate) {
        p.bulgeFlat = sampleEllipticalAxisRatio(r());
      }
    } else {
      p.arms = sampleLitArms(r(), (p.companions ?? 0) > 0.1);
      p.pitchDeg = Math.round(9 + r() * 27);
      p.bar = r() < 0.36 ? round2(0.45 + 0.5 * r()) : 0;
      p.barLen = p.bar > 0.2 ? round2(0.75 + 0.6 * r()) : 0.6;
      p.bpPseudobulge = p.bar > 0.55 ? round2(0.35 + 0.45 * r()) : 0;
      p.bulge = round2(0.04 + r() * r() * 0.55);
      p.ring = r() < sampleLitRingRate(p.bar, p.bulge) ? round2(0.55 + 0.4 * r()) : 0;
      p.flocc = p.arms > 0 && r() < 0.28 ? round2(0.4 + 0.5 * r()) : round2(0.14 + 0.2 * r());
      p.dust = round2(0.45 + 0.75 * r());
      p.knots = p.arms > 0 ? round2(0.45 + 0.5 * r()) : round2(0.15 * r());
    }

    // 18% chance to upgrade into a fresh dynamical two-galaxy KDK encounter!
    if (r() < 0.18) {
      const pickType = (): MergerGalaxyType => {
        const u = r();
        return u < 0.62 ? 'spiral' : u < 0.82 ? 'lenticular' : 'elliptical';
      };
      p.mergerActive = true;
      p.mTime = MERGER_DEFAULT_MTIME;
      p.mergerMassRatio = round2(0.16 + 0.84 * r());
      p.mPeri = round2(0.8 + 1.45 * r());
      p.mStage = round2(sampleMergerStage(r()));
      p.mSpin1 = Math.round(r() * 90);
      p.mSpin2 = Math.round(r() * 175);
      p.mTilt = Math.round(r() < 0.55 ? r() * 28 : r() * 85);
      p.mEcc = round2(0.86 + 0.26 * r());
      p.mFriction = r() < 0.35 ? 0.65 : 0.3;
      p.mType1 = pickType();
      p.mType2 = pickType();
      p.mArms1 = 1 + Math.floor(r() * 4);
      p.mArms2 = 1 + Math.floor(r() * 4);
      p.mBar1 = r() < 0.25 ? 1 : 0;
      p.mBar2 = r() < 0.2 ? 1 : 0;
      cam.zoom = 0.9;
    }
  }

  // Optional placed bright 3D Milky Way star (~13%) & rare physical exposure artefact (~6%)
  if (p.subjectMode !== 'star') {
    if (r() < 0.13) {
      p.ovStar = round2(0.45 + 0.5 * r());
      p.ovStarDist = round2(1.1 + 1.35 * r());
      p.ovStarAngleDeg = Math.round(r() * 360);
    } else {
      p.ovStar = 0;
    }
    const arts: ArtefactOverlayMode[] = ['trail', 'ghost', 'cosmic'];
    obsPatch.artefactMode = r() < 0.06 ? (arts[Math.floor(r() * 3)] ?? 'none') : (obsPatch.artefactMode ?? 'none');
  }

  return {
    baseScenario: base,
    params: p,
    camera: cam,
    obsPatch,
  };
}
