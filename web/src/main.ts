import GUI from 'lil-gui';
import './style.css';
import {
  defaultCamera,
  enterFlyFromOrbit,
  enterOrbitFromFly,
  mat3ToQuat,
  orbitDragScreenDelta,
  panOrbitScreenDelta,
  screenPointToGalaxyTarget3D,
  stepFlyCamera,
  zoomOrbitAtScreenPoint,
  type CameraControlMode,
  type CameraState,
  type FlyInputState,
} from './rosse-core/camera';
import { anyVectorOverlayActive, renderDebugOverlay } from './photometric/debug-overlay';
import {
  decodeStateFromHash,
  encodeStateToHash,
  exportSplatsToDotSplat,
  exportSplatsToPly,
  serializeGalaxyState,
} from './photometric/export';
import { PRESETS, type CorePresetId } from './photometric/procedural';
import { PhotometricGalaxyRenderer, type FrameTelemetry } from './photometric/renderer';
import { REGISTERED_BANDS, SURVEY_PRESETS } from './photometric/spectra';
import { tierBudgets } from './photometric/subsystems/galaxy-field';
import type {
  DebugOverlayConfig,
  DiffractionSpikeMode,
  ObsState,
  PersistentGalaxyState,
  ProceduralGalaxyParams,
  QualityTierId,
  ShaderDebugMode,
  SurveyPresetId,
} from './photometric/types';

export interface GalaxyViewerApi {
  getState: () => {
    params: ProceduralGalaxyParams;
    camera: CameraState;
    obs: ObsState;
    debug: DebugOverlayConfig;
    lastTelemetry: FrameTelemetry | null;
  };
  setPreset: (id: CorePresetId) => void;
  setParams: (patch: Partial<ProceduralGalaxyParams>) => void;
  setObs: (patch: Partial<ObsState>) => void;
  setCamera: (patch: Partial<CameraState>) => void;
  setCameraMode: (mode: CameraControlMode) => void;
  setZoom: (zoom: number, panGal?: [number, number, number]) => void;
  setWavelengthUm: (centerUm: number) => void;
  setSurveyPreset: (preset: SurveyPresetId) => void;
  setDebugOverlay: (patch: Partial<DebugOverlayConfig>) => void;
  stepFly: (input: Partial<FlyInputState>, dtSec: number) => void;
}

declare global {
  interface Window {
    __galaxyRenderer?: PhotometricGalaxyRenderer;
    __galaxyViewer?: GalaxyViewerApi;
  }
}

const PRESET_META: Record<
  CorePresetId,
  {
    label: string;
    inclDeg: number;
    azDeg: number;
    paDeg: number;
    zoom: number;
    enableLensing?: boolean;
    einsteinRadius?: number;
  }
> = {
  spiral: {
    label: '1. Grand-Design Spiral (M51 / NGC 628)',
    inclDeg: 26,
    azDeg: 18,
    paDeg: 0,
    zoom: 1.16,
  },
  barred: {
    label: '2. Barred B/P + Leading Dust Shocks (NGC 1300)',
    inclDeg: 34,
    azDeg: 42,
    paDeg: 0,
    zoom: 1.15,
  },
  flocculent: {
    label: '3. Flocculent Multi-Arm Disc (NGC 4414)',
    inclDeg: 32,
    azDeg: 28,
    paDeg: 0,
    zoom: 1.18,
  },
  clumpy_vdi: {
    label: '4. High-z Clumpy VDI Disc (TNG50 z~2)',
    inclDeg: 36,
    azDeg: 15,
    paDeg: 0,
    zoom: 1.15,
  },
  edge_on: {
    label: '5. Warped Edge-On + Dust Chimneys (NGC 891 / 4013)',
    inclDeg: 86.5,
    azDeg: 22,
    paDeg: 0,
    zoom: 1.24,
  },
  quenched_s0: {
    label: '6. Kinetic-AGN Quenched Lenticular S0 + Bicone',
    inclDeg: 58,
    azDeg: 24,
    paDeg: 0,
    zoom: 1.12,
  },
  elliptical: {
    label: '7. Giant cD Elliptical + Globular Swarm (M87)',
    inclDeg: 38,
    azDeg: 12,
    paDeg: 0,
    zoom: 1.1,
  },
  tidal_shells: {
    label: '8. Phase-Wrapped Tidal Shells + Stream (NGC 474)',
    inclDeg: 44,
    azDeg: 18,
    paDeg: 0,
    zoom: 0.88,
  },
  antennae_merger: {
    label: '9. Interacting Major Merger (Antennae Tails)',
    inclDeg: 32,
    azDeg: 14,
    paDeg: 0,
    zoom: 0.82,
  },
  cartwheel_ring: {
    label: '10. Collisional Ring + Spokes (Cartwheel)',
    inclDeg: 38,
    azDeg: 25,
    paDeg: 0,
    zoom: 0.96,
  },
  polar_ring: {
    label: '11. Orthogonal Polar-Ring S0 (NGC 4650A)',
    inclDeg: 74,
    azDeg: 28,
    paDeg: 0,
    zoom: 1.04,
  },
  jellyfish_rps: {
    label: '12. Ram-Pressure Jellyfish Wake (JW100 / TNG50)',
    inclDeg: 46,
    azDeg: -18,
    paDeg: 0,
    zoom: 0.88,
  },
  dwarf_irr: {
    label: '13. Lopsided Low-Z Dwarf Irregular (dIrr)',
    inclDeg: 34,
    azDeg: 20,
    paDeg: 0,
    zoom: 1.25,
  },
  einstein_lens: {
    label: '14. Strong Lens: Cosmic Horseshoe Einstein Ring',
    inclDeg: 35,
    azDeg: 10,
    paDeg: 0,
    zoom: 1.12,
    enableLensing: true,
    einsteinRadius: 1.28,
  },
  ring12: {
    label: '15. Sandbox: 12-Arm Multi-Ring (Unrestricted)',
    inclDeg: 32,
    azDeg: 20,
    paDeg: 0,
    zoom: 1.05,
  },
};

function makeDefaultObs(): ObsState {
  const s = SURVEY_PRESETS.hst_true_halpha;
  return {
    surveyPreset: 'hst_true_halpha',
    bandIds: [...s.bandIds] as [string, string, string],
    bandWavelengthsUm: [...s.wavelengthsUm] as [number, number, number],
    bandLabels: [...s.bandLabels] as [string, string, string],
    distanceMpc: 100.0,
    redshiftZ: 0.023,
    displayPsfSigmaPx: s.displayPsfSigmaPx,
    exposureScale: 0.2,
    enableDust: true,
    presentMode: 1,
    provenanceFilter: -1,
    displayGainMult: 1.0,
    halphaNarrowbandWeight: s.halphaNarrowbandWeight,
    shaderDebugMode: 0,
    enableDeepField: true,
    deepFieldDensity: 1.0,
    enableMilkyWayStars: true,
    spikeMode: 'jwst_6plus2',
    spikeStrength: 1.0,
    enableLensing: false,
    einsteinRadius: 1.25,
    lensAxisRatioQ: 0.78,
    lensCoreRadius: 0.03,
    lensPaDeg: 18,
    shearGamma: 0.045,
    shearPhiDeg: 25,
    enableLensedSource: true,
    sourceOffsetX: 0.055,
    sourceOffsetY: 0.025,
    sourceScale: 0.16,
    sourceRedshiftZ: 1.85,
  };
}

function makeDefaultDebugConfig(): DebugOverlayConfig {
  return {
    shaderDebugMode: 0,
    showAxesAndDustBox: false,
    showDepthSlabPlanes: false,
    showMortonBricks: false,
    showHierarchyTree: false,
    showSplatEllipses: false,
    ellipseColorBy: 'component',
    maxEllipses: 450,
    ellipseSigma: 1.5,
    showFlyReticle: true,
    showCriticalCaustics: false,
  };
}

function ensureParamDefaults(p: ProceduralGalaxyParams): ProceduralGalaxyParams {
  p.qualityTier ??= 'desktop_96k';
  p.enableDiffuseStellar ??= true;
  p.enableFractalDust ??= true;
  p.enableHiiNebulae ??= true;
  p.enableStarClusters ??= true;
  p.enableCameraStars ??= true;
  p.bpPseudobulge ??= 0;
  p.warpStrength ??= 0;
  p.warpAngleDeg ??= 20;
  p.lopsidedM1 ??= 0;
  p.quenchRadius ??= 0;
  p.agnStrength ??= 0;
  p.agnConeDeg ??= 30;
  p.clumpVdi ??= 0;
  p.tidalShells ??= 0;
  p.streamStrength ??= 0;
  p.mergerSep ??= 0;
  p.mergerAngleDeg ??= 36;
  p.mergerMassRatio ??= 0.75;
  p.collisionalRing ??= 0;
  p.polarRing ??= 0;
  p.polarTiltDeg ??= 84;
  p.ramPressure ??= 0;
  p.ramAngleDeg ??= 32;
  p.gcSwarm ??= 0;
  return p;
}

function continuousWavelengthTriplet(centerUm: number): [number, number, number] {
  return [
    Math.min(centerUm * 1.22, 600),
    centerUm,
    Math.max(centerUm / 1.22, 0.11),
  ];
}

function regimeLabelForWavelength(um: number): string {
  if (um < 0.32) return 'Ultraviolet (Young OB)';
  if (um < 0.95) return 'Optical (Stars + Hα + Dust Lanes)';
  if (um < 4.5) return 'Near-IR (Old Stellar Mass)';
  if (um < 30.0) return 'Mid-IR (DL07 PAH + Warm Dust)';
  return 'Far-IR / Sub-mm (Cold Dust)';
}

function downloadBlob(data: BlobPart, filename: string, mime: string): void {
  const blob = new Blob([data], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

async function boot(): Promise<void> {
  const canvas = document.getElementById('galaxy-canvas') as HTMLCanvasElement;
  const overlayCanvas = document.getElementById('debug-overlay') as HTMLCanvasElement;
  const guiDock = document.getElementById('gui-dock') as HTMLDivElement;

  const statBackend = document.getElementById('stat-backend') as HTMLElement;
  const statFps = document.getElementById('stat-fps') as HTMLElement;
  const statSplats = document.getElementById('stat-splats') as HTMLElement;
  const statPool = document.getElementById('stat-pool') as HTMLElement;
  const statBricks = document.getElementById('stat-bricks') as HTMLElement;
  const statCamera = document.getElementById('stat-camera') as HTMLElement;
  const statBand = document.getElementById('stat-band') as HTMLElement;
  const debugLegend = document.getElementById('debug-legend') as HTMLElement;
  const controlsHint = document.getElementById('controls-hint') as HTMLElement;
  const btnModeOrbit = document.getElementById('btn-mode-orbit') as HTMLButtonElement;
  const btnModeFly = document.getElementById('btn-mode-fly') as HTMLButtonElement;
  const btnToggleGui = document.getElementById('btn-toggle-gui') as HTMLButtonElement;

  const renderer = new PhotometricGalaxyRenderer(canvas);
  const backendKind = await renderer.init();
  window.__galaxyRenderer = renderer;

  statBackend.textContent = backendKind === 'webgpu' ? 'WebGPU 3DGRT' : 'Canvas2D';
  if (backendKind !== 'webgpu') {
    statBackend.style.color = '#fbbf24';
  }

  let activePreset: CorePresetId = 'spiral';
  let params: ProceduralGalaxyParams = ensureParamDefaults(structuredClone(PRESETS.spiral));
  const initMeta = PRESET_META.spiral;
  let camera: CameraState = {
    ...defaultCamera(Math.max(256, window.innerWidth), Math.max(256, window.innerHeight)),
    inclDeg: initMeta.inclDeg,
    azDeg: initMeta.azDeg,
    paDeg: initMeta.paDeg,
    zoom: initMeta.zoom,
  };
  let obs: ObsState = makeDefaultObs();
  const debugCfg: DebugOverlayConfig = makeDefaultDebugConfig();

  const fromHash = decodeStateFromHash(window.location.hash);
  if (fromHash) {
    params = ensureParamDefaults(fromHash.params);
    camera = {
      ...defaultCamera(window.innerWidth, window.innerHeight),
      ...fromHash.camera,
      width: Math.max(256, window.innerWidth),
      height: Math.max(256, window.innerHeight),
    };
    obs = { ...makeDefaultObs(), ...fromHash.obs };
  }

  const undoStack: string[] = [];
  const redoStack: string[] = [];
  const pushUndo = (): void => {
    const snap = serializeGalaxyState({ version: 'galaxy-jepa-s0-v3', params, camera, obs });
    if (undoStack[undoStack.length - 1] !== snap) {
      undoStack.push(snap);
      if (undoStack.length > 50) undoStack.shift();
      redoStack.length = 0;
    }
  };

  let dirty = true;
  let lastTelemetry: FrameTelemetry | null = null;
  let smoothedFps = 60.0;

  const hierarchy = renderer.getHierarchy();
  const uiBridge = {
    preset: activePreset as CorePresetId,
    qualityTier: (params.qualityTier ?? 'desktop_96k') as QualityTierId,
    cameraMode: (camera.mode ?? 'orbit') as CameraControlMode,
    log10LambdaUm: Math.log10(0.5308),
    lambdaReadout: '0.53 µm (HST True-Colour + Hα)',
    bandR: obs.bandIds[0],
    bandG: obs.bandIds[1],
    bandB: obs.bandIds[2],
    linearCanonical: obs.presentMode === 0,
    flySpeed: camera.flySpeed ?? 2.2,
    fovYDeg: camera.fovYDeg ?? 55,
    nearClip: camera.nearClip ?? 0.02,
    maxHierarchyLevel: hierarchy.maxLevel,
    rSplitPx: hierarchy.rSplitPx,
    rFadePx: hierarchy.rFadePx,
    etaSpread: hierarchy.etaSpread,
    maxSpawnsPerFrame: hierarchy.maxSpawnsPerFrame,
  };

  const gui = new GUI({ container: guiDock, title: 'Galaxy-JEPA S0 v3: 3DGRT & TNG50 Engine' });

  const markDirty = (): void => {
    dirty = true;
  };

  const syncModeUi = (): void => {
    const isFly = camera.mode === 'fly';
    uiBridge.cameraMode = isFly ? 'fly' : 'orbit';
    btnModeOrbit.classList.toggle('active', !isFly);
    btnModeFly.classList.toggle('active', isFly);
    canvas.classList.toggle('fly-cursor', isFly);
    controlsHint.textContent = isFly
      ? 'Click/Drag: Look · WASD: Fly · Space: Up · Shift: Down · Q/E: Roll · Wheel: Speed · [F]: Orbit'
      : 'L-Drag: Orbit · R-Drag / Shift+Drag: Pan · Wheel: Cursor Zoom (96×) · Dbl-Click: Focus 3D Pivot · [F]: Fly';
  };

  const switchCameraMode = (targetMode: CameraControlMode): void => {
    const cur = camera.mode ?? 'orbit';
    if (cur === targetMode) return;
    if (targetMode === 'fly') {
      enterFlyFromOrbit(camera);
    } else {
      if (document.pointerLockElement === canvas) {
        document.exitPointerLock();
      }
      enterOrbitFromFly(camera);
    }
    uiBridge.flySpeed = camera.flySpeed ?? 2.2;
    uiBridge.fovYDeg = camera.fovYDeg ?? 55;
    syncModeUi();
    markDirty();
  };

  btnModeOrbit.addEventListener('click', () => switchCameraMode('orbit'));
  btnModeFly.addEventListener('click', () => switchCameraMode('fly'));
  btnToggleGui.addEventListener('click', () => guiDock.classList.toggle('hidden'));

  const updateDebugLegend = (): void => {
    const chips: [string, string][] = [];
    const sm = obs.shaderDebugMode ?? 0;
    if (sm === 1) {
      chips.push(['#320a5e', 'Low τ_V'], ['#d9483b', 'Mid τ_V'], ['#fcf89e', 'High τ_V > 3']);
    } else if (sm === 2) {
      chips.push(['#ef4444', 'Red Trans T_R'], ['#22c55e', 'Green Trans T_G'], ['#3b82f6', 'Blue Trans T_B']);
    } else if (
      sm === 3 ||
      (debugCfg.showSplatEllipses && debugCfg.ellipseColorBy === 'hierarchy') ||
      debugCfg.showHierarchyTree ||
      debugCfg.showDepthSlabPlanes
    ) {
      chips.push(
        ['#388eff', 'L0 Base'],
        ['#29eb7a', 'L1 / Octree 1'],
        ['#ffb824', 'L2 / Octree 2'],
        ['#fa3de0', 'L3+ Deep Zoom'],
      );
    } else if (sm === 4 || (debugCfg.showSplatEllipses && debugCfg.ellipseColorBy === 'component')) {
      chips.push(
        ['#ffc73d', 'Bulge'],
        ['#3d8aff', 'Disc'],
        ['#ff7524', 'Bar'],
        ['#eb4728', '3DGRT Fractal Dust'],
        ['#ff38b8', 'H II Shell'],
        ['#2ef28f', 'Star Cluster'],
        ['#e0f5ff', 'Resolved Star'],
      );
    } else if (sm === 5) {
      chips.push(['#1f8feb', '1–15 Prims'], ['#2ee685', '50 Prims'], ['#f5c726', '120 Prims'], ['#f03324', '220+ Overdraw']);
    }
    if (debugCfg.showMortonBricks) {
      chips.push(['#2ee680', 'Brick Subdiv'], ['#58a6ff', 'Brick L0'], ['#f05252', 'Brick Culled']);
    }
    if (chips.length === 0) {
      debugLegend.classList.add('hidden');
      debugLegend.innerHTML = '';
    } else {
      debugLegend.classList.remove('hidden');
      debugLegend.innerHTML = chips
        .map(
          ([col, lbl]) =>
            `<span class="legend-chip"><span class="legend-swatch" style="background:${col}"></span>${lbl}</span>`,
        )
        .join('');
    }
  };

  const applyQualityTier = (tier: QualityTierId): void => {
    uiBridge.qualityTier = tier;
    params.qualityTier = tier;
    const b = tierBudgets(tier);
    params.nStellar = b.nStellarMacro;
    if (params.dust > 0.01) {
      params.nDustEmit = b.nDustMacro;
    }
    gui.controllersRecursive().forEach((c) => c.updateDisplay());
    markDirty();
  };

  const applyPreset = (id: CorePresetId): void => {
    pushUndo();
    activePreset = id;
    uiBridge.preset = id;
    const currentTier = uiBridge.qualityTier;
    const nextParams = ensureParamDefaults(structuredClone(PRESETS[id]));
    // Reset all fields cleanly so previous preset's TNG flags don't linger
    for (const k of Object.keys(params) as (keyof ProceduralGalaxyParams)[]) {
      delete params[k];
    }
    Object.assign(params, nextParams);
    applyQualityTier(currentTier);

    const meta = PRESET_META[id];
    camera.mode = 'orbit';
    camera.inclDeg = meta.inclDeg;
    camera.azDeg = meta.azDeg;
    camera.paDeg = meta.paDeg;
    camera.zoom = meta.zoom;
    camera.panGal = [0, 0, 0];

    obs.enableLensing = Boolean(meta.enableLensing);
    if (meta.einsteinRadius !== undefined) {
      obs.einsteinRadius = meta.einsteinRadius;
      obs.enableLensedSource = true;
    }

    if (document.pointerLockElement === canvas) {
      document.exitPointerLock();
    }
    syncModeUi();
    gui.controllersRecursive().forEach((c) => c.updateDisplay());
    markDirty();
  };

  const applySurveyPreset = (pid: SurveyPresetId): void => {
    obs.surveyPreset = pid;
    if (pid !== 'custom_lambda' && pid !== 'custom_bands') {
      const s = SURVEY_PRESETS[pid];
      obs.bandIds = [...s.bandIds] as [string, string, string];
      obs.bandWavelengthsUm = [...s.wavelengthsUm] as [number, number, number];
      obs.bandLabels = [...s.bandLabels] as [string, string, string];
      obs.displayPsfSigmaPx = s.displayPsfSigmaPx;
      obs.halphaNarrowbandWeight = s.halphaNarrowbandWeight ?? 0;
      uiBridge.bandR = s.bandIds[0];
      uiBridge.bandG = s.bandIds[1];
      uiBridge.bandB = s.bandIds[2];
      uiBridge.log10LambdaUm = Number(Math.log10(s.wavelengthsUm[1]).toFixed(3));
      uiBridge.lambdaReadout = `${s.wavelengthsUm[1].toFixed(2)} µm`;
    } else if (pid === 'custom_bands') {
      obs.halphaNarrowbandWeight = 0;
      const findB = (id: string) =>
        REGISTERED_BANDS.find((b) => b.id === id) ?? REGISTERED_BANDS[4]!;
      const br = findB(uiBridge.bandR);
      const bg = findB(uiBridge.bandG);
      const bb = findB(uiBridge.bandB);
      obs.bandIds = [br.id, bg.id, bb.id];
      obs.bandWavelengthsUm = [
        br.effectiveWavelengthUm,
        bg.effectiveWavelengthUm,
        bb.effectiveWavelengthUm,
      ];
      obs.bandLabels = [
        `${br.id} (${br.effectiveWavelengthUm.toFixed(2)} µm)`,
        `${bg.id} (${bg.effectiveWavelengthUm.toFixed(2)} µm)`,
        `${bb.id} (${bb.effectiveWavelengthUm.toFixed(2)} µm)`,
      ];
    }
    gui.controllersRecursive().forEach((c) => c.updateDisplay());
    markDirty();
  };

  const applyContinuousWavelength = (centerUm: number): void => {
    const clamped = Math.min(Math.max(centerUm, 0.12), 500.0);
    uiBridge.log10LambdaUm = Number(Math.log10(clamped).toFixed(3));
    const labelStr = clamped >= 10 ? `${clamped.toFixed(1)} µm` : `${clamped.toFixed(2)} µm`;
    uiBridge.lambdaReadout = `${labelStr} (${regimeLabelForWavelength(clamped)})`;
    const trip = continuousWavelengthTriplet(clamped);
    obs.surveyPreset = 'custom_lambda';
    obs.halphaNarrowbandWeight = 0;
    obs.bandIds = ['custom_r', 'custom_g', 'custom_b'];
    obs.bandWavelengthsUm = trip;
    obs.bandLabels = [
      `${trip[0].toFixed(2)} µm`,
      `${trip[1].toFixed(2)} µm`,
      `${trip[2].toFixed(2)} µm`,
    ];
    markDirty();
  };

  // =========================================================================
  // Folder 1: IllustrisTNG Presets, Quality Tier & Compositional Subsystems
  // =========================================================================
  const fPreset = gui.addFolder('1. TNG50 Presets & Subsystems');
  const presetOptions: Record<string, CorePresetId> = {};
  for (const [k, v] of Object.entries(PRESET_META) as [CorePresetId, (typeof PRESET_META)['spiral']][]) {
    presetOptions[v.label] = k;
  }
  fPreset
    .add(uiBridge, 'preset', presetOptions)
    .name('IllustrisTNG Preset')
    .onChange((id: CorePresetId) => applyPreset(id));
  fPreset
    .add(uiBridge, 'qualityTier', {
      'Laptop Balanced (~32k Prims)': 'laptop_32k',
      'Desktop High (~96k Prims, Default)': 'desktop_96k',
      'Workstation Ultra (~180k Prims)': 'ultra_180k',
    })
    .name('Quality Tier')
    .onChange((t: QualityTierId) => applyQualityTier(t));
  fPreset.add(params, 'seed', 1, 999999, 1).name('RNG Seed').listen().onChange(markDirty);
  fPreset
    .add(
      {
        reroll: () => {
          pushUndo();
          params.seed = ((params.seed * 1664525 + 1013904223) >>> 0) % 100000;
          markDirty();
        },
      },
      'reroll',
    )
    .name('Randomise Galaxy Seed');
  fPreset.add(params, 'enableDiffuseStellar').name('Subsystem: Diffuse Stellar').listen().onChange(markDirty);
  fPreset.add(params, 'enableFractalDust').name('Subsystem: 3DGRT Fractal Dust').listen().onChange(markDirty);
  fPreset.add(params, 'enableHiiNebulae').name('Subsystem: Frothy H II Shells').listen().onChange(markDirty);
  fPreset.add(params, 'enableStarClusters').name('Subsystem: OB & Globulars').listen().onChange(markDirty);
  fPreset.add(params, 'enableCameraStars').name('Subsystem: SpaceEngine Stars').listen().onChange(markDirty);

  // =========================================================================
  // Folder 2: Wavelength, HST H-alpha, Filters & Observation
  // =========================================================================
  const fBands = gui.addFolder('2. Wavelength, Filters & Obs');
  fBands
    .add(obs, 'surveyPreset', {
      'HST True-Colour + Hα (Default)': 'hst_true_halpha',
      'SDSS Optical (i / r / g)': 'sdss_opt',
      'Roman + JWST Near-IR (1.15–2.0 µm)': 'nir_roman_jwst',
      'GALEX Ultraviolet (g / NUV / FUV)': 'galex_uv',
      'JWST MIRI PAH Dust (21 / 11.3 / 7.7 µm)': 'jwst_miri',
      'Custom 3-Filter SVO Selection': 'custom_bands',
      'Continuous Wavelength Scrubber (λ)': 'custom_lambda',
    })
    .name('Survey / Palette')
    .listen()
    .onChange((pid: SurveyPresetId) => applySurveyPreset(pid));
  fBands
    .add(uiBridge, 'log10LambdaUm', -0.92, 2.7, 0.005)
    .name('Log10 λ (0.12–500 µm)')
    .listen()
    .onChange((lg: number) => applyContinuousWavelength(Math.pow(10, lg)));
  fBands.add(uiBridge, 'lambdaReadout').name('Active λ Regime').listen().disable();

  const bandSelectMap: Record<string, string> = {};
  for (const b of REGISTERED_BANDS) {
    bandSelectMap[`${b.id} (${b.effectiveWavelengthUm.toFixed(2)} µm)`] = b.id;
  }
  const onCustomChannelChange = (): void => applySurveyPreset('custom_bands');
  fBands.add(uiBridge, 'bandR', bandSelectMap).name('Red Ch Filter').listen().onChange(onCustomChannelChange);
  fBands.add(uiBridge, 'bandG', bandSelectMap).name('Green Ch Filter').listen().onChange(onCustomChannelChange);
  fBands.add(uiBridge, 'bandB', bandSelectMap).name('Blue Ch Filter').listen().onChange(onCustomChannelChange);

  fBands.add(obs, 'distanceMpc', 15, 500, 5).name('Distance D_L (Mpc)').listen().onChange(markDirty);
  fBands.add(obs, 'redshiftZ', 0.0, 2.0, 0.005).name('Redshift z').listen().onChange(markDirty);
  fBands.add(obs, 'displayPsfSigmaPx', 0.0, 3.0, 0.05).name('Display PSF σ (px)').listen().onChange(markDirty);
  fBands.add(obs, 'displayGainMult', 0.15, 4.0, 0.05).name('Display Gain ×').listen().onChange(markDirty);
  fBands.add(obs, 'enableDust').name('3D Dust Extinction').listen().onChange(markDirty);
  fBands
    .add(uiBridge, 'linearCanonical')
    .name('Canonical Linear (nMgy)')
    .listen()
    .onChange((lin: boolean) => {
      obs.presentMode = lin ? 0 : 1;
      markDirty();
    });

  // =========================================================================
  // Folder 3: Strong Gravitational Lensing, Deep Field & Diffraction Spikes
  // =========================================================================
  const fLens = gui.addFolder('3. Lensing, Deep Field & Spikes');
  fLens.add(obs, 'enableDeepField').name('4π Cosmological Deep Field').listen().onChange(markDirty);
  fLens.add(obs, 'deepFieldDensity', 0.2, 2.2, 0.05).name('Deep-Field Galaxy Density').listen().onChange(markDirty);
  fLens.add(obs, 'enableMilkyWayStars').name('Milky Way Field Stars').listen().onChange(markDirty);
  fLens
    .add(obs, 'spikeMode', {
      'JWST Hexagonal 6+2 Spikes': 'jwst_6plus2',
      'HST 4-Vane Cross Spikes': 'hst_4vane',
      'Ground Moffat Seeing Halo': 'ground_moffat',
      'Clean Pinpoint (No Spikes)': 'clean',
    })
    .name('Diffraction Spikes')
    .listen()
    .onChange((_m: DiffractionSpikeMode) => markDirty());
  fLens.add(obs, 'spikeStrength', 0.0, 2.5, 0.05).name('Spike Intensity').listen().onChange(markDirty);
  fLens
    .add(
      {
        toggleIsolated: () => {
          const isolate = Boolean(obs.enableDeepField || obs.enableMilkyWayStars);
          obs.enableDeepField = !isolate;
          obs.enableMilkyWayStars = !isolate;
          gui.controllersRecursive().forEach((c) => c.updateDisplay());
          markDirty();
        },
      },
      'toggleIsolated',
    )
    .name('1-Click Isolated / Sky Toggle');
  fLens.add(obs, 'enableLensing').name('Enable Keeton NIE Lensing').listen().onChange(markDirty);
  fLens.add(obs, 'einsteinRadius', 0.0, 3.0, 0.02).name('Einstein Radius θ_E (h_R)').listen().onChange(markDirty);
  fLens.add(obs, 'lensAxisRatioQ', 0.2, 0.999, 0.01).name('Lens Axis Ratio q_L').listen().onChange(markDirty);
  fLens.add(obs, 'lensCoreRadius', 0.0, 0.5, 0.01).name('NIE Core Radius s_c').listen().onChange(markDirty);
  fLens.add(obs, 'lensPaDeg', -90, 90, 1).name('Lens Major-Axis PA (°)').listen().onChange(markDirty);
  fLens.add(obs, 'shearGamma', 0.0, 0.3, 0.005).name('External Shear γ_ext').listen().onChange(markDirty);
  fLens.add(obs, 'enableLensedSource').name('Dedicated Background Source').listen().onChange(markDirty);
  fLens.add(obs, 'sourceOffsetX', -1.2, 1.2, 0.01).name('Source β_x Offset (h_R)').listen().onChange(markDirty);
  fLens.add(obs, 'sourceOffsetY', -1.2, 1.2, 0.01).name('Source β_y Offset (h_R)').listen().onChange(markDirty);
  fLens.add(debugCfg, 'showCriticalCaustics').name('Show Critical Curve (det J=0)').listen().onChange(markDirty);

  // =========================================================================
  // Folder 4: Camera Controls (Smooth Arcball Orbit + 6-DOF Fly)
  // =========================================================================
  const fCam = gui.addFolder('4. Camera: Orbit & 6-DOF Fly');
  fCam
    .add(uiBridge, 'cameraMode', {
      'Orbit + Cursor Zoom (96×)': 'orbit',
      '6-DOF Fly (WASD + QE + Space/Shift)': 'fly',
    })
    .name('Camera Mode [F]')
    .listen()
    .onChange((m: CameraControlMode) => switchCameraMode(m));
  fCam
    .add(uiBridge, 'flySpeed', 0.02, 35.0, 0.05)
    .name('Fly Speed (Scroll)')
    .listen()
    .onChange((s: number) => {
      camera.flySpeed = s;
    });
  fCam
    .add(uiBridge, 'fovYDeg', 25, 105, 1)
    .name('Fly FOV (°)')
    .listen()
    .onChange((fov: number) => {
      camera.fovYDeg = fov;
      markDirty();
    });
  fCam.add(camera, 'inclDeg', 0, 180, 0.25).name('Orbit Inclination (°)').listen().onChange(markDirty);
  fCam.add(camera, 'azDeg', -180, 180, 0.25).name('Orbit Azimuth (°)').listen().onChange(markDirty);
  fCam.add(camera, 'paDeg', -180, 180, 0.5).name('Orbit PA / Roll (°)').listen().onChange(markDirty);
  fCam.add(camera, 'zoom', 0.18, 64.0, 0.05).name('Orbit Zoom (×)').listen().onChange(markDirty);
  fCam.add(camera, 'persp', 0.0, 0.16, 0.005).name('Orbit Weak Persp').listen().onChange(markDirty);
  fCam
    .add(
      {
        flyArm: () => {
          switchCameraMode('fly');
          camera.flyPos = [1.05, -1.65, 0.34];
          const lookAt: [number, number, number] = [-0.15, 0.15, 0.0];
          const fx = lookAt[0] - camera.flyPos[0];
          const fy = lookAt[1] - camera.flyPos[1];
          const fz = lookAt[2] - camera.flyPos[2];
          const fn = Math.hypot(fx, fy, fz);
          const bx = -fx / fn;
          const by = -fy / fn;
          const bz = -fz / fn;
          let rx = -by;
          let ry = bx;
          let rz = 0;
          const rn = Math.max(Math.hypot(rx, ry, rz), 1e-6);
          rx /= rn;
          ry /= rn;
          rz /= rn;
          const dx = by * rz - bz * ry;
          const dy = bz * rx - bx * rz;
          const dz = bx * ry - by * rx;
          camera.flyQuat = mat3ToQuat(new Float32Array([rx, ry, rz, dx, dy, dz, bx, by, bz]));
          camera.mode = 'fly';
          syncModeUi();
          markDirty();
        },
      },
      'flyArm',
    )
    .name('Fly Inside Spiral Arm');
  fCam
    .add(
      {
        zoomArm: () => {
          switchCameraMode('orbit');
          camera.panGal = [0.95, 0.42, 0.0];
          camera.zoom = 12.0;
          markDirty();
        },
      },
      'zoomArm',
    )
    .name('Deep Zoom Spiral Arm (12×)');
  fCam
    .add(
      {
        resetCam: () => {
          const meta = PRESET_META[activePreset];
          if (document.pointerLockElement === canvas) document.exitPointerLock();
          camera.mode = 'orbit';
          camera.inclDeg = meta.inclDeg;
          camera.azDeg = meta.azDeg;
          camera.paDeg = meta.paDeg;
          camera.zoom = meta.zoom;
          camera.panGal = [0, 0, 0];
          syncModeUi();
          markDirty();
        },
      },
      'resetCam',
    )
    .name('Reset Camera');
  fCam.close();

  // =========================================================================
  // Folder 5: Morphology — Bulge, Disc, Bar, Rings & ISM
  // =========================================================================
  const fMorph1 = gui.addFolder('5. Morphology: Disc, Arms, Bar & ISM');
  fMorph1.add(params, 'bulge', 0, 1, 0.01).name('Bulge Fraction (B/T)').listen().onChange(markDirty);
  fMorph1.add(params, 'bulgeSize', 0.1, 1.2, 0.02).name('Bulge R_e (h_R)').listen().onChange(markDirty);
  fMorph1.add(params, 'sersicN', 0.55, 6.0, 0.05).name('Sérsic Index n').listen().onChange(markDirty);
  fMorph1.add(params, 'thick', 0.04, 0.35, 0.01).name('Disc Thickness h_z').listen().onChange(markDirty);
  fMorph1
    .add(params, 'arms', 0, 24, 1)
    .name('Spiral Arm Count m')
    .listen()
    .onChange((m: number) => {
      if (m > 6) params.unrestricted = true;
      markDirty();
    });
  fMorph1.add(params, 'pitchDeg', 5, 52, 0.5).name('Pitch Angle (°)').listen().onChange(markDirty);
  fMorph1.add(params, 'armStrength', 0, 1, 0.02).name('Arm Wave Contrast').listen().onChange(markDirty);
  fMorph1.add(params, 'flocc', 0, 1, 0.02).name('Flocculence').listen().onChange(markDirty);
  fMorph1.add(params, 'bar', 0, 1, 0.02).name('Hooked Bar Prominence').listen().onChange(markDirty);
  fMorph1.add(params, 'barLen', 0.3, 2.2, 0.05).name('Bar Half-Length').listen().onChange(markDirty);
  fMorph1.add(params, 'ring', 0, 1, 0.02).name('Resonance Ring').listen().onChange(markDirty);
  fMorph1.add(params, 'dust', 0, 1.5, 0.02).name('Dust Optical Depth τ_V').listen().onChange(markDirty);
  fMorph1.add(params, 'knots', 0, 1, 0.02).name('Star-Forming H II / OB').listen().onChange(markDirty);
  fMorph1.close();

  // =========================================================================
  // Folder 6: IllustrisTNG Baryonic Feedback, Mergers, Rings & Stripping
  // =========================================================================
  const fTng = gui.addFolder('6. TNG50 Physics: Warps, AGN & Mergers');
  fTng.add(params, 'bpPseudobulge', 0, 1, 0.02).name('B/P X-Shaped Pseudobulge').listen().onChange(markDirty);
  fTng.add(params, 'warpStrength', 0, 1.2, 0.02).name('3D Integral-Sign S-Warp').listen().onChange(markDirty);
  fTng.add(params, 'lopsidedM1', 0, 0.7, 0.02).name('m=1 Azimuthal Lopsidedness').listen().onChange(markDirty);
  fTng.add(params, 'quenchRadius', 0, 2.6, 0.05).name('Kinetic-AGN Quench Radius').listen().onChange(markDirty);
  fTng.add(params, 'agnStrength', 0, 1, 0.02).name('AGN Nucleus & Bicone').listen().onChange(markDirty);
  fTng.add(params, 'clumpVdi', 0, 1, 0.02).name('High-z VDI Giant Clumps').listen().onChange(markDirty);
  fTng.add(params, 'tidalShells', 0, 1, 0.02).name('Phase-Wrapped Tidal Shells').listen().onChange(markDirty);
  fTng.add(params, 'streamStrength', 0, 1, 0.02).name('3D Rosetta Tidal Stream').listen().onChange(markDirty);
  fTng.add(params, 'mergerSep', 0, 3.2, 0.05).name('Merger Companion Sep (h_R)').listen().onChange(markDirty);
  fTng.add(params, 'mergerMassRatio', 0.15, 1.0, 0.05).name('Merger Mass Ratio').listen().onChange(markDirty);
  fTng.add(params, 'collisionalRing', 0, 1, 0.02).name('Cartwheel Collisional Ring').listen().onChange(markDirty);
  fTng.add(params, 'polarRing', 0, 1, 0.02).name('Orthogonal Polar Ring').listen().onChange(markDirty);
  fTng.add(params, 'ramPressure', 0, 1, 0.02).name('Jellyfish Ram Pressure').listen().onChange(markDirty);
  fTng.add(params, 'gcSwarm', 0, 1, 0.02).name('Globular Cluster Swarm').listen().onChange(markDirty);
  fTng.close();

  // =========================================================================
  // Folder 7: Debug Shaders, Octree Wireframes & Hierarchy LOD
  // =========================================================================
  const fDebug = gui.addFolder('7. Debug Shaders, Octree & LOD');
  fDebug
    .add(debugCfg, 'shaderDebugMode', {
      '0: Photometric Radiative + Sky': 0,
      '1: 3D Dust Optical Depth τ_V (Inferno)': 1,
      '2: 3-Band Dust Transmittance T_fg': 2,
      '3: Multi-Scale Hierarchy / Octree Level': 3,
      '4: Compositional Archetype & Component': 4,
      '5: 16×16 Tile Overdraw (Turbo)': 5,
    })
    .name('GPU Shader View')
    .listen()
    .onChange((m: ShaderDebugMode) => {
      obs.shaderDebugMode = Number(m) as ShaderDebugMode;
      updateDebugLegend();
      markDirty();
    });
  fDebug
    .add(obs, 'provenanceFilter', {
      'All Active Primitives': -1,
      'Macro Scaffold Only': 0,
      'Sub-PSF Hierarchy & Octree Stars': 2,
    })
    .name('Provenance Filter')
    .listen()
    .onChange(markDirty);
  fDebug
    .add(debugCfg, 'showDepthSlabPlanes')
    .name('Overlay: SpaceEngine 3D Octree Cells')
    .listen()
    .onChange(() => {
      updateDebugLegend();
      markDirty();
    });
  fDebug
    .add(debugCfg, 'showHierarchyTree')
    .name('Overlay: 4-Ary Hierarchy Tree')
    .listen()
    .onChange(() => {
      updateDebugLegend();
      markDirty();
    });
  fDebug
    .add(debugCfg, 'showMortonBricks')
    .name('Overlay: Morton 64-Splat Bricks')
    .listen()
    .onChange(() => {
      updateDebugLegend();
      markDirty();
    });
  fDebug
    .add(debugCfg, 'showSplatEllipses')
    .name('Overlay: Splat 2D Ellipses')
    .listen()
    .onChange(() => {
      updateDebugLegend();
      markDirty();
    });
  fDebug.add(debugCfg, 'showAxesAndDustBox').name('Overlay: 3D Galactic Triad').listen().onChange(markDirty);
  fDebug.add(debugCfg, 'showFlyReticle').name('Overlay: Fly Cockpit Reticle').listen().onChange(markDirty);

  const syncHier = (): void => {
    hierarchy.setRuntimeConfig({
      maxLevel: uiBridge.maxHierarchyLevel,
      rSplitPx: uiBridge.rSplitPx,
      rFadePx: uiBridge.rFadePx,
      etaSpread: uiBridge.etaSpread,
      maxSpawnsPerFrame: uiBridge.maxSpawnsPerFrame,
    });
    uiBridge.rFadePx = hierarchy.rFadePx;
    markDirty();
  };
  fDebug
    .add(uiBridge, 'maxHierarchyLevel', {
      '0: Macro L0 Only': 0,
      '1: L0 -> L1 (4x)': 1,
      '2: L0 -> L2 (16x, Default)': 2,
      '3: L0 -> L3 (64x)': 3,
    })
    .name('Macro Split Depth')
    .onChange(syncHier);
  fDebug.close();

  // =========================================================================
  // Folder 8: History & Scene Export
  // =========================================================================
  const fExport = gui.addFolder('8. History & Export (.PLY / .SPLAT)');
  const restoreJson = (snap: string): void => {
    const parsed = JSON.parse(snap) as PersistentGalaxyState;
    Object.assign(params, ensureParamDefaults(parsed.params));
    Object.assign(camera, parsed.camera, {
      width: canvas.width,
      height: canvas.height,
    });
    Object.assign(obs, parsed.obs);
    syncModeUi();
    gui.controllersRecursive().forEach((c) => c.updateDisplay());
    markDirty();
  };
  fExport
    .add(
      {
        undo: () => {
          const prev = undoStack.pop();
          if (!prev) return;
          redoStack.push(
            serializeGalaxyState({ version: 'galaxy-jepa-s0-v3', params, camera, obs }),
          );
          restoreJson(prev);
        },
      },
      'undo',
    )
    .name('Undo');
  fExport
    .add(
      {
        redo: () => {
          const next = redoStack.pop();
          if (!next) return;
          undoStack.push(
            serializeGalaxyState({ version: 'galaxy-jepa-s0-v3', params, camera, obs }),
          );
          restoreJson(next);
        },
      },
      'redo',
    )
    .name('Redo');
  fExport
    .add(
      {
        savePng: () => {
          const out = document.createElement('canvas');
          out.width = canvas.width;
          out.height = canvas.height;
          const ctx2d = out.getContext('2d');
          if (ctx2d) {
            ctx2d.drawImage(canvas, 0, 0);
            ctx2d.drawImage(overlayCanvas, 0, 0);
            out.toBlob((blob) => {
              if (blob) downloadBlob(blob, `galaxy-jepa-s0-v3-${params.seed}.png`, 'image/png');
            }, 'image/png');
          }
        },
      },
      'savePng',
    )
    .name('Save Viewport PNG');
  fExport
    .add(
      {
        savePly: () => {
          const cur = renderer.splatBuffers;
          if (!cur) return;
          downloadBlob(
            exportSplatsToPly(cur.splats, cur.count),
            `galaxy-jepa-s0-v3-${params.seed}.ply`,
            'application/octet-stream',
          );
        },
      },
      'savePly',
    )
    .name('Export 3D .PLY');
  fExport
    .add(
      {
        saveSplat: () => {
          const cur = renderer.splatBuffers;
          if (!cur) return;
          downloadBlob(
            exportSplatsToDotSplat(cur.splats, cur.count),
            `galaxy-jepa-s0-v3-${params.seed}.splat`,
            'application/octet-stream',
          );
        },
      },
      'saveSplat',
    )
    .name('Export .SPLAT');
  fExport
    .add(
      {
        copyLink: () => {
          window.history.replaceState(
            null,
            '',
            encodeStateToHash({ version: 'galaxy-jepa-s0-v3', params, camera, obs }),
          );
          navigator.clipboard?.writeText(window.location.href).catch(() => {});
        },
      },
      'copyLink',
    )
    .name('Copy Permalink URL');
  fExport.close();

  // =========================================================================
  // Mouse, Pointer-Lock & Keyboard Input (Smooth Orbit + 6-DOF WASD/QE/Space/Shift Fly)
  // =========================================================================
  const keysDown = new Set<string>();
  let dragging = false;
  let dragButton = 0;
  let lastMouseX = 0;
  let lastMouseY = 0;
  let accumYawRad = 0;
  let accumPitchRad = 0;

  window.addEventListener('resize', () => {
    camera.width = Math.max(256, window.innerWidth);
    camera.height = Math.max(256, window.innerHeight);
    markDirty();
  });

  canvas.addEventListener('contextmenu', (e) => e.preventDefault());

  canvas.addEventListener('pointerdown', (e) => {
    if (document.activeElement instanceof HTMLElement && document.activeElement !== document.body) {
      document.activeElement.blur();
    }
    if (camera.mode === 'fly' && e.button === 0 && document.pointerLockElement !== canvas) {
      canvas.requestPointerLock?.();
    }
    dragging = true;
    dragButton = e.button;
    lastMouseX = e.clientX;
    lastMouseY = e.clientY;
  });

  window.addEventListener('pointerup', () => {
    dragging = false;
  });

  window.addEventListener('pointermove', (e) => {
    const isLocked = document.pointerLockElement === canvas;
    if (camera.mode === 'fly') {
      if (isLocked || dragging) {
        const dx = isLocked ? e.movementX : e.clientX - lastMouseX;
        const dy = isLocked ? e.movementY : e.clientY - lastMouseY;
        lastMouseX = e.clientX;
        lastMouseY = e.clientY;
        const sens = 0.0026;
        accumYawRad += dx * sens;
        accumPitchRad += dy * sens;
        markDirty();
      }
      return;
    }

    if (!dragging) return;
    const dx = e.clientX - lastMouseX;
    const dy = e.clientY - lastMouseY;
    lastMouseX = e.clientX;
    lastMouseY = e.clientY;

    if (e.shiftKey || dragButton === 1 || dragButton === 2) {
      panOrbitScreenDelta(camera, dx, dy);
    } else {
      orbitDragScreenDelta(camera, dx, dy);
    }
    markDirty();
  });

  canvas.addEventListener('dblclick', (e) => {
    if (camera.mode === 'fly') return;
    const rect = canvas.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * camera.width;
    const py = ((e.clientY - rect.top) / Math.max(rect.height, 1)) * camera.height;
    camera.panGal = screenPointToGalaxyTarget3D(camera, px, py);
    camera.zoom = Number(Math.min(Math.max(camera.zoom * 1.5, 0.25), 96.0).toFixed(4));
    gui.controllersRecursive().forEach((c) => c.updateDisplay());
    markDirty();
  });

  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      if (camera.mode === 'fly') {
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        const nextSpeed = Math.min(Math.max((camera.flySpeed ?? 2.2) * factor, 0.02), 35.0);
        camera.flySpeed = Number(nextSpeed.toFixed(3));
        uiBridge.flySpeed = camera.flySpeed;
        markDirty();
      } else {
        const rect = canvas.getBoundingClientRect();
        const px = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * camera.width;
        const py = ((e.clientY - rect.top) / Math.max(rect.height, 1)) * camera.height;
        const factor = Math.exp(-e.deltaY * 0.00145);
        zoomOrbitAtScreenPoint(camera, factor, px, py);
        markDirty();
      }
    },
    { passive: false },
  );

  const isTypingInInput = (target: EventTarget | null): boolean => {
    if (!(target instanceof HTMLElement)) return false;
    const tag = target.tagName;
    return tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || target.isContentEditable;
  };

  window.addEventListener('keydown', (e) => {
    if (isTypingInInput(e.target)) return;
    const code = e.code;
    if (code === 'KeyH') {
      guiDock.classList.toggle('hidden');
      return;
    }
    if (code === 'KeyF') {
      switchCameraMode((camera.mode ?? 'orbit') === 'orbit' ? 'fly' : 'orbit');
      return;
    }
    if (
      camera.mode === 'fly' &&
      (code === 'Space' ||
        code === 'ShiftLeft' ||
        code === 'ShiftRight' ||
        code === 'KeyW' ||
        code === 'KeyA' ||
        code === 'KeyS' ||
        code === 'KeyD' ||
        code === 'KeyQ' ||
        code === 'KeyE')
    ) {
      e.preventDefault();
    }
    keysDown.add(code);
  });

  window.addEventListener('keyup', (e) => {
    keysDown.delete(e.code);
  });

  window.addEventListener('blur', () => {
    keysDown.clear();
  });

  window.__galaxyViewer = {
    getState: () => ({ params, camera, obs, debug: debugCfg, lastTelemetry }),
    setPreset: (id) => applyPreset(id),
    setParams: (patch) => {
      Object.assign(params, patch);
      gui.controllersRecursive().forEach((c) => c.updateDisplay());
      markDirty();
    },
    setObs: (patch) => {
      Object.assign(obs, patch);
      gui.controllersRecursive().forEach((c) => c.updateDisplay());
      markDirty();
    },
    setCamera: (patch) => {
      Object.assign(camera, patch);
      syncModeUi();
      gui.controllersRecursive().forEach((c) => c.updateDisplay());
      markDirty();
    },
    setCameraMode: (m) => switchCameraMode(m),
    setZoom: (zm, pan) => {
      camera.zoom = zm;
      if (pan) camera.panGal = [...pan] as [number, number, number];
      markDirty();
    },
    setWavelengthUm: (um) => applyContinuousWavelength(um),
    setSurveyPreset: (pid) => applySurveyPreset(pid),
    setDebugOverlay: (patch) => {
      Object.assign(debugCfg, patch);
      if (patch.shaderDebugMode !== undefined) {
        obs.shaderDebugMode = patch.shaderDebugMode;
      }
      updateDebugLegend();
      gui.controllersRecursive().forEach((c) => c.updateDisplay());
      markDirty();
    },
    stepFly: (inp, dtSec) => {
      if (camera.mode !== 'fly') switchCameraMode('fly');
      stepFlyCamera(
        camera,
        {
          forward: inp.forward ?? 0,
          right: inp.right ?? 0,
          up: inp.up ?? 0,
          roll: inp.roll ?? 0,
          yawDeltaRad: inp.yawDeltaRad ?? 0,
          pitchDeltaRad: inp.pitchDeltaRad ?? 0,
        },
        dtSec,
      );
      markDirty();
    },
  };

  syncModeUi();
  updateDebugLegend();

  let lastFrameTime = performance.now();

  const tick = (now: number): void => {
    const dtSec = Math.min(Math.max((now - lastFrameTime) * 0.001, 0.001), 0.1);
    lastFrameTime = now;

    if (camera.mode === 'fly') {
      const fwd = (keysDown.has('KeyW') ? 1 : 0) - (keysDown.has('KeyS') ? 1 : 0);
      const right = (keysDown.has('KeyD') ? 1 : 0) - (keysDown.has('KeyA') ? 1 : 0);
      const up =
        (keysDown.has('Space') ? 1 : 0) -
        (keysDown.has('ShiftLeft') || keysDown.has('ShiftRight') ? 1 : 0);
      const roll = (keysDown.has('KeyE') ? 1 : 0) - (keysDown.has('KeyQ') ? 1 : 0);
      const moved = stepFlyCamera(
        camera,
        {
          forward: fwd,
          right,
          up,
          roll,
          yawDeltaRad: accumYawRad,
          pitchDeltaRad: accumPitchRad,
        },
        dtSec,
      );
      accumYawRad = 0;
      accumPitchRad = 0;
      if (moved) dirty = true;
    }

    if (dirty) {
      const wantOverlay = anyVectorOverlayActive(debugCfg, camera);
      const tel = renderer.render(
        params,
        camera,
        obs,
        wantOverlay,
        Boolean(debugCfg.showCriticalCaustics),
      );
      lastTelemetry = tel;
      renderDebugOverlay(
        overlayCanvas,
        camera,
        debugCfg,
        renderer.getDebugSnapshot(),
        4.5,
        0.6,
        renderer.getDebugOctreeBoxes(),
      );

      dirty = tel.hierarchy.spawnsThisFrame > 0;

      const instFps = 1000 / Math.max(tel.frameMs, 0.2);
      smoothedFps = smoothedFps * 0.85 + instFps * 0.15;
      const h = tel.hierarchy;
      const sf = tel.starfield;
      statFps.textContent = `${tel.frameMs.toFixed(1)} ms (CPU ${tel.cpuMs.toFixed(1)} ms · ~${Math.round(smoothedFps)} FPS)`;
      statSplats.textContent = `${tel.activeSplatCount.toLocaleString()} (${(sf.baseStarCount + sf.dynamicPrimCount).toLocaleString()} stars/sub · oct L${sf.activeOctreeLevels})`;
      statPool.textContent = `${h.residentBlocks * 4} LOD + ${sf.cachedCells} octree cells (hits ${h.cacheHits + sf.cellHits})`;
      statBricks.textContent = `${h.visibleBricks} vis / ${h.culledBricks} culled`;

      if (camera.mode === 'fly') {
        const p = camera.flyPos ?? [0, 0, 0];
        statCamera.textContent = `FLY (${p[0].toFixed(2)}, ${p[1].toFixed(2)}, ${p[2].toFixed(2)}) · ${(camera.flySpeed ?? 2.2).toFixed(2)} h_R/s · FOV ${camera.fovYDeg ?? 55}°`;
      } else {
        statCamera.textContent = `ORBIT incl ${camera.inclDeg.toFixed(1)}° · az ${camera.azDeg.toFixed(1)}° · zoom ${camera.zoom.toFixed(2)}×`;
      }

      const modeTag = obs.presentMode === 0 ? 'LINEAR nMgy' : obs.enableLensing ? 'LENSED HDR' : 'HDR';
      statBand.textContent = `${modeTag} · ${obs.bandLabels[0]}`;
    }

    requestAnimationFrame(tick);
  };

  requestAnimationFrame(tick);
}

void boot();
