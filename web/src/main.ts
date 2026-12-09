import GUI from 'lil-gui';
import './style.css';
import {
  defaultCamera,
  enterFlyFromOrbit,
  enterOrbitFromFly,
  stepFlyCamera,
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
import type {
  DebugOverlayConfig,
  ObsState,
  PersistentGalaxyState,
  ProceduralGalaxyParams,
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
  { label: string; inclDeg: number; azDeg: number; paDeg: number; zoom: number }
> = {
  spiral: {
    label: 'Grand-Design Spiral (2 Arms + Spurs)',
    inclDeg: 28,
    azDeg: 18,
    paDeg: 20,
    zoom: 1.18,
  },
  barred: {
    label: 'Hooked Barred Ringed Spiral (SB(r))',
    inclDeg: 36,
    azDeg: 55,
    paDeg: 28,
    zoom: 1.18,
  },
  edge_on: {
    label: 'Edge-On Dusty Disc (86° Inclination)',
    inclDeg: 86,
    azDeg: 25,
    paDeg: 12,
    zoom: 1.25,
  },
  elliptical: {
    label: 'Smooth Elliptical (3D Sérsic n = 4)',
    inclDeg: 35,
    azDeg: 10,
    paDeg: 22,
    zoom: 1.12,
  },
  flocculent: {
    label: 'Flocculent Multi-Arm Spiral (5 Arms)',
    inclDeg: 30,
    azDeg: 32,
    paDeg: 14,
    zoom: 1.18,
  },
  ring12: {
    label: 'Extreme 12-Arm Sandbox Ring (Unrestricted)',
    inclDeg: 34,
    azDeg: 20,
    paDeg: 16,
    zoom: 1.1,
  },
};

function makeDefaultObs(): ObsState {
  const s = SURVEY_PRESETS.sdss_opt;
  return {
    surveyPreset: 'sdss_opt',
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
    dustStepsPerSlab: 10,
    displayGainMult: 1.0,
    shaderDebugMode: 0,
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
  };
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
  if (um < 0.95) return 'Optical (Stars + Dust Lanes)';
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

  statBackend.textContent = backendKind === 'webgpu' ? 'WebGPU' : 'Canvas2D';
  if (backendKind !== 'webgpu') {
    statBackend.style.color = '#fbbf24';
  }

  let activePreset: CorePresetId = 'spiral';
  let params: ProceduralGalaxyParams = structuredClone(PRESETS.spiral);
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
    params = fromHash.params;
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
    const snap = serializeGalaxyState({ version: 'galaxy-jepa-s0-v2', params, camera, obs });
    if (undoStack[undoStack.length - 1] !== snap) {
      undoStack.push(snap);
      if (undoStack.length > 50) undoStack.shift();
      redoStack.length = 0;
    }
  };

  let dirty = true;
  let lastTelemetry: FrameTelemetry | null = null;
  let smoothedFps = 60.0;

  // Wrapper object for lil-gui reactive bindings
  const hierarchy = renderer.getHierarchy();
  const uiBridge = {
    preset: activePreset as CorePresetId,
    cameraMode: (camera.mode ?? 'orbit') as CameraControlMode,
    log10LambdaUm: Math.log10(0.6166),
    lambdaReadout: '0.62 µm (Optical)',
    bandR: obs.bandIds[0],
    bandG: obs.bandIds[1],
    bandB: obs.bandIds[2],
    linearCanonical: obs.presentMode === 0,
    flySpeed: camera.flySpeed ?? 2.2,
    fovYDeg: camera.fovYDeg ?? 55,
    nearClip: camera.nearClip ?? 0.035,
    maxHierarchyLevel: hierarchy.maxLevel,
    rSplitPx: hierarchy.rSplitPx,
    rFadePx: hierarchy.rFadePx,
    etaSpread: hierarchy.etaSpread,
    maxSpawnsPerFrame: hierarchy.maxSpawnsPerFrame,
  };

  const gui = new GUI({ container: guiDock, title: '3DGS Splat & Physics Inspector' });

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
      : 'L-Drag: Orbit · R-Drag / Shift+Drag: Pan · Wheel: Zoom · [F]: 6-DOF Fly Mode';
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
      chips.push(
        ['#26ebfa', 'Slab 0 (Front)'],
        ['#33eb61', 'Slab 1'],
        ['#ffb824', 'Slab 2'],
        ['#f2388c', 'Slab 3 (Back)'],
        ['#ffffff', 'FG Stars'],
      );
    } else if (sm === 3 || (debugCfg.showSplatEllipses && debugCfg.ellipseColorBy === 'hierarchy') || debugCfg.showHierarchyTree) {
      chips.push(
        ['#388eff', 'L0 Base'],
        ['#29eb7a', 'L1 Split'],
        ['#ffb824', 'L2 Split'],
        ['#fa3de0', 'L3 Split'],
      );
    } else if (sm === 4 || (debugCfg.showSplatEllipses && debugCfg.ellipseColorBy === 'component')) {
      chips.push(
        ['#ffc73d', 'Bulge'],
        ['#3d8aff', 'Disc'],
        ['#ff7524', 'Bar'],
        ['#29e6eb', 'Ring'],
        ['#fa40c7', 'SF Clump'],
        ['#f23833', 'Dust IR'],
        ['#ffffff', 'FG Star'],
      );
    } else if (sm === 5) {
      chips.push(['#1f8feb', '1–4 Splats'], ['#2ee685', '12 Splats'], ['#f5c726', '32 Splats'], ['#f03324', '96+ Overdraw']);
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

  const applyPreset = (id: CorePresetId): void => {
    pushUndo();
    activePreset = id;
    uiBridge.preset = id;
    Object.assign(params, structuredClone(PRESETS[id]));
    const meta = PRESET_META[id];
    camera.mode = 'orbit';
    camera.inclDeg = meta.inclDeg;
    camera.azDeg = meta.azDeg;
    camera.paDeg = meta.paDeg;
    camera.zoom = meta.zoom;
    camera.panGal = [0, 0, 0];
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
      uiBridge.bandR = s.bandIds[0];
      uiBridge.bandG = s.bandIds[1];
      uiBridge.bandB = s.bandIds[2];
      uiBridge.log10LambdaUm = Number(Math.log10(s.wavelengthsUm[1]).toFixed(3));
      uiBridge.lambdaReadout = `${s.wavelengthsUm[1].toFixed(2)} µm`;
    } else if (pid === 'custom_bands') {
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
    const labelStr =
      clamped >= 10 ? `${clamped.toFixed(1)} µm` : `${clamped.toFixed(2)} µm`;
    uiBridge.lambdaReadout = `${labelStr} (${regimeLabelForWavelength(clamped)})`;
    const trip = continuousWavelengthTriplet(clamped);
    obs.surveyPreset = 'custom_lambda';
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
  // Folder 1: Presets & Scene Budget
  // =========================================================================
  const fPreset = gui.addFolder('1. Galaxy Presets & Budget');
  const presetOptions: Record<string, CorePresetId> = {};
  for (const [k, v] of Object.entries(PRESET_META) as [CorePresetId, (typeof PRESET_META)['spiral']][]) {
    presetOptions[v.label] = k;
  }
  fPreset
    .add(uiBridge, 'preset', presetOptions)
    .name('Default Galaxy')
    .onChange((id: CorePresetId) => applyPreset(id));
  fPreset
    .add(params, 'seed', 1, 999999, 1)
    .name('RNG Seed')
    .listen()
    .onChange(markDirty);
  fPreset.add(
    {
      reroll: () => {
        pushUndo();
        params.seed = ((params.seed * 1664525 + 1013904223) >>> 0) % 100000;
        markDirty();
      },
    },
    'reroll',
  ).name('Randomise Seed');
  fPreset
    .add(params, 'nStellar', 512, 16384, 128)
    .name('Base Stellar Splats')
    .listen()
    .onChange(markDirty);
  fPreset
    .add(params, 'nDustEmit', 0, 4096, 64)
    .name('Dust IR Splats')
    .listen()
    .onChange(markDirty);
  fPreset
    .add(params, 'nFgStars', 0, 48, 1)
    .name('Foreground Stars')
    .listen()
    .onChange(markDirty);
  fPreset
    .add(params, 'intrinsicLum1e6LsunR', 2000, 120000, 500)
    .name('Lum (10^6 L_sun,r)')
    .listen()
    .onChange(markDirty);
  fPreset
    .add(params, 'unrestricted')
    .name('Unrestricted Mode')
    .listen()
    .onChange(markDirty);
  fPreset
    .add(params, 'scaffoldOnly')
    .name('Scaffold-Only (No Noise)')
    .listen()
    .onChange(markDirty);

  // =========================================================================
  // Folder 2: Wavelength, Filters & Observation
  // =========================================================================
  const fBands = gui.addFolder('2. Wavelength, Filters & Obs');
  fBands
    .add(obs, 'surveyPreset', {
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
  fBands.add(obs, 'redshiftZ', 0.0, 0.2, 0.002).name('Redshift z').listen().onChange(markDirty);
  fBands.add(obs, 'displayPsfSigmaPx', 0.0, 3.5, 0.05).name('Display PSF σ (px)').listen().onChange(markDirty);
  fBands.add(obs, 'displayGainMult', 0.15, 4.0, 0.05).name('Display Gain ×').listen().onChange(markDirty);
  fBands.add(obs, 'enableDust').name('3D Dust Extinction').listen().onChange(markDirty);
  fBands.add(obs, 'dustStepsPerSlab', 4, 24, 1).name('Dust Steps / Slab').listen().onChange(markDirty);
  fBands
    .add(uiBridge, 'linearCanonical')
    .name('Canonical Linear (nMgy)')
    .listen()
    .onChange((lin: boolean) => {
      obs.presentMode = lin ? 0 : 1;
      markDirty();
    });

  // =========================================================================
  // Folder 3: Camera Controls (Orbit + 6-DOF Fly)
  // =========================================================================
  const fCam = gui.addFolder('3. Camera: Orbit & 6-DOF Fly');
  fCam
    .add(uiBridge, 'cameraMode', {
      'Orbit + Zoom (Telescope)': 'orbit',
      '6-DOF Fly (WASD + QE + Space/Shift)': 'fly',
    })
    .name('Camera Mode [F]')
    .listen()
    .onChange((m: CameraControlMode) => switchCameraMode(m));
  fCam
    .add(uiBridge, 'flySpeed', 0.05, 25.0, 0.05)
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
  fCam.add(camera, 'inclDeg', 0, 90, 1).name('Orbit Inclination (°)').listen().onChange(markDirty);
  fCam.add(camera, 'azDeg', -180, 180, 1).name('Orbit Azimuth (°)').listen().onChange(markDirty);
  fCam.add(camera, 'paDeg', -180, 180, 1).name('Orbit PA / Roll (°)').listen().onChange(markDirty);
  fCam.add(camera, 'zoom', 0.35, 10.0, 0.05).name('Orbit Zoom (×)').listen().onChange(markDirty);
  fCam.add(camera, 'persp', 0.0, 0.16, 0.005).name('Orbit Weak Persp').listen().onChange(markDirty);
  fCam.add(
    {
      flyArm: () => {
        switchCameraMode('fly');
        camera.flyPos = [1.15, -2.35, 0.55];
        // Aim gently across the dusty star-forming spiral arm towards the golden bulge
        const lookAt: [number, number, number] = [-0.2, 0.1, 0.0];
        const fx = lookAt[0] - camera.flyPos[0];
        const fy = lookAt[1] - camera.flyPos[1];
        const fz = lookAt[2] - camera.flyPos[2];
        const fn = Math.hypot(fx, fy, fz);
        const bx = -fx / fn;
        const by = -fy / fn;
        const bz = -fz / fn;
        // Right = worldUp (0,0,1) x back
        let rx = -by;
        let ry = bx;
        let rz = 0;
        const rn = Math.max(Math.hypot(rx, ry, rz), 1e-6);
        rx /= rn;
        ry /= rn;
        rz /= rn;
        // Down = back x right (so det([right; down; back]) = +1)
        const dx = by * rz - bz * ry;
        const dy = bz * rx - bx * rz;
        const dz = bx * ry - by * rx;
        // Sync via temporary orbit->fly quaternion helper
        enterFlyFromOrbit({ ...camera });
        camera.flyPos = [1.15, -2.35, 0.55];
        import('./rosse-core/camera').then(({ mat3ToQuat }) => {
          camera.flyQuat = mat3ToQuat(new Float32Array([rx, ry, rz, dx, dy, dz, bx, by, bz]));
          camera.mode = 'fly';
          syncModeUi();
          markDirty();
        });
      },
    },
    'flyArm',
  ).name('Fly Low Over Spiral Arm');
  fCam.add(
    {
      zoomArm: () => {
        switchCameraMode('orbit');
        camera.panGal = [0.92, 0.42, 0.0];
        camera.zoom = 3.8;
        markDirty();
      },
    },
    'zoomArm',
  ).name('Orbit Zoom Spiral Arm (3.8×)');
  fCam.add(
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
  ).name('Reset Camera');

  // =========================================================================
  // Folder 4: Debug Shaders & Wireframe Overlays (All Optional / Toggleable)
  // =========================================================================
  const fDebug = gui.addFolder('4. Debug Shaders & Overlays');
  fDebug
    .add(debugCfg, 'shaderDebugMode', {
      '0: Photometric Radiative Composite': 0,
      '1: 3D Dust Optical Depth τ_V (Inferno)': 1,
      '2: Shared 4-Slab View-Depth Slices': 2,
      '3: 4-Ary Hierarchy Level (L0–L3)': 3,
      '4: Astrophysical Component IDs': 4,
      '5: Splat Footprint Overdraw (Turbo)': 5,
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
      'All Active Splats': -1,
      'L0 Macro-Scaffold Only': 0,
      'L1–L3 Hierarchy Children Only': 2,
    })
    .name('Provenance Filter')
    .listen()
    .onChange(markDirty);
  fDebug
    .add(debugCfg, 'showSplatEllipses')
    .name('Overlay: Splat 2D Ellipses')
    .listen()
    .onChange(() => {
      updateDebugLegend();
      markDirty();
    });
  fDebug
    .add(debugCfg, 'ellipseColorBy', {
      'Astrophysical Component': 'component',
      '4-Ary Hierarchy Level': 'hierarchy',
    })
    .name('Ellipse Colouring')
    .listen()
    .onChange(() => {
      updateDebugLegend();
      markDirty();
    });
  fDebug
    .add(debugCfg, 'maxEllipses', 64, 3000, 32)
    .name('Max Splat Ellipses')
    .listen()
    .onChange(markDirty);
  fDebug
    .add(debugCfg, 'ellipseSigma', 0.75, 2.5, 0.05)
    .name('Ellipse Radius (σ)')
    .listen()
    .onChange(markDirty);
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
    .add(debugCfg, 'showDepthSlabPlanes')
    .name('Overlay: 4-Slab Depth Planes')
    .listen()
    .onChange(markDirty);
  fDebug
    .add(debugCfg, 'showAxesAndDustBox')
    .name('Overlay: 3D Dust Box & Triad')
    .listen()
    .onChange(markDirty);
  fDebug
    .add(debugCfg, 'showFlyReticle')
    .name('Overlay: Fly Cockpit Reticle')
    .listen()
    .onChange(markDirty);

  // =========================================================================
  // Folder 5: Morphology — Bulge, Disc & Spiral Arms
  // =========================================================================
  const fMorph1 = gui.addFolder('5. Morphology: Bulge, Disc & Arms');
  fMorph1.add(params, 'bulge', 0, 1, 0.01).name('Bulge Fraction (B/T)').listen().onChange(markDirty);
  fMorph1.add(params, 'bulgeSize', 0.1, 1.2, 0.02).name('Bulge R_e (h_R)').listen().onChange(markDirty);
  fMorph1.add(params, 'bulgeFlat', 0.35, 1.0, 0.02).name('Bulge Flattening q').listen().onChange(markDirty);
  fMorph1.add(params, 'sersicN', 0.55, 8.0, 0.05).name('Sérsic Index n').listen().onChange(markDirty);
  fMorph1.add(params, 'thick', 0.04, 0.4, 0.01).name('Disc Thickness h_z').listen().onChange(markDirty);
  fMorph1.add(params, 'halo', 0.0, 0.4, 0.01).name('Stellar Halo').listen().onChange(markDirty);
  fMorph1
    .add(params, 'arms', 0, 24, 1)
    .name('Spiral Arm Count m')
    .listen()
    .onChange((m: number) => {
      if (m > 6) params.unrestricted = true;
      markDirty();
    });
  fMorph1.add(params, 'pitchDeg', 4, 58, 0.5).name('Pitch Angle (°)').listen().onChange(markDirty);
  fMorph1.add(params, 'armStrength', 0, 1, 0.02).name('Arm Wave Contrast').listen().onChange(markDirty);
  fMorph1.add(params, 'armWidth', 0.08, 0.75, 0.02).name('Arm Width').listen().onChange(markDirty);
  fMorph1.add(params, 'flocc', 0, 1, 0.02).name('Flocculence').listen().onChange(markDirty);
  fMorph1.close();

  // =========================================================================
  // Folder 6: Morphology — Hooked Bar, Rings, Dust & Star Formation
  // =========================================================================
  const fMorph2 = gui.addFolder('6. Morphology: Bar, Rings & ISM');
  fMorph2.add(params, 'bar', 0, 1, 0.02).name('Hooked Bar Prominence').listen().onChange(markDirty);
  fMorph2.add(params, 'barLen', 0.3, 2.4, 0.05).name('Bar Half-Length').listen().onChange(markDirty);
  fMorph2.add(params, 'barAngleDeg', -90, 90, 1).name('Bar Phase Angle (°)').listen().onChange(markDirty);
  fMorph2.add(params, 'ring', 0, 1, 0.02).name('Resonance Ring').listen().onChange(markDirty);
  fMorph2.add(params, 'ringR', 0.4, 2.4, 0.05).name('Inner Ring Radius').listen().onChange(markDirty);
  fMorph2.add(params, 'nRings', 1, 4, 1).name('Concentric Rings').listen().onChange(markDirty);
  fMorph2.add(params, 'dust', 0, 1.8, 0.02).name('Dust Optical Depth τ_V').listen().onChange(markDirty);
  fMorph2.add(params, 'knots', 0, 1, 0.02).name('SF Complexes (OB/H II)').listen().onChange(markDirty);
  fMorph2.close();

  // =========================================================================
  // Folder 7: 4-Ary Splat Hierarchy (Sub-PSF LOD) Tuning
  // =========================================================================
  const fHier = gui.addFolder('7. 4-Ary Splat Hierarchy (LOD)');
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
  fHier
    .add(uiBridge, 'maxHierarchyLevel', {
      '0: L0 Base Only (Off)': 0,
      '1: L0 -> L1 (4x)': 1,
      '2: L0 -> L2 (16x, Default)': 2,
      '3: L0 -> L3 (64x, Deep Fly)': 3,
    })
    .name('Max Hierarchy Depth')
    .onChange(syncHier);
  fHier.add(uiBridge, 'rSplitPx', 2.0, 24.0, 0.5).name('Split Radius (px)').onChange(syncHier);
  fHier.add(uiBridge, 'rFadePx', 4.0, 40.0, 0.5).name('Cross-Fade End (px)').onChange(syncHier);
  fHier.add(uiBridge, 'etaSpread', 0.25, 0.78, 0.01).name('Tetrahedral Spread η').onChange(syncHier);
  fHier.add(uiBridge, 'maxSpawnsPerFrame', 32, 1024, 32).name('Max Spawns / Frame').onChange(syncHier);
  fHier.add(
    {
      flush: () => {
        hierarchy.clearCache();
        markDirty();
      },
    },
    'flush',
  ).name('Flush Hierarchy Pool');
  fHier.close();

  // =========================================================================
  // Folder 8: History & Scene Export
  // =========================================================================
  const fExport = gui.addFolder('8. History & Export (.PLY / .SPLAT)');
  const restoreJson = (snap: string): void => {
    const parsed = JSON.parse(snap) as PersistentGalaxyState;
    Object.assign(params, parsed.params);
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
            serializeGalaxyState({ version: 'galaxy-jepa-s0-v2', params, camera, obs }),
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
            serializeGalaxyState({ version: 'galaxy-jepa-s0-v2', params, camera, obs }),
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
          // Composite WebGPU canvas + optional active debug overlay into a clean PNG
          const out = document.createElement('canvas');
          out.width = canvas.width;
          out.height = canvas.height;
          const ctx = out.getContext('2d');
          if (ctx) {
            ctx.drawImage(canvas, 0, 0);
            ctx.drawImage(overlayCanvas, 0, 0);
            out.toBlob((blob) => {
              if (blob) downloadBlob(blob, `galaxy-jepa-s0-v2-${params.seed}.png`, 'image/png');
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
            `galaxy-jepa-s0-v2-${params.seed}.ply`,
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
            `galaxy-jepa-s0-v2-${params.seed}.splat`,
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
        saveJson: () => {
          const json = serializeGalaxyState({ version: 'galaxy-jepa-s0-v2', params, camera, obs });
          downloadBlob(json, `galaxy-jepa-state-v2-${params.seed}.json`, 'application/json');
        },
      },
      'saveJson',
    )
    .name('Export Canonical .JSON');
  fExport
    .add(
      {
        copyLink: () => {
          window.history.replaceState(
            null,
            '',
            encodeStateToHash({ version: 'galaxy-jepa-s0-v2', params, camera, obs }),
          );
          navigator.clipboard?.writeText(window.location.href).catch(() => {});
        },
      },
      'copyLink',
    )
    .name('Copy Permalink URL');
  fExport.close();

  // =========================================================================
  // Mouse, Pointer-Lock & Keyboard Input (Orbit + 6-DOF WASD/QE/Space/Shift Fly)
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
    // Blur any focused GUI text input so WASD keys drive Fly Mode cleanly
    if (document.activeElement instanceof HTMLElement && document.activeElement !== document.body) {
      document.activeElement.blur();
    }
    if (camera.mode === 'fly' && e.button === 0 && document.pointerLockElement !== canvas) {
      // Request optional pointer lock on left-click for smooth FPS mouse-look; drag also works if declined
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
      const scale = 0.012 / Math.max(camera.zoom, 0.25);
      camera.panGal = [
        (camera.panGal[0] ?? 0) - dx * scale,
        (camera.panGal[1] ?? 0) - dy * scale,
        camera.panGal[2] ?? 0,
      ];
    } else {
      camera.azDeg = ((camera.azDeg + dx * 0.45 + 540) % 360) - 180;
      camera.inclDeg = Math.round(Math.min(Math.max(camera.inclDeg + dy * 0.35, 0), 90));
    }
    markDirty();
  });

  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      if (camera.mode === 'fly') {
        // Mouse scroll speeds up (wheel up, deltaY < 0) and slows down (wheel down, deltaY > 0) flying speed!
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        const nextSpeed = Math.min(Math.max((camera.flySpeed ?? 2.2) * factor, 0.03), 25.0);
        camera.flySpeed = Number(nextSpeed.toFixed(3));
        uiBridge.flySpeed = camera.flySpeed;
        markDirty();
      } else {
        const factor = Math.exp(-e.deltaY * 0.0014);
        camera.zoom = Number(Math.min(Math.max(camera.zoom * factor, 0.35), 10.0).toFixed(3));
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

  // Expose clean programmatic viewer API for automated Playwright testing & console scripting
  window.__galaxyViewer = {
    getState: () => ({ params, camera, obs, debug: debugCfg, lastTelemetry }),
    setPreset: (id) => applyPreset(id),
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

  // =========================================================================
  // Main Real-Time Render & 6-DOF Flight Loop
  // =========================================================================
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
      const tel = renderer.render(params, camera, obs, wantOverlay);
      lastTelemetry = tel;
      renderDebugOverlay(overlayCanvas, camera, debugCfg, renderer.getDebugSnapshot(), 4.5, 0.6);

      // If throttled L1/L2/L3 child blocks spawned this frame, keep rendering next frame until converged
      dirty = tel.hierarchy.spawnsThisFrame > 0;

      const instFps = 1000 / Math.max(tel.frameMs, 0.2);
      smoothedFps = smoothedFps * 0.85 + instFps * 0.15;
      const h = tel.hierarchy;
      const l3Part = (h.activeL3 ?? 0) > 0 ? ` / ${h.activeL3}` : '';
      statFps.textContent = `${tel.frameMs.toFixed(1)} ms (CPU ${tel.cpuMs.toFixed(1)} ms · ~${Math.round(smoothedFps)} FPS)`;
      statSplats.textContent = `${tel.activeSplatCount} (${h.activeL0} / ${h.activeL1} / ${h.activeL2}${l3Part})`;
      statPool.textContent = `${h.residentBlocks * 4} / ${h.maxBlocks * 4} slots (hits ${h.cacheHits}, +${h.spawnsThisFrame})`;
      statBricks.textContent = `${h.visibleBricks} vis / ${h.culledBricks} culled (64-splat AABBs)`;

      if (camera.mode === 'fly') {
        const p = camera.flyPos ?? [0, 0, 0];
        statCamera.textContent = `FLY (${p[0].toFixed(2)}, ${p[1].toFixed(2)}, ${p[2].toFixed(2)}) · ${(camera.flySpeed ?? 2.2).toFixed(2)} h_R/s · FOV ${camera.fovYDeg ?? 55}°`;
      } else {
        statCamera.textContent = `ORBIT incl ${camera.inclDeg}° · az ${Math.round(camera.azDeg)}° · zoom ${camera.zoom.toFixed(2)}×`;
      }

      const modeTag = obs.presentMode === 0 ? 'LINEAR nMgy' : 'Lupton';
      statBand.textContent = `${modeTag} · ${obs.bandLabels[1]}`;
    }

    requestAnimationFrame(tick);
  };

  requestAnimationFrame(tick);
}

void boot();
