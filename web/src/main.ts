import GUI from 'lil-gui';
import './style.css';
import { setupInspector } from './viewer-inspector';
import {
  defaultCamera,
  enterFlyFromOrbit,
  enterOrbitFromFly,
  mat3ToQuat,
  orbitDragScreenDelta,
  panOrbitScreenDelta,
  screenPointToGalaxyTarget3D,
  startGoToPoint3D,
  stepFlyCamera,
  zoomOrbitAtScreenPoint,
  type CameraControlMode,
  type CameraGeometryPolicy,
  type CameraState,
  type FlyInputState,
} from './rosse-core/camera';
import { parseSceneConditioning } from './photometric/scene-conditioning';
import { anyVectorOverlayActive, renderDebugOverlay } from './photometric/debug-overlay';
import {
  decodeStateFromHash,
  encodeStateToHash,
  embedViewportMetadata,
  exportSplatsToDotSplat,
  exportSplatsToPly,
  serializeGalaxyState,
  snapshotViewportState,
} from './photometric/export';
import {
  PHYSICAL_CAMERA_PRESETS,
  defaultSpikeModeForCameraPreset,
  resolveCameraPresetForState,
  type PhysicalCameraPresetId,
} from './photometric/camera-optics';
import { ALL_SCENARIOS, findScenario, type ScenarioFamilyId } from './photometric/presets';
import {
  FramePerformanceMonitor,
  type PerfMonitorSnapshot,
} from './photometric/perf-monitor';
import { type CorePresetId } from './photometric/procedural';
import {
  PhotometricGalaxyRenderer,
  type BenchmarkSequenceResult,
  type CpuStageTimingsMs,
  type FrameTelemetry,
  type GpuPassTimingsMs,
  type LinearSceneStage,
} from './photometric/renderer';
import {
  isDynamicalMergerEnabled,
  MERGER_DEFAULT_MTIME,
  MERGER_MAX_MTIME,
} from './photometric/sim/merger-sim';
import { REGISTERED_BANDS, SURVEY_PRESETS } from './photometric/spectra';
import { tierBudgets } from './photometric/subsystems/galaxy-field';
import { generateSurpriseGalaxy } from './photometric/surprise';
import type {
  ArtefactOverlayMode,
  DebugOverlayConfig,
  DiffractionSpikeMode,
  ObsState,
  PersistentGalaxyState,
  ProceduralGalaxyParams,
  QualityTierId,
  ShaderDebugMode,
  StrongLensMode,
  SurveyPresetId,
  ViewSurveyModeId,
} from './photometric/types';

interface LinearSceneReadbackOptions {
  width?: number;
  height?: number;
  bandIds?: [string, string, string];
  bandWavelengthsUm?: [number, number, number];
  stage?: LinearSceneStage;
  geometryPolicy?: CameraGeometryPolicy;
}

export interface GalaxyViewerApi {
  getState: () => {
    params: ProceduralGalaxyParams;
    camera: CameraState;
    obs: ObsState;
    debug: DebugOverlayConfig;
    lastTelemetry: FrameTelemetry | null;
    perfSnapshot: PerfMonitorSnapshot;
    guiHidden: boolean;
  };
  getPerfSnapshot: () => PerfMonitorSnapshot;
  resetPerfMonitor: () => void;
  setContinuousRender: (enabled: boolean) => void;
  recordScriptedRafSequence: (
    cameras: CameraState[],
    opts?: { warmupFrames?: number; measureContinuity?: boolean },
  ) => Promise<{
    snapshot: PerfMonitorSnapshot;
    frames: Array<{
      frameIndex: number;
      rafTimestampMs: number;
      rafDeltaMs: number;
      cpu: CpuStageTimingsMs | undefined;
      gpu: GpuPassTimingsMs | null | undefined;
      activeSplats: number;
    }>;
    continuity: BenchmarkSequenceResult['continuity'];
  }>;
  setPreset: (idOrRosseName: string | CorePresetId) => void;
  surpriseMe: () => void;
  setGuiVisible: (visible: boolean) => void;
  setParams: (patch: Partial<ProceduralGalaxyParams>) => void;
  applySceneConditioning: (input: unknown) => void;
  setObs: (patch: Partial<ObsState>) => void;
  setCamera: (patch: Partial<CameraState>) => void;
  setCameraMode: (mode: CameraControlMode) => void;
  setZoom: (zoom: number, panGal?: [number, number, number]) => void;
  setWavelengthUm: (centerUm: number) => void;
  setSurveyPreset: (preset: SurveyPresetId) => void;
  setDebugOverlay: (patch: Partial<DebugOverlayConfig>) => void;
  stepFly: (input: Partial<FlyInputState>, dtSec: number) => void;
  flyToTarget3D: (targetPos: [number, number, number], opts?: { standoffHr?: number; durationSec?: number }) => void;
  renderSceneLinear: (opts?: LinearSceneReadbackOptions) => Promise<number[]>;
  renderSceneLinearB64: (opts?: LinearSceneReadbackOptions) => Promise<{ shape: [number, number, number]; b64: string }>;
  readAutoExposureState: () => Promise<[number, number, number, number]>;
  benchmarkCameraSequence: (
    cameras: CameraState[],
    opts?: { warmupFrames?: number; measureContinuity?: boolean },
  ) => Promise<BenchmarkSequenceResult>;
}

declare global {
  interface Window {
    __galaxyRenderer?: PhotometricGalaxyRenderer;
    __galaxyViewer?: GalaxyViewerApi;
  }
}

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
    viewSurveyMode: 'mode_a',
    provenanceFilter: -1,
    displayGainMult: 1.0,
    halphaNarrowbandWeight: s.halphaNarrowbandWeight,
    shaderDebugMode: 0,
    enableDeepField: true,
    deepFieldDensity: 0.35,
    enableMilkyWayStars: true,
    spikeMode: s.defaultSpikeMode ?? 'hst_4vane',
    spikeStrength: 0.9,
    enableLensing: false,
    einsteinRadius: 1.5,
    lensAxisRatioQ: 0.82,
    lensCoreRadius: 0.004,
    lensPaDeg: 18,
    shearGamma: 0.03,
    shearPhiDeg: 25,
    enableLensedSource: true,
    sourceOffsetX: 0.02,
    sourceOffsetY: 0.015,
    sourceScale: 0.14,
    sourceRedshiftZ: 1.85,
    lensMode: 'single',
    lensLock: true,
    cirrusStrength: 0.14,
    artefactMode: 'none',
    starRings: 0.0,
    ccdBleed: 0.0,
    luptonQ: s.luptonQ ?? 6.2,
    volumetricScattering: 1.0,
    godRayStrength: 0.85,
    dustAlbedo: 0.65,
    hgAnisotropyG: 0.65,
    multiScatterBoost: 1.0,
    tonemapMode: 'lupton_asinh',
    autoExposure: false,
    meteringMode: 'centre_weighted',
    adaptationTimeSec: 0.85,
    preferHdrDisplay: false,
    motionBlurStrength: 0.0,
    enableDetectorNoise: false,
    enableSaturationBleed: false,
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
  p.winding ??= 1;
  p.prolate ??= false;
  p.boxyA4 ??= 0;
  p.isophoteTwistDeg ??= 0;
  p.coreBreak ??= 0;
  p.jetStrength ??= 0;
  p.jetTiltDeg ??= 22;
  p.shellTime ??= 72;
  p.shellAxisDeg ??= 25;
  p.outerTail ??= 0;
  p.companions ??= 0;
  p.ovStar ??= 0;
  p.mergerActive ??= false;
  p.mStage ??= 1.2;
  p.mPeri ??= 1.0;
  p.mTilt ??= 22;
  p.mTime ??= MERGER_DEFAULT_MTIME;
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
  const viewportRoot = document.getElementById('viewport-root') as HTMLDivElement;
  const canvas = document.getElementById('galaxy-canvas') as HTMLCanvasElement;
  const overlayCanvas = document.getElementById('debug-overlay') as HTMLCanvasElement;
  const guiDock = document.getElementById('gui-dock') as HTMLDivElement;
  const panel = document.getElementById('imgui-hud') as HTMLElement;
  const openPanel = document.getElementById('btn-open-panel') as HTMLButtonElement;
  const closePanel = document.getElementById('btn-collapse-panel') as HTMLButtonElement;
  const help = document.getElementById('help-dialog') as HTMLDialogElement;
  const timelineBar = document.getElementById('timeline-bar') as HTMLDivElement;
  const timelineSlider = document.getElementById('timeline-slider') as HTMLInputElement;
  const timelineLabel = document.getElementById('timeline-label') as HTMLLabelElement;
  const btnTimePlay = document.getElementById('btn-time-play') as HTMLButtonElement;
  const btnTimeReset = document.getElementById('btn-time-reset') as HTMLButtonElement;

  const statBackend = document.getElementById('stat-backend') as HTMLElement;
  const statFps = document.getElementById('stat-fps') as HTMLElement;
  const statGpu = document.getElementById('stat-gpu') as HTMLElement | null;
  const statDrops = document.getElementById('stat-drops') as HTMLElement | null;
  const statSplats = document.getElementById('stat-splats') as HTMLElement;
  const statPool = document.getElementById('stat-pool') as HTMLElement;
  const statBricks = document.getElementById('stat-bricks') as HTMLElement;
  const statCamera = document.getElementById('stat-camera') as HTMLElement;
  const statBand = document.getElementById('stat-band') as HTMLElement;
  const perfSparkline = document.getElementById('perf-sparkline') as HTMLCanvasElement | null;
  const debugLegend = document.getElementById('debug-legend') as HTMLElement;
  const controlsHint = document.getElementById('controls-hint') as HTMLElement;
  const btnModeOrbit = document.getElementById('btn-mode-orbit') as HTMLButtonElement;
  const btnModeFly = document.getElementById('btn-mode-fly') as HTMLButtonElement;
  const btnToggleGui = document.getElementById('btn-toggle-gui') as HTMLButtonElement;

  const renderer = new PhotometricGalaxyRenderer(canvas);
  const backendKind = await renderer.init();
  window.__galaxyRenderer = renderer;

  statBackend.textContent = backendKind === 'webgpu' ? 'WebGPU' : 'Canvas 2D';
  statBackend.classList.toggle('ready', backendKind === 'webgpu');

  let activeScenario = findScenario('spiral');
  let params: ProceduralGalaxyParams = ensureParamDefaults(structuredClone(activeScenario.params));
  let camera: CameraState = {
    ...defaultCamera(Math.max(256, window.innerWidth), Math.max(256, window.innerHeight)),
    inclDeg: activeScenario.camera.inclDeg,
    azDeg: activeScenario.camera.azDeg,
    paDeg: activeScenario.camera.paDeg,
    zoom: activeScenario.camera.zoom,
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
    const snap = serializeGalaxyState({ version: 'galaxy-jepa-s0-v4', params, camera, obs });
    if (undoStack[undoStack.length - 1] !== snap) {
      undoStack.push(snap);
      if (undoStack.length > 50) undoStack.shift();
      redoStack.length = 0;
    }
  };

  let dirty = true;
  let viewportCapturePending = false;
  let continuousRender = false;
  let scriptedRafActive = false;
  let paramsEpoch = 1;
  let interactiveScrub = false;
  let scrubSettleTimer: number | null = null;
  let savedCirrusBeforeIsolate = 0.14;
  let timelinePlaying = false;
  let lastTelemetry: FrameTelemetry | null = null;
  let lastHudUpdateMs = -1e9;
  const perfMonitor = new FramePerformanceMonitor(240);

  const hierarchy = renderer.getHierarchy();
  const uiBridge = {
    scenarioId: activeScenario.id,
    qualityTier: (params.qualityTier ?? 'desktop_96k') as QualityTierId,
    cameraMode: (camera.mode ?? 'orbit') as CameraControlMode,
    freeZeroGFly: Boolean(camera.freeZeroGFly),
    log10LambdaUm: Math.log10(0.5308),
    lambdaReadout: '0.53 µm (HST Heritage + Hα)',
    bandR: obs.bandIds[0],
    bandG: obs.bandIds[1],
    bandB: obs.bandIds[2],
    linearCanonical: obs.presentMode === 0,
    flySpeed: camera.flySpeed ?? 2.2,
    fovYDeg: camera.fovYDeg ?? 55,
    nearClip: camera.nearClip ?? 0.015,
    maxHierarchyLevel: hierarchy.maxLevel,
    rSplitPx: hierarchy.rSplitPx,
    rFadePx: hierarchy.rFadePx,
    etaSpread: hierarchy.etaSpread,
    maxSpawnsPerFrame: hierarchy.maxSpawnsPerFrame,
  };

  const gui = new GUI({
    container: guiDock,
    title: 'Viewer settings',
    closeFolders: true,
  });

  const markDirty = (): void => {
    dirty = true;
  };

  const markModelDirty = (): void => {
    if (scrubSettleTimer !== null) {
      window.clearTimeout(scrubSettleTimer);
      scrubSettleTimer = null;
    }
    interactiveScrub = false;
    paramsEpoch++;
    dirty = true;
  };

  const markScrubDirty = (): void => {
    interactiveScrub = true;
    paramsEpoch++;
    dirty = true;
    if (scrubSettleTimer !== null) {
      window.clearTimeout(scrubSettleTimer);
    }
    scrubSettleTimer = window.setTimeout(() => {
      scrubSettleTimer = null;
      interactiveScrub = false;
      paramsEpoch++;
      dirty = true;
    }, 90);
  };

  const syncTimelineUi = (): void => {
    const hasTimeline =
      isDynamicalMergerEnabled(params) ||
      (Boolean(obs.enableLensing) && obs.lensMode === 'quasar_cross');
    timelineBar.classList.toggle('hidden', !hasTimeline);
    if (hasTimeline) {
      const tVal = params.mTime ?? MERGER_DEFAULT_MTIME;
      timelineSlider.value = tVal.toFixed(2);
      const tag =
        obs.enableLensing && obs.lensMode === 'quasar_cross'
          ? 'Fermat Delay'
          : 'Dynamical Epoch';
      timelineLabel.textContent = `${tag} · ${tVal.toFixed(2)}`;
    } else {
      timelinePlaying = false;
    }
    btnTimePlay.textContent = timelinePlaying ? 'Pause' : 'Play';
  };

  let interactivePresentation = false;
  let presentationFocus: HTMLElement | null = null;
  const setInspectorOpen = (open: boolean, moveFocus = false): void => {
    panel.hidden = !open;
    openPanel.hidden = open;
    openPanel.setAttribute('aria-expanded', String(open));
    if (moveFocus) (open ? closePanel : openPanel).focus();
  };

  const setAllGuiVisible = (visible: boolean): void => {
    interactivePresentation = false;
    viewportRoot.classList.toggle('ui-cinema-hidden', !visible);
    if (!visible && help.open) {
      help.close();
    }
  };

  setInspectorOpen(!window.matchMedia('(max-width: 580px)').matches);
  closePanel.addEventListener('click', () => setInspectorOpen(false, true));
  openPanel.addEventListener('click', () => setInspectorOpen(true, true));

  const toggleHelp = (): void => {
    if (help.open) {
      help.close();
    } else if (!viewportRoot.classList.contains('ui-cinema-hidden')) {
      help.showModal();
    }
  };
  document.getElementById('btn-help')?.addEventListener('click', toggleHelp);

  const toggleAllGui = (): void => {
    const currentlyHidden = viewportRoot.classList.contains('ui-cinema-hidden');
    if (currentlyHidden) {
      setAllGuiVisible(true);
      if (presentationFocus?.getClientRects().length) presentationFocus.focus({preventScroll: true});
      presentationFocus = null;
    } else {
      presentationFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      setAllGuiVisible(false);
      interactivePresentation = true;
    }
  };

  const syncModeUi = (): void => {
    const isFly = camera.mode === 'fly';
    const isLocked = document.pointerLockElement === canvas;
    uiBridge.cameraMode = isFly ? 'fly' : 'orbit';
    btnModeOrbit.classList.toggle('active', !isFly);
    btnModeFly.classList.toggle('active', isFly);
    btnModeFly.setAttribute('aria-pressed', String(isFly));
    btnModeOrbit.setAttribute('aria-pressed', String(!isFly));
    canvas.classList.toggle('fly-cursor', isFly);
    controlsHint.textContent = isFly
      ? `${isLocked ? 'Pointer locked.' : 'Drag to look around.'} Use WASD to fly, Space or Shift to move up or down, and Q or E to roll. Scroll to change speed.`
      : 'Drag to orbit. Right-drag or Shift-drag to pan. Scroll to zoom, or double-click to set the orbit centre.';
    syncTimelineUi();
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
    // The switch can render only one frame. Refresh the HUD even if that frame is inside the throttle window.
    lastHudUpdateMs = -Infinity;
    markDirty();
  };

  btnModeOrbit.addEventListener('click', () => switchCameraMode('orbit'));
  btnModeFly.addEventListener('click', () => switchCameraMode('fly'));
  btnToggleGui.addEventListener('click', () => toggleAllGui());

  btnTimePlay.addEventListener('click', () => {
    timelinePlaying = !timelinePlaying;
    syncTimelineUi();
  });
  btnTimeReset.addEventListener('click', () => {
    timelinePlaying = false;
    params.mTime = MERGER_DEFAULT_MTIME;
    syncTimelineUi();
    gui.controllersRecursive().forEach((c) => c.updateDisplay());
    markModelDirty();
  });
  timelineSlider.addEventListener('input', () => {
    params.mTime = Number(timelineSlider.value);
    syncTimelineUi();
    markScrubDirty();
  });

  const updateDebugLegend = (): void => {
    const chips: [string, string][] = [];
    const sm = obs.shaderDebugMode ?? 0;
    if (sm === 1) {
      chips.push(['#320a5e', 'Low τ_V'], ['#d9483b', 'Mid τ_V'], ['#fcf89e', 'High τ_V > 3']);
    } else if (sm === 2) {
      chips.push(
        ['#ef4444', 'Red Trans T_R'],
        ['#22c55e', 'Green Trans T_G'],
        ['#3b82f6', 'Blue Trans T_B'],
      );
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
        ['#fa3de0', 'L3–L12 Deep Zoom'],
      );
    } else if (
      sm === 4 ||
      (debugCfg.showSplatEllipses && debugCfg.ellipseColorBy === 'component')
    ) {
      chips.push(
        ['#ffc73d', 'MGE Bulge/Ellip'],
        ['#3d8aff', 'Disc'],
        ['#ff7524', 'Bar'],
        ['#eb4728', '7-Oct Curl Dust'],
        ['#ff38b8', 'Strömgren H II'],
        ['#2ef28f', 'Cluster'],
        ['#e0f5ff', 'Point-PSF Star'],
      );
    } else if (sm === 5) {
      chips.push(
        ['#1f8feb', '1–15 Prims'],
        ['#2ee685', '50 Prims'],
        ['#f5c726', '120 Prims'],
        ['#f03324', '220+ Overdraw'],
      );
    } else if (sm === 6) {
      chips.push(
        ['#4f9cff', 'Draine Reflection Nebulae'],
        ['#ffd166', '3D Crepuscular God-Rays'],
        ['#ff8c42', 'Backlit Mie Silver-Lining'],
      );
    }
    if (debugCfg.showMortonBricks) {
      chips.push(
        ['#2ee680', 'Brick Subdiv'],
        ['#58a6ff', 'Brick L0'],
        ['#f05252', 'Brick Culled'],
      );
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
    params.nDustEmit = params.dust > 0.01 ? b.nDustMacro : 0;
    gui.controllersRecursive().forEach((c) => c.updateDisplay());
    markModelDirty();
  };

  const applyScenarioSpec = (
    specParams: ProceduralGalaxyParams,
    specCam: { inclDeg: number; azDeg: number; paDeg: number; zoom: number },
    specObsPatch?: Partial<ObsState>,
    scenarioId?: string,
  ): void => {
    pushUndo();
    timelinePlaying = false;
    if (scenarioId) {
      activeScenario = findScenario(scenarioId);
      uiBridge.scenarioId = activeScenario.id;
    }
    const currentTier = uiBridge.qualityTier;
    const nextParams = ensureParamDefaults(structuredClone(specParams));
    for (const k of Object.keys(params) as (keyof ProceduralGalaxyParams)[]) {
      delete params[k];
    }
    Object.assign(params, nextParams);
    applyQualityTier(currentTier);

    camera.mode = 'orbit';
    camera.inclDeg = specCam.inclDeg;
    camera.azDeg = specCam.azDeg;
    camera.paDeg = specCam.paDeg;
    camera.zoom = specCam.zoom;
    camera.panGal = [0, 0, 0];

    // Reset transient overlay/lens overrides cleanly while preserving user's active survey & sky toggle
    obs.enableLensing = false;
    obs.lensMode = 'single';
    obs.lensLock = true;
    obs.artefactMode = 'none';
    obs.starRings = 0.0;
    obs.ccdBleed = 0.0;
    if (specObsPatch) {
      Object.assign(obs, specObsPatch);
    }

    if (document.pointerLockElement === canvas) {
      document.exitPointerLock();
    }
    syncModeUi();
    gui.controllersRecursive().forEach((c) => c.updateDisplay());
    markDirty();
  };

  const applyPreset = (idOrRosseName: string | CorePresetId): void => {
    const sc = findScenario(idOrRosseName);
    applyScenarioSpec(sc.params, sc.camera, sc.obsPatch, sc.id);
  };

  const runSurprise = (): void => {
    const surp = generateSurpriseGalaxy();
    applyScenarioSpec(surp.params, surp.camera, surp.obsPatch, surp.baseScenario.id);
  };

  const camOptBridge = {
    instrumentPreset: 'auto_survey',
    activeCameraLabel: PHYSICAL_CAMERA_PRESETS.hst_acs.label,
    apertureDiameterM: PHYSICAL_CAMERA_PRESETS.hst_acs.apertureDiameterM,
    focalLengthM: PHYSICAL_CAMERA_PRESETS.hst_acs.focalLengthM,
    exposureTimeSec: PHYSICAL_CAMERA_PRESETS.hst_acs.exposureTimeSec,
    stackCount: PHYSICAL_CAMERA_PRESETS.hst_acs.stackCount,
  };

  const syncCameraBridgeFromObs = (): void => {
    const resolvedId: PhysicalCameraPresetId = resolveCameraPresetForState(
      obs.cameraPreset,
      obs.viewSurveyMode,
      obs.surveyPreset,
      obs.spikeMode,
      obs.telescopeOptics,
    );
    const cfg = PHYSICAL_CAMERA_PRESETS[resolvedId];
    camOptBridge.instrumentPreset = obs.cameraPreset ?? 'auto_survey';
    camOptBridge.activeCameraLabel = cfg.label;
    camOptBridge.apertureDiameterM = obs.apertureDiameterM ?? cfg.apertureDiameterM;
    camOptBridge.focalLengthM = obs.focalLengthM ?? cfg.focalLengthM;
    camOptBridge.exposureTimeSec = obs.exposureTimeSec ?? cfg.exposureTimeSec;
    camOptBridge.stackCount = obs.stackCount ?? cfg.stackCount;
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
      obs.luptonQ = s.luptonQ ?? 6.2;
      // Switching survey automatically adopts that survey's exact physical camera, pupil diffraction spikes & detector defaults!
      obs.cameraPreset = undefined;
      obs.apertureDiameterM = undefined;
      obs.focalLengthM = undefined;
      obs.exposureTimeSec = undefined;
      obs.stackCount = undefined;
      obs.fullWellElectrons = undefined;
      obs.readNoiseElectrons = undefined;
      obs.skyMagArcsec2 = undefined;
      if (s.defaultSpikeMode) {
        obs.spikeMode = s.defaultSpikeMode;
      }
      uiBridge.bandR = s.bandIds[0];
      uiBridge.bandG = s.bandIds[1];
      uiBridge.bandB = s.bandIds[2];
      uiBridge.log10LambdaUm = Number(Math.log10(s.wavelengthsUm[1]).toFixed(3));
      uiBridge.lambdaReadout = `${s.wavelengthsUm[1].toFixed(2)} µm (${s.label})`;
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
    syncCameraBridgeFromObs();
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
  // Folder 1: All 45 Rosse + 8 TNG50 + 10 GZ2 Scenarios & Subsystems
  // =========================================================================
  const galaxyPanel = gui.addFolder('Galaxy');
  const observationPanel = gui.addFolder('Observe');
  const navigationPanel = gui.addFolder('Navigate');
  const analysisPanel = gui.addFolder('Tools');
  for (const category of [galaxyPanel, observationPanel, navigationPanel, analysisPanel]) category.open();
  const fPreset = galaxyPanel.addFolder('Scene').open();
  const fSceneAdvanced = fPreset.addFolder('Advanced');
  const fStars = galaxyPanel.addFolder('Stars & populations');
  const fGas = galaxyPanel.addFolder('Dust & gas');
  const scenariosByLabel = new Map(ALL_SCENARIOS.map(scenario => [scenario.label, scenario]));
  const scenarioOptions = Object.fromEntries(Array.from(scenariosByLabel, ([label, scenario]) => [label, scenario.id]));
  const presetControl = fPreset
    .add(uiBridge, 'scenarioId', scenarioOptions)
    .name('Preset')
    .listen()
    .onChange((id: string) => applyPreset(id));
  presetControl.domElement.classList.add('wide-control');
  const familyLabels: Record<ScenarioFamilyId, string> = {
    rosse_galaxies: 'Galaxies',
    rosse_mergers: 'Galaxy mergers',
    rosse_lenses: 'Gravitational lenses',
    rosse_layered: 'Multi-plane scenes',
    rosse_stars_artefacts: 'Stars & detector effects',
    rosse_creative: 'Peculiar galaxies',
    tng50_benchmarks: 'IllustrisTNG references',
    gz2_archetypes: 'Galaxy Zoo morphologies',
  };
  const presetSelect = presetControl.domElement.querySelector('select')!;
  let presetGroup: HTMLOptGroupElement | undefined;
  for (const option of Array.from(presetSelect.options)) {
    const scenario = scenariosByLabel.get(option.text);
    if (!scenario) continue;
    const family = familyLabels[scenario.family];
    if (presetGroup?.label !== family) {
      presetGroup = document.createElement('optgroup');
      presetGroup.label = family;
      presetSelect.append(presetGroup);
    }
    presetGroup.append(option);
  }
  presetControl.updateDisplay();
  fPreset
    .add({ surprise: () => runSurprise() }, 'surprise')
    .name('Random galaxy');
  const fPerformanceSettings = analysisPanel.addFolder('Rendering quality');
  fPerformanceSettings
    .add(uiBridge, 'qualityTier', {
      'Laptop Balanced (~32k Prims)': 'laptop_32k',
      'Desktop High (~96k Prims, Default)': 'desktop_96k',
      'Workstation Ultra (~180k Prims)': 'ultra_180k',
    })
    .name('Quality')
    .onChange((t: QualityTierId) => applyQualityTier(t));
  fSceneAdvanced.add(params, 'seed', 1, 999999, 1).name('Scene seed').listen().onChange(markScrubDirty);
  fSceneAdvanced
    .add(
      {
        reroll: () => {
          pushUndo();
          params.seed = ((params.seed * 1664525 + 1013904223) >>> 0) % 100000;
          markModelDirty();
        },
      },
      'reroll',
    )
    .name('New seed');
  fStars
    .add(params, 'enableDiffuseStellar')
    .name('Diffuse stellar light')
    .listen()
    .onChange(markModelDirty);
  fGas
    .add(params, 'enableFractalDust')
    .name('Dust structure')
    .listen()
    .onChange(markModelDirty);
  fGas
    .add(params, 'enableHiiNebulae')
    .name('Emission nebulae')
    .listen()
    .onChange(markModelDirty);
  fStars
    .add(params, 'enableStarClusters')
    .name('Star clusters')
    .listen()
    .onChange(markModelDirty);
  fStars
    .add(params, 'enableCameraStars')
    .name('Resolved sources')
    .listen()
    .onChange(markModelDirty);

  // =========================================================================
  // Folder 2: Authentic Survey Palettes (HST, PHANGS-JWST, SDSS, Euclid, Roman)
  // =========================================================================
  const fBands = observationPanel.addFolder('Observation').open();
  const fSpectral = fBands.addFolder('Advanced filters');
  const fPresentation = observationPanel.addFolder('Display');
  const fTransport = fGas.addFolder('Advanced transport');
  const observingModeControl = fBands
    .add(obs, 'viewSurveyMode', {
      'Native render': 'mode_a',
      'SDSS DR17': 'sdss',
      'DESI Legacy DR10': 'decals',
      'Hubble WFC3 / ACS': 'hst',
      'JWST NIRCam / MIRI': 'jwst',
      'Euclid': 'euclid',
      'Roman WFI': 'roman',
      'GALEX ultraviolet': 'galex',
    })
    .name('Observing mode')
    .listen()
    .onChange((vm: ViewSurveyModeId) => {
      const mapPreset: Partial<Record<ViewSurveyModeId, SurveyPresetId>> = {
        sdss: 'sdss_opt',
        decals: 'sdss_opt',
        hst: 'hst_true_halpha',
        jwst: 'phangs_jwst',
        euclid: 'euclid_ero',
        roman: 'roman_wfi',
        galex: 'galex_uv',
      };
      const targetPreset = mapPreset[vm];
      if (targetPreset) {
        applySurveyPreset(targetPreset);
      }
      obs.viewSurveyMode = vm;
      markDirty();
    });
  const filterSetControl = fBands
    .add(obs, 'surveyPreset', {
      'HST Heritage + F657N Hα (Default)': 'hst_true_halpha',
      'PHANGS-JWST (NIRCam + MIRI PAH 5-Band)': 'phangs_jwst',
      'SDSS DR17 Optical (i / r / g Lupton)': 'sdss_opt',
      'JWST NIRCam (F335M / F200W / F115W)': 'jwst_nircam',
      'JWST MIRI PAH Dust (21 / 11.3 / 7.7 µm)': 'jwst_miri',
      'GALEX Ultraviolet Atlas (NUV + FUV)': 'galex_uv',
      'Euclid ERO (VIS + NISP Y/J/H)': 'euclid_ero',
      'Roman WFI (F184 / F129 / F062)': 'roman_wfi',
      'Roman + JWST Hybrid NIR (1.15–2.0 µm)': 'nir_roman_jwst',
      'Custom 3-Filter SVO Selection': 'custom_bands',
      'Continuous Wavelength Scrubber (λ)': 'custom_lambda',
    })
    .name('Filter set')
    .listen()
    .onChange((pid: SurveyPresetId) => applySurveyPreset(pid));
  fSpectral
    .add(uiBridge, 'log10LambdaUm', -0.92, 2.7, 0.005)
    .name('Log10 λ (0.12–500 µm)')
    .listen()
    .onChange((lg: number) => applyContinuousWavelength(Math.pow(10, lg)));
  fSpectral.add(uiBridge, 'lambdaReadout').name('Active λ Regime').listen().disable();

  const bandSelectMap: Record<string, string> = {};
  for (const b of REGISTERED_BANDS) {
    bandSelectMap[`${b.id} (${b.effectiveWavelengthUm.toFixed(2)} µm)`] = b.id;
  }
  const onCustomChannelChange = (): void => applySurveyPreset('custom_bands');
  fSpectral
    .add(uiBridge, 'bandR', bandSelectMap)
    .name('Red channel')
    .listen()
    .onChange(onCustomChannelChange);
  fSpectral
    .add(uiBridge, 'bandG', bandSelectMap)
    .name('Green channel')
    .listen()
    .onChange(onCustomChannelChange);
  fSpectral
    .add(uiBridge, 'bandB', bandSelectMap)
    .name('Blue channel')
    .listen()
    .onChange(onCustomChannelChange);

  fSpectral.add(obs, 'distanceMpc', 15, 500, 5).name('Distance (Mpc)').listen().onChange(markDirty);
  fSpectral.add(obs, 'redshiftZ', 0.0, 2.0, 0.005).name('Redshift').listen().onChange(markDirty);
  fPresentation
    .add(obs, 'displayPsfSigmaPx', 0.0, 3.0, 0.05)
    .name('Display PSF σ (px)')
    .listen()
    .onChange(markDirty);
  fPresentation
    .add(obs, 'displayGainMult', 0.15, 4.0, 0.05)
    .name('Brightness gain')
    .listen()
    .onChange(markDirty);
  fPresentation.add(obs, 'luptonQ', 1.5, 16.0, 0.25).name('Lupton Stretch Q').listen().onChange(markDirty);
  fGas.add(obs, 'enableDust').name('Dust extinction').listen().onChange(markDirty);
  fTransport
    .add(obs, 'volumetricScattering', 0.0, 2.5, 0.02)
    .name('3D Volumetric Scattering')
    .listen()
    .onChange(markDirty);
  fTransport
    .add(obs, 'godRayStrength', 0.0, 2.5, 0.02)
    .name('3D Crepuscular God-Rays')
    .listen()
    .onChange(markDirty);
  fTransport
    .add(obs, 'dustAlbedo', 0.0, 0.92, 0.01)
    .name('Dust Albedo ω_V (Draine 03)')
    .listen()
    .onChange(markDirty);
  fTransport
    .add(obs, 'hgAnisotropyG', -0.5, 0.9, 0.01)
    .name('Forward Scattering g_HG')
    .listen()
    .onChange(markDirty);
  fTransport
    .add(obs, 'multiScatterBoost', 0.2, 1.6, 0.02)
    .name('Multi-Scatter Cloud Glow')
    .listen()
    .onChange(markDirty);
  fPresentation
    .add(uiBridge, 'linearCanonical')
    .name('Canonical Linear (nMgy)')
    .listen()
    .onChange((lin: boolean) => {
      obs.presentMode = lin ? 0 : 1;
      markDirty();
    });

  // =========================================================================
  // Folder 3: [0..2.5] Zero-Floor Sky, Spikes, Artefacts & Calibrated Lensing
  // =========================================================================
  const fLens = observationPanel.addFolder('Sky, lensing & artefacts');
  fLens.add(obs, 'enableDeepField').name('Background galaxies').listen().onChange(markDirty);
  fLens
    .add(obs, 'deepFieldDensity', 0.0, 2.5, 0.01)
    .name('Deep-Field Density (0 = Off)')
    .listen()
    .onChange(markDirty);
  fLens
    .add(obs, 'cirrusStrength', 0.0, 1.0, 0.02)
    .name('Galactic IFN Dust Cirrus')
    .listen()
    .onChange(markDirty);
  fLens.add(obs, 'enableMilkyWayStars').name('Foreground stars').listen().onChange(markDirty);
  fLens
    .add(obs, 'spikeMode', {
      'HST 4-Vane Cross Spikes': 'hst_4vane',
      'JWST Hexagonal 6+2 Spikes': 'jwst_6plus2',
      'Roman WFI 6-Strut 12-Ray Spikes': 'roman_6vane',
      'Euclid VIS 3-Vane 6-Ray Spikes': 'euclid_6vane',
      'Ground / UV Seeing + Spider Halo': 'ground_moffat',
      'Clean Pinpoint (No Spikes)': 'clean',
    })
    .name('Telescope Spikes')
    .listen()
    .onChange((_m: DiffractionSpikeMode) => {
      syncCameraBridgeFromObs();
      markDirty();
    });
  fLens
    .add(obs, 'spikeStrength', 0.0, 2.5, 0.05)
    .name('Spike Intensity')
    .listen()
    .onChange(markDirty);
  fLens
    .add(obs, 'starRings', 0.0, 1.0, 0.02)
    .name('Optical Pupil Glare Rings')
    .listen()
    .onChange(markDirty);
  fLens
    .add(obs, 'ccdBleed', 0.0, 1.0, 0.02)
    .name('CCD Saturation Bleed')
    .listen()
    .onChange(markDirty);
  fLens
    .add(obs, 'artefactMode', {
      'None (Clean Exposure)': 'none',
      'LEO Satellite Glint Trail': 'trail',
      'Dichroic Pupil Ghost Reflection': 'ghost',
      'CCD Cosmic-Ray Tracks': 'cosmic',
    })
    .name('Detector Artefact')
    .listen()
    .onChange((_a: ArtefactOverlayMode) => markDirty());
  fLens
    .add(
      {
        toggleIsolated: () => {
          const isolate = Boolean(
            (obs.enableDeepField && (obs.deepFieldDensity ?? 0) > 0) ||
              obs.enableMilkyWayStars ||
              (obs.cirrusStrength ?? 0) > 0,
          );
          if (isolate) {
            if ((obs.cirrusStrength ?? 0) > 0.005) {
              savedCirrusBeforeIsolate = obs.cirrusStrength ?? 0.14;
            }
            obs.enableDeepField = false;
            obs.enableMilkyWayStars = false;
            obs.cirrusStrength = 0.0;
          } else {
            obs.enableDeepField = true;
            obs.enableMilkyWayStars = true;
            if ((obs.deepFieldDensity ?? 0) <= 0.01) {
              obs.deepFieldDensity = 0.35;
            }
            obs.cirrusStrength = savedCirrusBeforeIsolate;
          }
          gui.controllersRecursive().forEach((c) => c.updateDisplay());
          markDirty();
        },
      },
      'toggleIsolated',
    )
    .name('1-Click Isolated / Sky Toggle');

  fLens
    .add(obs, 'enableLensing')
    .name('Enable Strong Lensing')
    .listen()
    .onChange(() => {
      syncTimelineUi();
      markDirty();
    });
  fLens
    .add(obs, 'lensMode', {
      'Single Source (Ring / Arc / Quad)': 'single',
      'Einstein Cross Quasar (+ Fermat Flare)': 'quasar_cross',
      'Multi-Halo Galaxy Cluster (SMACS 0723)': 'cluster',
      'Compound Double Einstein Ring': 'double_ring',
    })
    .name('Lens Topology Mode')
    .listen()
    .onChange((_lm: StrongLensMode) => {
      syncTimelineUi();
      markDirty();
    });
  fLens
    .add(obs, 'lensLock')
    .name('Lock Source to Lens Axis')
    .listen()
    .onChange(markDirty);
  fLens
    .add(obs, 'einsteinRadius', 0.0, 3.0, 0.02)
    .name('Einstein Radius θ_E (h_R)')
    .listen()
    .onChange(markDirty);
  fLens
    .add(obs, 'lensAxisRatioQ', 0.2, 0.999, 0.01)
    .name('Lens Axis Ratio q_L')
    .listen()
    .onChange(markDirty);
  fLens
    .add(obs, 'lensCoreRadius', 0.0, 0.25, 0.002)
    .name('NIE Core Radius s_c')
    .listen()
    .onChange(markDirty);
  fLens
    .add(obs, 'lensPaDeg', -90, 90, 1)
    .name('Lens Major-Axis PA (°)')
    .listen()
    .onChange(markDirty);
  fLens
    .add(obs, 'shearGamma', 0.0, 0.3, 0.005)
    .name('External Shear γ_ext')
    .listen()
    .onChange(markDirty);
  fLens
    .add(obs, 'enableLensedSource')
    .name('Dedicated Background Source')
    .listen()
    .onChange(markDirty);
  fLens
    .add(obs, 'sourceOffsetX', -1.2, 1.2, 0.005)
    .name('Source β_x Offset (h_R)')
    .listen()
    .onChange(markDirty);
  fLens
    .add(obs, 'sourceOffsetY', -1.2, 1.2, 0.005)
    .name('Source β_y Offset (h_R)')
    .listen()
    .onChange(markDirty);
  fLens
    .add(obs, 'sourceRedshiftZ', 0.5, 4.5, 0.05)
    .name('Source Redshift z_s')
    .listen()
    .onChange(markDirty);
  fLens
    .add(debugCfg, 'showCriticalCaustics')
    .name('Show Critical Curve (det J=0)')
    .listen()
    .onChange(markDirty);

  // =========================================================================
  // Folder 4: Camera Controls (4,096x Orbit + Horizon-Stabilized 6-DOF Fly)
  // =========================================================================
  let justLockedIgnoreEvents = 0;
  const togglePointerLock = (): void => {
    if (camera.mode !== 'fly') switchCameraMode('fly');
    if (document.pointerLockElement === canvas) {
      document.exitPointerLock();
    } else {
      justLockedIgnoreEvents = 2;
      canvas.requestPointerLock?.();
    }
  };
  document.addEventListener('pointerlockchange', () => {
    if (document.pointerLockElement === canvas) {
      justLockedIgnoreEvents = 2;
    }
    syncModeUi();
  });

  const fCam = navigationPanel.addFolder('Camera movement').open();
  fCam
    .add(uiBridge, 'freeZeroGFly')
    .name('Unconstrained Zero-G Roll')
    .listen()
    .onChange((v: boolean) => {
      camera.freeZeroGFly = v;
    });
  fCam
    .add({ lock: () => togglePointerLock() }, 'lock')
    .name('Toggle FPS Pointer Lock [L]');
  fCam
    .add(uiBridge, 'flySpeed', 0.005, 45.0, 0.02)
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
  fCam
    .add(camera, 'inclDeg', 0, 180, 0.25)
    .name('Orbit Inclination (°)')
    .listen()
    .onChange(markDirty);
  fCam
    .add(camera, 'azDeg', -180, 180, 0.25)
    .name('Orbit Azimuth (°)')
    .listen()
    .onChange(markDirty);
  fCam
    .add(camera, 'paDeg', -180, 180, 0.5)
    .name('Orbit PA / Roll (°)')
    .listen()
    .onChange(markDirty);
  fCam
    .add(camera, 'zoom', 0.1, 4096.0, 0.05)
    .name('Orbit Zoom (0.1–4096×)')
    .listen()
    .onChange(markDirty);
  fCam
    .add(camera, 'persp', 0.0, 0.16, 0.005)
    .name('Orbit Weak Persp')
    .listen()
    .onChange(markDirty);

  const fOptics = observationPanel.addFolder('Telescope & exposure');
  const activeInstrumentControl = fOptics.add(camOptBridge, 'activeCameraLabel').name('Active telescope').listen().disable();
  const instrumentControl = fOptics
    .add(camOptBridge, 'instrumentPreset', {
      'Automatic from filter set': 'auto_survey',
      'Ideal Space Telescope (0-PSF Clean)': 'ideal_space',
      'Hubble ACS/WFC (2.4 m, 4-vane)': 'hst_acs',
      'JWST NIRCam (6.5 m, 18-hex 6+2)': 'jwst_nircam',
      'JWST MIRI (6.5 m, Mid-IR 7.7–21 µm)': 'jwst_miri',
      'Roman WFI (2.36 m, 6-strut 12-ray)': 'roman_wfi',
      'Euclid VIS (1.2 m, 3-vane 6-ray)': 'euclid_vis',
      'GALEX UV (0.50 m, 3-vane FUV/NUV)': 'galex_uv',
      'Legacy Surveys / DECam (4.0 m Ground)': 'decals_decam',
      'SDSS 2.5 m Drift-Scan (Ground)': 'sdss_2p5m',
      'Amateur 200 mm f/4 Newtonian + CMOS': 'amateur_cmos',
      'Human Naked Eye (7 mm Scotopic)': 'human_eye',
    })
    .name('Instrument')
    .listen()
    .onChange((val: string) => {
      obs.cameraPreset =
        val === 'auto_survey' ? undefined : (val as ObsState['cameraPreset']);
      obs.apertureDiameterM = undefined;
      obs.focalLengthM = undefined;
      obs.exposureTimeSec = undefined;
      obs.stackCount = undefined;
      if (obs.cameraPreset) {
        obs.spikeMode = defaultSpikeModeForCameraPreset(obs.cameraPreset);
      } else if (obs.surveyPreset !== 'custom_bands' && obs.surveyPreset !== 'custom_lambda') {
        obs.spikeMode = SURVEY_PRESETS[obs.surveyPreset].defaultSpikeMode;
      }
      syncCameraBridgeFromObs();
      gui.controllersRecursive().forEach((c) => c.updateDisplay());
      markDirty();
    });
  observationPanel.$children.insertBefore(fOptics.domElement, fPresentation.domElement);
  for (const control of [observingModeControl, filterSetControl, activeInstrumentControl, instrumentControl]) {
    control.domElement.classList.add('wide-control');
  }
  fOptics
    .add(camOptBridge, 'apertureDiameterM', 0.007, 15.0, 0.01)
    .name('Aperture (m)')
    .listen()
    .onChange((d: number) => {
      obs.apertureDiameterM = d;
      markDirty();
    });
  fOptics
    .add(camOptBridge, 'exposureTimeSec', 0.05, 3600.0, 1.0)
    .name('Exposure (s)')
    .listen()
    .onChange((t: number) => {
      obs.exposureTimeSec = t;
      markDirty();
    });
  fOptics
    .add(camOptBridge, 'stackCount', 1, 64, 1)
    .name('Stacked exposures')
    .listen()
    .onChange((n: number) => {
      obs.stackCount = Math.max(1, Math.round(n));
      markDirty();
    });
  fOptics
    .add(obs, 'enableDetectorNoise')
    .name('Simulate Sensor Noise')
    .listen()
    .onChange(markDirty);
  fOptics
    .add(obs, 'enableSaturationBleed')
    .name('CCD Full-Well Bleed')
    .listen()
    .onChange(markDirty);
  fPresentation
    .add(obs, 'tonemapMode', {
      'Astronomical (Lupton 2004 Asinh)': 'lupton_asinh',
      'Cinematic (Filmic / ACES HDR)': 'filmic_aces',
    })
    .name('Tone mapping')
    .listen()
    .onChange(markDirty);
  fPresentation
    .add(obs, 'autoExposure')
    .name('Auto exposure')
    .listen()
    .onChange(markDirty);
  fPresentation
    .add(obs, 'meteringMode', {
      'Centre-Weighted': 'centre_weighted',
      'Whole Frame': 'whole_frame',
      'Spot on Target Galaxy': 'spot_galaxy',
    })
    .name('Exposure Metering')
    .listen()
    .onChange(markDirty);
  fPresentation
    .add(obs, 'adaptationTimeSec', 0.1, 4.0, 0.05)
    .name('Eye Adaptation τ (s)')
    .listen()
    .onChange(markDirty);
  fPresentation
    .add(obs, 'preferHdrDisplay')
    .name('HDR Display (float16)')
    .listen()
    .onChange(markDirty);
  fCam
    .add(obs, 'motionBlurStrength', 0.0, 1.0, 0.05)
    .name('Flight Motion Blur')
    .listen()
    .onChange(markDirty);
  fOptics.close();
  fCam
    .add(
      {
        flyArm: () => {
          switchCameraMode('fly');
          camera.flyPos = [1.05, -1.55, 0.28];
          const lookAt: [number, number, number] = [-0.1, 0.12, 0.0];
          const fx = lookAt[0] - camera.flyPos[0];
          const fy = lookAt[1] - camera.flyPos[1];
          const fz = lookAt[2] - camera.flyPos[2];
          const fn = Math.hypot(fx, fy, fz);
          const bx = -fx / fn;
          const by = -fy / fn;
          const bz = -fz / fn;
          let rx = by;
          let ry = -bx;
          let rz = 0;
          const rn = Math.max(Math.hypot(rx, ry, rz), 1e-6);
          rx /= rn;
          ry /= rn;
          rz /= rn;
          const dx = by * rz - bz * ry;
          const dy = bz * rx - bx * rz;
          const dz = bx * ry - by * rx;
          camera.flyQuat = mat3ToQuat(new Float32Array([rx, ry, rz, dx, dy, dz, bx, by, bz]));
          camera.flyBankRad = 0;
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
          camera.zoom = 48.0;
          markDirty();
        },
      },
      'zoomArm',
    )
    .name('Deep Zoom Spiral Arm (48×)');
  fCam
    .add(
      {
        resetCam: () => {
          if (document.pointerLockElement === canvas) document.exitPointerLock();
          camera.mode = 'orbit';
          camera.inclDeg = activeScenario.camera.inclDeg;
          camera.azDeg = activeScenario.camera.azDeg;
          camera.paDeg = activeScenario.camera.paDeg;
          camera.zoom = activeScenario.camera.zoom;
          camera.panGal = [0, 0, 0];
          syncModeUi();
          markDirty();
        },
      },
      'resetCam',
    )
    .name('Reset Camera');

  // =========================================================================
  // Folder 5: Morphology — MGE Spheroids, Prolate Cigars, Disc, Bar & ISM
  // =========================================================================
  const fMorph1 = galaxyPanel.addFolder('Structure').open();
  const fShapeAdvanced = fMorph1.addFolder('Advanced shape');
  fMorph1.add(params, 'bulge', 0, 1, 0.01).name('Bulge fraction').listen().onChange(markScrubDirty);
  fShapeAdvanced.add(params, 'bulgeSize', 0.1, 1.4, 0.02).name('Spheroid R_e (h_R)').listen().onChange(markScrubDirty);
  fShapeAdvanced.add(params, 'bulgeFlat', 0.25, 1.0, 0.01).name('Spheroid Axis Ratio q').listen().onChange(markScrubDirty);
  fShapeAdvanced.add(params, 'prolate').name('Prolate 3D Cigar (E6/E7)').listen().onChange(markModelDirty);
  fShapeAdvanced.add(params, 'sersicN', 0.7, 8.0, 0.05).name('Sérsic Index n (MGE)').listen().onChange(markScrubDirty);
  fShapeAdvanced.add(params, 'boxyA4', -0.06, 0.08, 0.005).name('Boxy (<0) / Discy (>0) a4').listen().onChange(markScrubDirty);
  fShapeAdvanced.add(params, 'isophoteTwistDeg', -45, 45, 1).name('Radial Isophote Twist (°)').listen().onChange(markScrubDirty);
  fShapeAdvanced.add(params, 'thick', 0.04, 0.35, 0.01).name('Disc Thickness h_z').listen().onChange(markScrubDirty);
  fMorph1
    .add(params, 'arms', 0, 24, 1)
    .name('Spiral arms')
    .listen()
    .onChange((m: number) => {
      if (m > 6) params.unrestricted = true;
      markScrubDirty();
    });
  fMorph1
    .add(params, 'winding', { 'S-Wise (+1 CCW)': 1, 'Z-Wise (-1 CW)': -1 })
    .name('Spiral winding')
    .listen()
    .onChange((w: number) => {
      params.winding = Number(w) < 0 ? -1 : 1;
      markModelDirty();
    });
  fMorph1.add(params, 'pitchDeg', 5, 52, 0.5).name('Pitch angle (°)').listen().onChange(markScrubDirty);
  fMorph1.add(params, 'armStrength', 0, 1, 0.02).name('Arm contrast').listen().onChange(markScrubDirty);
  fShapeAdvanced.add(params, 'flocc', 0, 1, 0.02).name('Flocculence').listen().onChange(markScrubDirty);
  fMorph1.add(params, 'bar', 0, 1, 0.02).name('Bar strength').listen().onChange(markScrubDirty);
  fShapeAdvanced.add(params, 'barLen', 0.3, 2.2, 0.05).name('Bar Half-Length').listen().onChange(markScrubDirty);
  fShapeAdvanced.add(params, 'ring', 0, 1, 0.02).name('Inner + R1/R2 OLR Rings').listen().onChange(markScrubDirty);
  fGas.add(params, 'dust', 0, 1.6, 0.02).name('Dust optical depth').listen().onChange(markScrubDirty);
  fGas.add(params, 'knots', 0, 1, 0.02).name('Star formation').listen().onChange(markScrubDirty);

  // =========================================================================
  // Folder 6: Dynamical KDK Mergers, Radio Jets, Shells, Streams & Feedback
  // =========================================================================
  const fTng = galaxyPanel.addFolder('Interactions & dynamics');
  fTng
    .add(params, 'mergerActive')
    .name('Galaxy merger')
    .listen()
    .onChange(() => {
      syncTimelineUi();
      markModelDirty();
    });
  fTng
    .add(params, 'mStage', -1.5, 5.5, 0.05)
    .name('Encounter stage')
    .listen()
    .onChange(markScrubDirty);
  fTng
    .add(params, 'mTime', 0, MERGER_MAX_MTIME, 0.05)
    .name('Merger epoch')
    .listen()
    .onChange(() => {
      syncTimelineUi();
      markScrubDirty();
    });
  fTng.add(params, 'mergerMassRatio', 0.1, 1.0, 0.05).name('Merger Mass Ratio q').listen().onChange(markScrubDirty);
  fTng.add(params, 'mPeri', 0.5, 2.5, 0.05).name('Pericentre Sep r_p').listen().onChange(markScrubDirty);
  fTng.add(params, 'mTilt', 0, 90, 1).name('Orbital Plane Tilt (°)').listen().onChange(markScrubDirty);
  fTng.add(params, 'jetStrength', 0, 1, 0.02).name('M87 Relativistic Radio Jet').listen().onChange(markScrubDirty);
  fTng.add(params, 'tidalShells', 0, 1, 0.02).name('Phase-Wrapped Shells').listen().onChange(markScrubDirty);
  fTng.add(params, 'shellTime', 20, 140, 1).name('Shell Infall Age t_shell').listen().onChange(markScrubDirty);
  fTng.add(params, 'streamStrength', 0, 1, 0.02).name('3D Küpper Tidal Streams').listen().onChange(markScrubDirty);
  fTng.add(params, 'bpPseudobulge', 0, 1, 0.02).name('B/P X-Buckled Inner Bar').listen().onChange(markScrubDirty);
  fTng.add(params, 'warpStrength', 0, 1.2, 0.02).name('3D Integral-Sign S-Warp').listen().onChange(markScrubDirty);
  fTng.add(params, 'quenchRadius', 0, 2.6, 0.05).name('Kinetic-AGN Quench Radius').listen().onChange(markScrubDirty);
  fTng.add(params, 'agnStrength', 0, 1, 0.02).name('AGN Nucleus & Bicone').listen().onChange(markScrubDirty);
  fTng.add(params, 'collisionalRing', 0, 1, 0.02).name('Cartwheel Collisional Ring').listen().onChange(markScrubDirty);
  fTng.add(params, 'polarRing', 0, 1, 0.02).name('Orthogonal Polar Ring').listen().onChange(markScrubDirty);
  fTng.add(params, 'ramPressure', 0, 1, 0.02).name('Jellyfish Ram Pressure').listen().onChange(markScrubDirty);
  fTng.add(params, 'gcSwarm', 0, 1, 0.02).name('Globular Cluster Swarm').listen().onChange(markScrubDirty);
  fTng.add(params, 'companions', 0, 1, 0.05).name('Nearby Dwarf Satellites').listen().onChange(markScrubDirty);
  fTng.add(params, 'ovStar', 0, 1, 0.02).name('Placed Foreground MW Star').listen().onChange(markScrubDirty);
  fTng.close();

  // =========================================================================
  // Folder 7: Debug Shaders, 12-Level Octree Wireframes & 4-Ary Hierarchy LOD
  // =========================================================================
  const fDebug = analysisPanel.addFolder('Diagnostics');
  fDebug
    .add(debugCfg, 'shaderDebugMode', {
      '0: Photometric Radiative + Sky': 0,
      '1: 3D Dust Optical Depth τ_V (Inferno)': 1,
      '2: 3-Band Dust Transmittance T_fg': 2,
      '3: Multi-Scale Hierarchy / Octree Level': 3,
      '4: Compositional Archetype & Component': 4,
      '5: 16×16 Tile Overdraw (Turbo)': 5,
      '6: 3D Volumetric Scattering & God-Rays': 6,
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
    .name('Overlay: 12-Level 3D Clipmap Cells')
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
  fDebug
    .add(debugCfg, 'showAxesAndDustBox')
    .name('Overlay: 3D Galactic Triad')
    .listen()
    .onChange(markDirty);
  fDebug
    .add(debugCfg, 'showFlyReticle')
    .name('Overlay: Fly Cockpit Reticle')
    .listen()
    .onChange(markDirty);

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
      '2: L0 -> L2 (16x)': 2,
      '3: L0 -> L3 (64x, Default)': 3,
      '4: L0 -> L4 (256x Deep)': 4,
    })
    .name('Macro Split Depth')
    .onChange(syncHier);
  fDebug.close();

  // =========================================================================
  // Folder 8: History & Scene Export
  // =========================================================================
  const fExport = analysisPanel.addFolder('History & export');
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
    markModelDirty();
  };
  fExport
    .add(
      {
        undo: () => {
          const prev = undoStack.pop();
          if (!prev) return;
          redoStack.push(
            serializeGalaxyState({ version: 'galaxy-jepa-s0-v4', params, camera, obs }),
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
            serializeGalaxyState({ version: 'galaxy-jepa-s0-v4', params, camera, obs }),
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
          viewportCapturePending = true;
          markDirty();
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
            `galaxy-jepa-s0-v4-${params.seed}.ply`,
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
            `galaxy-jepa-s0-v4-${params.seed}.splat`,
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
            encodeStateToHash({ version: 'galaxy-jepa-s0-v4', params, camera, obs }),
          );
          navigator.clipboard?.writeText(window.location.href).catch(() => {});
        },
      },
      'copyLink',
    )
    .name('Copy Permalink URL');
  fExport.close();
  for (const advanced of [fSceneAdvanced, fShapeAdvanced, fSpectral, fTransport]) {
    advanced.parent.$children.append(advanced.domElement);
  }
  setupInspector({galaxy: galaxyPanel, observation: observationPanel, navigation: navigationPanel, analysis: analysisPanel});

  // =========================================================================
  // Mouse, Optional Pointer-Lock [L] & Keyboard Input (Zero-Roll-Drift Fly + 4096x Orbit)
  // =========================================================================
  const keysDown = new Set<string>();
  let dragging = false;
  let dragButton = 0;
  let lastMouseX = 0;
  let lastMouseY = 0;
  let accumYawRad = 0;
  let accumPitchRad = 0;
  let presentationTap: {id: number; x: number; y: number} | null = null;

  window.addEventListener('resize', () => {
    camera.width = Math.max(256, window.innerWidth);
    camera.height = Math.max(256, window.innerHeight);
    markDirty();
  });

  canvas.addEventListener('contextmenu', (e) => e.preventDefault());

  canvas.addEventListener('pointerdown', (e) => {
    if (interactivePresentation && e.pointerType === 'touch') {
      presentationTap = {id: e.pointerId, x: e.clientX, y: e.clientY};
    }
    if (
      document.activeElement instanceof HTMLElement &&
      document.activeElement !== document.body
    ) {
      document.activeElement.blur();
    }
    dragging = true;
    dragButton = e.button;
    lastMouseX = e.clientX;
    lastMouseY = e.clientY;
  });

  window.addEventListener('pointerup', (e) => {
    dragging = false;
    if (presentationTap?.id !== e.pointerId) return;
    const {x, y} = presentationTap;
    presentationTap = null;
    if (interactivePresentation && Math.hypot(e.clientX - x, e.clientY - y) < 8) toggleAllGui();
  });

  canvas.addEventListener('pointercancel', () => {
    presentationTap = null;
    dragging = false;
  });

  window.addEventListener('pointermove', (e) => {
    const isLocked = document.pointerLockElement === canvas;
    if (camera.mode === 'fly') {
      if (isLocked || dragging) {
        if (isLocked && justLockedIgnoreEvents > 0) {
          justLockedIgnoreEvents--;
          lastMouseX = e.clientX;
          lastMouseY = e.clientY;
          return;
        }
        const rawDx = isLocked ? e.movementX : e.clientX - lastMouseX;
        const rawDy = isLocked ? e.movementY : e.clientY - lastMouseY;
        lastMouseX = e.clientX;
        lastMouseY = e.clientY;
        // Clamp synthetic macOS cursor-warp spikes so pointer-lock never whips orientation!
        const dx = Math.min(Math.max(rawDx, -140), 140);
        const dy = Math.min(Math.max(rawDy, -140), 140);
        const sens = 0.0024;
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

  let lastPointerPx = 0.5 * canvas.clientWidth;
  let lastPointerPy = 0.5 * canvas.clientHeight;
  canvas.addEventListener('pointermove', (e) => {
    const rect = canvas.getBoundingClientRect();
    lastPointerPx = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * camera.width;
    lastPointerPy = ((e.clientY - rect.top) / Math.max(rect.height, 1)) * camera.height;
  });

  canvas.addEventListener('dblclick', (e) => {
    const rect = canvas.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * camera.width;
    const py = ((e.clientY - rect.top) / Math.max(rect.height, 1)) * camera.height;
    const target3D = screenPointToGalaxyTarget3D(camera, px, py, renderer.getStructureAnchors());
    if (camera.mode === 'fly' || e.shiftKey) {
      startGoToPoint3D(camera, target3D);
      syncModeUi();
    } else {
      camera.panGal = target3D;
      camera.zoom = Number(Math.min(Math.max(camera.zoom * 1.65, 0.1), 4096.0).toFixed(4));
    }
    gui.controllersRecursive().forEach((c) => c.updateDisplay());
    markDirty();
  });

  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      if (camera.mode === 'fly') {
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        const nextSpeed = Math.min(Math.max((camera.flySpeed ?? 1.8) * factor, 0.001), 50.0);
        camera.flySpeed = Number(nextSpeed.toFixed(4));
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
    if (e.key === '?' && !e.repeat) {
      toggleHelp();
      return;
    }
    if (help.open) return;
    if (e.key === 'Escape' && interactivePresentation) {
      toggleAllGui();
      return;
    }
    if (code === 'Space' && e.target instanceof HTMLButtonElement) return;
    if (code === 'KeyH' && !e.repeat && !e.metaKey && !e.ctrlKey && !e.altKey) {
      if (e.shiftKey) {
        if (viewportRoot.classList.contains('ui-cinema-hidden')) {
          setAllGuiVisible(true);
          setInspectorOpen(true, true);
        } else {
          setInspectorOpen(panel.hidden, true);
        }
      } else {
        toggleAllGui();
      }
      return;
    }
    if (code === 'KeyF') {
      switchCameraMode((camera.mode ?? 'orbit') === 'orbit' ? 'fly' : 'orbit');
      return;
    }
    if (code === 'KeyL' && camera.mode === 'fly') {
      togglePointerLock();
      return;
    }
    if (code === 'KeyG' && !e.metaKey && !e.ctrlKey) {
      const target3D = screenPointToGalaxyTarget3D(
        camera,
        lastPointerPx,
        lastPointerPy,
        renderer.getStructureAnchors(),
      );
      startGoToPoint3D(camera, target3D);
      syncModeUi();
      gui.controllersRecursive().forEach((c) => c.updateDisplay());
      markDirty();
      return;
    }
    if (code === 'KeyR' && !e.metaKey && !e.ctrlKey) {
      runSurprise();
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
    dragging = false;
  });

  const applyParamPatch = (patch: Partial<ProceduralGalaxyParams>): void => {
    Object.assign(params, patch);
    syncTimelineUi();
    gui.controllersRecursive().forEach((c) => c.updateDisplay());
    markModelDirty();
  };

  const readLinearScene = async (options?: LinearSceneReadbackOptions) => {
    const prevScripted = scriptedRafActive;
    scriptedRafActive = true;
    try {
      const width = Math.max(32, Math.floor(options?.width ?? camera.width));
      const height = Math.max(32, Math.floor(options?.height ?? camera.height));
      const camSnap = { ...camera, width, height };
      const obsSnap: ObsState = {
        ...obs,
        ...(options?.bandIds ? { bandIds: options.bandIds, surveyPreset: 'custom_bands' } : {}),
        ...(options?.bandWavelengthsUm ? { bandWavelengthsUm: options.bandWavelengthsUm } : {}),
      };
      const planar = await renderer.renderSceneLinearReadback(
        params, camSnap, obsSnap, options?.stage, options?.geometryPolicy,
      );
      return { planar, width, height };
    } finally {
      scriptedRafActive = prevScripted;
      markDirty();
    }
  };

  window.__galaxyViewer = {
    getState: () => ({
      params,
      camera,
      obs,
      debug: debugCfg,
      lastTelemetry,
      perfSnapshot: perfMonitor.getSnapshot(),
      guiHidden: viewportRoot.classList.contains('ui-cinema-hidden'),
    }),
    getPerfSnapshot: () => perfMonitor.getSnapshot(),
    resetPerfMonitor: () => perfMonitor.reset(),
    setContinuousRender: (enabled) => {
      continuousRender = Boolean(enabled);
      if (continuousRender) markDirty();
    },
    recordScriptedRafSequence: async (cameras, opts) => {
      if (cameras.length === 0) {
        throw new Error('recordScriptedRafSequence requires at least 1 CameraState');
      }
      const warmup = Math.max(0, Math.floor(opts?.warmupFrames ?? 6));
      scriptedRafActive = true;
      try {
        // Warm-up pass over real requestAnimationFrame callbacks so pipelines & LOD blocks settle
        for (let w = 0; w < warmup; w++) {
          await new Promise<void>((resolve) => {
            requestAnimationFrame(() => {
              Object.assign(camera, cameras[0]!);
              renderer.render(
                params,
                camera,
                obs,
                false,
                Boolean(debugCfg.showCriticalCaustics),
                false,
                paramsEpoch,
              );
              resolve();
            });
          });
        }

        perfMonitor.reset();
        const frames: Array<{
          frameIndex: number;
          rafTimestampMs: number;
          rafDeltaMs: number;
          cpu: CpuStageTimingsMs | undefined;
          gpu: GpuPassTimingsMs | null | undefined;
          activeSplats: number;
        }> = [];
        let prevNow = -1;

        // Prime t_0 rAF anchor so frameIndex=0..N-1 every have an exact consecutive rAF delta
        await new Promise<void>((resolve) => {
          requestAnimationFrame((now0) => {
            performance.mark('galaxy_perf_seq_anchor');
            prevNow = now0;
            Object.assign(camera, cameras[0]!);
            const tel0 = renderer.render(
              params,
              camera,
              obs,
              false,
              Boolean(debugCfg.showCriticalCaustics),
              false,
              paramsEpoch,
            );
            lastTelemetry = tel0;
            perfMonitor.recordRenderedRafFrame(
              now0,
              Boolean(tel0.hasTimestampQuery),
              tel0.cpuStages,
              tel0.gpuPasses,
              tel0.hierarchy,
              tel0.starfield,
              tel0.activeSplatCount,
            );
            resolve();
          });
        });

        for (let i = 0; i < cameras.length; i++) {
          await new Promise<void>((resolve) => {
            requestAnimationFrame((now) => {
              performance.mark(`galaxy_perf_seq_frame_${i}`);
              Object.assign(camera, cameras[i]!);
              const tel = renderer.render(
                params,
                camera,
                obs,
                false,
                Boolean(debugCfg.showCriticalCaustics),
                false,
                paramsEpoch,
              );
              lastTelemetry = tel;
              perfMonitor.recordRenderedRafFrame(
                now,
                Boolean(tel.hasTimestampQuery),
                tel.cpuStages,
                tel.gpuPasses,
                tel.hierarchy,
                tel.starfield,
                tel.activeSplatCount,
              );
              const dt = prevNow >= 0 ? now - prevNow : 0;
              prevNow = now;
              frames.push({
                frameIndex: i,
                rafTimestampMs: Number(now.toFixed(3)),
                rafDeltaMs: Number(dt.toFixed(3)),
                cpu: tel.cpuStages,
                gpu: tel.gpuPasses,
                activeSplats: tel.activeSplatCount,
              });
              resolve();
            });
          });
        }

        const snapshot = perfMonitor.getSnapshot();
        let continuity: BenchmarkSequenceResult['continuity'] = null;
        if (opts?.measureContinuity) {
          const contRes = await renderer.benchmarkCameraSequence(params, cameras, obs, {
            warmupFrames: 2,
            measureContinuity: true,
          });
          continuity = contRes.continuity;
        }
        return { snapshot, frames, continuity };
      } finally {
        scriptedRafActive = false;
        markDirty();
      }
    },
    setPreset: (id) => applyPreset(id),
    surpriseMe: () => runSurprise(),
    setGuiVisible: (visible) => setAllGuiVisible(visible),
    setParams: applyParamPatch,
    applySceneConditioning: (input) => {
      const patch = parseSceneConditioning(input);
      const keys = Object.keys(patch) as Array<keyof typeof patch>;
      if (keys.some(key => patch[key] !== params[key])) {
        applyParamPatch(patch);
      }
    },
    setObs: (patch) => {
      Object.assign(obs, patch);
      syncCameraBridgeFromObs();
      syncTimelineUi();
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
        renderer.getStructureAnchors(),
      );
      markDirty();
    },
    flyToTarget3D: (targetPos, opts) => {
      startGoToPoint3D(camera, targetPos, opts);
      syncModeUi();
      gui.controllersRecursive().forEach((c) => c.updateDisplay());
      markDirty();
    },
    renderSceneLinear: async (options) => Array.from((await readLinearScene(options)).planar),
    renderSceneLinearB64: async (options) => {
      const { planar, width, height } = await readLinearScene(options);
      const bytes = new Uint8Array(planar.buffer, planar.byteOffset, planar.byteLength);
      let bin = '';
      const chunk = 0x8000;
      for (let i = 0; i < bytes.length; i += chunk) {
        bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
      }
      return { shape: [3, height, width], b64: btoa(bin) };
    },
    readAutoExposureState: () => renderer.readAutoExposureState(),
    benchmarkCameraSequence: async (cameras, opts) => {
      const res = await renderer.benchmarkCameraSequence(params, cameras, obs, opts);
      markDirty();
      return res;
    },
  };

  syncModeUi();
  updateDebugLegend();

  let lastFrameTime = performance.now();

  const saveViewportPng = (telemetry: FrameTelemetry): void => {
    const out = document.createElement('canvas');
    out.width = canvas.width;
    out.height = canvas.height;
    const context = out.getContext('2d');
    if (!context) return;
    context.drawImage(canvas, 0, 0);
    const overlayVisible = !viewportRoot.classList.contains('ui-cinema-hidden');
    if (overlayVisible) context.drawImage(overlayCanvas, 0, 0);
    const filename = `galaxy-jepa-s0-v4-${params.seed}.png`;
    const metadata = JSON.stringify({
      version: 1,
      viewport: { width: out.width, height: out.height },
      ...snapshotViewportState({ version: 'galaxy-jepa-s0-v4', params, camera, obs }, overlayVisible ? debugCfg : null),
      selectedPresetId: activeScenario.id,
      source: __ROSSE_BUILD_SOURCE__,
      render: {
        backend: telemetry.backend,
        activeSplats: telemetry.activeSplatCount,
        cpuSubmitMs: telemetry.cpuMs,
        interactiveScrub,
      },
    });
    out.toBlob((png) => {
      if (!png) return;
      void embedViewportMetadata(png, metadata).then(
        result => downloadBlob(result, filename, 'image/png'),
        error => {
          console.warn('Viewport metadata could not be saved', error);
          downloadBlob(png, filename, 'image/png');
        },
      );
    }, 'image/png');
  };

  const tick = (now: number): void => {
    if (scriptedRafActive) {
      requestAnimationFrame(tick);
      return;
    }
    const dtSec = Math.min(Math.max((now - lastFrameTime) * 0.001, 0.001), 0.1);
    lastFrameTime = now;

    if (timelinePlaying) {
      let nextT = (params.mTime ?? MERGER_DEFAULT_MTIME) + dtSec * 2.1;
      if (nextT > MERGER_MAX_MTIME) nextT = 0.0;
      params.mTime = Number(nextT.toFixed(3));
      syncTimelineUi();
      if (isDynamicalMergerEnabled(params)) {
        markScrubDirty();
      } else {
        dirty = true;
      }
    }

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
        renderer.getStructureAnchors(),
      );
      accumYawRad = 0;
      accumPitchRad = 0;
      if (moved) dirty = true;
    }

    if (dirty || continuousRender) {
      // Backpressure guard: if >= 2 GPU command buffers are already in flight in Dawn/Metal,
      // coalesce input onto the next rAF instead of blocking on CAMetalLayer 3-drawable swapchain exhaustion!
      if (renderer.isGpuQueueSaturated()) {
        requestAnimationFrame(tick);
        return;
      }
      const wantOverlay = anyVectorOverlayActive(debugCfg, camera);
      const tel = renderer.render(
        params,
        camera,
        obs,
        wantOverlay,
        Boolean(debugCfg.showCriticalCaustics),
        interactiveScrub,
        paramsEpoch,
      );
      lastTelemetry = tel;
      perfMonitor.recordRenderedRafFrame(
        now,
        Boolean(tel.hasTimestampQuery),
        tel.cpuStages,
        tel.gpuPasses,
        tel.hierarchy,
        tel.starfield,
        tel.activeSplatCount,
      );
      renderDebugOverlay(
        overlayCanvas,
        camera,
        debugCfg,
        renderer.getDebugSnapshot(),
        4.5,
        0.6,
        renderer.getDebugOctreeBoxes(),
      );

      if (viewportCapturePending) {
        viewportCapturePending = false;
        try {
          saveViewportPng(tel);
        } catch (error) {
          console.warn('Viewport PNG could not be saved', error);
        }
      }

      dirty =
        tel.hierarchy.spawnsThisFrame > 0 ||
        Boolean(tel.starfield.budgetExhausted) ||
        Boolean(tel.starfield.fadingIn);

      // Throttle HUD DOM text & sparkline updates to ~7 Hz (140 ms) so UI layout never steals frame budget
      if (now - lastHudUpdateMs >= 140 || lastHudUpdateMs < 0) {
        lastHudUpdateMs = now;
        const snap = perfMonitor.getSnapshot();
        const h = tel.hierarchy;
        const sf = tel.starfield;
        const lod = snap.lodCounts;
        if (snap.sampleCount > 0) {
          statFps.textContent = `p50 ${snap.rafP50Ms.toFixed(1)} · p95 ${snap.rafP95Ms.toFixed(1)} · p99 ${snap.rafP99Ms.toFixed(1)} ms (${snap.fpsMean.toFixed(1)} FPS)`;
        } else {
          statFps.textContent = `CPU submit ${tel.cpuMs.toFixed(1)} ms (awaiting consecutive rAF)`;
        }
        if (statGpu) {
          if (!snap.hasGpuTimestamps) {
            statGpu.textContent = 'timestamps unsupported by browser';
          } else if (snap.lastGpuPasses) {
            const gp = snap.lastGpuPasses;
            statGpu.textContent = `span ${snap.gpuSpanP50Ms.toFixed(1)}ms (sort ${gp.splatsCullSortMs.toFixed(1)} · rast ${gp.rasterMs.toFixed(1)} · vol ${gp.volumetricsMs.toFixed(1)} · sky ${gp.composeMs.toFixed(1)})`;
          } else {
            statGpu.textContent = 'sampling GPU queries…';
          }
        }
        if (statDrops) {
          statDrops.textContent = `CPU p50 ${snap.cpuP50Ms.toFixed(1)}ms · >16.7: ${snap.droppedOver16_7} · >25: ${snap.droppedOver25_0} · >50: ${snap.longFramesOver50_0} (LT ${snap.mainThreadLongTasksOver50_0})`;
        }
        statSplats.textContent = `L0:${lod.l0.toLocaleString()} L1:${lod.l1.toLocaleString()} L2:${lod.l2.toLocaleString()} L3+:${lod.l3Plus.toLocaleString()} ★:${(lod.baseStars + lod.octreeDynamic).toLocaleString()}`;
        statPool.textContent = `${h.residentBlocks * 4} LOD + ${sf.cachedCells} octree cells (hits ${h.cacheHits + sf.cellHits})`;
        statBricks.textContent = `${h.visibleBricks} vis / ${h.culledBricks} culled`;
        if (perfSparkline) {
          perfMonitor.renderGraphToCanvas(perfSparkline);
        }

        if (camera.mode === 'fly') {
          const p = camera.flyPos ?? [0, 0, 0];
          statCamera.textContent = `FLY (${p[0].toFixed(2)}, ${p[1].toFixed(2)}, ${p[2].toFixed(2)}) · ${(camera.flySpeed ?? 2.2).toFixed(2)} h_R/s · FOV ${camera.fovYDeg ?? 55}°`;
        } else {
          statCamera.textContent = `ORBIT incl ${camera.inclDeg.toFixed(1)}° · az ${camera.azDeg.toFixed(1)}° · zoom ${camera.zoom.toFixed(2)}×`;
        }

        const modeTag =
          obs.presentMode === 0 ? 'LINEAR nMgy' : obs.enableLensing ? 'LENSED HDR' : 'HDR';
        statBand.textContent = `${modeTag} · ${obs.bandLabels[0]}`;
      }
    } else {
      perfMonitor.notifyIdleTick();
    }

    requestAnimationFrame(tick);
  };

  requestAnimationFrame(tick);
}

void boot();
