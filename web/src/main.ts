import './style.css';
import { defaultCamera } from './rosse-core/camera';
import {
  decodeStateFromHash,
  encodeStateToHash,
  exportSplatsToDotSplat,
  exportSplatsToPly,
  serializeGalaxyState,
} from './photometric/export';
import { defaultParams, GALAXY_PRESETS } from './photometric/procedural';
import { PhotometricGalaxyRenderer } from './photometric/renderer';
import { continuousWavelengthTriplet, SURVEY_PRESETS } from './photometric/spectra';
import type { ObsState, PersistentGalaxyState, SurveyPresetId } from './photometric/types';

function makeDefaultObs(): ObsState {
  const s = SURVEY_PRESETS.sdss_opt;
  return {
    surveyPreset: 'sdss_opt',
    bandWavelengthsUm: [...s.wavelengthsUm] as [number, number, number],
    bandLabels: [...s.bandLabels] as [string, string, string],
    psfSigmaPx: s.psfSigmaPx,
    exposureScale: 0.25,
    enableDust: true,
    redshiftZ: 0,
    spikeMode: s.spikeMode,
    provenanceFilter: -1,
    observedBandNote: 'Simulated Procedural',
  };
}

function downloadBlob(data: BlobPart, filename: string, mime: string): void {
  const blob = new Blob([data], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

async function boot(): Promise<void> {
  const canvas = document.getElementById('galaxy-canvas') as HTMLCanvasElement;
  const badge = document.getElementById('status-badge')!;
  const hud = document.getElementById('hud')!;
  const bandNote = document.getElementById('band-note')!;
  const presetSelect = document.getElementById('preset-select') as HTMLSelectElement;
  const surveySelect = document.getElementById('survey-select') as HTMLSelectElement;
  const provSelect = document.getElementById('prov-select') as HTMLSelectElement;

  for (const [k, v] of Object.entries(GALAXY_PRESETS)) {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = v.label;
    presetSelect.appendChild(opt);
  }
  for (const [k, v] of Object.entries(SURVEY_PRESETS)) {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = v.label;
    surveySelect.appendChild(opt);
  }
  surveySelect.value = 'sdss_opt';

  const restored = decodeStateFromHash(window.location.hash);
  let state: PersistentGalaxyState = restored ?? {
    version: 'galaxy-jepa-s0-v1',
    params: defaultParams(GALAXY_PRESETS.grand_design?.params),
    camera: defaultCamera(canvas.width, canvas.height),
    obs: makeDefaultObs(),
  };

  const undoStack: PersistentGalaxyState[] = [];
  const redoStack: PersistentGalaxyState[] = [];
  const pushUndo = (): void => {
    undoStack.push(structuredClone(state));
    if (undoStack.length > 40) undoStack.shift();
    redoStack.length = 0;
  };

  const renderer = new PhotometricGalaxyRenderer(canvas);
  const backend = await renderer.init();
  badge.textContent = backend === 'webgpu' ? 'WebGPU Active · 60 FPS' : 'Canvas2D Procedural Fallback';

  const draw = (): void => {
    const t = renderer.render(state.params, state.camera, state.obs);
    hud.textContent = `${t.backend} · ${t.splatCount.toLocaleString()} splats · ${t.frameMs.toFixed(1)} ms · incl ${state.camera.inclDeg.toFixed(0)}° · zoom ${state.camera.zoom.toFixed(2)}× · model rebuilds: ${t.modelRebuilds}`;
    bandNote.textContent = `${state.obs.observedBandNote} · ${state.obs.bandLabels.join(' / ')}`;
  };

  const syncUrl = (): void => {
    window.history.replaceState(null, '', encodeStateToHash(state));
  };

  // Interactive orbit & scroll-zoom
  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  canvas.addEventListener('pointerdown', (e) => {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    state.camera.azDeg = (state.camera.azDeg + dx * 0.45 + 360) % 360;
    state.camera.inclDeg = Math.min(90, Math.max(0, state.camera.inclDeg + dy * 0.35));
    (document.getElementById('sld-incl') as HTMLInputElement).value = String(Math.round(state.camera.inclDeg));
    document.getElementById('val-incl')!.textContent = `${Math.round(state.camera.inclDeg)}°`;
    draw();
  });
  canvas.addEventListener('pointerup', () => {
    dragging = false;
    syncUrl();
  });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    state.camera.zoom = Math.min(5, Math.max(0.4, state.camera.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    (document.getElementById('sld-zoom') as HTMLInputElement).value = state.camera.zoom.toFixed(2);
    document.getElementById('val-zoom')!.textContent = `${state.camera.zoom.toFixed(2)}×`;
    draw();
  });

  // Wire presets & survey wavelength controls
  presetSelect.addEventListener('change', () => {
    pushUndo();
    const chosen = GALAXY_PRESETS[presetSelect.value];
    if (chosen) state.params = defaultParams({ ...chosen.params, seed: state.params.seed });
    draw();
    syncUrl();
  });

  surveySelect.addEventListener('change', () => {
    const id = surveySelect.value as Exclude<SurveyPresetId, 'custom_lambda'>;
    const cfg = SURVEY_PRESETS[id];
    if (!cfg) return;
    state.obs.surveyPreset = id;
    state.obs.bandWavelengthsUm = [...cfg.wavelengthsUm] as [number, number, number];
    state.obs.bandLabels = [...cfg.bandLabels] as [string, string, string];
    state.obs.psfSigmaPx = cfg.psfSigmaPx;
    state.obs.spikeMode = cfg.spikeMode;
    const mid = cfg.wavelengthsUm[1];
    (document.getElementById('sld-lambda') as HTMLInputElement).value = Math.log10(mid).toFixed(2);
    document.getElementById('val-lambda')!.textContent = `${mid < 10 ? mid.toFixed(2) : mid.toFixed(0)} µm`;
    draw();
    syncUrl();
  });

  (document.getElementById('sld-lambda') as HTMLInputElement).addEventListener('input', (e) => {
    const logLam = Number((e.target as HTMLInputElement).value);
    const lam = 10 ** logLam;
    const trip = continuousWavelengthTriplet(lam);
    state.obs.surveyPreset = 'custom_lambda';
    state.obs.bandWavelengthsUm = trip;
    state.obs.bandLabels = [
      `${trip[0].toFixed(2)} µm`,
      `${trip[1].toFixed(2)} µm`,
      `${trip[2].toFixed(2)} µm`,
    ];
    state.obs.psfSigmaPx = lam > 50 ? 2.8 : lam > 5 ? 1.1 : 1.0;
    document.getElementById('val-lambda')!.textContent = `${lam < 10 ? lam.toFixed(2) : lam.toFixed(0)} µm`;
    draw();
  });

  const bindRange = (id: string, valId: string, fmt: (v: number) => string, apply: (v: number) => void): void => {
    const el = document.getElementById(id) as HTMLInputElement;
    el.addEventListener('input', () => {
      const v = Number(el.value);
      document.getElementById(valId)!.textContent = fmt(v);
      apply(v);
      draw();
    });
    el.addEventListener('change', () => {
      pushUndo();
      syncUrl();
    });
  };

  bindRange('sld-bulge', 'val-bulge', (v) => v.toFixed(2), (v) => (state.params.bulge = v));
  bindRange('sld-sersic', 'val-sersic', (v) => v.toFixed(1), (v) => (state.params.sersicN = v));
  bindRange('sld-arms', 'val-arms', (v) => String(Math.round(v)), (v) => (state.params.arms = Math.round(v)));
  bindRange('sld-pitch', 'val-pitch', (v) => String(Math.round(v)), (v) => (state.params.pitchDeg = v));
  bindRange('sld-bar', 'val-bar', (v) => v.toFixed(2), (v) => (state.params.bar = v));
  bindRange('sld-barlen', 'val-barlen', (v) => v.toFixed(2), (v) => (state.params.barLen = v));
  bindRange('sld-ring', 'val-ring', (v) => v.toFixed(2), (v) => (state.params.ring = v));
  bindRange('sld-nrings', 'val-nrings', (v) => String(Math.round(v)), (v) => (state.params.nRings = Math.round(v)));
  bindRange('sld-dust', 'val-dust', (v) => v.toFixed(2), (v) => (state.params.dust = v));
  bindRange('sld-knots', 'val-knots', (v) => v.toFixed(2), (v) => (state.params.knots = v));
  bindRange('sld-incl', 'val-incl', (v) => `${Math.round(v)}°`, (v) => (state.camera.inclDeg = v));
  bindRange('sld-zoom', 'val-zoom', (v) => `${v.toFixed(2)}×`, (v) => (state.camera.zoom = v));
  bindRange('sld-persp', 'val-persp', (v) => (v === 0 ? 'Ortho' : v.toFixed(2)), (v) => (state.camera.persp = v));

  (document.getElementById('chk-unrestricted') as HTMLInputElement).addEventListener('change', (e) => {
    pushUndo();
    state.params.unrestricted = (e.target as HTMLInputElement).checked;
    draw();
  });
  (document.getElementById('chk-scaffold') as HTMLInputElement).addEventListener('change', (e) => {
    pushUndo();
    state.params.scaffoldOnly = (e.target as HTMLInputElement).checked;
    draw();
  });
  (document.getElementById('chk-dust') as HTMLInputElement).addEventListener('change', (e) => {
    state.obs.enableDust = (e.target as HTMLInputElement).checked;
    draw();
  });
  provSelect.addEventListener('change', () => {
    state.obs.provenanceFilter = Number(provSelect.value) as -1 | 0 | 1 | 2;
    draw();
  });

  document.getElementById('btn-undo')!.addEventListener('click', () => {
    const prev = undoStack.pop();
    if (!prev) return;
    redoStack.push(structuredClone(state));
    state = prev;
    draw();
  });
  document.getElementById('btn-redo')!.addEventListener('click', () => {
    const next = redoStack.pop();
    if (!next) return;
    undoStack.push(structuredClone(state));
    state = next;
    draw();
  });
  document.getElementById('btn-reroll')!.addEventListener('click', () => {
    pushUndo();
    state.params.seed = (state.params.seed * 1664525 + 1013904223) >>> 0;
    draw();
    syncUrl();
  });

  document.getElementById('btn-png')!.addEventListener('click', () => {
    canvas.toBlob((blob) => {
      if (blob) downloadBlob(blob, `galaxy-jepa-s${state.params.seed}.png`, 'image/png');
    });
  });
  document.getElementById('btn-ply')!.addEventListener('click', () => {
    const buf = renderer.splatBuffers;
    if (buf) downloadBlob(exportSplatsToPly(buf.splats, buf.count), `galaxy-jepa-s${state.params.seed}.ply`, 'application/octet-stream');
  });
  document.getElementById('btn-splat')!.addEventListener('click', () => {
    const buf = renderer.splatBuffers;
    if (buf) downloadBlob(exportSplatsToDotSplat(buf.splats, buf.count), `galaxy-jepa-s${state.params.seed}.splat`, 'application/octet-stream');
  });
  document.getElementById('btn-json')!.addEventListener('click', () => {
    downloadBlob(serializeGalaxyState(state), `galaxy-jepa-s${state.params.seed}.json`, 'application/json');
  });

  draw();
}

void boot();
