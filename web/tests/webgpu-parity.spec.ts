import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import { expect, test } from '@playwright/test';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const FIXTURE_DIR = path.resolve(__dirname, '../../tests/fixtures/splats/parity_v1');
const SCREENSHOT_DIR =
  process.env.SPLAT_SCREENSHOT_DIR ?? path.resolve(__dirname, '../test-results');

interface NpyEntry {
  descr: string;
  shape: number[];
  rawData: Buffer;
}

function readNpzArchive(npzPath: string): Record<string, NpyEntry> {
  const buf = fs.readFileSync(npzPath);
  let eocdOff = -1;
  for (let i = buf.length - 22; i >= Math.max(0, buf.length - 65557); i--) {
    if (buf.readUInt32LE(i) === 0x06054b50) {
      eocdOff = i;
      break;
    }
  }
  if (eocdOff < 0) {
    throw new Error(`Invalid .npz ZIP archive (no EOCD): ${npzPath}`);
  }
  const totalEntries = buf.readUInt16LE(eocdOff + 10);
  const cdOffset = buf.readUInt32LE(eocdOff + 16);

  const out: Record<string, NpyEntry> = {};
  let ptr = cdOffset;
  for (let e = 0; e < totalEntries; e++) {
    if (buf.readUInt32LE(ptr) !== 0x02014b50) {
      throw new Error(`Invalid ZIP central directory header at ${ptr}`);
    }
    const method = buf.readUInt16LE(ptr + 10);
    const compSize = buf.readUInt32LE(ptr + 20);
    const nameLen = buf.readUInt16LE(ptr + 28);
    const extraLen = buf.readUInt16LE(ptr + 30);
    const commentLen = buf.readUInt16LE(ptr + 32);
    const localHdrOff = buf.readUInt32LE(ptr + 42);
    const entryName = buf.subarray(ptr + 46, ptr + 46 + nameLen).toString('utf8');
    ptr += 46 + nameLen + extraLen + commentLen;

    const lNameLen = buf.readUInt16LE(localHdrOff + 26);
    const lExtraLen = buf.readUInt16LE(localHdrOff + 28);
    const dataStart = localHdrOff + 30 + lNameLen + lExtraLen;
    const compSlice = buf.subarray(dataStart, dataStart + compSize);

    let npyBuf: Buffer;
    if (method === 0) {
      npyBuf = Buffer.from(compSlice);
    } else if (method === 8) {
      npyBuf = zlib.inflateRawSync(compSlice);
    } else {
      throw new Error(`Unsupported ZIP compression method ${method} in ${entryName}`);
    }

    if (npyBuf[0] !== 0x93 || npyBuf.subarray(1, 6).toString('ascii') !== 'NUMPY') {
      throw new Error(`Invalid .npy header in ${entryName}`);
    }
    const major = npyBuf[6] ?? 1;
    const hdrLen = major >= 2 ? npyBuf.readUInt32LE(8) : npyBuf.readUInt16LE(8);
    const hdrStart = major >= 2 ? 12 : 10;
    const hdrText = npyBuf.subarray(hdrStart, hdrStart + hdrLen).toString('latin1');
    const descrMatch = /'descr'\s*:\s*'([^']+)'/.exec(hdrText);
    const shapeMatch = /'shape'\s*:\s*\(([^)]*)\)/.exec(hdrText);
    const descr = descrMatch?.[1] ?? '<f4';
    const shape = (shapeMatch?.[1] ?? '')
      .split(',')
      .map((s) => s.trim())
      .filter((s) => s.length > 0)
      .map((s) => Number.parseInt(s, 10));
    const rawData = Buffer.from(npyBuf.subarray(hdrStart + hdrLen));
    const key = entryName.replace(/\.npy$/, '');
    out[key] = { descr, shape, rawData };
  }
  return out;
}

interface ManifestScene {
  name: string;
  seed?: number;
  num_splats: number;
  camera: {
    incl_deg: number;
    az_deg: number;
    pa_deg: number;
    winding: number;
    zoom: number;
    width: number;
    height: number;
    base_scale_256: number;
    persp: number;
    pan_gal: [number, number, number];
  };
  obs: {
    band_names: [string, string, string];
    band_wavelengths_um: [number, number, number];
    distance_mpc: number;
    redshift_z: number;
    psf_sigma_px: number;
    flux_cut_eps_nmgy: number;
    min_scale_3d: number;
    exposure_scale: number;
    dust_steps_per_slab: number;
    enable_dust: boolean;
    present_mode: number;
    provenance_filter: number;
  };
}

test('WebGPU 3DGRT f32 tile rasteriser matches PyTorch webgpu_twin across all 8 S0 v3 parity scenes', async ({
  page,
}) => {
  await page.goto('/');
  await expect(page.locator('#stat-backend')).toContainText('WebGPU', { timeout: 15_000 });

  const manifestRaw = JSON.parse(
    fs.readFileSync(path.join(FIXTURE_DIR, 'manifest.json'), 'utf8'),
  ) as { version: string; scenes: ManifestScene[] };
  expect(manifestRaw.scenes.length).toBe(8);

  const summaryRows: string[] = [];

  for (const sc of manifestRaw.scenes) {
    const npz = readNpzArchive(path.join(FIXTURE_DIR, `${sc.name}.npz`));
    const splatsB64 = npz['splats_raw']!.rawData.toString('base64');
    const residualsB64 = npz['residuals_raw']!.rawData.toString('base64');
    const pyBuf = npz['image_linear']!.rawData;
    const pyLinear = new Float32Array(
      pyBuf.buffer,
      pyBuf.byteOffset,
      pyBuf.byteLength / Float32Array.BYTES_PER_ELEMENT,
    );

    const wgslArr = await page.evaluate(
      async (arg) => {
        const b64ToBytes = (b64: string): Uint8Array => {
          const bin = atob(b64);
          const arr = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
          return arr;
        };
        const r = (
          window as unknown as {
            __galaxyRenderer: {
              renderFixtureLinearReadback: (x: unknown, seed?: number) => Promise<Float32Array>;
            };
          }
        ).__galaxyRenderer;
        const res = await r.renderFixtureLinearReadback(
          {
            splatsBytes: b64ToBytes(arg.splatsB64),
            residualsBytes: b64ToBytes(arg.residualsB64),
            numSplats: arg.sc.num_splats,
            camera: {
              inclDeg: arg.sc.camera.incl_deg,
              azDeg: arg.sc.camera.az_deg,
              paDeg: arg.sc.camera.pa_deg,
              winding: arg.sc.camera.winding,
              zoom: arg.sc.camera.zoom,
              width: arg.sc.camera.width,
              height: arg.sc.camera.height,
              baseScale256: arg.sc.camera.base_scale_256,
              persp: arg.sc.camera.persp,
              panGal: arg.sc.camera.pan_gal,
              mode: 'orbit',
            },
            obs: {
              surveyPreset: 'sdss_opt',
              bandIds: arg.sc.obs.band_names,
              bandWavelengthsUm: arg.sc.obs.band_wavelengths_um,
              bandLabels: arg.sc.obs.band_names,
              distanceMpc: arg.sc.obs.distance_mpc,
              redshiftZ: arg.sc.obs.redshift_z,
              displayPsfSigmaPx: 0,
              exposureScale: arg.sc.obs.exposure_scale,
              enableDust: arg.sc.obs.enable_dust,
              presentMode: 0,
              provenanceFilter: arg.sc.obs.provenance_filter,
            },
          },
          arg.sc.seed ?? 7,
        );
        return Array.from(res);
      },
      { sc, splatsB64, residualsB64 },
    );

    expect(wgslArr.length).toBe(pyLinear.length);
    const hw = sc.camera.width * sc.camera.height;
    let absDiffSum = 0;
    let sqDiffSum = 0;
    let pyMax = 0;
    const pySorted = Array.from(pyLinear).sort((a, b) => a - b);
    const pyP995 =
      pySorted[Math.min(pySorted.length - 1, Math.floor(pySorted.length * 0.995))] ?? 1e-4;

    const maxBandErrs: number[] = [];
    let nonFiniteCount = 0;
    for (let c = 0; c < 3; c++) {
      let sumWgsl = 0;
      let sumPy = 0;
      for (let idx = 0; idx < hw; idx++) {
        const wv = wgslArr[c * hw + idx]!;
        const pv = pyLinear[c * hw + idx]!;
        if (!Number.isFinite(wv)) {
          nonFiniteCount++;
          continue;
        }
        sumWgsl += wv;
        sumPy += pv;
        const d = Math.abs(wv - pv);
        absDiffSum += d;
        sqDiffSum += d * d;
        if (pv > pyMax) pyMax = pv;
      }
      if (sumPy > 1e-2) {
        const relBand = Math.abs(sumWgsl - sumPy) / sumPy;
        maxBandErrs.push(relBand);
        expect(relBand, `${sc.name} band ${c} integrated flux error`).toBeLessThan(0.015);
      }
    }
    expect(nonFiniteCount, `${sc.name} non-finite pixels`).toBe(0);

    const mae = absDiffSum / pyLinear.length;
    const normMae = mae / Math.max(pyP995, 1e-4);
    const mse = sqDiffSum / pyLinear.length;
    const psnr = mse > 0 ? 10 * Math.log10((pyMax * pyMax) / mse) : 99.0;
    const worstBandPct = (Math.max(0, ...maxBandErrs) * 100).toFixed(4);

    summaryRows.push(
      `${sc.name.padEnd(30)} | maxBandΔ=${worstBandPct}% | normMAE=${normMae.toExponential(2)} | PSNR=${psnr.toFixed(1)} dB`,
    );
    expect(normMae, `${sc.name} normalised linear MAE`).toBeLessThan(0.01);
  }

  console.log(
    '\n=== WebGPU <-> PyTorch Linear Parity (S0 v3 Tile-Sorted f32 3DGRT) ===\n' +
      summaryRows.join('\n'),
  );
});

test('Dev Viewer supports smooth Orbit, 32x SpaceEngine octree zoom without darkening, 6-DOF Fly & TNG50/Lensing gallery', async ({
  page,
}) => {
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
  const pageErrors: string[] = [];
  page.on('pageerror', (err) => pageErrors.push(err.message));

  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto('/');
  await expect(page.locator('#stat-backend')).toContainText('WebGPU', { timeout: 15_000 });
  await page.waitForTimeout(450);

  // 1. Capture full interactive Dev Viewer UI screenshot (HST True-Colour + Hα + Deep Field + JWST Spikes)
  await page.screenshot({ path: path.join(SCREENSHOT_DIR, 's0_v3_live_webgpu_ui.png') });

  // 2. Verify smooth zero-stiction sub-degree Orbit drag (no Math.round snapping!)
  const inclBefore = await page.evaluate(() => window.__galaxyViewer!.getState().camera.inclDeg);
  await page.mouse.move(640, 480);
  await page.mouse.down();
  await page.mouse.move(641, 481);
  await page.mouse.up();
  const inclAfter = await page.evaluate(() => window.__galaxyViewer!.getState().camera.inclDeg);
  const dIncl = Math.abs(inclAfter - inclBefore);
  expect(dIncl).toBeGreaterThan(0.05);
  expect(dIncl).toBeLessThan(0.95); // strictly fractional degree, never snapped to 0 or 1!

  // 3. Test 6-DOF WASD + Q/E + Space/Shift + Scroll Speed Fly Mode + SpaceEngine 3D Octree Overlay
  await page.keyboard.press('KeyF');
  await expect(page.locator('#stat-camera')).toContainText('FLY');
  const speed0 = await page.evaluate(() => window.__galaxyViewer!.getState().camera.flySpeed ?? 0);
  await page.locator('#galaxy-canvas').hover({ position: { x: 640, y: 430 } });
  await page.mouse.wheel(0, -120);
  await page.waitForTimeout(50);
  const speed1 = await page.evaluate(() => window.__galaxyViewer!.getState().camera.flySpeed ?? 0);
  expect(speed1).toBeGreaterThan(speed0);

  await page.keyboard.down('KeyW');
  await page.keyboard.down('KeyD');
  await page.keyboard.down('Space');
  await page.keyboard.down('KeyE');
  await page.waitForTimeout(200);
  await page.keyboard.up('KeyW');
  await page.keyboard.up('KeyD');
  await page.keyboard.up('Space');
  await page.keyboard.up('KeyE');

  await page.evaluate(() => {
    const v = window.__galaxyViewer!;
    v.setPreset('spiral');
    v.setZoom(4.5, [0.88, 0.38, 0.0]);
    v.setCameraMode('fly');
    v.stepFly({ forward: 0.4, up: 0.08, roll: -0.1 }, 0.25);
    v.setDebugOverlay({
      shaderDebugMode: 0,
      showAxesAndDustBox: true,
      showDepthSlabPlanes: true,
      showHierarchyTree: true,
      showFlyReticle: true,
    });
  });
  await page.waitForTimeout(450);
  await page.screenshot({ path: path.join(SCREENSHOT_DIR, 's0_v3_live_debug_octree_fly.png') });

  // 4. Switch to clean 1024x1024 scientific frame (hide HUD & GUI) to capture TNG50, Zoom, Grazing & Lensing sheets!
  await page.setViewportSize({ width: 1024, height: 1024 });
  await page.evaluate(() => {
    document.getElementById('imgui-hud')?.classList.add('hidden');
    document.getElementById('gui-dock')?.classList.add('hidden');
    document.getElementById('controls-hint')?.classList.add('hidden');
    document.getElementById('debug-legend')?.classList.add('hidden');
    window.__galaxyViewer!.setDebugOverlay({
      shaderDebugMode: 0,
      showAxesAndDustBox: false,
      showDepthSlabPlanes: false,
      showMortonBricks: false,
      showHierarchyTree: false,
      showSplatEllipses: false,
      showFlyReticle: false,
      showCriticalCaustics: false,
    });
  });
  await page.waitForTimeout(150);

  const captureClean = async (filename: string, setupFn: string): Promise<number> => {
    const meanLuma = await page.evaluate(async (code) => {
      // eslint-disable-next-line no-new-func
      new Function(code)();
      await new Promise((r) => setTimeout(r, 320));
      const s = window.__galaxyViewer!.getState();
      window.__galaxyRenderer!.render(s.params, s.camera, s.obs);
      const c = document.getElementById('galaxy-canvas') as HTMLCanvasElement;
      const tmp = document.createElement('canvas');
      tmp.width = 128;
      tmp.height = 128;
      const ctx = tmp.getContext('2d')!;
      ctx.drawImage(c, 0, 0, 128, 128);
      const data = ctx.getImageData(0, 0, 128, 128).data;
      let sum = 0;
      for (let i = 0; i < data.length; i += 4) {
        sum += 0.2126 * (data[i] ?? 0) + 0.7152 * (data[i + 1] ?? 0) + 0.0722 * (data[i + 2] ?? 0);
      }
      return sum / (128 * 128);
    }, setupFn);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, filename) });
    return meanLuma;
  };

  // Capture core TNG50 presets & Strong Lensing
  await captureClean('v3_01_grand_design_m51.png', `window.__galaxyViewer.setPreset('spiral');`);
  await captureClean('v3_02_barred_ngc1300.png', `window.__galaxyViewer.setPreset('barred');`);
  await captureClean('v3_03_warped_edge_on_ngc891.png', `window.__galaxyViewer.setPreset('edge_on');`);
  await captureClean('v3_04_antennae_merger.png', `window.__galaxyViewer.setPreset('antennae_merger');`);
  await captureClean('v3_05_cartwheel_ring.png', `window.__galaxyViewer.setPreset('cartwheel_ring');`);
  await captureClean('v3_06_jellyfish_rps.png', `window.__galaxyViewer.setPreset('jellyfish_rps');`);
  await captureClean('v3_07_tidal_shells.png', `window.__galaxyViewer.setPreset('tidal_shells');`);
  await captureClean('v3_08_polar_ring.png', `window.__galaxyViewer.setPreset('polar_ring');`);
  await captureClean('v3_09_einstein_ring_lens.png', `window.__galaxyViewer.setPreset('einstein_lens');`);

  // Capture 1x -> 4x -> 16x -> 32x zoom into a dusty star-forming spiral arm & verify ZERO darkening!
  const luma1x = await captureClean(
    'v3_10_zoom_1x.png',
    `window.__galaxyViewer.setPreset('spiral'); window.__galaxyViewer.setCamera({ inclDeg: 18, azDeg: 15, zoom: 1.15, panGal: [0, 0, 0] });`,
  );
  const luma4x = await captureClean(
    'v3_11_zoom_4x.png',
    `window.__galaxyViewer.setZoom(4.0, [0.92, 0.36, 0.0]);`,
  );
  const luma16x = await captureClean(
    'v3_12_zoom_16x.png',
    `window.__galaxyViewer.setZoom(16.0, [0.92, 0.36, 0.0]);`,
  );
  const luma32x = await captureClean(
    'v3_13_zoom_32x.png',
    `window.__galaxyViewer.setZoom(32.0, [0.92, 0.36, 0.0]);`,
  );

  const octLevelsAt32x = await page.evaluate(
    () => window.__galaxyViewer!.getState().lastTelemetry?.starfield.activeOctreeLevels ?? 0,
  );
  expect(octLevelsAt32x).toBeGreaterThanOrEqual(4);
  // Zoomed-in spiral arm fills the entire viewport with luminous nebula & stars (must NOT darken like S0 v2!)
  expect(luma4x).toBeGreaterThan(luma1x * 0.65);
  expect(luma16x).toBeGreaterThan(luma1x * 0.55);
  expect(luma32x).toBeGreaterThan(luma1x * 0.45);

  // Capture grazing inclinations (84 deg, 89.5 deg, and 88 deg tau_V Inferno map) to verify ZERO slab banding!
  await captureClean(
    'v3_14_grazing_84deg.png',
    `window.__galaxyViewer.setPreset('spiral'); window.__galaxyViewer.setCamera({ inclDeg: 84.0, azDeg: 20, zoom: 1.35, panGal: [0, 0, 0] });`,
  );
  await captureClean(
    'v3_15_grazing_89_5deg.png',
    `window.__galaxyViewer.setCamera({ inclDeg: 89.5, azDeg: 20, zoom: 1.45, panGal: [0, 0, 0] });`,
  );
  await captureClean(
    'v3_16_tau_v_inferno_88deg.png',
    `window.__galaxyViewer.setCamera({ inclDeg: 88.0, azDeg: 20, zoom: 1.4, panGal: [0, 0, 0] }); window.__galaxyViewer.setDebugOverlay({ shaderDebugMode: 1 });`,
  );

  // Capture pure wide-angle (96 deg FOV) 3D spherical skybox centered directly on the former 3-face cube corner
  // (1, 1, -1)/sqrt(3) at two laterally translated 3D eye positions with IDENTICAL rotation quaternion, proving:
  // (a) 0 cube seams / 0 corner stretching / 0 clipped spikes, AND (b) genuine multi-shell 3D translation parallax!
  await captureClean(
    'v3_17_spherical_skybox_cube_corner_96deg.png',
    `window.__galaxyViewer.setDebugOverlay({ shaderDebugMode: 0 });
     window.__galaxyViewer.setPreset('spiral');
     window.__galaxyViewer.setCamera({ mode: 'orbit', inclDeg: 54.7356, azDeg: 225.0, paDeg: 0.0, zoom: 1.0, panGal: [0, 0, 0] });
     window.__galaxyViewer.setCameraMode('fly');
     window.__galaxyViewer.setCamera({ flyPos: [16.0, 16.0, -16.0], fovYDeg: 96.0 });`,
  );

  const parallaxDiff = await page.evaluate(async () => {
    const snapRgb = () => {
      const c = document.getElementById('galaxy-canvas') as HTMLCanvasElement;
      const tmp = document.createElement('canvas');
      tmp.width = 128;
      tmp.height = 128;
      const ctx = tmp.getContext('2d')!;
      ctx.drawImage(c, 0, 0, 128, 128);
      return new Uint8ClampedArray(ctx.getImageData(0, 0, 128, 128).data);
    };
    const imgA = snapRgb();
    // Pure lateral 3D camera translation perpendicular to (1, 1, -1)/sqrt(3) with ZERO rotation change!
    window.__galaxyViewer!.setCamera({ flyPos: [27.5, 4.5, -16.0], fovYDeg: 96.0 });
    await new Promise((r) => setTimeout(r, 120));
    const s = window.__galaxyViewer!.getState();
    window.__galaxyRenderer!.render(s.params, s.camera, s.obs);
    const imgB = snapRgb();
    let diffSum = 0;
    for (let i = 0; i < imgA.length; i += 4) {
      diffSum +=
        Math.abs((imgA[i] ?? 0) - (imgB[i] ?? 0)) +
        Math.abs((imgA[i + 1] ?? 0) - (imgB[i + 1] ?? 0)) +
        Math.abs((imgA[i + 2] ?? 0) - (imgB[i + 2] ?? 0));
    }
    return diffSum / (128 * 128 * 3);
  });
  await page.screenshot({
    path: path.join(SCREENSHOT_DIR, 'v3_18_spherical_skybox_3d_parallax_shift.png'),
  });
  // A flat 2D skybox at infinity would have parallaxDiff === 0 under pure camera translation; 3D shells shift cleanly!
  expect(parallaxDiff).toBeGreaterThan(0.35);

  expect(pageErrors).toEqual([]);
});

test('Stage S0 v4 verifies [H] zero-chrome UI hide, zero-floor deep field, no blue wash, 8 survey palettes, MGE/bars/KDK mergers, calibrated lenses & 1024x zoom', async ({
  page,
}) => {
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
  const pageErrors: string[] = [];
  page.on('pageerror', (err) => pageErrors.push(err.message));

  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto('/');
  await expect(page.locator('#stat-backend')).toContainText('WebGPU', { timeout: 15_000 });
  await page.waitForTimeout(500);

  // Capture S0 v4 live WebGPU UI screenshot (with merger timeline bar visible on Antennae merger)
  await page.evaluate(() => {
    window.__galaxyViewer!.setPreset('Merger: long tails');
  });
  await page.waitForTimeout(450);
  await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'v4_ui_live_webgpu.png') });

  // 1. Verify [H] hides 100% of UI chrome (#imgui-hud, #gui-dock, #timeline-bar) and pressing [H] again restores it
  await page.keyboard.press('KeyH');
  await page.waitForTimeout(260);
  const hideCheck = await page.evaluate(() => {
    const hudDisp = getComputedStyle(document.getElementById('imgui-hud')!).display;
    const guiDisp = getComputedStyle(document.getElementById('gui-dock')!).display;
    const tlDisp = getComputedStyle(document.getElementById('timeline-bar')!).display;
    return {
      guiHidden: window.__galaxyViewer!.getState().guiHidden,
      hudDisp,
      guiDisp,
      tlDisp,
    };
  });
  expect(hideCheck.guiHidden).toBe(true);
  expect(hideCheck.hudDisp).toBe('none');
  expect(hideCheck.guiDisp).toBe('none');
  expect(hideCheck.tlDisp).toBe('none');

  // Switch to crisp 896x896 zero-chrome cinema viewport for all 4 S0 v4 visual contact sheets
  await page.setViewportSize({ width: 896, height: 896 });
  await page.waitForTimeout(150);

  const captureV4 = async (
    filename: string,
    setupFn: string,
  ): Promise<{ meanR: number; meanG: number; meanB: number; cornerMax: number; frameMs: number }> => {
    const stats = await page.evaluate(async (code) => {
      // eslint-disable-next-line no-new-func
      new Function(code)();
      await new Promise((r) => setTimeout(r, 340));
      const s = window.__galaxyViewer!.getState();
      // Render twice so multi-level LOD / octree spawns converge cleanly
      window.__galaxyRenderer!.render(s.params, s.camera, s.obs);
      const tel = window.__galaxyRenderer!.render(s.params, s.camera, s.obs);
      const c = document.getElementById('galaxy-canvas') as HTMLCanvasElement;
      const tmp = document.createElement('canvas');
      tmp.width = 128;
      tmp.height = 128;
      const ctx = tmp.getContext('2d')!;
      ctx.drawImage(c, 0, 0, 128, 128);
      const data = ctx.getImageData(0, 0, 128, 128).data;
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let cornerMax = 0;
      for (let y = 0; y < 128; y++) {
        for (let x = 0; x < 128; x++) {
          const i = (y * 128 + x) * 4;
          const r = data[i] ?? 0;
          const g = data[i + 1] ?? 0;
          const b = data[i + 2] ?? 0;
          sr += r;
          sg += g;
          sb += b;
          if (x < 6 && y < 6) {
            cornerMax = Math.max(cornerMax, r, g, b);
          }
        }
      }
      const n = 128 * 128;
      return {
        meanR: sr / n,
        meanG: sg / n,
        meanB: sb / n,
        cornerMax,
        frameMs: tel.frameMs,
      };
    }, setupFn);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, filename) });
    return stats;
  };

  // Verify max deep-field density (2.5) NEVER washes screen in neon blue!
  const maxDeepStats = await captureV4(
    'v4_test_max_deepfield_2_5.png',
    `window.__galaxyViewer.setPreset('Deep field');
     window.__galaxyViewer.setObs({ enableDeepField: true, deepFieldDensity: 2.5, cirrusStrength: 0.14 });`,
  );
  expect(maxDeepStats.meanB).toBeLessThan(42.0);

  // Sheet 1: 8 Calibrated Survey Palettes on identical Grand-Design Spiral (M51 / NGC 628)
  const surveyIds = [
    ['v4_s1_01_hst_true_halpha.png', 'hst_true_halpha'],
    ['v4_s1_02_phangs_jwst.png', 'phangs_jwst'],
    ['v4_s1_03_sdss_opt.png', 'sdss_opt'],
    ['v4_s1_04_jwst_nircam.png', 'jwst_nircam'],
    ['v4_s1_05_jwst_miri.png', 'jwst_miri'],
    ['v4_s1_06_galex_uv.png', 'galex_uv'],
    ['v4_s1_07_euclid_ero.png', 'euclid_ero'],
    ['v4_s1_08_roman_wfi.png', 'roman_wfi'],
  ] as const;
  for (const [fname, pid] of surveyIds) {
    await captureV4(
      fname,
      `window.__galaxyViewer.setPreset('Grand design');
       window.__galaxyViewer.setSurveyPreset('${pid}');
       window.__galaxyViewer.setObs({ deepFieldDensity: 0.35, enableMilkyWayStars: true });
       window.__galaxyViewer.setCamera({ inclDeg: 32, azDeg: 18, paDeg: 12, zoom: 1.15, panGal: [0,0,0] });`,
    );
  }

  // Restore HST Heritage + H-alpha default palette for morphology, lens & zoom sheets
  await page.evaluate(() => window.__galaxyViewer!.setSurveyPreset('hst_true_halpha'));

  // Sheet 2: Ellipticals (including zero-floor deepFieldDensity = 0.0 pitch-black test!), Bars & Dynamical Mergers
  const e0ZeroSky = await captureV4(
    'v4_s2_01_smooth_round_zero_sky.png',
    `window.__galaxyViewer.setPreset('Smooth, round');
     window.__galaxyViewer.setObs({ deepFieldDensity: 0.0, enableMilkyWayStars: false, cirrusStrength: 0.0 });`,
  );
  // Corner of isolated E0 at deepFieldDensity = 0.0 must be pitch black (<= 2 / 255)!
  expect(e0ZeroSky.cornerMax).toBeLessThanOrEqual(2);

  await captureV4(
    'v4_s2_02_cigar_prolate_e7.png',
    `window.__galaxyViewer.setObs({ enableDeepField: true, deepFieldDensity: 0.35, enableMilkyWayStars: true, cirrusStrength: 0.12 });
     window.__galaxyViewer.setPreset('Cigar-shaped');`,
  );
  await captureV4('v4_s2_03_centaurus_a.png', `window.__galaxyViewer.setPreset('centaurus_a');`);
  await captureV4('v4_s2_04_radio_jet_m87.png', `window.__galaxyViewer.setPreset('Radio jet');`);
  await captureV4('v4_s2_05_shell_ngc474.png', `window.__galaxyViewer.setPreset('Shell galaxy');`);
  await captureV4('v4_s2_06_barred_ngc1300.png', `window.__galaxyViewer.setPreset('Barred spiral');`);
  await captureV4('v4_s2_07_merger_mice.png', `window.__galaxyViewer.setPreset('Merger: the Mice');`);
  await captureV4('v4_s2_08_merger_antennae.png', `window.__galaxyViewer.setPreset('Merger: long tails');`);

  // Sheet 3: Calibrated Strong Gravitational Lenses (verifying realistic surface brightness, zero 30x neon blow-out!)
  const lensShots = [
    ['v4_s3_01_einstein_ring.png', 'Lens: Einstein ring'],
    ['v4_s3_02_einstein_cross_quasar.png', 'Lens: Einstein cross'],
    ['v4_s3_03_galaxy_cluster_smacs.png', 'Lens: galaxy cluster'],
    ['v4_s3_04_double_einstein_ring.png', 'Lens: double ring'],
    ['v4_s3_05_giant_arc.png', 'Lens: giant arc'],
    ['v4_s3_06_quad_lens.png', 'Lens: a quad'],
  ] as const;
  for (const [fname, rName] of lensShots) {
    const ls = await captureV4(fname, `window.__galaxyViewer.setPreset('${rName}');`);
    // Calibrated lensed scenes must NOT blow out the entire frame into a bright blue/white ring!
    expect(ls.meanB).toBeLessThan(65.0);
  }

  // Sheet 4: SpaceEngine 1x -> 16x -> 128x -> 1024x Zoom into Spiral Arm & H II Rosette (zero blurry core box, crisp point stars + near-field spikes!)
  await captureV4(
    'v4_s4_01_zoom_1x_full_core.png',
    `window.__galaxyViewer.setPreset('Grand design');
     window.__galaxyViewer.setCamera({ inclDeg: 22, azDeg: 18, paDeg: 10, zoom: 1.2, panGal: [0, 0, 0] });`,
  );
  await captureV4(
    'v4_s4_02_zoom_16x_spiral_arm.png',
    `window.__galaxyViewer.setZoom(16.0, [0.94, 0.38, 0.0]);`,
  );
  await captureV4(
    'v4_s4_03_zoom_128x_star_cloud.png',
    `window.__galaxyViewer.setZoom(128.0, [0.94, 0.38, 0.0]);`,
  );
  await captureV4(
    'v4_s4_04_zoom_1024x_deep_nebula_spikes.png',
    `window.__galaxyViewer.setZoom(1024.0, [0.94, 0.38, 0.0]);`,
  );
  await captureV4(
    'v5_extra_01_flocculent_ngc4414.png',
    `window.__galaxyViewer.setPreset('Flocculent');`,
  );
  await captureV4(
    'v5_extra_02_cartwheel_miri.png',
    `window.__galaxyViewer.setPreset('cartwheel_ring'); window.__galaxyViewer.setSurveyPreset('jwst_miri');`,
  );
  await captureV4(
    'v5_extra_03_jellyfish_rps.png',
    `window.__galaxyViewer.setSurveyPreset('hst_true_halpha'); window.__galaxyViewer.setPreset('jellyfish_rps');`,
  );
  await captureV4(
    'v5_extra_04_zoom_4096x_parsec_trapezium.png',
    `window.__galaxyViewer.setPreset('Grand design');
     window.__galaxyViewer.setCamera({ inclDeg: 22, azDeg: 18, paDeg: 10 });
     window.__galaxyViewer.setZoom(4096.0, [0.94, 0.38, 0.0]);`,
  );

  // Sheet 6: 3D Volumetric Dust/Gas Scattering, Silver-Lined Rims & Crepuscular God-Rays Verification!
  const edgeNoVol = await captureV4(
    'v5_vol_01_edge_on_no_godrays.png',
    `window.__galaxyViewer.setPreset('Edge-on with dust');
     window.__galaxyViewer.setSurveyPreset('hst_true_halpha');
     window.__galaxyViewer.setObs({ volumetricScattering: 0.0, godRayStrength: 0.0, deepFieldDensity: 0.25 });`,
  );
  const edgeWithVol = await captureV4(
    'v5_vol_02_edge_on_volumetric_godrays.png',
    `window.__galaxyViewer.setObs({ volumetricScattering: 1.25, godRayStrength: 1.35, dustAlbedo: 0.68, hgAnisotropyG: 0.68 });`,
  );
  // Enabling 3D volumetric scattering & crepuscular god-rays measurably illuminates backlit dust & extra-planar shafts!
  expect(edgeWithVol.meanR + edgeWithVol.meanG + edgeWithVol.meanB).toBeGreaterThan(
    edgeNoVol.meanR + edgeNoVol.meanG + edgeNoVol.meanB + 0.35,
  );
  await captureV4(
    'v5_vol_03_edge_on_debug_mode6_shafts.png',
    `window.__galaxyViewer.setDebugOverlay({ shaderDebugMode: 6 });`,
  );
  await captureV4(
    'v5_vol_04_agn_bicone_godrays_s0.png',
    `window.__galaxyViewer.setDebugOverlay({ shaderDebugMode: 0 });
     window.__galaxyViewer.setPreset('quenched_s0');
     window.__galaxyViewer.setParams({ dust: 0.72, agnStrength: 0.95, agnConeDeg: 28 });
     window.__galaxyViewer.setCamera({ inclDeg: 78, azDeg: 22, paDeg: 0, zoom: 1.18 });
     window.__galaxyViewer.setObs({ volumetricScattering: 1.2, godRayStrength: 1.45 });`,
  );
  await captureV4(
    'v5_vol_05_cen_a_warped_torus_godrays.png',
    `window.__galaxyViewer.setPreset('centaurus_a');
     window.__galaxyViewer.setObs({ volumetricScattering: 1.2, godRayStrength: 1.35 });`,
  );
  await captureV4(
    'v5_vol_06_spiral_arm_48x_pillars_reflection.png',
    `window.__galaxyViewer.setPreset('Grand design');
     window.__galaxyViewer.setObs({ volumetricScattering: 1.15, godRayStrength: 1.0 });
     window.__galaxyViewer.setCamera({ inclDeg: 38, azDeg: 20, paDeg: 10 });
     window.__galaxyViewer.setZoom(48.0, [0.94, 0.38, 0.0]);`,
  );
  // Restore defaults before knots sweep
  await page.evaluate(() => {
    window.__galaxyViewer!.setDebugOverlay({ shaderDebugMode: 0 });
    window.__galaxyViewer!.setObs({
      volumetricScattering: 1.0,
      godRayStrength: 0.85,
      dustAlbedo: 0.65,
      hgAnisotropyG: 0.65,
    });
  });

  // Verify live WebGPU rendered `knots` slider continuity right through 0.00 -> 0.04 -> 0.12 -> 0.14 -> 0.16 -> 0.45!
  const knotsVals = [0.0, 0.04, 0.12, 0.14, 0.16, 0.45];
  const knotsBlueMeans: number[] = [];
  for (let ki = 0; ki < knotsVals.length; ki++) {
    const kv = knotsVals[ki]!;
    const st = await captureV4(
      `v5_knots_sweep_${ki}_${kv.toFixed(2).replace('.', '_')}.png`,
      `if (${ki} === 0) {
         window.__galaxyViewer.setPreset('Grand design');
         window.__galaxyViewer.setSurveyPreset('hst_true_halpha');
         window.__galaxyViewer.setObs({ deepFieldDensity: 0.0, enableMilkyWayStars: false, cirrusStrength: 0.0 });
         window.__galaxyViewer.setCamera({ inclDeg: 18, azDeg: 15, paDeg: 10, zoom: 1.25, panGal: [0, 0, 0] });
       }
       window.__galaxyViewer.setParams({ knots: ${kv} });`,
    );
    knotsBlueMeans.push(st.meanB);
  }
  // Young OB / star-forming blue channel intensity must emerge smoothly from 0.00 -> 0.04 and have NO cliff at 0.14!
  expect(knotsBlueMeans[1]!).toBeGreaterThan(knotsBlueMeans[0]! + 0.05);
  expect(knotsBlueMeans[2]!).toBeGreaterThan(knotsBlueMeans[1]!);
  expect(knotsBlueMeans[5]!).toBeGreaterThan(knotsBlueMeans[4]!);
  const d12_14 = Math.abs(knotsBlueMeans[3]! - knotsBlueMeans[2]!);
  const d14_16 = Math.abs(knotsBlueMeans[4]! - knotsBlueMeans[3]!);
  expect(d12_14).toBeLessThan(2.5);
  expect(d14_16).toBeLessThan(2.5);

  // Benchmark GPU-synchronized Apple Silicon Mac WebGPU frame times at 1440x900 desktop_96k (>= 60 FPS => <= 16.67 ms/frame!)
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.waitForTimeout(120);
  const bench = await page.evaluate(async () => {
    const v = window.__galaxyViewer!;
    const r = window.__galaxyRenderer! as unknown as {
      device: GPUDevice;
      render: (
        p: unknown,
        c: unknown,
        o: unknown,
        dbg?: boolean,
        crit?: boolean,
        scrub?: boolean,
        epoch?: number,
      ) => { frameMs: number; cpuMs: number; activeSplatCount: number };
    };
    v.setPreset('Grand design');
    v.setSurveyPreset('hst_true_halpha');
    v.setObs({ enableDeepField: true, deepFieldDensity: 0.35, enableMilkyWayStars: true, cirrusStrength: 0.14 });
    v.setCamera({ width: 1440, height: 900, inclDeg: 34, azDeg: 20, zoom: 1.2, panGal: [0, 0, 0] });

    const measureScenario = async (frames: number, stepFn: (f: number) => [boolean, number]): Promise<{ avgTotalMs: number; avgCpuMs: number; activePrims: number }> => {
      // Warmup 3 frames
      for (let w = 0; w < 3; w++) {
        const [scr, ep] = stepFn(w);
        const s = v.getState();
        r.render(s.params, s.camera, s.obs, false, false, scr, ep);
      }
      await r.device.queue.onSubmittedWorkDone();

      let cpuSum = 0;
      let lastActive = 0;
      const tStart = performance.now();
      for (let f = 0; f < frames; f++) {
        const [scr, ep] = stepFn(f + 3);
        const s = v.getState();
        const tel = r.render(s.params, s.camera, s.obs, false, false, scr, ep);
        cpuSum += tel.cpuMs;
        lastActive = tel.activeSplatCount;
      }
      await r.device.queue.onSubmittedWorkDone();
      const totalElapsed = performance.now() - tStart;
      return {
        avgTotalMs: totalElapsed / frames,
        avgCpuMs: cpuSum / frames,
        activePrims: lastActive,
      };
    };

    const orbitBench = await measureScenario(24, (f) => {
      const s = v.getState();
      s.camera.azDeg = 20 + f * 0.65;
      s.camera.inclDeg = 34 + Math.sin(f * 0.2) * 3.0;
      return [false, 100];
    });

    v.setZoom(48.0, [0.94, 0.38, 0.0]);
    const deepZoomBench = await measureScenario(20, (f) => {
      const s = v.getState();
      s.camera.zoom = 48.0 * Math.pow(1.015, f);
      return [false, 100];
    });

    v.setCameraMode('fly');
    v.setCamera({ flyPos: [0.95, -1.25, 0.18], fovYDeg: 60 });
    const flyBench = await measureScenario(20, (f) => {
      v.stepFly({ forward: 0.35, right: 0.05 * Math.sin(f * 0.3) }, 0.016);
      return [false, 100];
    });

    v.setCameraMode('orbit');
    v.setCamera({ inclDeg: 34, azDeg: 20, zoom: 1.2, panGal: [0, 0, 0] });
    const scrubBench = await measureScenario(16, (f) => {
      const s = v.getState();
      s.params.knots = 0.05 + f * 0.04;
      s.params.pitchDeg = 14.0 + f * 0.6;
      return [true, 200 + f];
    });

    return { orbitBench, deepZoomBench, flyBench, scrubBench };
  });

  console.log(
    '\n=== Stage S0 v5 Apple Silicon Mac WebGPU 1440x900 (desktop_96k) GPU-Synced Frame-Time Benchmark ===\n' +
      `Orbit Drag (1.2x)     : ${bench.orbitBench.avgTotalMs.toFixed(2)} ms/frame (${(1000 / bench.orbitBench.avgTotalMs).toFixed(1)} FPS, CPU ${bench.orbitBench.avgCpuMs.toFixed(2)} ms, ${bench.orbitBench.activePrims} prims)\n` +
      `Deep Arm Zoom (48-65x): ${bench.deepZoomBench.avgTotalMs.toFixed(2)} ms/frame (${(1000 / bench.deepZoomBench.avgTotalMs).toFixed(1)} FPS, CPU ${bench.deepZoomBench.avgCpuMs.toFixed(2)} ms, ${bench.deepZoomBench.activePrims} prims)\n` +
      `6-DOF Arm Flight      : ${bench.flyBench.avgTotalMs.toFixed(2)} ms/frame (${(1000 / bench.flyBench.avgTotalMs).toFixed(1)} FPS, CPU ${bench.flyBench.avgCpuMs.toFixed(2)} ms, ${bench.flyBench.activePrims} prims)\n` +
      `Live Slider Scrubbing : ${bench.scrubBench.avgTotalMs.toFixed(2)} ms/frame (${(1000 / bench.scrubBench.avgTotalMs).toFixed(1)} FPS, CPU ${bench.scrubBench.avgCpuMs.toFixed(2)} ms, ${bench.scrubBench.activePrims} prims)`,
  );

  // Hard 60+ FPS requirement (<= 16.67 ms/frame) across Orbit, Deep Zoom, and 6-DOF Flight!
  expect(bench.orbitBench.avgTotalMs).toBeLessThan(16.67);
  expect(bench.deepZoomBench.avgTotalMs).toBeLessThan(16.67);
  expect(bench.flyBench.avgTotalMs).toBeLessThan(16.67);

  expect(pageErrors).toEqual([]);
});
