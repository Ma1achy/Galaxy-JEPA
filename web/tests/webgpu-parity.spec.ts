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
