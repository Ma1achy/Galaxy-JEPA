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
const LIVE_UI_SCREENSHOT = path.join(SCREENSHOT_DIR, 's0_v2_live_webgpu_ui.png');
const LIVE_DEBUG_FLY_SCREENSHOT = path.join(SCREENSHOT_DIR, 's0_v2_live_debug_fly_viewer.png');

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
  dust_cfg: {
    nx: number;
    ny: number;
    nz: number;
    bounds_xy: number;
    bounds_z: number;
  };
}

test('WebGPU linear readback matches PyTorch webgpu_twin across all 8 S0 v2 parity scenes', async ({
  page,
}) => {
  await page.goto('/');
  await expect(page.locator('#stat-backend')).toHaveText('WebGPU', { timeout: 15_000 });

  const manifestRaw = JSON.parse(
    fs.readFileSync(path.join(FIXTURE_DIR, 'manifest.json'), 'utf8'),
  ) as { version: string; scenes: ManifestScene[] };
  expect(manifestRaw.scenes.length).toBe(8);

  const summaryRows: string[] = [];

  for (const sc of manifestRaw.scenes) {
    const npz = readNpzArchive(path.join(FIXTURE_DIR, `${sc.name}.npz`));
    const splatsB64 = npz['splats_raw']!.rawData.toString('base64');
    const residualsB64 = npz['residuals_raw']!.rawData.toString('base64');
    const dustB64 = npz['dust_packed_f16']!.rawData.toString('base64');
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
              renderFixtureLinearReadback: (x: unknown) => Promise<Float32Array>;
            };
          }
        ).__galaxyRenderer;
        const res = await r.renderFixtureLinearReadback({
          splatsBytes: b64ToBytes(arg.splatsB64),
          residualsBytes: b64ToBytes(arg.residualsB64),
          dustPackedF16Bytes: b64ToBytes(arg.dustB64),
          dustNx: arg.sc.dust_cfg.nx,
          dustNy: arg.sc.dust_cfg.ny,
          dustNz: arg.sc.dust_cfg.nz,
          dustBoundsXy: arg.sc.dust_cfg.bounds_xy,
          dustBoundsZ: arg.sc.dust_cfg.bounds_z,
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
            dustStepsPerSlab: arg.sc.obs.dust_steps_per_slab,
          },
        });
        return Array.from(res);
      },
      { sc, splatsB64, residualsB64, dustB64 },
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
        expect(relBand, `${sc.name} band ${c} integrated flux error`).toBeLessThan(0.025);
      }
    }
    expect(nonFiniteCount, `${sc.name} non-finite pixels`).toBe(0);

    const mae = absDiffSum / pyLinear.length;
    const normMae = mae / Math.max(pyP995, 1e-4);
    const mse = sqDiffSum / pyLinear.length;
    const psnr = mse > 0 ? 10 * Math.log10((pyMax * pyMax) / mse) : 99.0;
    const worstBandPct = (Math.max(0, ...maxBandErrs) * 100).toFixed(3);

    summaryRows.push(
      `${sc.name.padEnd(30)} | maxBandΔ=${worstBandPct}% | normMAE=${normMae.toExponential(2)} | PSNR=${psnr.toFixed(1)} dB`,
    );
    expect(normMae, `${sc.name} normalised linear MAE`).toBeLessThan(0.015);
  }

  console.log(
    '\n=== WebGPU <-> PyTorch Linear Parity (rgba16float 4-Slab MRT) ===\n' + summaryRows.join('\n'),
  );
});

test('Dev Viewer supports Orbit, 6-DOF WASD/QE/Space/Shift/Scroll Fly Mode, Wavelengths & Debug Overlays', async ({
  page,
}) => {
  const pageErrors: string[] = [];
  page.on('pageerror', (err) => pageErrors.push(err.message));

  await page.goto('/');
  await expect(page.locator('#stat-backend')).toHaveText('WebGPU', { timeout: 15_000 });
  await page.waitForTimeout(250);

  // 1. Capture clean default photometric WebGPU viewer UI screenshot
  await page.screenshot({ path: LIVE_UI_SCREENSHOT });

  // 2. Verify Orbit Zoom activates L0 -> L2 4-ary splat hierarchy children
  await page.evaluate(() => {
    window.__galaxyViewer!.setZoom(3.8, [0.85, 0.38, 0.0]);
  });
  await page.waitForTimeout(300);

  const hierText = await page.locator('#stat-splats').innerText();
  const match = /\((\d+)\s*\/\s*(\d+)\s*\/\s*(\d+)/.exec(hierText);
  expect(match).not.toBeNull();
  const l1 = Number.parseInt(match![2]!, 10);
  const l2 = Number.parseInt(match![3]!, 10);
  expect(l1 + l2).toBeGreaterThan(0);

  // 3. Switch to 6-DOF Fly Mode via 'F' key, test scroll-wheel fly speed & WASD + Space/Shift + Q/E roll!
  await page.evaluate(() => {
    window.__galaxyViewer!.setZoom(1.35, [0, 0, 0]);
  });
  await page.waitForTimeout(100);
  await page.keyboard.press('KeyF');
  await expect(page.locator('#stat-camera')).toContainText('FLY');

  const initialFly = await page.evaluate(() => {
    const s = window.__galaxyViewer!.getState();
    return {
      speed: s.camera.flySpeed ?? 0,
      pos: [...(s.camera.flyPos ?? [0, 0, 0])],
      quat: [...(s.camera.flyQuat ?? [0, 0, 0, 1])],
    };
  });

  // Wheel up over canvas increases flySpeed!
  await page.locator('#galaxy-canvas').hover({ position: { x: 640, y: 430 } });
  await page.mouse.wheel(0, -120);
  await page.waitForTimeout(60);

  const speedAfterScrollUp = await page.evaluate(
    () => window.__galaxyViewer!.getState().camera.flySpeed ?? 0,
  );
  expect(speedAfterScrollUp).toBeGreaterThan(initialFly.speed);

  // Hold W + D + Space + E (forward + right + up + clockwise roll) for 220 ms
  await page.keyboard.down('KeyW');
  await page.keyboard.down('KeyD');
  await page.keyboard.down('Space');
  await page.keyboard.down('KeyE');
  await page.waitForTimeout(220);
  await page.keyboard.up('KeyW');
  await page.keyboard.up('KeyD');
  await page.keyboard.up('Space');
  await page.keyboard.up('KeyE');

  const afterFlyMove = await page.evaluate(() => {
    const s = window.__galaxyViewer!.getState();
    return {
      pos: [...(s.camera.flyPos ?? [0, 0, 0])],
      quat: [...(s.camera.flyQuat ?? [0, 0, 0, 1])],
    };
  });
  const distMoved = Math.hypot(
    afterFlyMove.pos[0]! - initialFly.pos[0]!,
    afterFlyMove.pos[1]! - initialFly.pos[1]!,
    afterFlyMove.pos[2]! - initialFly.pos[2]!,
  );
  const quatDelta = Math.hypot(
    afterFlyMove.quat[0]! - initialFly.quat[0]!,
    afterFlyMove.quat[1]! - initialFly.quat[1]!,
    afterFlyMove.quat[2]! - initialFly.quat[2]!,
    afterFlyMove.quat[3]! - initialFly.quat[3]!,
  );
  expect(distMoved).toBeGreaterThan(0.15);
  expect(quatDelta).toBeGreaterThan(0.02);

  // Test Shift (fly down) + Q (counter-roll)
  await page.keyboard.down('ShiftLeft');
  await page.keyboard.down('KeyQ');
  await page.waitForTimeout(120);
  await page.keyboard.up('ShiftLeft');
  await page.keyboard.up('KeyQ');

  // 4. Position camera in 6-DOF Fly Mode overlooking the barred spiral with debug overlays active
  await page.evaluate(() => {
    const v = window.__galaxyViewer!;
    v.setPreset('barred');
    v.setZoom(1.45, [0.35, 0.15, 0.0]);
    v.setCameraMode('fly');
    v.stepFly({ forward: 0.9, up: 0.15, roll: -0.15 }, 0.35);
    v.setDebugOverlay({
      shaderDebugMode: 0,
      showAxesAndDustBox: true,
      showDepthSlabPlanes: true,
      showMortonBricks: true,
      showHierarchyTree: true,
      showSplatEllipses: true,
      ellipseColorBy: 'component',
      maxEllipses: 420,
      ellipseSigma: 1.4,
      showFlyReticle: true,
    });
  });
  await page.waitForTimeout(350);
  await page.screenshot({ path: LIVE_DEBUG_FLY_SCREENSHOT });

  // Cycle through all 5 GPU debug shader modes & wavelength scrubber to ensure 0 runtime errors
  for (const mode of [1, 2, 3, 4, 5, 0] as const) {
    await page.evaluate((m) => {
      window.__galaxyViewer!.setDebugOverlay({ shaderDebugMode: m });
    }, mode);
    await page.waitForTimeout(60);
  }
  await page.evaluate(() => {
    window.__galaxyViewer!.setWavelengthUm(7.7);
  });
  await page.waitForTimeout(80);

  expect(pageErrors).toEqual([]);
});
