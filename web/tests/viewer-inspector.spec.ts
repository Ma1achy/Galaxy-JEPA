import { readFile } from 'node:fs/promises';
import { expect, test } from '@playwright/test';

test('organises settings, searches hidden controls and preserves viewer actions', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/');
  await expect(page.locator('#stat-backend')).toContainText('WebGPU');

  const controls = page.getByRole('complementary', { name: 'Viewer controls' });
  const preset = controls.getByRole('combobox', { name: 'Preset', exact: true });
  await expect(preset).toBeVisible();
  await expect(preset.locator('optgroup[label="Galaxy mergers"]')).toHaveCount(1);
  await expect(controls.getByRole('combobox', { name: 'Observing mode' })).toBeHidden();

  const search = controls.getByRole('searchbox', { name: 'Search settings' });
  await search.fill('aperture');
  await expect(controls.getByText('Aperture (m)', { exact: true })).toBeVisible();
  await expect(controls.getByText('Bulge fraction', { exact: true })).toBeHidden();
  await search.fill('camera mode');
  await expect(controls.getByRole('button', { name: 'Orbit', exact: true })).toBeVisible();
  await search.fill('unavailable-control-key');
  await expect(controls.getByText('No settings match your search.')).toBeVisible();
  await search.press('Escape');
  await expect(preset).toBeVisible();

  const physicalState = () => page.evaluate(() => {
    const {params, camera} = window.__galaxyViewer!.getState();
    return {params, camera};
  });
  const sceneBefore = await physicalState();
  await controls.getByRole('button', { name: 'Observe', exact: true }).click();
  await expect(controls.getByRole('button', { name: 'Telescope & exposure' })).toHaveAttribute('aria-expanded', 'false');
  await controls.getByRole('combobox', { name: 'Observing mode' }).selectOption({ label: 'JWST NIRCam / MIRI' });
  expect(await page.evaluate(() => window.__galaxyViewer!.getState().obs.viewSurveyMode)).toBe('jwst');
  expect(await physicalState()).toEqual(sceneBefore);

  await controls.getByRole('button', { name: 'Navigate', exact: true }).click();
  await controls.getByRole('button', { name: 'Fly', exact: true }).click();
  await expect(page.locator('#stat-camera')).toContainText('FLY');
  await controls.getByRole('button', { name: 'Orbit', exact: true }).click();
  await expect(page.locator('#stat-camera')).toContainText('ORBIT');
  await controls.getByRole('button', { name: 'Tools', exact: true }).click();
  await expect(controls.getByRole('heading', { name: 'Performance' })).toBeVisible();

  await page.keyboard.press('Shift+Slash');
  await expect(page.getByRole('dialog')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toBeHidden();
  await controls.getByRole('button', { name: 'Close settings' }).click();
  const settings = page.getByRole('button', { name: 'Settings', exact: true });
  await expect(controls).toBeHidden();
  await expect(settings).toBeFocused();
  await settings.click();
  await expect(controls).toBeVisible();
  await page.keyboard.press('h');
  await expect(controls).toBeHidden();
  await expect(settings).toBeHidden();
  await page.keyboard.press('h');
  await expect(controls).toBeVisible();
  await page.keyboard.press('Shift+H');
  await expect(settings).toBeFocused();
  await page.keyboard.press('Shift+H');
  await expect(controls.getByRole('button', { name: 'Close settings' })).toBeFocused();

  await controls.getByRole('button', { name: 'Galaxy', exact: true }).click();
  await preset.selectOption({ label: 'Rosse · Merger: long tails (Antennae NGC 4038/39)' });
  expect(await page.evaluate(() => window.__galaxyViewer!.getState().params.seed)).toBe(4038);
  await expect(page.locator('#timeline-bar')).toBeVisible();
  const timeline = controls.getByRole('slider');
  await expect(timeline).toBeVisible();
  const startEpoch = await timeline.inputValue();
  await timeline.fill('5');
  await expect(timeline).toHaveValue('5');
  await controls.getByRole('button', { name: 'Reset', exact: true }).click();
  await expect(timeline).toHaveValue(startEpoch);
  expect(errors).toEqual([]);
});

test('fits the settings and keeps the scene available on a narrow viewport', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  await expect(page.locator('#stat-backend')).toContainText('WebGPU');
  const controls = page.getByRole('complementary', { name: 'Viewer controls' });
  const settings = page.getByRole('button', { name: 'Settings', exact: true });
  await expect(controls).toBeHidden();
  await settings.click();
  await expect(controls).toBeVisible();
  const box = (await controls.boundingBox())!;
  expect(box.x).toBeGreaterThanOrEqual(0);
  expect(box.x + box.width).toBeLessThanOrEqual(390);
  expect(box.y).toBeGreaterThan(250);
  expect(box.y + box.height).toBeLessThanOrEqual(844);
  await controls.getByRole('button', { name: 'Enter presentation mode' }).click();
  await expect(controls).toBeHidden();
  const canvas = page.locator('#galaxy-canvas');
  const touch = {pointerId: 4, pointerType: 'touch', clientX: 30, clientY: 60, bubbles: true};
  await canvas.dispatchEvent('pointerdown', touch);
  await canvas.dispatchEvent('pointerup', touch);
  await expect(controls).toBeVisible();
  await controls.getByRole('button', { name: 'Close settings' }).click();
  await expect(settings).toBeVisible();
  await expect(page.locator('#galaxy-canvas')).toBeVisible();
});

test('downloads the rendered viewport with its scene and observation settings', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 960, height: 540 });
  await page.goto('/');
  await expect(page.locator('#stat-backend')).toContainText('WebGPU');
  const controls = page.getByRole('complementary', { name: 'Viewer controls' });
  await controls.getByRole('searchbox', { name: 'Search settings' }).fill('Save Viewport PNG');
  const save = controls.getByRole('button', { name: 'Save Viewport PNG' });
  await expect(save).toBeVisible();

  // Schedule an edited scene without waiting for its next animation frame.
  const pendingDownload = page.waitForEvent('download');
  await save.evaluate(button => {
    window.__galaxyViewer!.setParams({ ...{ privateNote: 'do not export' }, seed: 70325 });
    window.__galaxyViewer!.setCamera({ inclDeg: 44 });
    window.__galaxyViewer!.setObs({ enableDust: false });
    (button as HTMLButtonElement).click();
  });
  const download = await pendingDownload;
  expect(download.suggestedFilename()).toBe('galaxy-jepa-s0-v4-70325.png');
  const artifact = testInfo.outputPath(download.suggestedFilename());
  await download.saveAs(artifact);
  const png = await readFile(artifact);
  const canvasSize = await page.locator('#galaxy-canvas').evaluate((el: HTMLCanvasElement) => [el.width, el.height]);
  let metadata;
  for (let offset = 8; offset + 12 <= png.length;) {
    const length = png.readUInt32BE(offset);
    const end = offset + length + 12;
    expect(end).toBeLessThanOrEqual(png.length);
    if (png.toString('ascii', offset + 4, offset + 8) === 'iTXt') {
      const text = png.toString('utf8', offset + 8, end - 4);
      const header = 'Rosse viewport\0\0\0\0\0';
      if (text.startsWith(header)) metadata = JSON.parse(text.slice(header.length));
    }
    offset = end;
  }
  expect(metadata).toMatchObject({
    version: 1,
    viewport: { width: canvasSize[0], height: canvasSize[1] },
    scene: { params: { seed: 70325 }, camera: { inclDeg: 44 }, obs: { enableDust: false } },
    render: { backend: 'webgpu', interactiveScrub: false },
    source: { mode: 'build' },
  });
  expect(metadata.scene.params).not.toHaveProperty('privateNote');
  const colourfulPixels = await page.evaluate(async pngBase64 => {
    const bytes = Uint8Array.from(atob(pngBase64), character => character.charCodeAt(0));
    const image = await createImageBitmap(new Blob([bytes], { type: 'image/png' }));
    const target = document.createElement('canvas');
    target.width = image.width;
    target.height = image.height;
    const context = target.getContext('2d')!;
    context.drawImage(image, 0, 0);
    const pixels = context.getImageData(0, 0, target.width, target.height).data;
    let illuminated = 0;
    for (let i = 0; i < pixels.length; i += 4) {
      if (pixels[i]! > 16 || pixels[i + 1]! > 16 || pixels[i + 2]! > 16) illuminated++;
    }
    image.close();
    return illuminated;
  }, png.toString('base64'));
  expect(colourfulPixels).toBeGreaterThan(100);
});

test('refreshes the ground PSF atlas when focal length changes its sampling', async ({ page }) => {
  await page.setViewportSize({ width: 640, height: 360 });
  await page.goto('/');
  await expect(page.locator('#stat-backend')).toContainText('WebGPU');

  const samples = await page.evaluate(async () => {
    const viewer = window.__galaxyViewer!;
    const renderer = window.__galaxyRenderer!;
    viewer.setContinuousRender(false);
    const { device, psfSpriteTex } = renderer as unknown as {
      device: GPUDevice;
      psfSpriteTex: GPUTexture;
    };

    const queue = device.queue;
    const writeTexture = queue.writeTexture;
    const uploads: Uint8Array<ArrayBuffer>[] = [];
    queue.writeTexture = (...args: Parameters<GPUQueue['writeTexture']>) => {
      const [destination, data] = args;
      if (destination.texture === psfSpriteTex && ArrayBuffer.isView(data)) {
        uploads.push(new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice());
      }
      writeTexture.apply(queue, args);
    };

    const steps = [
      { cameraPreset: 'sdss_2p5m', focalLengthM: 12.5 },
      { cameraPreset: 'sdss_2p5m', focalLengthM: 6 },
      { cameraPreset: 'sdss_2p5m', focalLengthM: 12.5 },
      { cameraPreset: 'sdss_2p5m', focalLengthM: 20 },
      { cameraPreset: 'hst_acs', focalLengthM: 57.6 },
      { cameraPreset: 'hst_acs', focalLengthM: 20 },
    ] as const;
    const counts: number[] = [];
    try {
      for (const change of steps) {
        viewer.setObs(change);
        const { params, camera, obs } = viewer.getState();
        renderer.render(params, camera, obs);
        counts.push(uploads.length);
      }
    } finally {
      queue.writeTexture = writeTexture;
    }
    const hashes = await Promise.all(uploads.map(async bytes => {
      const digest = await crypto.subtle.digest('SHA-256', bytes);
      return Array.from(new Uint8Array(digest)).join(',');
    }));
    return { counts, hashes };
  });

  expect(samples.counts).toEqual([1, 2, 3, 3, 4, 4]);
  expect(samples.hashes[0]).not.toEqual(samples.hashes[1]);
  expect(samples.hashes[2]).toEqual(samples.hashes[0]);
});
