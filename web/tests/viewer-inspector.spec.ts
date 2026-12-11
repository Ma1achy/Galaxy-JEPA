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
