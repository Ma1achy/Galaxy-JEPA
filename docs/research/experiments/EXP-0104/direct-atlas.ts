import { createHash } from 'node:crypto';
import { buildDualScaleFourierPsfSpriteRgba16, computeCameraPixelScaleArcsec, PHYSICAL_CAMERA_PRESETS } from '../../../../web/src/photometric/camera-optics.ts';
for (const id of ['sdss_2p5m','hst_acs'] as const) {
  const base = PHYSICAL_CAMERA_PRESETS[id];
  let first: Uint16Array | undefined;
  for (const focalLengthM of (id === 'sdss_2p5m' ? [12.5, 6, 20] : [57.6, 6])) {
    const config = { ...base, focalLengthM };
    const atlas = buildDualScaleFourierPsfSpriteRgba16(config, [0.748, 0.617, 0.468]);
    first ??= atlas;
    let changedWords = 0;
    for (let i = 0; i < atlas.length; i += 1) changedWords += Number(atlas[i] !== first[i]);
    console.log(JSON.stringify({ id, focalLengthM, nativeScale: computeCameraPixelScaleArcsec(config), changedWords, atlasHash: createHash('sha256').update(Buffer.from(atlas.buffer)).digest('hex') }));
  }
}
