import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { generateProceduralSplats } from 'ROSSEROOT/web/src/photometric/procedural';
import { cameraFocalPx, cameraRefOrigin, cameraRotationMatrix } from 'ROSSEROOT/web/src/rosse-core/camera';
import { RADIATIVE_SPLAT_3D_FLOATS } from 'ROSSEROOT/web/src/photometric/types';

const input = JSON.parse(readFileSync(process.argv[2]!, 'utf8'));
const outPath = process.argv[3]!;
const params = input.views[0].builds.control.params;
const model = generateProceduralSplats(params);
const source = Buffer.from(model.splats.buffer, model.splats.byteOffset, model.splats.byteLength);
writeFileSync(outPath + '/macros.bin', source);
const viewMeta = input.views.map((row: any) => {
  const obs = row.builds.control.obs;
  const psf = obs.telescopeOptics === undefined ? obs.displayPsfSigmaPx :
    obs.telescopeOptics === 'off' ? 0 : obs.telescopeOptics === 'jwst' ? .24 : .28;
  return {
    id: row.id, mode: row.cam.mode, origin: cameraRefOrigin(row.cam), rotation: Array.from(cameraRotationMatrix(row.cam)),
    width: row.cam.width, height: row.cam.height, near: row.cam.nearClip ?? .012,
    focal: Math.fround(cameraFocalPx(row.cam)), psf,
  };
}).filter((view: any) => view.mode === 'fly');
writeFileSync(outPath + '/macro-meta.json', JSON.stringify({
  seed:params.seed,params, stride:RADIATIVE_SPLAT_3D_FLOATS, total:model.count, views:viewMeta,
  sha256:createHash('sha256').update(source).digest('hex'),
}, null, 2));
