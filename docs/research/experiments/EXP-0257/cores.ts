import fs from 'node:fs';
import { findScenario } from './stock/web/src/photometric/presets';
import { cameraRotationMatrix, cameraScalePx, defaultCamera } from './stock/web/src/rosse-core/camera';
import { evaluateDynamicalMerger as stock } from './stock/web/src/photometric/sim/merger-sim';
import { evaluateDynamicalMerger as candidate } from './candidate/web/src/photometric/sim/merger-sim';

const {fixtures, size} = JSON.parse(fs.readFileSync(process.argv[2]!, 'utf8'));
const cores = fixtures.map((f: {
  id: string; cam: {inclDeg:number; azDeg:number; paDeg:number; zoom:number};
  sequence: Array<{id:string; time:number}>;
}) => {
  const cfg = findScenario(f.id).params;
  const cam = { ...defaultCamera(size,size), ...f.cam, mode:'orbit' as const, winding:1, persp:0 };
  const m = cameraRotationMatrix(cam);
  const scale = cameraScalePx(cam);
  const point = ([x,y,z]: [number,number,number]) => [
    size/2 + scale * (m[0]!*x + m[1]!*y + m[2]!*z),
    size/2 + scale * (m[3]!*x + m[4]!*y + m[5]!*z),
  ];
  return [f.id, Object.fromEntries(Object.entries({stock,candidate}).map(([id,method]) => [
    id, Object.fromEntries(f.sequence.map(s => {
      const v = method({ ...cfg, nFgStars:0, mTime:s.time });
      return [s.id, { pixelXY:[point(v.core0),point(v.core1)], modelXYZ:[v.core0,v.core1],
        shockSfrMultiplier:v.shockSfrMultiplier }];
    })),
  ]))];
});
console.log(JSON.stringify(Object.fromEntries(cores), null, 2));
