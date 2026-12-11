/**
 * CPU-only point-splat admission and tile-budget discriminator. Uses the
 * production TS camera builder and a narrow mirror of the GPU point branch.
 */
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const root = resolve(process.argv[2] ?? '.');
const {
  cameraFocalPx, cameraRefOrigin, cameraRotationMatrix, cameraScalePx, defaultCamera,
  toUnifiedPinholeCamera, projectPoint3DToScreen,
} = await import(pathToFileURL(resolve(root, 'web/src/rosse-core/camera.ts')));

const TILE = 16;
const LOCAL_CAP = 4096;
const PROTECTED_CAP = 1024;
const FULL_SCALE = 65536;
const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);
const smooth = x => { const w = clamp(x, 0, 1); return w * w * (3 - 2 * w); };

function cullPoint(camera, pos) {
  // Physical parity options for this test: point PSF adjustment=0, weight=1,
  // no native-only L0 handoff, aperture/colour scales held fixed.
  const r = cameraRotationMatrix(camera);
  const origin = cameraRefOrigin(camera);
  const relative = pos.map((v, i) => v - origin[i]);
  const dot = i => relative.reduce((sum, v, j) => sum + v * r[3 * i + j], 0);
  const [vx, vy, vz] = [0, 1, 2].map(dot);
  let scale = cameraScalePx(camera), nearFade = 1;
  if (camera.mode === 'fly') {
    const near = Math.max(camera.nearClip ?? .012, .00015);
    const depth = -vz;
    if (depth <= near) return { accepted: false, reason: 'near-plane', depth, near };
    scale = Math.max(cameraFocalPx(camera), 16) / depth;
    nearFade = smooth((depth-near) / (2.5 * near));
  } else if (camera.persp !== 0) {
    const denominator = 1 - vz * Math.abs(camera.persp);
    if (denominator <= .08) return { accepted: false, reason: 'weak-near-pole' };
    scale /= denominator;
  }
  const x = .5 * camera.width + vx * scale;
  const y = .5 * camera.height + vy * scale;
  const unitFlux = 1;
  const peak = unitFlux * (scale/camera.baseScale256)**2 * nearFade / (2 * Math.PI * .20);
  if (peak < .00015) return { accepted: false, reason: 'emission-cut' };
  const q = clamp(2 * Math.log(Math.max(peak, 1e-12) / .001), 4.5, 7.5);
  const extent = Math.max(Math.sqrt(.13 * q) + .65, 1.85);
  if (x + extent < 0 || x - extent >= camera.width || y + extent < 0 || y - extent >= camera.height) {
    return { accepted: false, reason: 'viewport' };
  }
  const [tx0, tx1, ty0, ty1] = [x-extent, x+extent, y-extent, y+extent].map(v => Math.floor(v/TILE));
  const cols = Math.ceil(camera.width/TILE);
  const rows = Math.ceil(camera.height/TILE);
  const tiles = [];
  for (let iy=Math.max(0,ty0); iy<=Math.min(rows-1,ty1); iy++) {
    for (let ix=Math.max(0,tx0); ix<=Math.min(cols-1,tx1); ix++) tiles.push(iy*cols+ix);
  }
  return { accepted: true, centrePx: [x,y], scale, depth: -vz, tiles };
}

function budgets(cap, multi, protectedPoints) {
  const reserve = Math.min(protectedPoints, PROTECTED_CAP, Math.floor(cap / 2));
  const chosenMulti = Math.min(multi, cap-reserve);
  return chosenMulti + Math.min(protectedPoints, cap-chosenMulti, PROTECTED_CAP);
}

function protectedTileList(camera, points, maxPairs) {
  const cols = Math.ceil(camera.width/TILE);
  const rows = Math.ceil(camera.height/TILE), numTiles=cols*rows;
  const slots = Array.from({length:numTiles},()=>[]);
  points.forEach((point,id) => {
    for (const tile of cullPoint(camera, point).tiles ?? []) slots[tile].push(id);
  });
  const counts=slots.map(v=>v.length);
  const request = counts.map(count => budgets(LOCAL_CAP, 0, count));
  const total = request.reduce((a,b)=>a+b, 0);
  const scale = total > maxPairs ? Math.max(Math.floor(Math.fround(Math.fround(
    Math.fround(maxPairs-Math.min(maxPairs,numTiles))*FULL_SCALE) / Math.fround(total)))-1,0) : FULL_SCALE;
  const cap = new Array(numTiles);
  let prefix = 0;
  for (let i=0; i<numTiles; i++) {
    const requested = request[i];
    const start = Math.floor(prefix * scale / FULL_SCALE);
    const end = Math.floor((prefix+requested) * scale / FULL_SCALE);
    const offset = scale === FULL_SCALE ? prefix : start + i;
    const soft = scale === FULL_SCALE ? requested : Math.min(requested,1+end-start);
    cap[i] = Math.min(soft, maxPairs-Math.min(offset,maxPairs));
    prefix += requested;
  }
  const rank = id => {
    let h = (Math.imul(id, 747796405) + 2891336453) >>> 0;
    h = Math.imul((h >>> ((h >>> 28)+4)) ^ h, 277803737) >>> 0;
    return ((h >>> 22) ^ h) & 0xffff;
  };
  return counts.flatMap((raw, id) => {
    if (!raw) return [];
    const keep = budgets(cap[id], 0, raw);
    const countClamped = Math.min(raw, 65535);
    const passing = slots[id].filter(i => raw <= keep || rank(i)*countClamped < keep*65536);
    return [{tile:[id%cols,Math.floor(id/cols)], raw, local:request[id], cap:cap[id],
      passingRank:passing.length, retainedCount:Math.min(cap[id],passing.length),
      saturatedAtomicIdentities:passing.length>cap[id]}];
  });
}

const orbit = { ...defaultCamera(272,272), mode:'orbit', inclDeg:0, azDeg:0, paDeg:0,
  baseScale256:36, width:272, height:272, zoom:16, persp:0, autoPersp:true };
const native = toUnifiedPinholeCamera(orbit, []);
const dEye = native.flyPos[2];
const rawScale = cameraScalePx(orbit);
const probes = {
  pivot: [0,0,0],
  twoTileMarker: [16/rawScale,0,dEye/2],
  viewerSide: [0,0,dEye+.05],
  clippedBeforeEye: [0,0,dEye-native.nearClip/2],
};
const spot = Object.fromEntries(Object.entries(probes).map(([k, p]) =>
  [k, { world:p, headlessLiteral:cullPoint(orbit,p), displayAuto:cullPoint(native,p) }]));
assert.equal(spot.pivot.headlessLiteral.scale,spot.pivot.displayAuto.scale);
assert.deepEqual(spot.twoTileMarker.headlessLiteral.centrePx,[152,136]);
assert.deepEqual(spot.twoTileMarker.displayAuto.centrePx,[168,136]);
assert.equal(spot.viewerSide.headlessLiteral.accepted,true);
assert.equal(spot.viewerSide.displayAuto.accepted,false);
assert.equal(spot.clippedBeforeEye.displayAuto.accepted,false);

const points=[probes.pivot, probes.twoTileMarker, ...Array(1025).fill(probes.viewerSide)];
const capacity = Object.fromEntries([2**25, 500].map(n => [n, {
  headlessLiteral:protectedTileList(orbit,points,n),
  displayAuto:protectedTileList(native,points,n),
}]));
const legacyCentre=capacity[2**25].headlessLiteral.find(x=>x.tile.toString()==='8,8');
const nativeCentre=capacity[2**25].displayAuto.find(x=>x.tile.toString()==='8,8');
assert.deepEqual([legacyCentre.raw,legacyCentre.cap],[1026,1024]);
assert.deepEqual([nativeCentre.raw,nativeCentre.cap,nativeCentre.retainedCount],[1,1,1]);

const explicitOrtho={...orbit,autoPersp:false};
const explicitWeak={...orbit,persp:.05};
assert.strictEqual(toUnifiedPinholeCamera(explicitOrtho),explicitOrtho);
assert.strictEqual(toUnifiedPinholeCamera(explicitWeak),explicitWeak);
const shortPoint=[0,0,dEye-.006];
const anchoredDisplay=toUnifiedPinholeCamera(native,[{x:0,y:0,z:dEye,radius:.004}]);
const literalFly=cullPoint(native,shortPoint);
const adaptiveFly=cullPoint(anchoredDisplay,shortPoint);
const helperFly=projectPoint3DToScreen(anchoredDisplay,...shortPoint);
assert.equal(literalFly.accepted,false);
assert.equal(adaptiveFly.accepted,true);
assert.equal(helperFly,null);

console.log(JSON.stringify({orbit,native,spot,capacity, compatibility:
  {explicitOrthoMatches:true,explicitWeakMatches:true,literalFly,adaptiveFly,cpuHelperFly:helperFly}},null,2));
