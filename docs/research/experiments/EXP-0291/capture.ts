import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync} from 'node:fs';
import {generateProceduralSplats} from './src/photometric/procedural';
import {evaluateDynamicalMerger} from './src/photometric/sim/merger-sim';
import {compileBandLut} from './src/photometric/spectra';
import {cameraRotationMatrix,cameraRefOrigin,cameraScalePx,resolveCameraGeometry} from './src/rosse-core/camera';

const cfg=JSON.parse(readFileSync('fixture.json','utf8'));
const s=cfg.pinned;
const h=(a)=>createHash('sha256').update(Buffer.from(a.buffer,a.byteOffset,a.byteLength)).digest('hex');
if(s.params.mTime!==0||s.params.seed!==4038)throw Error('Fixture lock');
const data=generateProceduralSplats(s.params);
const merger=evaluateDynamicalMerger(s.params);
const camera=resolveCameraGeometry(s.camera,'literal',data.structureCtx.anchors);
const {lut,kExt}=compileBandLut({...s.obs,presentMode:2,bandIds:cfg.bands,bandWavelengthsUm:[.8057,.6567,.53237],surveyPreset:'custom_bands'});
const hashes={macroHash:h(data.splats),residualHash:h(data.residuals),lutHash:h(lut)};
const expected=JSON.parse(readFileSync(process.env.EXP0284_EVIDENCE || '/tmp/rosse-exp0284.aCgssw/evidence/archived-render-state.json')).stable_hashes;
for(const [k,v] of Object.entries(hashes))if(k!=='lutHash'&&v!==expected[k])throw Error(k+' not matched '+v);
for(const [name,value] of [['macro',data.splats],['residual',data.residuals],['lut',lut]]){
  writeFileSync(name+'.f32',Buffer.from(value.buffer,value.byteOffset,value.byteLength));
}
const meta={hashes,archivedLutSha:expected.lutHash,kExt,count:data.count,camera:camera,rotation:Array.from(cameraRotationMatrix(camera)),
    origin:cameraRefOrigin(camera),scale:cameraScalePx(camera),sceneScale:merger.scaleFactor,
    cores:[merger.core0,merger.core1],gals:merger.gals.map(({e1,e2,n,rd,pitch,arms})=>({e1,e2,n,rd,pitch,arms})),
    gasTracers:merger.gasTracers,sheets:merger.sheets.map(sh=>({gal:sh.gal,nR:sh.nR,nPhi:sh.nPhi,pos:Array.from(sh.pos)})),bands:cfg.bands};
console.log(JSON.stringify(meta));
