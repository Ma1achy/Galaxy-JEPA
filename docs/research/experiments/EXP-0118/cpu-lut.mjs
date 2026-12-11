import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';
import {createHash} from 'node:crypto';
const e=path.dirname(fileURLToPath(import.meta.url));
const web=path.join(e,'control/web');
const req=createRequire(path.join(web,'package.json'));
const bundle=await req('esbuild').build({stdin:{contents:
  "export {compileBandLut} from './src/photometric/spectra.ts';",resolveDir:web},
  bundle:true,write:false,platform:'node',format:'esm'});
const {compileBandLut}=await import('data:text/javascript;base64,'+Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
const ref=JSON.parse(fs.readFileSync(path.join(e,'exp0115-reference.json')));
const exact=compileBandLut(ref.observations).lut;
const buffer=Buffer.from(exact.buffer,exact.byteOffset,exact.byteLength);
const sha=createHash('sha256').update(buffer).digest('hex');
if(sha!==ref.lutSha256)throw new Error('Current compiled CPU LUT differs from EXP-0115');
console.log(JSON.stringify({sha,words:Array.from(new Uint32Array(exact.buffer,exact.byteOffset,exact.length))}));
