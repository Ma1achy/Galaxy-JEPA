import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {readFileSync} from 'node:fs';
import {resolve,dirname} from 'node:path';

const web=resolve(process.argv[2]);
const {build}=createRequire(resolve(web,'package.json'))('esbuild');
const result=await build({entryPoints:[resolve(web,'src/photometric/tile-overflow.ts')],write:false,bundle:true,
  platform:'node',format:'esm',plugins:[{name:'wgsl-as-text',setup(b){
    b.onResolve({filter:/\.wgsl\?raw$/},a=>({path:resolve(a.resolveDir,a.path.slice(0,-4)),namespace:'shader'}));
    b.onLoad({filter:/.*/,namespace:'shader'},a=>({contents:readFileSync(a.path,'utf8'),loader:'text',resolveDir:dirname(a.path)}));
  }}]});
const {PackedTileOverflow}=await import('data:text/javascript;base64,'+Buffer.from(result.outputFiles[0].contents).toString('base64'));
globalThis.GPUBufferUsage={STORAGE:1,UNIFORM:2,COPY_DST:4,INDIRECT:8};

function mock(config={}){
  const state={scopes:[],popped:[],allocations:[],pipes:[],groups:0,queueWrites:0};
  const device={
    limits:{maxStorageBufferBindingSize:1<<26,maxBufferSize:1<<26,
            maxStorageBuffersPerShaderStage:config.maxStorage??8,maxComputeWorkgroupStorageSize:16384},
    pushErrorScope(name){state.scopes.push(name);},
    async popErrorScope(){
      const scope=state.scopes.pop();state.popped.push(scope);
      if(config.rejectScope===scope)throw Error('synthetic scope rejection');
      return config.scopedFailure===scope ? {message:'scoped '+scope}:null;
    },
    createShaderModule(data){return data;},
    async createComputePipelineAsync({compute}){
      state.pipes.push(compute.entryPoint);
      if(config.pipelineFailure===compute.entryPoint)throw Error('synthetic pipeline initialization failure');
      return {entry:compute.entryPoint,getBindGroupLayout(){return 'layout/'+compute.entryPoint;}};
    },
    createBuffer({size}){
      if(config.failBufferAt===state.allocations.length)throw Error('synthetic createBuffer failure');
      const item={size,destroyed:false,destroy(){this.destroyed=true;}};
      state.allocations.push(item);return item;
    },
    createBindGroup(descriptor){
      if(config.failBind)throw Error('synthetic bind group construction failure');
      state.groups++;return descriptor;
    },
    queue:{writeBuffer(){
      state.queueWrites++;
      if(config.failWrite)throw Error('synthetic writeBuffer failure');
    }},
  };
  return {state,device};
}
function buffers(){
  return Object.fromEntries(['observation','bounds','counts','caps','offsets','cursors','entries'].map(x=>[x,{x}]));
}
function recording(){
  const trace=[];
  return {trace,encoder:{
    clearBuffer(_buf,offset,length){trace.push(['clear',offset??0,length??null]);},
    beginComputePass({timestampWrites}){
      let stage=null;
      return {setPipeline(arg){stage=arg.entry;},setBindGroup(_i,_bg){},dispatchWorkgroups(x){trace.push([stage,'direct',x]);},
        dispatchWorkgroupsIndirect(_buf,offset){trace.push([stage,'indirect',offset]);},end(){}};
    },
  }};
}
const seenWarnings=[];
console.warn=(...args)=>seenWarnings.push(args.join(' '));
const make=m=>PackedTileOverflow.create(m.device,16000000,s=>s);
const small=mock({maxStorage:7});assert.equal(await make(small),null);
assert.equal(small.state.pipes.length,0);assert.equal(small.state.allocations.length,0);

const resultStates=[];
for (const config of [{pipelineFailure:'validate_overflow'},{failBufferAt:4},{scopedFailure:'validation'},
                      {scopedFailure:'out-of-memory'},{failWrite:true}]){
  const m=mock(config);
  assert.equal(await make(m),null);
  assert.deepEqual(m.state.popped,['validation','out-of-memory']);
  assert(m.state.allocations.every(b=>b.destroyed));
  resultStates.push({config,allocated:m.state.allocations.length,destroyed:m.state.allocations.filter(a=>a.destroyed).length});
}
const success=mock();
const h=await make(success);assert(h);
assert.equal(success.state.allocations.length,10);
assert.equal(success.state.pipes.length,6);
assert.equal(success.state.allocations.reduce((sum,x)=>sum+x.size,0),12860496);
assert(!success.state.allocations.some(x=>x.destroyed));
const b=buffers();
const c=recording();
assert.equal(h.encode(c.encoder,b,65537),false);
assert.equal(c.trace.length,0);assert.equal(success.state.groups,0);
assert.equal(h.encode(c.encoder,b,65536),true);
assert.equal(success.state.groups,6);
assert.deepEqual(c.trace,[
  ['clear',0,65536*4],['clear',0,null],['clear',0,null],['plan_overflow','direct',1],
  ['collect_forward','indirect',0],['select_and_stage','indirect',16],['validate_overflow','indirect',16],
  ['gate_overflow','direct',1],['commit_overflow','indirect',32],
]);
assert.equal(h.encode(recording().encoder,{...b},65536),true);assert.equal(success.state.groups,6);
assert.equal(h.encode(recording().encoder,{...b,caps:{}},65536),true);assert.equal(success.state.groups,12);
const err=mock({failBind:true});
const binding=await make(err);
assert.throws(()=>binding.encode(recording().encoder,b,100),/synthetic bind group construction failure/);
const scope=mock({rejectScope:'validation'});
await assert.rejects(make(scope), /synthetic scope rejection/);
console.log(JSON.stringify({rejectedCapabilityAllocations:small.state.allocations.length,
  initializationFailureControls:resultStates,optInBuffers:success.state.allocations.map(x=>x.size),
  encodeTrace:c.trace,bindGroupCountsInitialRepeatResize:[6,6,12],warnings:seenWarnings,
  syntheticBindTimeThrowPropagated:true,syntheticScopeRejectionPropagated:true},null,2));
