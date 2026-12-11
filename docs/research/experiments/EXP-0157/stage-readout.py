from pathlib import Path
root=Path(__file__).resolve().parent
s=(root/'runner-floor.mjs').read_text()
s=s.replace("const points = load('trace-pixels.json');","const points = load('trace-pixels.json');\nconst bank = load('packed-seeds.json');\nconst witness = load('floor-attribution.json');\nconst approved = new Map(bank.hii.map(s=>[s.slot,s]));")
s=s.replace('            packedSeed:packed[15],', '''            packedSeed:packed[15],
            projectedPhaseSeed:projected[15],
            projectedProfileCode:projected[19]>>>24,
            mainProfileLog2:(projected[19]>>>24)/16,
            fallbackProfileLog2:Math.min(Math.fround(5.4),(projected[19]>>>24)/16),''')
a=s.index('  const originalConvex =')
b=s.index('  assert.deepEqual(errors,[]);',a)
s=s[:a]+'''  const zoom='5',slot=3106;
  const fixture=original.cases[zoom];
  const expectedRoot=approved.get(slot);
  assert(fixture&&points[zoom]&&expectedRoot);
  await page.evaluate(camera => window.__galaxyViewer.setCamera(camera),fixture.camera);
  await capture(null,0,[]);
  const px=points[zoom];
  const nominalCfg={mode:0,root:original.root,expectedFade:fixture.captures.nominal.witness.expectedFade};
  const familyCfg={mode:1,root:original.root,expectedFade:fixture.captures['family-off'].witness.expectedFade};
  const nominal=await capture(nominalCfg,0,px);
  assert.equal(nominal.sha256,fixture.captures.nominal.sha256,zoom+' stock hash');
  assert.deepEqual(nominal.raw,fixture.captures.nominal.trace);
  const parentRemoved=await capture(familyCfg,0,px);
  assert.equal(parentRemoved.sha256,fixture.captures['family-off'].sha256,zoom+' parent-removal hash');
  assert.deepEqual(parentRemoved.raw,fixture.captures['family-off'].trace,zoom+' parent-removal signed samples');
  const traced=await capture(familyCfg,1,px);
  assert.equal(traced.sha256,parentRemoved.sha256,zoom+' profile trace changes normal output');
  assert.deepEqual(traced.raw.map(p=>[p.emission.slice(0,3),p.transmission.slice(0,3)]),
                   parentRemoved.raw.map(p=>[p.emission.slice(0,3),p.transmission.slice(0,3)]));
  const record=traced.sources.find(x=>x.id===slot);
  const existing=witness.cases[zoom].rays.sources.find(x=>x.id===slot);
  assert(record&&existing);
  assert.equal(record.packedSeed,expectedRoot.seedId);
  assert.equal(record.packedSeed,existing.packedSeed);
  assert.equal(record.packedArchetype,2);
  assert.equal(record.projectedArchetype,2);
  assert.equal(record.microDetailHalf,15688);
  assert.equal(record.projectedPhaseSeed,expectedRoot.phaseSeed);
  assert.deepEqual(record.projectedFlux,existing.projectedFlux);
  assert(record.mainProfileLog2>0&&record.projectedFlux.every(f=>f>0));
  const restored=await capture(familyCfg,0,px);
  assert.equal(restored.sha256,parentRemoved.sha256);
  assert.deepEqual(restored.raw,parentRemoved.raw);
  out.cases[zoom]={stock_sha256:nominal.sha256,parent_removed_sha256:parentRemoved.sha256,
                  restored_sha256:restored.sha256, slot:record, fixed_camera:fixture.camera,
                  observed_negative_pixel_count:px.filter((_,i)=>traced.raw[i].transmission[3]===slot+1).length};
''' + s[b:]
s=s.replace("'floor-attribution.json'),JSON.stringify(out,null,2)","'profile-readout.json'),JSON.stringify(out,null,2)")
(root/'runner.mjs').write_text(s)
