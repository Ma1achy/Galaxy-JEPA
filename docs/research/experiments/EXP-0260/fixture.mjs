import fs from 'node:fs';

const prior = JSON.parse(fs.readFileSync(new URL('./report.json', import.meta.url)));
export const size = 448;
export const bands = ['hst.acs.f814w', 'hst.wfc3.f657n', 'hst.wfc3.f555w'];
export const variants = ['stock', 'candidate'];
export const fixtures = [
  { id: 'antennae_merger', name: 'Merger: long tails', timeOrder: 'forward',
    cam: { inclDeg: 26, azDeg: 14, paDeg: 28, zoom: 0.88 } },
  { id: 'rosse_merger_minor', name: 'Merger: minor, a stream', timeOrder: 'reverse',
    cam: { inclDeg: 28, azDeg: 15, paDeg: 10, zoom: 0.96 } },
].map(fixture => {
  const row = prior.rows.find(r => r.name === fixture.name);
  const ends = [0,10,24].map(time => ({ id:'endpoint-'+time,time }));
  const sequence = [...ends.flatMap(endpoint => [
    endpoint, ...[1,2,3].map(rep => ({ ...endpoint, id:endpoint.id+'-repeat-'+rep })),
  ]),
  { id:'excursion', time:8.3 },
  ...[24,0,10].map(time => ({ id:'restore-'+time,time }))];
  return { ...fixture, seed:row.seed, chosen:row.chosen,total:row.total,sequence };
});
