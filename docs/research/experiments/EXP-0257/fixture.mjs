import fs from 'node:fs';

const prior = JSON.parse(fs.readFileSync(new URL('./report.json', import.meta.url)));
const eps = [1e-4, 1e-5, 1e-6];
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
  const toTime = step => step <= row.chosen ? 10 * step / row.chosen
    : 10 + 14 * (step - row.chosen) / (row.total - row.chosen);
  const ends = [0, 10, 24].map(time => ({ id: 'endpoint-' + time, time }));
  const terminal = row.terminal.map((t, i) => ({ id: 'terminal-' + i, time: toTime(t.midpoint), ...t }));
  const boundary = [[9.999, 'left'], [10.001, 'right']].flatMap(([pivot, tag]) => eps.flatMap(e => [
    { id: tag + '-' + e + '-minus', time: pivot - e, pivot, eps: e },
    { id: tag + '-' + e + '-plus', time: pivot + e, pivot, eps: e },
  ]));
  const samples = [...terminal, ...boundary,
    { id: 'inside-left', time: 9.9995 }, { id: 'inside-right', time: 10.0005 },
    { id: 'normal-left-minus', time: 9.998 - 1e-5 }, { id: 'normal-left-plus', time: 9.998 + 1e-5 },
    { id: 'normal-right-minus', time: 10.002 - 1e-5 }, { id: 'normal-right-plus', time: 10.002 + 1e-5 },
  ].sort((a, b) => fixture.timeOrder === 'forward' ? a.time - b.time : b.time - a.time);
  return { ...fixture, seed: row.seed, chosen: row.chosen, total: row.total,
    sequence: [...ends, { id: 'aa-24', time: 24 }, ...samples,
      ...ends.map(e => ({ ...e, id: 'restore-' + e.time }))] };
});
