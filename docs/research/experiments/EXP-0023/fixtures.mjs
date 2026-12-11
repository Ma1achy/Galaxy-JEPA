import assert from 'node:assert/strict';

export const sentinel = 0xffffffff;
const row = (sampleId, left, right = left, pool = 0, depth = 200 + sampleId) => (
  { sampleId, left, right, pool, depth }
);
export const fixtures = [
  {
    name: 'cap-one-arrival', caps: [1],
    rows: [0, 1, 2, 3, 4].map((id) => row(id, 0)),
    staged: true, stockWinners: [0, 4], expectedRetained: [1],
  },
  {
    name: 'protected-crossing-all-or-none', caps: [1, 1],
    rows: [
      row(0, -1, 2, 1), row(1, 0, 0, 1), row(2, 0, 0, 1), row(3, 0, 0, 1),
      row(4, 1, 1, 1), row(5, 0, 0, 1), ...[1, 2, 3, 5].map((id) => row(id, 1, 1, 1)),
    ],
    staged: true, crossing: 0, stockCrossing: [true, false], expectedRetained: [0, 1],
  },
  {
    name: 'cap-one-mixed-priority', caps: [1],
    rows: [row(0, 0), row(4, 0, 0, 1)],
    staged: true, stockWinners: [0, 0], expectedRetained: [1],
  },
  {
    name: 'unsaturated-mixed-pools', caps: [2, 2],
    rows: [row(0, 0, 1, 0, 8191), row(1, 0, 0, 1), row(2, 1, 1, 1)],
    staged: true, parity: true, expectedRetained: [2, 2],
  },
  {
    name: 'multi-slot-crossing-with-local-loose-neighbor', caps: [4, 2],
    rows: [
      row(0, -1, 2), row(4, 0), row(7, 0), row(1, 0),
      row(4, 1), row(7, 1), row(2, 1), row(5, 1),
    ],
    crossing: 0, expectedRetained: [3, 2],
  },
  { name: 'mixed-pool-pressure', caps: [4096], n0: 4000, n1: 2000 },
  { name: 'maximum-index-pressure', caps: [4096], n0: 524288, n1: 0, expectedRetained: [4054] },
  { name: 'equal-rank-boundary-underfill', caps: [32], n0: 120, n1: 0, commonSampleId: 4,
    expectedRetained: [0] },
];

// Standalone so the browser can build packed fixtures without sending large JSON inputs.
export function packFixture(f) {
  const n = f.rows?.length ?? f.n0 + f.n1;
  const bounds = new Uint32Array(4 * n);
  const counts = new Uint32Array(2 * f.caps.length);
  const rank = (sampleId) => {
    let h = (Math.imul(sampleId, 747796405) + 2891336453) >>> 0;
    h = Math.imul((h >>> ((h >>> 28) + 4)) ^ h, 277803737) >>> 0;
    return (h ^ (h >>> 22)) & 0xffff;
  };
  for (let idx = 0; idx < n; idx++) {
    const record = f.rows?.[idx];
    const pool = record?.pool ?? Number(idx >= f.n0);
    const q = rank(record?.sampleId ?? f.commonSampleId ?? idx);
    const depth = record?.depth ?? 1 + idx % 8189;
    const left = record?.left ?? 0;
    const right = record?.right ?? 0;
    bounds[4 * idx] = 0x80000000 | (left + 32768);
    bounds[4 * idx + 1] = 0x80000000 | (right + 32768);
    bounds[4 * idx + 2] = (q << 13) | depth;
    bounds[4 * idx + 3] = pool + 1;
    for (let t = Math.max(0, left); t <= Math.min(right, f.caps.length - 1); t++) {
      counts[2 * t + pool]++;
    }
  }
  return { n, bounds, counts };
}

export const depthKey = (depth, idx) => ((Math.min(depth, 8190) << 19) | idx) >>> 0;
const budgets = (cap, countA, countB) => {
  const reserve = Math.min(countB, 1024, cap >> 1);
  const a = Math.min(countA, cap - reserve);
  return [a, Math.min(countB, cap - a, 1024)];
};

// Reference enumerates and sorts actual rows. It does not simulate atomic arrival.
export function oracle(fixture) {
  const { n, bounds, counts } = packFixture(fixture);
  const rank = (idx) => (bounds[4 * idx + 2] >>> 13) & 0xffff;
  const members = Array.from({ length: counts.length }, () => []);
  for (let idx = 0; idx < n; idx++) {
    const pool = bounds[4 * idx + 3] - 1;
    const left = Math.max(0, (bounds[4 * idx] & 0xffff) - 32768);
    const right = Math.min(fixture.caps.length - 1, (bounds[4 * idx + 1] & 0xffff) - 32768);
    for (let tile = left; tile <= right; tile++) members[2 * tile + pool].push(idx);
  }
  const fail = new Uint8Array(n);
  const metadata = members.map((ids, p) => {
    const t = p >> 1;
    const cap = fixture.caps[t];
    const keep = budgets(cap, counts[2 * t], counts[2 * t + 1])[p & 1];
    let upper = 0;
    let cutoff = 0;
    let admitted = [];
    if (cap === 1) {
      const winner = ids.reduce((best, idx) => Math.min(best, depthKey(rank(idx) >>> 3, idx)), sentinel);
      cutoff = keep ? winner : sentinel;
      admitted = cutoff === sentinel ? [] : [cutoff & 0x7ffff];
    } else if (keep && keep === ids.length) {
      cutoff = 65536;
      admitted = ids;
    } else if (keep) {
      upper = Math.min(65536, Math.ceil((keep + Math.max(64, Math.floor(keep / 8))) * 65536 / ids.length));
      const sorted = ids.toSorted((a, b) => rank(a) - rank(b) || a - b);
      cutoff = upper;
      if (rank(sorted[keep]) < upper) {
        const offending = Math.floor(32 * rank(sorted[keep]) / upper);
        cutoff = Math.ceil(offending * upper / 32);
      }
      admitted = sorted.filter((id) => rank(id) < cutoff);
    }
    const admittedSet = new Set(admitted);
    for (const idx of ids) if (!admittedSet.has(idx)) fail[idx] = 1;
    return [upper, keep, cutoff, admitted.length];
  });
  const retained = fixture.caps.map((_cap, tile) => (
    members[2 * tile].concat(members[2 * tile + 1]).filter((idx) => !fail[idx])
      .map((idx) => depthKey(bounds[4 * idx + 2] & 0x1fff, idx)).toSorted((a, b) => a - b)
  ));
  const stockEligible = members.map((ids, p) => {
    const t = p >> 1;
    const k = budgets(fixture.caps[t], counts[2 * t], counts[2 * t + 1])[p & 1];
    if (!k) return 0;
    if (k === ids.length) return k;
    return ids.filter((i) => rank(i) * Math.min(ids.length, 65535) < k * 65536).length;
  });
  if (fixture.expectedRetained) assert.deepEqual(retained.map((rows) => rows.length), fixture.expectedRetained, fixture.name);
  return { counts: Array.from(counts), metadata, retained, stockEligible };
}
