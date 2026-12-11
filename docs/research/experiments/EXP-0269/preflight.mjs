export const MASK = 0x1fff;
const HARD_CAP = 4096;

export function preflight(layout, metadata, limits = {}) {
  const { width, height, activeSlots, nativePairs } = layout;
  const maxTiles = limits.tiles ?? 256;
  const maxRecords = limits.records ?? (1 << 20);
  const maxStaged = limits.staged ?? (1 << 20);
  const screenTiles = width * height;
  if (![width, height, activeSlots, nativePairs].every(Number.isInteger) ||
      width < 1 || height < 1 || screenTiles > 65536 || activeSlots < 0 || activeSlots > 0x80000 ||
      nativePairs < 1 || nativePairs > 1 << 25) {
    return { kind:'unsupported' };
  }
  if (metadata.length !== 5 * screenTiles) return { kind:'invalid', reason:'census-size' };

  const markers = new Uint32Array(screenTiles);
  const descriptors = [];
  let recordCount = 0, stagedWords = 0;
  for (let tile=0;tile<screenTiles;tile++) {
    const rawMulti = metadata[2*tile];
    const rawSingle = metadata[2*tile+1];
    const capWord = metadata[2*screenTiles+tile];
    const capacity = capWord & MASK;
    const accepted = capWord >>> 13;
    const cursor = metadata[3*screenTiles+tile];
    const offset = metadata[4*screenTiles+tile];
    const limit = tile+1 === screenTiles ? nativePairs : Math.min(metadata[4*screenTiles+tile+1],nativePairs);
    if (rawMulti + rawSingle > activeSlots || cursor > rawMulti + rawSingle ||
        accepted !== Math.min(cursor, capacity) || capacity > HARD_CAP ||
        offset > limit || capacity > limit-offset || (cursor > capacity && capacity === 0)) {
      return { kind:'invalid', reason:'native-metadata', tile };
    }
    if (cursor <= capacity) continue;
    if (descriptors.length === maxTiles || recordCount + cursor > maxRecords || stagedWords + capacity > maxStaged) {
      return { kind:'cap-ineligible', tile, recordCount, stagedWords };
    }
    descriptors.push({tile,capacity,cursor,rawMulti,rawSingle,first:recordCount});
    recordCount += cursor;
    stagedWords += capacity;
    markers[tile] = descriptors.length;
  }
  if (!descriptors.length) return { kind:'no-pressure' };
  const words=Uint32Array.from(descriptors.flatMap(d=>[d.first,d.cursor,d.capacity,d.rawMulti,d.rawSingle]));
  return {kind:'ready', descriptors, words, markers, recordCount, stagedWords};
}

export function checkRecords(plan, bounds, counts, records) {
  if (records.length !== 2*plan.recordCount || counts.length !== 2*plan.descriptors.length) {
    return {kind:'invalid', reason:'output-size'};
  }
  const output = [];
  for (const [i,tile] of plan.descriptors.entries()) {
    if (counts[2*i]!==tile.cursor || counts[2*i+1]!==0) {
      return {kind:'invalid', reason:'collector-census', tile:tile.tile, observed:counts[2*i], flags:counts[2*i+1]};
    }
    const seen=new Set();
    const decoded=[];
    for (let j=tile.first;j<tile.first+tile.cursor;j++) {
      const entry=records[2*j];
      const id=entry & 0x7ffff;
      const depth=entry >>> 19;
      const rankPool=records[2*j+1];
      const y=bounds[4*id+2];
      const priority=bounds[4*id+3] & 3;
      if (seen.has(id)) return {kind:'invalid',reason:'duplicate',tile:tile.tile,slot:id};
      if (4*id+3>=bounds.length || depth>8190 || depth!==(y & MASK) || priority<1 || priority>2 ||
          rankPool!==(((y >>> 13) & 0xffff) | ((priority-1) << 16))) {
        return {kind:'invalid',reason:'packed-record',tile:tile.tile,slot:id};
      }
      seen.add(id);
      decoded.push([entry,rankPool]);
    }
    decoded.sort(([a],[b])=>(a & 0x7ffff)-(b & 0x7ffff));
    output.push({tile:tile.tile, records:decoded});
  }
  return {kind:'observed', tiles:output};
}
