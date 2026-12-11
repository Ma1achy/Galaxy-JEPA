// Experimental exchange for pinned clean-stock selectors.
// The clean collector uses the physical slot as its sample identifier.
const OVERFLOW_SLOT_MASK: u32 = 0x7ffffu;
const OVERFLOW_RANK_MASK: u32 = 0xffffu;
const OVERFLOW_MAX_DEPTH: u32 = 8190u;
const OVERFLOW_RANK_POOL_MASK: u32 = 0x1ffffu;

fn pack_overflow_record(depth: u32, slot: u32, rank: u32, pool: u32, sample_id: u32) -> vec2<u32> {
  if (depth > OVERFLOW_MAX_DEPTH || slot > OVERFLOW_SLOT_MASK ||
      rank > OVERFLOW_RANK_MASK || pool > 1u || sample_id != slot) {
    return vec2<u32>(0xffffffffu);
  }
  return vec2<u32>((depth << 19u) | slot, rank | (pool << 16u));
}

fn valid_overflow_record(word: vec2<u32>) -> bool {
  return word.x >> 19u <= OVERFLOW_MAX_DEPTH && word.y <= OVERFLOW_RANK_POOL_MASK;
}

fn overflow_slot(word: vec2<u32>) -> u32 {
  return word.x & OVERFLOW_SLOT_MASK;
}

fn overflow_rank(word: vec2<u32>) -> u32 {
  return word.y & OVERFLOW_RANK_MASK;
}

fn overflow_pool(word: vec2<u32>) -> u32 {
  return word.y >> 16u;
}
