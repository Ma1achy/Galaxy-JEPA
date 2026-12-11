"""CPU reference for inherited tile admission and a bounded no-write selection draft."""
from dataclasses import dataclass

WORD_MASK = (1 << 32) - 1
SLOT_MASK = (1 << 19) - 1
DEPTH_MASK = (1 << 13) - 1
NATIVE_TILE_CAP = 4096
RECORD_CAP = 1 << 20
STAGED_CAP = 1 << 20
WORKLIST_CAP = 256

def pcg(value):
    h = (value * 747796405 + 2891336453) & WORD_MASK
    h = (((h >> ((h >> 28) + 4)) ^ h) * 277803737) & WORD_MASK
    return (h ^ (h >> 22)) & WORD_MASK

def cull_word(depth, slot, provenance, seed_id):
    sample = seed_id if provenance >= 2 else slot
    return depth | ((pcg(sample) & 0xffff) << 13)

def budgets(cap, multi, singles):
    reserve = min(singles, 1024, cap >> 1)
    keep_m = min(multi, cap-reserve)
    return keep_m, min(singles, cap-keep_m, 1024)

def passes(rank, count, budget):
    if count <= budget:
        return True
    clipped = min(count, 65535)
    keep = min(budget, clipped)
    return keep != 0 and rank * clipped < keep * 65536

@dataclass(frozen=True)
class Record:
    slot: int
    bounds_z: int
    priority: int

    @property
    def depth(self):
        return self.bounds_z & DEPTH_MASK

    @property
    def rank(self):
        return (self.bounds_z >> 13) & 0xffff

    @property
    def native(self):
        return (min(self.depth,8190) << 19) | self.slot

    @property
    def exchange(self):
        return self.native, self.rank | ((self.priority-1) << 16)

def eligible(records, cap, raw_counts):
    keep = budgets(cap,*raw_counts)
    return tuple(r for r in records
                 if passes(r.rank,raw_counts[r.priority-1],keep[r.priority-1]))

@dataclass(frozen=True)
class Tile:
    cap: int
    native_start: int
    cursor: int
    raw_counts: tuple[int,int]
    observed: tuple[Record,...]

def stage_only(tiles, native_words, active_slots, seed, *, record_cap=RECORD_CAP,
               staged_cap=STAGED_CAP, tile_cap=WORKLIST_CAP):
    """Return a complete validated patch or exact no-write fallback.

    The caller supplies independently walked eligible arrivals. This CPU
    implementation does not re-enact camera projection or overlap tessellation.
    """
    pressure = [(i,t) for i,t in enumerate(tiles) if t.cursor > t.cap]
    if not pressure:
        return "no-pressure", ()
    if (len(pressure)>tile_cap or sum(t.cursor for _,t in pressure)>record_cap or
        sum(t.cap for _,t in pressure)>staged_cap or not 0 < active_slots <= SLOT_MASK+1):
        return "capacity", ()
    spans=[]
    seen_end = 0
    for i,tile in pressure:
        end = min(native_words,tiles[i+1].native_start) if i+1<len(tiles) else native_words
        if not (0 < tile.cap <= NATIVE_TILE_CAP and 0 <= tile.native_start <= end-tile.cap
                and tile.native_start >= seen_end and tile.cursor <= active_slots):
            return "invalid", ()
        seen_end=tile.native_start+tile.cap
        keep = budgets(tile.cap,*tile.raw_counts)
        seen=set()
        eligible_class=[0,0]
        for r in tile.observed:
            if (r.slot in seen or not 0 <= r.slot < active_slots or not 0 <= r.depth <= 8190
                or r.priority not in (1,2) or not 0 <= r.bounds_z < 1<<29):
                return "invalid", ()
            pos=r.priority-1
            if not passes(r.rank,tile.raw_counts[pos],keep[pos]):
                return "invalid", ()
            eligible_class[pos]+=1
            seen.add(r.slot)
        if len(seen)!=tile.cursor or any(n>c for n,c in zip(eligible_class,tile.raw_counts)):
            return "invalid", ()
        # One common capped cursor. Avoid reusing eligibility rank as oversubscription rank.
        winners=sorted(tile.observed,key=lambda r:(pcg(r.slot ^ seed ^ 0x9e3779b9),r.slot))[:tile.cap]
        spans.append((tile.native_start,tuple(sorted(r.native for r in winners))))
    return "ready", tuple(spans)

def commit(stock, result):
    mode, spans = result
    if mode != "ready":
        return stock
    words=list(stock)
    for native_start,replacement in spans:
        words[native_start:native_start+len(replacement)] = replacement
    return tuple(words)
