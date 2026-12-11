"""Host layout and signed term parser for the detached EXP-0312 observer."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import struct

MAX_TILES = 13
MAX_RAYS = 108
MAX_EVENTS = 95_736
MAX_SLOTS = 524_288
MAX_ARENA_WORDS = 33_554_432
PLAN_BYTES = 32 + 32*MAX_TILES + 16*MAX_RAYS
EVENT = struct.Struct("<I15f")
TERMINAL = struct.Struct("<8f")
RGB_WORDS = struct.Struct("<3f")
OPAQUE = struct.unpack("<f", struct.pack("<f", 0.0015))[0]
MIN_UPDATE_TAU = struct.unpack("<f", struct.pack("<f", 1e-5))[0]
PRE_FLIGHT_HASH = "172840249e18a030528038e9740c0be44fdff1b3b3b669a63cd692bb217ad1f6"


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


@dataclass(frozen=True)
class Ray:
    x: int
    y: int
    lane: int
    first_event: int
    count: int


@dataclass(frozen=True)
class Tile:
    index: int
    x: int
    y: int
    first_ray: int
    ray_count: int
    offset: int
    count: int


@dataclass(frozen=True)
class Plan:
    side: int
    active_slots: int
    tiles: tuple[Tile, ...]
    rays: tuple[Ray, ...]
    event_count: int

    def pack(self):
        data = bytearray(PLAN_BYTES)
        struct.pack_into("<8I", data, 0, self.side, self.side, len(self.tiles),
                         len(self.rays), self.event_count, self.active_slots, 0, 0)
        for index, tile in enumerate(self.tiles):
            struct.pack_into("<8I", data, 32+32*index, tile.x, tile.y, tile.first_ray,
                             tile.ray_count, tile.offset, tile.count, 0, 0)
        for index, ray in enumerate(self.rays):
            struct.pack_into("<4I", data, 32+32*MAX_TILES+16*index, ray.lane,
                             ray.first_event, ray.count, 0)
        return bytes(data)


def tile_census(side, active_slots, words):
    require(type(side) is int and side in (448, 1344), "Unsupported viewport")
    require(type(active_slots) is int and 0 < active_slots <= MAX_SLOTS, "Invalid active slot count")
    count = (side//16)**2
    require(len(words)==5*count*4, "Wrong native census byte length")
    values = struct.unpack(f"<{5*count}I", words)
    return count, values


def budget(cap, multi, single):
    reserve = min(single, 1024, cap//2)
    keep_multi = min(multi, cap-reserve)
    return keep_multi, min(single, cap-keep_multi, 1024)


def build_plan(side, active_slots, native_census, requested, arena_words=MAX_ARENA_WORDS):
    count, values = tile_census(side,active_slots,native_census)
    require(type(arena_words) is int and 0 < arena_words <= MAX_ARENA_WORDS,
            "Invalid arena allocation length")
    require(0 < len(requested) <= MAX_RAYS,"Ray capacity exceeded")
    require(len(set(requested))==len(requested),"Duplicate requested ray")
    across = side//16
    groups = {}
    for x,y in requested:
        require(type(x) is int and type(y) is int and 0<=x<side and 0<=y<side,
                "Invalid requested ray coordinates")
        t=(y//16)*across+x//16
        groups.setdefault(t, []).append((16*(y%16)+x%16, x, y))
    require(len(groups)<=MAX_TILES,"Tile capacity exceeded")
    tiles,rays=[],[]
    event_count=0
    previous_end=0
    for t, group in sorted(groups.items()):
        multi,single=values[2*t:2*t+2]
        packed=values[2*count+t]
        cap,kept=packed&8191,packed>>13
        cursor,offset=values[3*count+t],values[4*count+t]
        end=values[4*count+t+1] if t+1<count else arena_words
        require(0<kept==cursor==multi+single<=active_slots and kept<=cap<=4096 and
                budget(cap,multi,single)==(multi,single),"Incomplete or thinned native tile")
        require(previous_end<=offset and offset+cap<=min(end,arena_words),"Native arena span overflow or overlap")
        previous_end=offset+cap
        tiles.append(Tile(t,t%across,t//across,len(rays),len(group),offset,kept))
        for lane,x,y in sorted(group):
            require(event_count+kept<=MAX_EVENTS,"Event capacity exceeded")
            rays.append(Ray(x,y,lane,event_count,kept))
            event_count+=kept
    return Plan(side,active_slots,tuple(tiles),tuple(rays),event_count)


def parse_plan(raw, native_census, arena_words=MAX_ARENA_WORDS):
    require(len(raw)==PLAN_BYTES,"Wrong uniform byte length")
    side,height,n_tiles,n_rays,_,active_slots,p0,p1=struct.unpack_from("<8I", raw)
    require(side==height and 0<n_tiles<=MAX_TILES and 0<n_rays<=MAX_RAYS and p0==p1==0,
            "Malformed plan header")
    addresses=[]
    expected_first=0
    for index in range(n_tiles):
        x,y,first,n,_,_,_,_=struct.unpack_from("<8I",raw,32+32*index)
        require(first==expected_first and n>0 and n<=n_rays-first,"Malformed ray partition")
        for j in range(first,first+n):
            lane,_,_,_=struct.unpack_from("<4I",raw,32+32*MAX_TILES+16*j)
            require(lane<256,"Malformed local ray lane")
            addresses.append((16*x+lane%16,16*y+lane//16))
        expected_first+=n
    require(expected_first==n_rays,"Incomplete ray partition")
    plan=build_plan(side,active_slots,native_census,addresses,arena_words)
    require(plan.pack()==raw,"Uniform differs from canonical guarded addressing")
    return plan


def validate_memberships(plan, native_spans):
    require(set(native_spans)=={t.index for t in plan.tiles},"Selected native tile set differs")
    output={}
    for tile in plan.tiles:
        raw=native_spans[tile.index]
        require(len(raw)==4*tile.count,"Wrong selected native tile byte length")
        words=struct.unpack(f"<{tile.count}I",raw)
        slots=[w&0x7ffff for w in words]
        require(all(s<plan.active_slots for s in slots) and all(w>>19<=8190 for w in words)
                and all(a<b for a,b in zip(words,words[1:])) and len(set(slots))==len(slots),
                "Invalid packed sort order, depth or duplicate slot")
        output[tile.index]=words
    return output


@dataclass(frozen=True)
class Event:
    flags: int
    q: float
    limit: float
    delta_tau: float
    source: tuple[float, ...]
    interior: tuple[float, ...]
    delivered: tuple[float, ...]
    incoming: tuple[float, ...]


def event_at(trace, rank):
    offset=rank*EVENT.size
    fields=EVENT.unpack_from(trace,offset)
    flags=fields[0]
    if flags==0:
        require(trace[offset:offset+EVENT.size]==bytes(EVENT.size),"Nonzero data in untouched row")
        return None
    require(flags&~31==0 and 1<=flags&15<=10 and
            (flags&16==0 or flags&15 in (4,5)),"Unknown state or clear-gate flag")
    require(all(isfinite(v) for v in fields[1:]),"Nonfinite event payload")
    q,limit,tau=fields[1:4]
    require(q>=0 and limit>=0 and 0<=tau<=18,"Invalid support or optical depth")
    require(tau==0 or ((flags & 15) in (8,9) and tau>MIN_UPDATE_TAU),
            "An event outside the native opacity branch recorded positive depth")
    result=Event(flags,q,limit,tau,fields[4:7],fields[8:11],fields[12:15],
                 (fields[7],fields[11],fields[15]))
    require(all(0<=x<=1 for x in result.incoming),"Invalid pre-source transmittance")
    if flags&15 in (1,2,3,4,5,10):
        require(not any((*result.source,*result.interior,*result.delivered,tau)),
                "A rejected source recorded a contribution")
    if flags&15 in (1,3):
        require(q>limit,"Geometric rejection inside support")
    if flags&15 in (4,5,6,7,8,9,10):
        require(q<=limit,"Reached shading outside support")
    return result


def parse_observation(plan, trace, terminals, stock_terminals, native_spans):
    membership=validate_memberships(plan,native_spans)
    require(len(trace)==plan.event_count*EVENT.size,"Wrong event buffer byte length")
    require(len(terminals)==len(plan.rays)*TERMINAL.size and terminals==stock_terminals,
            "Detached and stock terminal bytes differ")
    output=[]
    global_error=[[],[],[]]
    global_absolute=[[],[],[]]
    for tile in plan.tiles:
        for ray_index in range(tile.first_ray,tile.first_ray+tile.ray_count):
            ray=plan.rays[ray_index]
            term=TERMINAL.unpack_from(terminals,TERMINAL.size*ray_index)
            require(all(isfinite(x) for x in term) and all(0<=v<=1 for v in term[4:7]) and
                    term[3]>=0 and term[7]>=0,"Invalid terminal words")
            entries=[]
            previous=(1.,1.,1.)
            previous_tau=0.
            hits=0
            gap=False
            for rank, word in enumerate(membership[tile.index]):
                event=event_at(trace,ray.first_event+rank)
                if event is None:
                    gap=True
                    continue
                require(not gap,"Trace has a visited row after the termination suffix")
                if previous_tau==0:
                    require(RGB_WORDS.pack(*event.incoming)==RGB_WORDS.pack(*previous),
                            "Foreground transmission changed after a zero-tau event or at ray entry")
                else:
                    require(all(a<=b for a,b in zip(event.incoming,previous)),
                            "Foreground transmission order violation")
                for self_term, foreground, observed in zip(event.interior,event.incoming,event.delivered):
                    transported=self_term*foreground
                    require(abs(transported-observed)<=3e-7*max(abs(transported),abs(observed))+1e-37,
                            "Recorded received term differs from signed foreground product")
                previous=event.incoming
                previous_tau=event.delta_tau
                hits+=int(6 <= (event.flags & 15) <= 10)
                entries.append((word,event))
            require(not gap or (entries and max(term[4:7])<=OPAQUE),"Unexpected unvisited suffix")
            if previous_tau==0:
                require(RGB_WORDS.pack(*term[4:7])==RGB_WORDS.pack(*previous),
                        "Terminal transmission changed after a zero-tau event or at ray entry")
            else:
                require(all(a<=b for a,b in zip(term[4:7],previous)),"Terminal transmission increases")
            require(term[7]==hits,"Terminal overdraw differs from counted events")
            terms=[tuple(event.delivered)+(event.delta_tau,) for _,event in entries]
            n=len(terms)
            u=2.**-24
            gamma=(n+4)*u/(1-(n+4)*u)
            for band in range(4):
                vals=[e[band] for e in terms]
                residual=abs(fsum(vals)-term[band])
                absolute=fsum(abs(v) for v in vals)
                require(residual<=gamma*absolute+1e-37,
                        "Signed contribution or optical depth exceeds summation closure")
                if band<3:
                    global_error[band].append(residual)
                    global_absolute[band].append(absolute)
            output.append(entries)
    for error,absolute in zip(global_error,global_absolute):
        require(fsum(error)<=2e-6*fsum(absolute)+1e-37,"Global signed RGB closure exceeds 2e-6")
    return output


def write_plan(preflight_path, root, side, output):
    preflight_raw=preflight_path.read_bytes()
    require(sha256(preflight_raw).hexdigest()==PRE_FLIGHT_HASH,"EXP-0308 preflight digest differs")
    preflight=json.loads(preflight_raw)
    report=json.loads((root/"result.json").read_text())
    require(report["runnerComplete"] and not report["errors"] and report["size"]==side,
            "Wrong or incomplete capture")
    off,= [f for f in report["frames"] if f["tag"]=="off"]
    require(all(off[k]==v for k,v in preflight["off_manifests"][str(side)].items()),
            "Pinned EXP-0308 state differs")
    native=(root/off["censusFile"]).read_bytes()
    require(sha256(native).hexdigest()==off["metaHash"],"Native census mismatch")
    requested=[tuple(p["xy"]) for item in preflight["cohort"] if item["strict_common_supported"]
               for p in ([item["low"]] if side==448 else item["fine"])]
    plan=build_plan(side,off["activeSlots"],native,requested)
    require(parse_plan(plan.pack(),native)==plan,"Plan does not round-trip")
    expected=preflight["bounds_by_resolution"][str(side)]
    require(len(plan.tiles)==expected["tiles"] and len(plan.rays)==expected["rays"] and
            plan.event_count==expected["trace_rows"],"Plan sizing differs from EXP-0308")
    output.mkdir(parents=True,exist_ok=True)
    encoded=plan.pack()
    (output/f"plan-{side}.u32").write_bytes(encoded)
    meta={**asdict(plan),"uniform_sha256":sha256(encoded).hexdigest(),
          "sizing":{"uniform_bytes":len(encoded),"event_bytes":plan.event_count*EVENT.size,
                    "terminal_bytes":len(plan.rays)*TERMINAL.size}}
    (output/f"plan-{side}.json").write_text(json.dumps(meta,indent=2)+"\n")
    return meta["sizing"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preflight",type=Path)
    parser.add_argument("capture",type=Path)
    parser.add_argument("side",type=int,choices=[448,1344])
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    print(json.dumps(write_plan(a.preflight,a.capture,a.side,a.output)))


if __name__=="__main__":
    main()
