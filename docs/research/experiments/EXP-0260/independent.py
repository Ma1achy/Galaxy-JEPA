"""Independent checksum and per-tile identity replay, using only Python stdlib."""
from array import array
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys

src = Path(sys.argv[1])
data = json.loads((src/"capture.json").read_text())
size = data["size"]
tiles_per_axis = size//16
tiles = tiles_per_axis**2
assert sys.byteorder == "little"
scenes = {}
counts = Counter()

for cap in data["captures"]:
    for shot in cap["samples"]:
        sp = (src/shot["membership"]["file"]).read_bytes()
        im = (src/shot["file"]).read_bytes()
        assert sha256(sp).hexdigest() == shot["membership"]["sha256"]
        assert sha256(im).hexdigest() == shot["sha256"]
        assert len(im) == 3*size*size*4
        words = array('I')
        words.frombytes(sp)
        assert words.itemsize == 4 and len(words) == shot["membership"]["words"]
        survivors = []
        offset = 2*tiles
        for t in range(tiles):
            start,n = words[2*t:2*t+2]
            assert start == offset and n <= 4096
            offset += n
            tile = words[start:offset]
            assert all(a < b for a,b in zip(tile,tile[1:]))
            slots = set(v & 0x7ffff for v in tile)
            assert len(slots) == n
            survivors.append((tuple(tile), slots))
        assert offset == len(words) == 2*tiles+shot["pressure"]["totalKept"]
        scenes[cap["scene"],cap["variant"],shot["id"]] = (shot, survivors, im)
        counts["frames"] += 1
        counts["pressure_frames"] += bool(shot["pressure"]["overDemandTiles"])
        counts["race_risk_frames"] += bool(shot["pressure"]["capRaceRiskTiles"])
        counts["max_race_risk_tiles"] = max(counts["max_race_risk_tiles"],shot["pressure"]["capRaceRiskTiles"])

pairs = []
for (scene,variant,sample),(a, ap, ai) in scenes.items():
    if sample not in ("endpoint-0","endpoint-10","endpoint-24"):
        continue
    t = sample[9:]
    requested = [(variant,sample+"-repeat-"+str(j)) for j in range(1,4)] + [(variant,"restore-"+t)]
    if variant == "stock":
        requested.append(("candidate",sample))
    for v,k in requested:
        b,bp,bi = scenes[scene,v,k]
        pd = {t for t in range(tiles) if ap[t][0] != bp[t][0]}
        sd = {t for t in range(tiles) if ap[t][1] != bp[t][1]}
        diff = set()
        if ai != bi:
            for i,(x,y) in enumerate(zip(memoryview(ai).cast('I'),memoryview(bi).cast('I'))):
                if x != y:
                    px = i%(size*size)
                    diff.add((px//size//16)*tiles_per_axis+(px%size//16))
        counts["pairs"] += 1
        counts["same_raster_hash"] += ai == bi
        counts["same_packed_hash"] += not pd
        counts["same_slot_membership"] += not sd
        counts["same_macro"] += a["macroHash"] == b["macroHash"]
        counts["same_metadata"] += a["pressure"]["metadataHash"] == b["pressure"]["metadataHash"]
        counts["raster_change_fully_matches_member_delta"] += bool(diff) and diff == sd
        counts["raster_change_covered_by_member_delta"] += bool(diff) and diff <= sd
        counts["raster_changed_despite_matching_members"] += bool(diff) and not sd
        pairs.append([scene,variant,sample,v,k,sorted(pd),sorted(sd),sorted(diff)])

print(json.dumps(dict(counts=counts,pairs=pairs),indent=2))
