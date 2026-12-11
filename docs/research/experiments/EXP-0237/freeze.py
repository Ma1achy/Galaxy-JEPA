"""Verify the complete prepacked CPU confidence chain before preparing a native readback."""
from hashlib import sha256
import json
from pathlib import Path
import sys

p35,hist = map(Path,sys.argv[1:3])
root = Path(__file__).resolve().parent
def checked(directory,name):
    blob = (directory/name).read_bytes()
    h = sha256(blob).hexdigest()
    assert f"{h}  {name}" in (directory/"manifest.sha256").read_text().splitlines()
    return h,blob

pack_hash,raw = checked(p35,"report.json")
spec = json.loads(raw)
assert spec["same_source_discretization_passes"] and not spec["historical_finite_source_equivalence_passes"]
assert spec["historical_head"]=="3f2a2d7e0af91bf6e1849d4056e26efb28f2aeac"
shaders = {}
for f,value in spec["historical_shader_hashes"].items():
    checksum,body = checked(hist,f)
    assert checksum==value
    shaders[f]=checksum
    out = root/f
    if out.exists():
        assert out.read_bytes()==body
    else:
        out.write_bytes(body)

branches = {}
for label,d in spec["branches"].items():
    d0 = d["packed_buffer_sha256"]
    branches[label] = {}
    for f,v in d0.items():
        name = f"{label}-{f}.bin"
        raw_path = p35/"local-inputs"/name
        raw = raw_path.read_bytes()
        assert sha256(raw).hexdigest()==v
        out = root/name
        if out.exists():
            assert out.read_bytes()==raw
        else:
            out.write_bytes(raw)
        branches[label][f] = {"basename":name,"bytes":len(raw),"sha256":v}
    assert d["veil_owners"]==1 and d["maximum_tile_entries"]==331
assert spec["single_shared_veil_sha256"]==sha256((root/"fixed_order-projected.bin").read_bytes()[:80]).hexdigest()
assert spec["single_shared_veil_sha256"]==sha256((root/"crossing-projected.bin").read_bytes()[:80]).hexdigest()
print(json.dumps({"source_rev":spec["historical_head"],"shader_hashes":shaders,"frozen_source_report_sha256":pack_hash,
                  "viewport":[401,401],"views":["crossing","fixed_order"],"buffers":branches,
                  "diagnostic_only":True,"unit_material_rgb":True,"direct_raster_only":True,
                  "run_order":["crossing_A","fixed_order_A","crossing_clear","fixed_order_clear",
                               "crossing_restored","fixed_order_restored"]},indent=2))
