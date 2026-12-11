"""Recheck the exact EXP-0139 stop independently from browser execution."""
from pathlib import Path
from hashlib import sha256
import json

base=Path(__file__).resolve().parent
raw=(base/'paired.json').read_bytes()
j=json.loads(raw)
assert not j['exact']
assert len(j['pairs'])==0
s=j['snapshots']
assert len(s['stock-a'])==len(s['stock-b'])==10
assert s['stock-a']==s['stock-b']
assert list(s['candidate'])==['orbit']
a=s['stock-a']['orbit']
b=s['candidate']['orbit']
assert a['raster']==b['raster']
assert a['display']==b['display']
assert a['scene']['shape']==b['scene']['shape']
assert a['scene']['sha256']!=b['scene']['sha256']
print(json.dumps({
   'manifest_sha256':sha256(raw).hexdigest(),
   'stock_AA_exact_snapshot_triples':len(s['stock-a']),
   'first_failure':'candidate orbit full linear scene',
   'stock_scene_sha256':a['scene']['sha256'],
   'candidate_scene_sha256':b['scene']['sha256'],
   'candidate_native_raster_and_display_match':True,
   'timing_pairs':0,
},indent=2))
