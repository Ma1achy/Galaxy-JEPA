"""Check treatment arm identities and quantify the post-visual conditional contrast."""
import json
from pathlib import Path

import numpy as np

def read(label):
    return np.fromfile("macro-0-"+label+".f32",dtype="<u4").reshape(-1,16)

off,on,dust=map(read,("off","on","dust"))
component=(off[:,3]>>8)&15
assert np.array_equal(dust[component==7],on[component==7])
assert np.array_equal(dust[component!=7],off[component!=7])
assert np.array_equal(off[:,3:],on[:,3:])
j=json.loads(Path("annular-results.json").read_text())
out={}
for band in ("F814W","F657N","F555W"):
    contrast=lambda arm:j["profiles"][arm+"_"+band]["ring_contrasts"]
    diff=np.array(contrast("combined"))-np.array(contrast("dust-only"))
    out[band]={"combined_minus_dust_ring_contrast":diff.tolist(),
       "seventh_centre":j["ring_centres_eq_px"][6],"seventh_legacy":contrast("off")[6],
       "seventh_combined":contrast("combined")[6],"seventh_dust":contrast("dust-only")[6]}
print(json.dumps({"exact_dust_packing_shared_by_treatments":True,
    "dust_only_preserves_all_non_dust_macro_words":True,"combined_minus_dust":out},indent=2))
