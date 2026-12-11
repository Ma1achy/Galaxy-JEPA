"""Test off-anchor midpoint transfer and a compact interpolated compatibility arm."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from quadrature import rendered_midpoint
from textured_cpu import phase
from moments import ANCHORS, MIDPOINTS, PRIMARY, WAVELENGTHS, tint_coefficients

p=ArgumentParser(description=__doc__)
p.add_argument("table_report",type=Path)
p.add_argument("texture",type=Path)
args=p.parse_args()
all_data=json.loads(args.table_report.read_text())
table=np.load(args.texture)
assert sha256(table.tobytes()).hexdigest()==all_data['inputs']['cpu_texture_sha256']
weights=tint_coefficients(WAVELENGTHS)
dirs=([0,0,1],[1,0,0],[0,1,0],[1,-2,1])
rows=[]
def kn(samples,kind,d):
    vals=[samples[str(a)]["calibration"][kind] if str(a) in samples else samples[str(int(a))]["calibration"][kind] for a in ANCHORS]
    return np.stack([np.interp(d,ANCHORS,np.stack(vals)[:,j]) for j in range(3)])

for x in all_data["cases"]:
    if x["source"]["split"]!="held":
        continue
    for d in MIDPOINTS:
        lookup=x["scales"]
        key=str(d)
        f=lookup[key]["calibration"]
        t=lookup[key]["validation"]
        pos_fit=np.asarray(f["positive_moments"],dtype=np.float32).astype(float)@weights
        neg_fit=np.asarray(f["signed_moments"],dtype=np.float32).astype(float)@weights
        pos_test=np.asarray(t["positive_moments"])@weights
        neg_test=np.asarray(t["signed_moments"])@weights
        legacy_gain=neg_fit/pos_fit
        interp_positive=kn(lookup,"positive_moments",d)@weights
        interp_signed=kn(lookup,"signed_moments",d)@weights
        knot_gain=interp_signed/interp_positive
        projected=[]
        for md,q in [(1,7.2),(2,11.2)]:
            for direction in dirs:
                a=rendered_midpoint(table,phase(x["source"]["phase_seed"]),d,direction,md,q,pos_test[PRIMARY])
                project_signed=np.asarray(a["signed"])
                project_floor=np.asarray(a["floor"])
                assert np.all(project_signed>0)
                projected.append({"q_max":q,"present_mode":md,"local_direction":direction,
                                  "legacy_signed_midpoint_total_relative_to_nominal_source":project_signed.tolist(),
                                  "legacy_compat_repair_midpoint_ratio_to_stock":(project_floor*legacy_gain[PRIMARY]/project_signed).tolist(),
                                  "legacy_compat_knot_repair_midpoint_ratio_to_stock":(project_floor*knot_gain[PRIMARY]/project_signed).tolist(),
                                  "physical_nominal_repair_midpoint_ratio_to_nominal":(project_floor/pos_fit[PRIMARY]).tolist(),
                                  "physical_nominal_repair_midpoint_ratio_to_stock":(project_floor/(pos_fit[PRIMARY]*project_signed)).tolist()})
        rows.append({"source":x["source"],"fixed_profile_log2":d,
                     "true_intrinsic_legacy_exact_profile_ratio":(legacy_gain*pos_test/neg_test)[PRIMARY].tolist(),
                     "true_intrinsic_legacy_knot_ratio":(knot_gain*pos_test/neg_test)[PRIMARY].tolist(),
                     "true_intrinsic_nominal_ratio":(pos_test/pos_fit)[PRIMARY].tolist(),
                     "midpoint_views":projected})

s={}
for key in ("true_intrinsic_legacy_exact_profile_ratio","true_intrinsic_legacy_knot_ratio","true_intrinsic_nominal_ratio"):
    a=np.stack([x[key] for x in rows])
    s[key]={"min":a.min(axis=0).tolist(),"max":a.max(axis=0).tolist(),
            "worst_abs_fractional_error":float(np.max(np.abs(a-1.0)))}
for k in rows[0]["midpoint_views"][0]:
    if "ratio" not in k and "relative" not in k:
        continue
    a=np.stack([y[k] for x in rows for y in x["midpoint_views"]])
    s[k]={"min":a.min(axis=0).tolist(),"max":a.max(axis=0).tolist(),
          "worst_abs_fractional_error":float(np.max(np.abs(a-1.0)))}
print(json.dumps({"based_on_report":sha256(args.table_report.read_bytes()).hexdigest(),
                  "fixed_support_q":11.2,"selected_wavelengths_um":WAVELENGTHS[PRIMARY].tolist(),
                  "held_comparison_count":len(rows),"summary":s,"cases":rows},indent=2,allow_nan=False))
