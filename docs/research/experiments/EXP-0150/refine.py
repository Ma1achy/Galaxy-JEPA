"""Refine exact missed fixed profiles or calibrate a bounded trace-verified root."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from moments import DETAIL, PRIMARY, WAVELENGTHS, measured, phase, points, tint_coefficients

ROOT=Path(__file__).resolve().parent
p=ArgumentParser(description=__doc__)
p.add_argument("--slot",type=int)
p.add_argument("--profile",type=float,action="append")
p.add_argument("--phase-seed",type=int)
p.add_argument("--previous-report",type=Path,default=ROOT/"report.json")
p.add_argument("--texture",type=Path,default=ROOT/"turbulence.npy")
args=p.parse_args()
baseline=json.loads(args.previous_report.read_text())
table=np.load(args.texture)
assert sha256(table.tobytes()).hexdigest()==baseline["inputs"]["cpu_texture_sha256"]
targets=[]
if args.slot is not None:
    assert args.profile is not None
    bank=json.loads((ROOT/"packed-seeds.json").read_text())
    root=next(x for x in bank["hii"] if x["slot"]==args.slot)
    if args.phase_seed is not None:
        assert args.phase_seed==root["phaseSeed"],"live phase must agree with the archived packed control"
    assert root["detailHalf"]==15688
    targets=[({"slot":args.slot,"seed":628,"phase_seed":root["phaseSeed"]},p,None) for p in args.profile]
else:
    for c in baseline["cases"]:
        for d,m in c["scales"].items():
            r=np.asarray(m["methods_budget_error"]["fixed_profile_3_moments"])[PRIMARY]
            if np.any(np.abs(r)>0.01):
                targets.append((c["source"],float(d),r.tolist()))
assert targets
basis=tint_coefficients(WAVELENGTHS)
x,w=points(19,183728,True)
y,wy=points(20,738192,True)
tests=[]
for r,profile,old in targets:
    ph=phase(r["phase_seed"])
    calibration=measured(table,x,w,ph,profile)
    validation=measured(table,y,wy,ph,profile)
    for k in ("positive_moments","signed_moments"):
        calibration[k]=calibration[k].astype(np.float32).astype(np.float64)
    plus=calibration["positive_moments"]@basis
    legacy=calibration["signed_moments"]@basis
    exact=validation["direct"]
    exact_legacy=validation["signed_moments"]@basis
    nominal=(exact/plus-1)[PRIMARY]
    signed=(exact*legacy/plus/exact_legacy-1)[PRIMARY]
    tests.append({"source":r,"packed_detail":DETAIL,"fixed_dimensionless_profile":profile,"previous_budget_error":old,
                  "emission_positive_moments_f32":calibration["positive_moments"].tolist(),
                  "emission_legacy_signed_moments_f32":calibration["signed_moments"].tolist(),
                  "phase_relative_budget_scale_nominal":(1/plus)[PRIMARY].tolist(),
                  "phase_relative_budget_scale_signed_compatibility":(legacy/plus)[PRIMARY].tolist(),
                  "held_nominal_error":nominal.tolist(),
                  "held_legacy_compatibility_error":signed.tolist(),
                  "pass_1_percent_held_nominal":bool(np.all(np.abs(nominal)<=0.01)),
                  "pass_1_percent_held_legacy":bool(np.all(np.abs(signed)<=0.01)),
                  "positive_pdr_tau_sha256_calibration":calibration["pdr_tau_sha256"]})
print(json.dumps({"local_support_q":11.2,"restricted_wavelength_um":WAVELENGTHS[PRIMARY].tolist(),
                  "point_count_calibration":len(x),"point_count_validation":len(y),"runs":tests},allow_nan=False,indent=2))
