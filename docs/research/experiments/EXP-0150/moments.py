"""Evaluate a compact positive H II spectral budget against independent volume quadrature."""
import argparse
from hashlib import sha256
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np
from scipy.special import gammainc, gammaincinv
from scipy.stats import qmc
from textured_cpu import bake, phase, shell

ROOT=Path(__file__).resolve().parent
DETAIL=float(np.float16(1.32))
R_MAX=sqrt(11.2)
ANCHORS=(3.75,4.75,5.75,6.75,8.0,9.25)
MIDPOINTS=tuple((a+b)/2 for a,b in zip(ANCHORS[:-1],ANCHORS[1:]))
SCALES=sorted((*ANCHORS,*MIDPOINTS))
WAVELENGTHS=np.array([0.19,0.498,0.6567,0.8057,2.10,7.70])
PRIMARY=np.array([2,3])
THRESHOLD=0.01
PHASE_SEED=187329
CALIBRATION=2610
VALIDATION=4742

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def points(power,seed,gaussian):
    a=qmc.Sobol(3,scramble=True,seed=seed).random_base2(power)
    if gaussian:
        r=np.sqrt(2*gammaincinv(1.5,a[:,0]*gammainc(1.5,0.5*R_MAX**2)))
    else:
        r=R_MAX*np.cbrt(a[:,0])
    mu=1-2*a[:,1]
    az=2*pi*a[:,2]
    rr=r*np.sqrt(1-mu**2)
    xyz=np.column_stack((rr*np.cos(az),rr*np.sin(az),r*mu))
    w=np.ones_like(r) if gaussian else np.exp(-0.5*r*r)
    return xyz,w/w.sum()

def selection():
    fixture=json.loads((ROOT/"root-inputs.json").read_text())
    bank=json.loads((ROOT/"packed-seeds.json").read_text())
    known={(x["galaxy_seed"],x["slot"]) for x in fixture}
    assert bank["macroSha256"]==fixture[0]["packed_sha256"]
    candidates=[r for r in bank["hii"] if (628,r["slot"]) not in known]
    ordered=sorted(candidates,key=lambda x:sha256(f'{PHASE_SEED}:{x["phaseSeed"]}'.encode()).digest())[:5]
    out=[{"seed":x["galaxy_seed"],"slot":x["slot"],"phase_seed":x["phase_seed"]}
         for x in fixture]
    out += [{"seed":628,"slot":x["slot"],"phase_seed":x["phaseSeed"]} for x in ordered]
    for i,r in enumerate(out):
        r["split"]="train" if i<4 else "held"
    return out

def tint_coefficients(wavelength):
    # These values follow volumetric-lighting.ts at redshift zero.
    o3=np.exp(-((wavelength-0.498)/0.11)**2)
    uv=np.exp(-((wavelength-0.19)/0.09)**2)
    ha=np.exp(-((wavelength-0.662)/0.13)**2)
    pah=np.exp(-((np.log10(wavelength)-np.log10(5.5))/0.38)**2)
    inner=0.84+0.52*np.maximum(o3,0.75*uv)-0.16*ha
    outer=0.86+0.48*np.maximum(ha,0.85*pah)-0.14*o3
    assert np.all(inner>0) and np.all(outer>0)
    return np.vstack((np.ones_like(inner),inner-1,outer-1))


def measured(table, xyz, w, phase_xyz, size):
    raw,tau,z=shell(table,xyz,phase_xyz,DETAIL,size)
    z=z.astype(np.float64)*0.85
    qi=np.minimum(np.maximum(-z,0),1)
    qo=np.minimum(np.maximum(z,0),1)
    basis=np.column_stack((np.ones(len(z)),qi,qo))
    coeff=tint_coefficients(WAVELENGTHS)
    tint=basis@coeff
    assert np.all(tint>0) and np.all(tau>=0) and np.isfinite(tau).all()
    plus=np.maximum(raw,0.0)
    assert (plus>=0).all() and np.array_equal(plus[raw>=0],raw[raw>=0])
    stock=np.einsum("n,nj->j",w*raw,basis)
    emission=np.einsum("n,nj->j",w*plus,basis)
    direct=np.einsum("n,nb->b",w*plus,tint)
    np.testing.assert_allclose(direct,emission@coeff,atol=2e-14,rtol=2e-14)
    assert np.all(direct>0)
    # Use the actual legacy floored positive shape as reference instead of
    # reviving the earlier d<=1 alteration of already valid source terms.
    return {"positive_moments":emission,"signed_moments":stock,"direct":direct,
            "negative_sample_fraction":float(np.count_nonzero(raw<0)/len(raw)),
            "valid_samples_preserved":True,"optical_depth_not_modified":True,
            "pdr_tau_sha256":sha256(tau.tobytes()).hexdigest()}

def safe_output(cal_b,test_b):
    assert np.all(cal_b>0) and np.all(test_b>0)
    return test_b/cal_b-1.0

def linear_knots(values,x):
    v=np.array(values)
    return np.array([np.interp(x,ANCHORS,v[:,j]) for j in range(v.shape[1])])

def output_number(v):
    if isinstance(v,np.ndarray):
        return v.tolist()
    if isinstance(v,np.floating):
        return float(v)
    raise TypeError(type(v).__name__)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--importance-gaussian",action="store_true")
    p.add_argument("--texel-cache",type=Path,default=ROOT/"turbulence.npy")
    args=p.parse_args()
    if not args.texel_cache.exists():
        np.save(args.texel_cache,bake())
    table=np.load(args.texel_cache)
    a,b= (14,15) if args.quick else (17,18)
    train_examples=selection()[:2] if args.quick else selection()
    cpts,cweight=points(a,CALIBRATION,args.importance_gaussian)
    tpts,tweight=points(b,VALIDATION,args.importance_gaussian)
    coeff=tint_coefficients(WAVELENGTHS)
    cases=[]
    for record in train_examples:
        samples={}
        for d in SCALES:
            ph=phase(record["phase_seed"])
            fitted=measured(table,cpts,cweight,ph,d)
            held=measured(table,tpts,tweight,ph,d)
            samples[d]={"calibration":fitted,"validation":held}
        cases.append({"source":record,"scales":samples})
    global_table={d:np.mean([u["scales"][d]["calibration"]["positive_moments"]
                            for u in cases if u["source"]["split"]=="train"],axis=0) for d in SCALES}
    for row in cases:
        anchor_positive=[row["scales"][d]["calibration"]["positive_moments"] for d in ANCHORS]
        for d,pair in row["scales"].items():
            train=pair["calibration"]
            validation=pair["validation"]
            exact=validation["direct"]
            per_root_m=np.asarray(train["positive_moments"],dtype=np.float32).astype(float)
            per_root=per_root_m@coeff
            scalar=np.asarray([per_root[3]]*len(WAVELENGTHS))
            compact_reference=np.asarray(linear_knots(anchor_positive,d),dtype=np.float32).astype(float)@coeff
            global_reference=np.asarray(global_table[d],dtype=np.float32).astype(float)@coeff
            train_signed=train["signed_moments"]@coeff
            test_signed=validation["signed_moments"]@coeff
            assert np.all(train_signed>0) and np.all(test_signed>0)
            pair["methods_budget_error"]={
                "fixed_profile_3_moments":safe_output(per_root,exact),
                "source_independent_phase_mean_table":safe_output(global_reference,exact),
                "per_root_interpolated_6_scale_knots":safe_output(compact_reference,exact),
                "scalar_calibrated_at_f814w":safe_output(scalar,exact),
                "preserve_legacy_signed_integral":(train_signed/per_root)*exact/test_signed-1.0}
            pair["legacy_signed_budget_relative_to_assigned_color_amplitude"]=test_signed
            pair["compatibility_factor_of_positive_after_floor"]=(train_signed/per_root)
            pair["intrinsic_arbitrary_band_control_max_error"]=float(np.max(np.abs(validation["positive_moments"]@coeff-exact)))
    rows=[]
    for case in cases:
        for d,x in case["scales"].items():
            rows.append((case["source"],d,x))
    summary={}
    for k in next(iter(rows))[2]["methods_budget_error"]:
        query=[(s,d,v) for s,d,v in rows if (k!="source_independent_phase_mean_table" or s["split"]=="held") and
                   (k!="per_root_interpolated_6_scale_knots" or d in MIDPOINTS)]
        if not query:
            continue
        values=np.stack([np.abs(x["methods_budget_error"][k]) for s,d,x in query])
        p_values=values[:,PRIMARY]
        flat=np.unravel_index(np.argmax(p_values),p_values.shape)
        culprit=query[flat[0]]
        all_high=values.max(axis=0)
        summary[k]={"n_source_scale_pairs":len(query),"max_fraction_primary":float(p_values.max()),
                    "q95_fraction_primary":float(np.percentile(p_values,95)),"max_by_band":all_high,
                    "cases_passing_primary_1pct":int(np.all(p_values<=THRESHOLD,axis=1).sum()),
                    "worst_pair":{"seed":culprit[0]["seed"],"slot":culprit[0]["slot"],"scale":culprit[1],
                                  "wavelength_um":float(WAVELENGTHS[PRIMARY[flat[1]]])}}
    out={"pinned_head":(ROOT/"source-head.txt").read_text().strip(),"inputs":{
        "root_hash":digest(ROOT/"root-inputs.json"),"628_macro_hashes":digest(ROOT/"packed-seeds.json"),
        "exp0148_signed_flux_report":digest(ROOT/"exp0148-summary.json"),
        "cpu_texture_sha256":sha256(table.tobytes()).hexdigest()},
        "calibration_qmc":[a,CALIBRATION],"validation_qmc":[b,VALIDATION],"truncated_gaussian_importance_measure":args.importance_gaussian,"selection_hash_seed":PHASE_SEED,
        "wavelengths_um":WAVELENGTHS,"test_primary_wavelengths_um":WAVELENGTHS[PRIMARY],
        "scales_anchors":ANCHORS,"held_scale_midpoints":MIDPOINTS,"one_percent_budget_screen":THRESHOLD,
        "summary":summary,"cases":cases}
    print(json.dumps(out,default=output_number,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
