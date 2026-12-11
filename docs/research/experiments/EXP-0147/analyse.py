"""Gate three signed archetype partitions and compare their fixed radial phases."""
from argparse import ArgumentParser
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
p=ArgumentParser(description=__doc__)
p.add_argument("rosse",type=Path)
p.add_argument("previous",type=Path)
p.add_argument("intervals",type=Path)
args=p.parse_args()
def module(name,filepath):
    spec=importlib.util.spec_from_file_location(name,filepath)
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m
    spec.loader.exec_module(m)
    return m

prior=module("radial_attribution",args.intervals)
phase=module("phase_scan",args.rosse/"docs/research/experiments/EXP-0076/phase_scan.py")
man=json.loads((ROOT/"manifest.json").read_text())
old=json.loads((args.previous/"manifest.json").read_text())
for key in ["side","camera","sceneArcsecPerHr","scenePixelArcsec","filters"]:
    assert man[key]==old[key],key
assert man["adapter"]["vendor"]=="apple" and man["adapter"]["architecture"]=="metal-3"
size=man["side"]
center=(size-1)/2
pix=man["scenePixelArcsec"]
rad=[np.arange(size)-center]*2
yy,xx=np.meshgrid(*rad,indexing="ij")
c=np.cos(np.deg2rad(man["camera"]["inclDeg"]))
disk_r=pix*np.hypot(yy/c,xx)
xy=phase.synthetic_xy(phase.DISK_X,phase.DISK_Y,(center,center),pix)
wedge=~((phase.PHI>=np.deg2rad(70))&(phase.PHI<np.deg2rad(124)))[None,:]
NAMES=("point","cluster","hii")


def read(path,digest):
    assert prior.digest(path)==digest,path
    output=np.fromfile(path,dtype="<f4").reshape(3,size,size)
    assert np.isfinite(output).all(),path
    return output


def common_profiles(maps, mask):
    result={}
    for key,arr in maps.items():
        f,m=phase.analysis_image(arr,np.isfinite(arr),phase.FWHM,pix)
        pol,valid=phase.polar(f,m,xy)
        assert np.all(valid)
        result[key]=prior.stage_phase(phase,pol,valid&mask)
    return result


def qwidth(row):
    return [(x["adjacent_winding_q10_q50_q90"][2]-x["adjacent_winding_q10_q50_q90"][0]
              if x.get("adjacent_winding_q10_q50_q90") else None) for x in row["strata"]] if row else None


results={}
for seed in (7,628,941):
    s=str(seed)
    file=ROOT/"control"/f"{seed}.f32"
    captured=read(file,man["captures"]["control"][s])
    assert man["captures"]["control"][s]==old["captures"]["control"][s],seed
    assert captured[0].tobytes()==captured[1].tobytes()==captured[2].tobytes()
    full=captured[0].astype(float)
    normalize=np.abs(full).sum()
    dims={}
    maps={"full":full}
    diffuse=read(args.previous/"probe"/f"{seed}.f32",old["captures"]["probe"][s])
    assert diffuse[0].tobytes()==captured[0].tobytes()
    maps["diffuse"]=diffuse[1].astype(float)
    maps["not_diffuse"]=diffuse[2].astype(float)
    for family in NAMES:
        arr=read(ROOT/family/f"{seed}.f32",man["captures"][family][s])
        assert arr[0].tobytes()==captured[0].tobytes(),family
        target,others=arr[1:].astype(float)
        if family!="hii":
            assert (target>=0.0).all(),family
        resid=target+others-full
        rel=np.abs(resid).sum()/normalize
        assert rel<=2e-6,(seed,family,rel)
        maps[family]=target
        maps[f"without_{family}"]=others
        strata=[]
        for lo,hi in phase.STRATA:
            keep=(disk_r>=lo)&(disk_r<hi)
            strata.append({"low_high_arcsec":[lo,hi],"signed_flux_fraction":float(target[keep].sum()/full[keep].sum())})
        dims[family]={"full_X_byte_exact":True,"relative_l1_signed_additivity":float(rel),"peak_abs_additivity_residual":float(np.abs(resid).max()),
                      "raw_signed_fraction":float(target.sum()/full.sum()),
                      "negative_target_pixel_count":int((target<0).sum()),
                      "negative_target_abs_flux_relative_to_full":float(-target[target<0].sum()/normalize),
                      "projected_annular_fractions":strata}
    other=maps["not_diffuse"]-maps["point"]-maps["cluster"]-maps["hii"]
    maps["outside_four_direct_families"]=other
    intervals={}
    for support,mask in [("nominal",np.ones_like(phase.DISK_X,dtype=bool)),("wedge",wedge)]:
        readout=common_profiles(maps,mask)
        finite={name:np.isfinite(prior.ax_decode(measurement)[0]) for name,measurement in readout.items()}
        width={}
        common_count={}
        comparisons={}
        for label in (*NAMES,"diffuse","outside_four_direct_families"):
            complement=f"without_{label}"
            if label=="diffuse":
                complement="not_diffuse"
            requested=("full",label,complement) if complement in readout else ("full",label)
            common=np.logical_and.reduce([finite[name] for name in requested])
            width[label]={name:qwidth(prior.bins(phase,*prior.ax_decode(readout[name]),common)) for name in requested}
            common_count[label]=int(common.sum())
            comparisons[label]={f"full->{name}":prior.paired_stage(phase,readout["full"],readout[name],common) for name in requested if name!="full"}
        intervals[support]={"slope_widths_rad_per_logR_by_pair":width,"common_radii_by_pair":common_count,
                            "signed_phase_delta_after_inner_offset":comparisons}
    results[s]={"arms":dims,"phase":intervals,
                "signed_outside_four_direct_families_fraction":float(other.sum()/full.sum()),
                "negative_outside_four_direct_families_fraction":float(-other[other<0].sum()/normalize)}
print(json.dumps({"capture_manifest":man,"phase_evaluator_sha256":prior.digest(args.rosse/"docs/research/experiments/EXP-0076/phase_scan.py"),
                  "interval_implementation_sha256":prior.digest(args.intervals),
                  "scopes":{"point":"point-star archetype, including its explicit 2D point branch",
                            "cluster":"star-cluster archetype",
                            "hii":"direct H II archetype, with local in-scattered term retained in remainder",
                            "diffuse":"archived aggregate diffuse stellar from signed EXP-0146"},
                  "results":results},indent=2,allow_nan=False))
