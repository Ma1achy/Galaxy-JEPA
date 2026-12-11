"""Gate and measure a native additive F814W attribution against EXP-0080."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from radial_attribution import ax_decode, bins, digest, module, paired_stage, stage_phase

parser=ArgumentParser(description=__doc__)
parser.add_argument("rosse",type=Path)
parser.add_argument("control_directory",type=Path)
parser.add_argument("seed",type=int)
parser.add_argument("probe_rgb_f32",type=Path)
parser.add_argument("probe_sha256")
parser.add_argument("--diagnose-clamped",action="store_true")
parser.add_argument("--scope",choices=("diffuse_archetype","diffuse_disc"),required=True)
args=parser.parse_args()
exp=args.rosse/"docs/research/experiments"
p=module("phase_scan",exp/"EXP-0076/phase_scan.py")
m=json.loads((args.control_directory/"manifest.json").read_text())
assert m["camera"]["inclDeg"]==22 and m["camera"]["paDeg"]==0 and m["camera"]["persp"]==0
assert len(set(m["filters"]))==1 and m["filters"][0]=="hst.acs.f814w"
side=m["side"]
basefile=args.control_directory/"control"/f"{args.seed}.f32"
base_sha=digest(basefile)
assert base_sha==m["captures"]["control"][str(args.seed)]
probe_sha=digest(args.probe_rgb_f32)
assert probe_sha==args.probe_sha256
untouched=np.fromfile(basefile,dtype="<f4").reshape(3,side,side)
planes=np.fromfile(args.probe_rgb_f32,dtype="<f4").reshape(3,side,side)
assert np.isfinite(planes).all()
assert np.array_equal(untouched[0],untouched[1]) and np.array_equal(untouched[0],untouched[2])
assert planes[0].tobytes()==untouched[0].tobytes(),"non-exact disabled/full X"
assert (planes[1]>=0).all(),"selected diffuse emission should be nonnegative"
raw=planes.astype(float)
delta=raw[1]+raw[2]-raw[0]
flux=np.abs(raw[0]).sum()
err=np.abs(delta).sum()/flux
strict=bool(err<=2e-6)  # Explicit diagnostic threshold, not a frozen project gate.
poserror=float(delta[delta>0].sum()/flux)
negerror=float(-delta[delta<0].sum()/flux)
zero_share=float(np.abs(delta[raw[2]==0]).sum()/max(np.abs(delta).sum(),np.finfo(float).tiny))
if not strict:
    assert args.diagnose_clamped,err
    assert (raw>=0).all() and zero_share>=0.995 and negerror<=2e-6
    # X=Y+Z wherever X survived the final positive clamp. In that
    # domain X-Y estimates signed Z without feeding its clipping into
    # the radial fit. Where X=0 its unclamped value is unidentified.
    eligible=raw[0]>0
    raw[2]=raw[0]-raw[1]
else:
    eligible=np.ones(raw.shape[1:], dtype=bool)
xy=p.synthetic_xy(p.DISK_X,p.DISK_Y,((side-1)/2,)*2,m["scenePixelArcsec"])
result={}
fixed=~((p.PHI>=np.deg2rad(70))&(p.PHI<np.deg2rad(124)))[None,:]
for label in ("nominal","wedge"):
    profiles={}
    for k,a in zip(("full","selected","complement"),raw):
        image,mask=p.analysis_image(a,np.isfinite(a)&eligible,p.FWHM,m["scenePixelArcsec"])
        polar,support=p.polar(image,mask,xy)
        if label=="wedge":
            support &= fixed
        profiles[k]=stage_phase(p,polar,support)
    keep=np.logical_and.reduce([np.isfinite(ax_decode(f)[0]) for f in profiles.values()])
    result[label]={"n_common":int(keep.sum()),
        "within_stage":{k:bins(p,*ax_decode(f),keep) for k,f in profiles.items()},
        "delta":{f"{a}->{b}":paired_stage(p,profiles[a],profiles[b],keep)
                 for a,b in (("full","selected"),("full","complement"),("selected","complement"))}}
print(json.dumps({"seed":args.seed,"selection_scope":args.scope,"control_sha256":base_sha,"probe_sha256":probe_sha,
                  "exact_full_X":True,"strict_additivity_pass":strict,"relative_additivity_error":float(err),
                  "negative_error_fraction_of_full":negerror,"positive_error_fraction_of_full":poserror,
                  "absolute_additivity_error_share_where_captured_Z_is_zero":zero_share,
                  "diagnostic_signed_complement_on_positive_X":not strict,"absolute_peak_additivity_error":float(np.max(np.abs(delta))),
                  "integrated_output_fraction_selected":float(raw[1].sum()/raw[0].sum()),
                  "intervals":result},indent=2,allow_nan=False))
