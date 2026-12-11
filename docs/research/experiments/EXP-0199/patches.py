"""Preselect sparse nonoverlapping admitted off-arm patches before injection."""
from pathlib import Path
import hashlib,json,sys

import numpy as np
from scipy.ndimage import map_coordinates,gaussian_filter1d

OUT=Path(__file__).resolve().parent
SOURCE=Path(sys.argv[1]).resolve()
STEP=35.
GRID=np.arange(-6650.,6650.1,STEP)
R=np.hypot(GRID[:,None],GRID[None,:])
X=np.arange(-1190.,1191.,STEP)
Y=np.arange(-980.,981.,STEP)
LOCAL=np.stack(np.meshgrid(X,Y,indexing="xy"),axis=-1)
BANDS=("m51r","m61r")
BEAMS=(200,220)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coordinates(degree):
    p=np.deg2rad(degree)
    radial=np.array([np.cos(p),np.sin(p)])
    tangent=np.array([-radial[1],radial[0]])
    center=4850.*radial
    disk=center + LOCAL[...,0,None]*tangent+LOCAL[...,1,None]*radial
    xy=((disk-GRID[0])/STEP).transpose(2,0,1)[::-1]
    return center,xy


def sample(values,mask,coords):
    finite=mask & np.isfinite(values)
    sampled=map_coordinates(np.where(finite,values,0.),coords,order=1,mode="constant")
    valid=map_coordinates(finite.astype(float),coords,order=1,mode="constant")>=.995
    return sampled,valid


def radial_pedestal(values,mask):
    edges=np.arange(2700.,6460.,250.)
    centers=(edges[1:]+edges[:-1])/2.
    bins=np.digitize(R,edges)-1
    vals=[np.median(values[(bins==b)&mask]) for b in range(len(centers))]
    return np.interp(R,centers,gaussian_filter1d(vals,1.,mode="nearest"))


def select():
    expected=dict((p,n) for n,p in (line.split() for line in (SOURCE/"replay.sha256").read_text().splitlines()))
    for name in ("admitted-arrays.npz","input-manifest.json","prepare.py"):
        assert sha(SOURCE/name)==expected[name]
    provenance=json.loads((SOURCE/"input-manifest.json").read_text())
    selected={}
    candidate_rows={}
    outputs={}
    with np.load(SOURCE/"admitted-arrays.npz") as images:
        for band in BANDS:
            selected[band]=[]
            candidate_rows[band]={}
            fields={}
            for beam in BEAMS:
                values=images[f"{beam}/{band}/nominal/values"]
                mask=images[f"{beam}/{band}/nominal/valid"]
                fields[beam]=(values,mask,values-radial_pedestal(values,mask))
            values,mask,_=fields[200]
            inner=mask&(R>=4550.)&(R<=5150.)
            baseline=float(np.median(values[inner]))
            for idx in range(16):
                theta=idx*22.5
                center,coords=coordinates(theta)
                pvalues={}
                pixels={}
                raw={}
                for beam in BEAMS:
                    image,valid,residual=fields[beam]
                    pvalues[beam],pixels[beam]=sample(residual,valid,coords)
                    raw[beam],_=sample(image,valid,coords)
                joint=pixels[200]&pixels[220]
                coverage=float(joint.mean())
                sample_median=float(np.median(raw[200][joint])) if joint.any() else None
                distance=min((float(np.linalg.norm(center-p["center_pc"])) for p in selected[band]),default=None)
                if coverage < .94:
                    reason="insufficient_joint_valid_pixels"
                elif sample_median > baseline:
                    reason="above_annular_median"
                elif distance is not None and distance < 3100.:
                    reason="overlaps_selected_patch_guard"
                elif len(selected[band]) >= 4:
                    reason="already_at_fixed_sample_cap"
                else:
                    reason="accepted"
                record={"azimuth_deg":theta,"coverage":coverage,"raw_median":sample_median,
                        "annular_median":baseline,"nearest_selected_center_pc":distance,
                        "decision":reason,"center_pc":center.tolist()}
                if reason=="accepted":
                    name=f"{band}-{idx:02}"
                    record["id"]=name
                    record["split"]="held_out_patch" if len(selected[band])%2 else "development_patch"
                    selected[band].append(record)
                    for beam in BEAMS:
                        outputs[f"{name}/{beam}/residual"]=pvalues[beam]
                        outputs[f"{name}/{beam}/valid"]=joint
                        outputs[f"{name}/{beam}/raw"]=raw[beam]
                candidate_rows[band][str(idx)]=record
            assert len(selected[band]) >=2, band
    manifest={"exp0191_derivative_sha256":expected["admitted-arrays.npz"],
              "admitted_provenance": provenance,"selected":selected,"candidates":candidate_rows}
    (OUT/"patch-manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(OUT/"patches.npz",**outputs)
    print(json.dumps({b:[(p["id"],p["split"],p["coverage"]) for p in selected[b]] for b in BANDS}))


if __name__=="__main__":
    select()
