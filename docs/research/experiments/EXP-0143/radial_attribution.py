"""Compare adjacent radial phase pairs and controlled finite diffuse projections."""
import argparse
from hashlib import sha256
import gzip
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import theilslopes


def module(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    x = importlib.util.module_from_spec(spec)
    sys.modules[name] = x
    spec.loader.exec_module(x)
    return x


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stage_phase(ph, a, support):
    o=ph.measure(a,support,True)
    return {k:o[k] for k in ("phase_rad_unwrapped_within_runs","local_m2_phase_slope_rad_per_ln_radius",
                             "phase_m2_amplitude_over_map_robust_range","candidate_sector_aligned_radial_ridges")}


def packed_maps(ph, gauss, packed, split_seed, incl):
    p=[r for r in packed if r["group"] in ("mature_disc","younger_disc")]
    pos=np.array([r["xyz"] for r in p])
    sig=np.array([r["sigma"] for r in p])
    rotation=Rotation.from_quat([r["q"] for r in p]).as_matrix()
    spectral=np.array([r["continuum"] for r in p])
    radii=np.hypot(pos[:,0],pos[:,1])*ph.ARCSEC_PER_HR
    block=np.floor(radii/5).astype(int)
    groups=np.array([r["group"]=="mature_disc" for r in p])
    cohort=np.array([sha256(f'{split_seed}:{r["id"]}'.encode()).digest()[0]&1 for r in p])
    resampled=np.broadcast_to(spectral[:,None],(len(spectral),2)).copy()
    fallback=[]
    for b in np.unique(block):
        for mature in (False,True):
            in_ring=(block==b)&(groups==mature)
            if not in_ring.any():
                continue
            tot=spectral[in_ring].sum()
            matched=[in_ring&(cohort==half) for half in (0,1)]
            subtotal=[spectral[a].sum() for a in matched]
            if min(subtotal)<=0:
                fallback.append((int(b),bool(mature),int(in_ring.sum())))
                continue
            for half,selection in enumerate(matched):
                resampled[in_ring,half]=0
                resampled[selection,half]=spectral[selection]*(tot/subtotal[half])
                np.testing.assert_allclose(resampled[in_ring,half].sum(),tot,rtol=4e-15,atol=0)
    plane=gauss.projected_axes(incl)
    sky_psf_var=(ph.FWHM/ph.ARCSEC_PER_HR)**2/(8*np.log(2.0))
    xy=np.column_stack((ph.DISK_X.ravel(),ph.DISK_Y.ravel()*np.cos(np.deg2rad(incl))))/ph.ARCSEC_PER_HR
    def draw(sigma,weights):
        c3=(rotation*sigma[:,None,:]**2)@np.swapaxes(rotation,1,2)
        c2=plane@c3@plane.T+sky_psf_var*np.eye(2)
        return gauss.gaussian_sums(pos@plane.T,c2,weights,xy).reshape(*ph.DISK_X.shape,weights.shape[1])
    normal=draw(sig,np.column_stack((spectral,spectral*groups,spectral*~groups,resampled)))
    circular=sig.copy()
    circular[:,0]=circular[:,1]=np.sqrt(sig[:,0]*sig[:,1])
    np.testing.assert_allclose(circular.prod(axis=1),sig.prod(axis=1),rtol=5e-16,atol=0)
    shaped=draw(circular,spectral[:,None])[...,0]
    maps={k:normal[...,i] for i,k in enumerate(("stock","mature","young","half_a","half_b"))}
    maps["equal_area_xy"]=shaped
    control={"inclination":incl,"full_selected_flux":float(spectral.sum()),
             "half_selected_flux":resampled.sum(axis=0).tolist(),
             "n_fixed_outer_or_singleton_bins":len(fallback),"unstable_support_not_perturbed":fallback,
             "retained_groups_n":[int((~groups).sum()),int(groups.sum())]}
    return maps,control


def unwrap_interval(z):
    return np.unwrap(2*z)/2


def axial_wrap(x):
    return np.angle(np.exp(2j*x))/2.0


def ax_decode(field):
    p=np.array(field["phase_rad_unwrapped_within_runs"],dtype=float)
    a=np.array(field["phase_m2_amplitude_over_map_robust_range"],dtype=float)
    return p,a


def bins(ph,p,a,keep):
    lower,upper=np.array(ph.STRATA).T
    out=[]
    inner=keep&(ph.RADIUS<lower[1])
    if inner.sum()<6:
        return None
    pin=np.flatnonzero(inner)
    fit=theilslopes(unwrap_interval(p[inner]),ph.U[inner])
    intercept,slope=fit.intercept,fit.slope
    for lo,hi in ph.STRATA:
        sub=keep&(ph.RADIUS>=lo)&(ph.RADIUS<hi)
        idx=np.flatnonzero(sub)
        if len(idx)<6:
            out.append({"lo_hi_arcsec":[lo,hi],"n":int(len(idx)),"sufficient":False})
            continue
        predicted=intercept+slope*ph.U[idx]
        resid=axial_wrap(p[idx]-predicted)
        starts=idx[(idx+2)<len(sub)]
        starts=starts[sub[starts+2]&sub[starts+1]]
        delta=axial_wrap(p[starts+2]-p[starts])/(ph.U[starts+2]-ph.U[starts])
        out.append({"lo_hi_arcsec":[lo,hi],"n":len(idx),"n_5arcsec_deltas":len(delta),"sufficient":True,
                    "adjacent_winding_q10_q50_q90":np.quantile(delta,[0.1,0.5,0.9]).tolist() if len(delta)>=3 else None,
                    "inner_fit_phase_residual_rms_deg":float(np.sqrt(np.average(np.rad2deg(resid)**2,weights=a[idx]))),
                    "inner_fit_phase_residual_coherence":float(np.abs(np.average(np.exp(2j*resid),weights=a[idx])))})
    return {"inner_fit_slope":float(slope),"strata":out}


def paired_stage(ph, one, two, common):
    p1,a1=ax_decode(one)
    p2,a2=ax_decode(two)
    common=common&np.isfinite(p1)&np.isfinite(p2)
    delta=axial_wrap(p2-p1)
    inner=common&(ph.RADIUS<95.)
    if inner.sum()<6:
        return None
    inner_z=np.mean(np.exp(2j*delta[inner]))
    centered=np.rad2deg(axial_wrap(delta-np.angle(inner_z)/2))
    levels=[]
    for lo,hi in ph.STRATA:
        idx=common&(ph.RADIUS>=lo)&(ph.RADIUS<hi)
        if idx.sum()<6:
            levels.append({"n":int(idx.sum()),"lo_hi_arcsec":[lo,hi],"sufficient":False})
        else:
            levels.append({"n":int(idx.sum()),"lo_hi_arcsec":[lo,hi],"sufficient":True,
                           "phase_delta_after_inner_offset_q10_q50_q90_deg":np.quantile(centered[idx],[0.1,0.5,0.9]).tolist(),
                           "phase_delta_after_inner_offset_rms_deg":float(np.sqrt(np.mean(centered[idx]**2)))})
    return levels


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rosse",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("source_report",type=Path)
    p.add_argument("diagnostics_0076",type=Path)
    p.add_argument("capture",type=Path)
    args=p.parse_args()
    exp=args.rosse/"docs/research/experiments"
    ph=module("phase_scan",exp/"EXP-0076/phase_scan.py")
    gs=module("compare_source",exp/"EXP-0079/compare_source.py")
    reader=gzip.open if args.source.suffix==".gz" else open
    with reader(args.source,"rt") as f:
        source=json.load(f)
    stage=json.loads(args.source_report.read_text())
    base=json.loads(args.diagnostics_0076.read_text())
    assert digest(args.diagnostics_0076)==source["parentMeasurementsSha256"]
    control_packed=json.loads((Path(__file__).parent/"prior-packed-sha256.json").read_text())
    manifest=json.loads((args.capture/"manifest.json").read_text())
    used_hashes={str(path.name):digest(path) for path in (args.source,args.source_report,args.diagnostics_0076)}
    for key,path in [("phase_evaluator",exp/"EXP-0076/phase_scan.py"),
                     ("gaussian_projection",exp/"EXP-0079/compare_source.py"),
                     ("0080_capture_manifest",args.capture/"manifest.json"),
                     ("longitudinal_sheet",args.rosse/"docs/research/benchmarks/rosse-user-2026-12-11.jpg")]:
        used_hashes[key]=digest(path)
    side=manifest["side"]
    assert manifest["camera"]["inclDeg"]==22 and manifest["camera"]["paDeg"]==0 and manifest["camera"]["persp"]==0
    assert len(set(manifest["filters"]))==1 and manifest["filters"][0]=="hst.acs.f814w"
    mapping=ph.synthetic_xy(ph.DISK_X,ph.DISK_Y,((side-1)/2,)*2,manifest["scenePixelArcsec"])
    assert np.array_equal(np.array(base["radius_arcsec"]),ph.RADIUS)
    np.testing.assert_allclose(source["theta"],ph.PHI,atol=1e-14)
    valid=np.ones_like(ph.DISK_X,dtype=bool)
    wedge=valid&~((ph.PHI>=np.deg2rad(70))&(ph.PHI<np.deg2rad(124)))[None,:]
    results={}
    for seed,r in source["rows"].items():
        assert r["allPackedMacroSha256"]==control_packed[f"spiral-{seed}"]
        planes={}
        for branch in ("control","probe"):
            f=args.capture/branch/f"{seed}.f32"
            assert digest(f)==manifest["captures"][branch][seed]
            used_hashes[f"{seed}_{branch}"]=manifest["captures"][branch][seed]
            planes[branch]=np.fromfile(f,dtype="<f4").reshape(3,side,side)
        assert np.array_equal(planes["control"][0],planes["control"][1]) and np.array_equal(planes["control"][0],planes["control"][2])
        assert np.array_equal(planes["probe"][0],planes["probe"][2])
        packed, checks=packed_maps(ph,gs,r["packed"],2051,22)
        data={}
        for filter_label,msk in [("nominal",valid),("wedge",wedge)]:
            maps={k:stage_phase(ph,v,msk) for k,v in packed.items()}
            ctl=stage["seeds"][seed]["angles"]["packed_gaussians_22deg"]["all_diffuse_disc_f814w"]["nominal" if filter_label=="nominal" else "masked"]
            np.testing.assert_allclose(np.array(maps["stock"]["phase_rad_unwrapped_within_runs"],dtype=float),
                                       np.array(ctl["phase_rad_unwrapped_within_runs"],dtype=float),atol=1e-11,rtol=0,equal_nan=True)
            for label,pix in (("native_control",planes["control"][1]),("native_companion",planes["probe"][0]),("native_no_raster_extinction",planes["probe"][1])):
                blur,kmask=ph.analysis_image(pix,np.isfinite(pix),ph.FWHM,manifest["scenePixelArcsec"])
                v,mask=ph.polar(blur,kmask,mapping)
                assert np.all(mask)
                maps[label]=stage_phase(ph,v,msk)
            maps["old_potential"]=stage_phase(ph,np.asarray(r["fields"]["old_potential"]),msk)
            maps["young_field"]=stage_phase(ph,np.asarray(r["fields"]["young_ridge"]),msk)
            obs_key="winsorized" if filter_label=="nominal" else "masked_54deg_winsorized"
            for tracer in ("M51_I","M51_R"):
                maps[tracer]=base["maps"][tracer][obs_key]
            # Pairwise support for perturbation deltas. A separate shared
            # support for the main phase trajectories avoids mixing populations
            # with different tracer reliability.
            global_common=np.logical_and.reduce([np.isfinite(ax_decode(maps[k])[0]) for k in
                   ("native_control","native_no_raster_extinction","stock","M51_I","M51_R")])
            pairs=(("native_control","native_companion"),
                   ("native_control","native_no_raster_extinction"),
                   ("stock","native_control"),("stock","equal_area_xy"),("half_a","half_b"),
                   ("mature","young"))
            bp={k:bins(ph,*ax_decode(v),global_common&np.isfinite(ax_decode(v)[0])) for k,v in maps.items()}
            pd={f"{a} -> {b}":paired_stage(ph,maps[a],maps[b],global_common) for a,b in pairs}
            data[filter_label]={"n_common":int(global_common.sum()),"profiles":bp,"paired_phase_delta":pd}
        results[seed]={"packed_checks":checks,"measurements":data}
    print(json.dumps({"input_hashes":used_hashes,"disc_scale_arcsec":ph.ARCSEC_PER_HR,
                      "native_fwhm_arcsec":ph.FWHM,"native_camera":manifest["camera"],
                      "fixed_strata_arcsec":ph.STRATA,"results":results},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
