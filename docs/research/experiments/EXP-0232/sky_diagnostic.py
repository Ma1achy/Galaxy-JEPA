"""EXP-0232 diagnostic using only the admitted, hash-confirmed PAWS moment section."""
from hashlib import sha256
from pathlib import Path
import gzip,json,sys,warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io.fits import Header
from astropy.wcs import WCS,FITSFixedWarning

from solve import OUT,solve,digest,NPOINTS,EAST,NORTH,BASES

ROOT=Path(sys.argv[1]).resolve()
REFERENCE=Path(sys.argv[2]).resolve()
sys.path.insert(0,str(REFERENCE))
from register import Drawing, key_ticks, y_axis, to_sky, line_components

CO=ROOT/"datasets/splat_realism_bench/iteration16_takeover/paws_co_fixed_trough/m51_paws_mom0.fits.gz"
SOURCE_HEADER=ROOT/"docs/research/experiments/EXP-0136/moment.header"
BOUNDARY=np.array([1378,1181,10161,4512])
ADMISSION_SHA="17bde715b9b2ef5cde8c34a27d966eebb046d79bc09fab10452ff43242dca61c"


def component_cycle(edges):
    links={}
    for a,b in edges:
        a,b=tuple(a),tuple(b)
        links.setdefault(a,set()).add(b)
        links.setdefault(b,set()).add(a)
    if not all(len(w)==2 for w in links.values()):
        return None
    first=min(links)
    previous=first
    point=min(links[first])
    ordered=[first,point]
    while point!=first and len(ordered)<=len(links):
        next_point=next(iter(links[point]-{previous}))
        previous,point=point,next_point
        ordered.append(point)
    if len(ordered)!=len(links)+1 or ordered[-1]!=first:
        return None
    return np.array(ordered)


def crop():
    a=OUT/"admission.json"
    assert digest(a)==ADMISSION_SHA
    admitted=json.loads(a.read_text())
    assert digest(CO)==admitted["local_compressed_sha256"]
    assert CO.stat().st_size==admitted["payload"]["moment_local_compressed_verified_bytes"]
    raw=SOURCE_HEADER.read_bytes()
    assert sha256(raw).hexdigest()==admitted["verified_local_fits_header_sha256"]
    obj=Header.fromstring(raw.decode("ascii"))
    assert (obj["NAXIS"],obj["NAXIS1"],obj["NAXIS2"],obj["BITPIX"],obj["BSCALE"],obj["BZERO"])==(2,935,601,-32,1.,0.)
    del obj["BLANK"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",FITSFixedWarning)
        w=WCS(obj,naxis=2)
    x0,y0,x1,y1=admitted["figure_with_common_beam_padding"]["source_x_y_half_open"]
    assert (x0,y0,x1,y1)==(262,378,709,599)
    image=np.empty((y1-y0,x1-x0),dtype=float)
    with gzip.open(CO,"rb") as stream:
        assert stream.read(len(raw))==raw
        for j,z in enumerate(range(y0,y1)):
            stream.seek(len(raw)+4*(z*obj["NAXIS1"]+x0))
            row=stream.read(4*(x1-x0))
            assert len(row)==4*(x1-x0)
            image[j]=np.frombuffer(row,dtype=">f4")
    assert image.size*4==admitted["figure_with_common_beam_padding"]["bytes_sole_plane_float32"]
    return image, w,np.array([x0,y0]), abs(obj["CDELT1"])*3600., admitted


def build_vectors():
    src=REFERENCE/"figure3-author.eps"
    checked=json.loads((REFERENCE/"registration-report.json").read_text())
    assert digest(src)==checked["source_hashes"][src.name]
    drawing=Drawing(src)
    _,y,_,_=key_ticks(drawing,BOUNDARY)
    assert y.tolist()==[2092.,3101.,4111.]
    assert abs(checked["held_ticks"]["fig3_dec40_arcsec"])<.01
    scale=20./(y[-1]-y[0])
    samples,labels,ids=[],[],[]
    omissions={}
    for i,(points,tips,edges) in enumerate(line_components(drawing.moves[1,3])):
        lo=points.min(axis=0)
        hi=points.max(axis=0)
        if tips or len(points)<12 or np.any(lo<=BOUNDARY[:2]) or np.any(hi>=BOUNDARY[2:]):
            key="open_small_or_boundary"
        elif np.any(((hi-lo)*scale < .35)|((hi-lo)*scale > 16.)):
            key="outside_shape_extent"
        elif (ordered:=component_cycle(edges)) is None:
            key="non_simple_component"
        else:
            if lo[0]>=3775 and hi[0]<=7750:
                group="fit"
            elif hi[0]<3475:
                group="held_east"
            elif lo[0]>8050:
                group="held_west"
            else:
                group=None
            if group is None:
                key="sector_guard_or_crosses_boundary"
            else:
                ease=np.column_stack(((7617.-ordered[:,0])*scale,y_axis(y,ordered[:,1])-40.))
                arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(ease,axis=0),axis=1))]
                at=arc[-1]*np.arange(NPOINTS)/NPOINTS
                physical=np.column_stack([np.interp(at,arc,ease[:,j]) for j in range(2)])
                samples.append(physical)
                ids.append(f"fig3-background-curve-{i:03d}")
                labels.append(group)
                continue
        omissions[key]=1+omissions.get(key,0)
    return np.array(samples),labels,ids,omissions


def figures(observed,summary):
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    curves=np.array(observed["fit_landscape_east_north_base"],dtype=float).reshape(len(EAST),len(NORTH),len(BASES),4)
    plot=axes[0].imshow(np.nanmin(curves[...,3],axis=2).T,aspect="auto",origin="lower",
               extent=(EAST[0],EAST[-1],NORTH[0],NORTH[-1]),cmap="viridis")
    q=observed["winning_east_north_arcsec"]
    axes[0].scatter(*q,facecolors="none",edgecolors="white",s=45)
    fig.colorbar(plot,ax=axes[0],label="Training contour score (arcsec)")
    axes[0].set_xlabel("East translation (arcsec)")
    axes[0].set_ylabel("North translation (arcsec)")
    for n,color in (("fit","#3288bd"),("held_east","#e67e22"),("held_west","#52a36a")):
        scores=[r["native_unclipped_score_arcsec"] for r in observed["shapes"] if r["split"]==n and r["valid"]]
        axes[1].scatter(np.arange(len(scores)),scores,label=n.replace("_"," "),color=color,alpha=.8)
    axes[1].axhline(.30,lw=.8,ls=":",color="#333333")
    axes[1].legend()
    axes[1].set_xlabel("Disconnected contour index by partition")
    axes[1].set_ylabel("Per-contour median residual (arcsec)")
    fig.suptitle("Published M51 CO contour registration diagnostic")
    fig.tight_layout()
    fig.savefig(OUT/"contour-diagnostic.png",dpi=132)
    plt.close(fig)


def main():
    # Freeze geometry independently before accessing any measured pixel values.
    samples,groups,ids,omitted=build_vectors()
    synthetic=json.loads((OUT/"synthetic-report.json").read_text())
    assert digest(OUT/"solve.py")==synthetic["protocol_hashes"]["solve.py"]
    image, w,origin,pixel,admitted=crop()
    tested=[]
    def sky_grid(shift):
        coords=np.stack(w.world_to_pixel(to_sky(samples+shift)),axis=-1)-origin
        tested.append([coords.min(axis=(0,1)).tolist(),coords.max(axis=(0,1)).tolist()])
        return coords
    out=solve(image,ids,groups,sky_grid,pixel)
    status="diagnostic_only_control_failed" if not synthetic["eligible_for_observational_claim"] else out["status"]
    report={"disposition":status,"method_verdict_before_synthetic_requirement":out["status"],
        "counts":{"omitted_shapes":omitted,"sampled_shapes":len(ids),"selected_source_words":image.size,
            "selected_bytes_source_float32":4*image.size,"selected_finite_words":int(np.isfinite(image).sum())},
        "source_policy":{"data_hash":admitted["local_compressed_sha256"],"header_hash":admitted["verified_local_fits_header_sha256"],
            "crop_xy_half_open":admitted["figure_with_common_beam_padding"]["source_x_y_half_open"],"cube_opened":False,
            "zero_values_interpreted_as_absence":False,"source_axis_transform": "FK5 published R.A./Dec converted to archived ARC WCS",
            "observational_topology_scored":False},
        "searched_local_pixel_extrema":{"xy_min":np.asarray(tested)[:,0,:].min(axis=0).tolist(),
             "xy_max":np.asarray(tested)[:,1,:].max(axis=0).tolist()},
        "all_scores":out}
    (OUT/"observation-diagnostic.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if "fit_landscape_east_north_base" in out:
        figures(out,report)
    print(status, out.get("winning_east_north_arcsec"), out.get("winning_base_level_K_km_s"), out.get("rival_gap_arcsec"),out.get("partitions"),flush=True)


if __name__=="__main__":
    main()
