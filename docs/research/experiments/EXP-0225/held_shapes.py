"""Secondary vector-only shape-registration check. No sky image arrays."""
from collections import Counter
import json
import numpy as np
from scipy.spatial import cKDTree

from register import (OUT,Drawing,EPS,key_ticks,from_f5,y_axis,vertices,line_components,CAL_BAND,
                      coordinate_error,digest)


def features(drawing,color,fn,bounds):
    result=[]
    for points,tips,lines in line_components(drawing.moves[color,3]):
        if len(points)<12 or tips:
            continue
        if not (np.all(points.min(axis=0)>bounds[:2]) and np.all(points.max(axis=0)<bounds[2:])):
            continue
        q=fn(points)
        width=np.ptp(q,axis=0)
        if not np.all((width>=.18)&(width<=10.)):
            continue
        pivot=.5*(q.min(axis=0)+q.max(axis=0))
        center_eps=.5*(points.min(axis=0)+points.max(axis=0))
        result.append({"curve":q-pivot,"ctr":pivot,"ctr_eps":center_eps,"width":width})
    return result


def match_scores(a,b):
    w=np.full((len(a),len(b)),np.inf)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            if np.linalg.norm(x["ctr"]-y["ctr"])>2.:
                continue
            if np.any(abs(x["width"]-y["width"])>.12):
                continue
            q1=np.quantile(cKDTree(x["curve"]).query(y["curve"])[0],.9)
            q2=np.quantile(cKDTree(y["curve"]).query(x["curve"])[0],.9)
            w[i,j]=max(q1,q2)
    return w


def unique_alternate(a):
    v=np.sort(a)
    return v[0]<=.08 and v[1]-v[0]>=.025


def main():
    a,b=Drawing(EPS[0]),Drawing(EPS[1])
    x3,y3,*_=key_ticks(a,(1378,1181,10161,4512))
    x5,y5,*_=key_ticks(b,(1378,1181,9941,4429))
    scale=20./(y3[-1]-y3[0])
    a_approx=lambda p: np.column_stack(((7617.-p[:,0])*scale,y_axis(y3,p[:,1])-40.))
    b_exact=lambda p: from_f5(p,x5,y5)
    aa=features(a,1,a_approx,np.array([1378,1181,10161,4512]))
    bb=features(b,15,b_exact,np.array([1378,1181,9941,4429]))
    distances=match_scores(aa,bb)
    selected=[]
    evaluated=[]
    def side(x):
        x=x[0]
        if x<CAL_BAND[0]: return "held_east"
        if x>CAL_BAND[1]: return "held_west"
        return "fit_centre"
    for i in range(len(aa)):
        group=side(aa[i]["ctr_eps"])
        j=int(np.argmin(distances[i]))
        if unique_alternate(distances[i]) and np.argmin(distances[:,j])==i and unique_alternate(distances[:,j]):
            selected.append({"fig3_feature_index":i,"fig5_feature_index":j, "group":group,
                            "center_difference_arcsec":(bb[j]["ctr"]-aa[i]["ctr"]).tolist(),
                            "figure3_nominal_east_north_arcsec":aa[i]["ctr"].tolist(),
                            "shape_p90_arcsec":float(distances[i,j])})
            evaluated.append((group,"accepted"))
        else:
            evaluated.append((group,"unavailable"))
    fit=[x for x in selected if x["group"]=="fit_centre"]
    east=float(np.median([x["center_difference_arcsec"][0] for x in fit])) if fit else None
    subsets={}
    for group in ("fit_centre","held_east","held_west"):
        points=[x for x in selected if x["group"]==group]
        if not points or east is None:
            subsets[group]={"eligible":len(points),"evaluated":False}
            continue
        d=np.array([x["center_difference_arcsec"] for x in points])
        best_offset=d-[east,0.]
        subsets[group]={"eligible":len(d),"offset_fit_east_north_arcsec":[east,0.],
                       "actual_east_offset_quantiles_arcsec":np.quantile(d[:,0],[.1,.5,.9]).tolist(),
                       "postfit_center_residuals":coordinate_error(np.linalg.norm(best_offset,axis=1)),
                       "prior_nominal_center_residuals":coordinate_error(np.linalg.norm(d,axis=1))}
    result={"precise_figure5_contour_candidates":len(bb),"fig3_contour_candidates":len(aa),
            "finite_candidate_pair_count":int(np.isfinite(distances).sum()),
            "best_finite_shape_distance_arcsec":float(np.min(distances[np.isfinite(distances)])) if np.isfinite(distances).any() else None,
            "counts":{f"{k}/{v}":n for (k,v),n in sorted(Counter(evaluated).items())},
            "fitted_translation_east_arcsec":east,"subsets":subsets,"matched_landmarks":selected,
            "protocol_sha256":digest(OUT/"contour-hold-protocol.md")}
    (OUT/"held-shape-check.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["counts"],subsets)


if __name__=="__main__":
    main()
