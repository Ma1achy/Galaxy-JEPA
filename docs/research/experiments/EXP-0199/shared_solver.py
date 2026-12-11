"""Manufactured CPU-only support-constrained geodesic traces for EXP-0189."""
from hashlib import sha256
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent
GRID = 35.
COS_INCLINATION = np.cos(np.deg2rad(22))
CENTER_REQUIREMENT = np.cos(np.deg2rad(35.))
TARGETS = np.array(np.meshgrid(np.arange(-900., 4201., GRID),
                              np.arange(-2900., 2901., GRID), indexing="xy")).transpose(1, 2, 0)
OFFSETS = tuple((x, y) for x in range(-2, 3) for y in range(-2, 3)
                if 0 < np.gcd(abs(x), abs(y)) <= 1 and (x*x+y*y) <= 5)
REPEATS = 12
CASES = ("primary", "left", "right", "reversal", "bright_knots",
         "detached", "knot_chain", "shoulder", "child_mask", "primary_mask")
BRANCH_POSITIVE = {"left", "right"}
PATH_POSITIVE = {"primary", "reversal", "bright_knots"}
NEGATIVE = {"detached", "knot_chain", "shoulder"}
MASK = {"child_mask", "primary_mask"}


def unit(vector):
    return vector / np.linalg.norm(vector)


def ribbon(curve, width):
    """Evaluate a densely sampled intrinsic ridge profile on the disk grid."""
    distance, inds = cKDTree(curve).query(TARGETS.reshape(-1, 2))
    return np.exp(-.5*(distance.reshape(TARGETS.shape[:2])/width)**2), inds.reshape(TARGETS.shape[:2])


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def make_case(case, sky_beam):
    x = np.linspace(-425., 3975., 991)
    parent = np.column_stack((x, 36. * np.sin(x / 820.)))
    child = None
    arc = None
    keep = np.ones(TARGETS.shape[:2], dtype=bool)
    if case == "reversal":
        angle = np.deg2rad(np.linspace(-115., 115., 901))
        arc = np.column_stack((1000.+1130.*np.cos(angle), 1130.*np.sin(angle)))
        flux = ribbon(arc, 87.)[0]
        parent = arc
    else:
        flux = ribbon(parent, 94.)[0]
    root = np.array([0., 0.])
    if case in BRANCH_POSITIVE | NEGATIVE | {"child_mask"}:
        x_child = np.linspace(0., 3800., 851)
        side = -1 if case == "left" else 1
        y_child = 36.*np.sin(x_child/820.) + side*1350.*np.clip(x_child/2550.,0.,1.)**1.46
        if case == "shoulder":
            y_child *= .09
        child = np.column_stack((x_child, y_child))
        if case in {"left", "right", "child_mask"}:
            # A smooth parent debit per horizontal cross section, with matched intrinsic widths.
            side_ridge, _ = ribbon(child, 94.)
            fraction = .57 * np.sin(.5*np.pi*np.clip(TARGETS[...,0]/650.,0.,1.))**2
            flux = (1-fraction)*flux + fraction*side_ridge
        if case == "detached":
            side_ridge, _ = ribbon(child[x_child >= 1775.], 77.)
            flux += .72 * side_ridge
        if case == "knot_chain":
            light = np.zeros_like(flux)
            for location in child[[340, 500, 660, 820]]:
                d2 = np.square(TARGETS-location).sum(axis=-1)
                light += .96*np.exp(-.5*d2/39.**2)
            flux += light
        if case == "shoulder":
            flux += .36 * ribbon(child, 98.)[0]
        if case == "child_mask":
            cut = (TARGETS[...,0] >= 1760.) & (TARGETS[...,0] < 2240.) & (TARGETS[...,1] > 300.)
            keep &= ~cut
    if case == "bright_knots":
        for i in [160, 360, 500, 720]:
            center = parent[i] + [0., 95.]
            d2 = np.square(TARGETS-center).sum(axis=-1)
            flux += 1.34*np.exp(-.5*d2/31.**2)
    if case == "primary_mask":
        keep &= ~((TARGETS[...,0] >= 1470.) & (TARGETS[...,0] <= 1840.))
    sigma = sky_beam / (2.354820045 * GRID)
    flux = gaussian_filter(flux, (sigma/COS_INCLINATION,sigma), mode="constant")
    # Trace endpoints are interior unless the intended candidate has no emission there.
    p_anchor = parent[[24,-25]]
    p_tangent = np.array([unit(parent[52]-parent[5]), unit(parent[-6]-parent[-46])])
    c_anchor = c_tangent = None
    if child is not None:
        c_anchor = np.array([root, child[-40]])
        c_tangent = np.array([unit(child[30]-root), unit(child[-14]-child[-59])])
    if case == "knot_chain":
        c_anchor[-1] = child[820]
    return flux, keep, (p_anchor,p_tangent,parent), (c_anchor,c_tangent,child)


def solve(data, valid, noise, beam, endpoints, directions, supplied_support=None, supplied_cost_scale=None):
    """Trace using only post-PSF brightness, validity, and requested labels/tangents."""
    floor_signal = max(.07 * data[valid].max(), 4 * noise)
    nodes_mask = valid & ((data >= floor_signal) if supplied_support is None else supplied_support)
    coords = np.argwhere(nodes_mask)
    positions = TARGETS[nodes_mask]
    if len(positions) < 2:
        return {"reason":"insufficient_signal"}, None
    neighbours = cKDTree(positions)
    ds, anchors = neighbours.query(endpoints)
    if ds.max() > .40*beam:
        return {"reason":"unsupported_endpoint"}, None
    scale = max(np.quantile(data[nodes_mask],.9),floor_signal) if supplied_cost_scale is None else supplied_cost_scale
    ny,nx = nodes_mask.shape
    mapping = np.full(nodes_mask.shape, -1, dtype=int)
    mapping[nodes_mask] = np.arange(len(coords))
    from_ids, to_ids, costs = [], [], []
    for dx,dy in OFFSETS:
        y = coords[:,0]+dy
        x = coords[:,1]+dx
        iy, = np.where((y >= 0)&(y < ny)&(x >= 0)&(x < nx))
        iy = iy[nodes_mask[y[iy],x[iy]]]
        if dx and dy:
            # Prevent a short diagonal or knight edge jumping a hidden or dark pixel.
            steps_ok = np.ones(len(iy), dtype=bool)
            for a in [.25,.50,.75]:
                xx = coords[iy,1]+int(np.rint(dx*a))
                yy = coords[iy,0]+int(np.rint(dy*a))
                steps_ok &= nodes_mask[yy,xx]
            iy = iy[steps_ok]
        target = mapping[y[iy],x[iy]]
        direction = unit(np.array([dx,dy]))
        near_start = np.linalg.norm(positions[iy]-endpoints[0],axis=1) <= .65*beam
        near_stop = np.linalg.norm(positions[target]-endpoints[1],axis=1) <= .65*beam
        if direction@directions[0] < CENTER_REQUIREMENT:
            keep = ~near_start
            iy,target,near_stop = iy[keep],target[keep],near_stop[keep]
        if direction@directions[1] < CENTER_REQUIREMENT:
            iy,target = iy[~near_stop],target[~near_stop]
        local_power = np.clip((data[nodes_mask][iy]+data[nodes_mask][target])/(2*scale),.01,2.)
        cost = GRID*np.hypot(dx,dy)*(.50 + 1.0/local_power**1.35)
        from_ids.extend(iy)
        to_ids.extend(target)
        costs.extend(cost)
    graph=coo_matrix((costs,(from_ids,to_ids)), shape=(len(coords),len(coords))).tocsr()
    distance, prev = dijkstra(graph,indices=int(anchors[0]),return_predecessors=True)
    if not np.isfinite(distance[anchors[1]]):
        return {"reason":"no_supported_connection"}, None
    path = [int(anchors[1])]
    while path[-1] != anchors[0]:
        path.append(int(prev[path[-1]]))
    xy = positions[path[::-1]]
    lengths = np.linalg.norm(np.diff(xy, axis=0),axis=1)
    chord = np.linalg.norm(xy[-1]-xy[0])
    ratio=float(lengths.sum()/chord)
    if ratio > 2.60:
        return {"reason":"excessive_detour","length_ratio":ratio}, None
    return {"reason":"traced","length_ratio":ratio,
            "endpoint_max_error_fwhm":float(ds.max()/beam),
            "support_threshold":float(floor_signal)}, xy


def connected(parent, child, beam, root):
    if parent is None or child is None:
        return {"attached":False,"reason":"trace_unavailable"}
    # Individual anchor requirements are already enforced by the solver.
    near = cKDTree(parent).query(root)[0]
    distance = cKDTree(parent).query(child)[0]
    far = np.flatnonzero(distance >= beam)
    groups = np.split(far,np.where(np.diff(far)>1)[0]+1)
    span = max((np.linalg.norm(np.diff(child[g],axis=0),axis=1).sum()/beam
                for g in groups if len(g) > 1), default=0.)
    return {"attached":bool(near <= beam and span >= 3.),
            "root_parent_fwhm":float(near/beam),"longest_separation_fwhm":float(span),
            "reason":"available" if span >= 3. else "no_resolved_separation"}


def perturb(anchor, tangent, beam, rng, clean):
    if clean:
        return anchor,tangent
    angles = rng.uniform(-np.pi,np.pi,2)
    length = rng.uniform(0.,.15*beam,2)
    da = np.deg2rad(rng.uniform(-10.,10.,2))
    return (anchor+length[:,None]*np.column_stack((np.cos(angles),np.sin(angles))),
            np.column_stack((np.cos(da)*tangent[:,0]-np.sin(da)*tangent[:,1],
                             np.sin(da)*tangent[:,0]+np.cos(da)*tangent[:,1])))


def score_path(path, truth, beam):
    if path is None:
        return None
    nearest = cKDTree(truth).query(path)[0]
    valid = np.linalg.norm(path-truth[0],axis=1)>beam
    return float(np.quantile(nearest[valid],.9)/beam) if np.any(valid) else None


def run_case(case, beam, noise_frac, repeat):
    flux,mask,p_spec,c_spec = make_case(case,beam)
    disk_beam=beam/COS_INCLINATION
    rng=np.random.default_rng(np.random.SeedSequence([1850189,CASES.index(case),round(noise_frac*1000),repeat]))
    noise = flux[mask].max()*noise_frac
    # The affine pedestal enters first and is removed using known setup values.
    pedestal=.11 + 9e-6*TARGETS[...,0] + 6e-6*TARGETS[...,1]
    observed=flux+pedestal+rng.normal(0.,noise,flux.shape)
    data=observed-pedestal
    traces, rows = {}, {}
    for name,(anchor,tangent,truth) in (("primary",p_spec),("child",c_spec)):
        if truth is None:
            continue
        traced_anchor,traced_tangent=perturb(anchor,tangent,disk_beam,rng,noise_frac==0.)
        metrics, xy=solve(data,mask,noise,disk_beam,traced_anchor,traced_tangent)
        if xy is not None:
            metrics["path_p90_truth_offset_fwhm"]=score_path(xy,truth,disk_beam)
        rows[name]=metrics
        traces[name]=xy
    evidence = connected(traces.get("primary"),traces.get("child"),disk_beam,np.zeros(2))
    return {"trace":rows,"branch":evidence}, (data,mask,traces,p_spec,c_spec)


def figure(artifacts):
    fig,axs=plt.subplots(2,5,sharex=True,sharey=True,figsize=(12,6))
    for ax,(case,(data,mask,traces,p_spec,c_spec)) in zip(axs.flat,artifacts.items()):
        vmax=np.quantile(data[mask],.96)
        extent=np.array([TARGETS[0,0,0],TARGETS[0,-1,0],TARGETS[0,0,1],TARGETS[-1,0,1]])/1000.
        ax.imshow(np.ma.masked_where(~mask,data),origin="lower",vmin=0,vmax=vmax,
                  extent=extent,cmap="gray",aspect="equal")
        for name in traces:
            path=traces[name]
            color = "#E69F00" if name=="primary" else "#56B4E9"
            spec=p_spec if name=="primary" else c_spec
            for pos,direction in zip(spec[0],spec[1]):
                ax.scatter(*pos/1000.,c=color,s=8,zorder=2)
                ax.arrow(*pos/1000.,*(direction*.27),color=color,width=.012)
            if path is not None:
                ax.plot(*path.T/1000.,color=color,linewidth=.9)
        ax.set_title(case.replace("_"," "))
    fig.supxlabel("Disk x (kpc)")
    fig.supylabel("Disk y (kpc)")
    fig.tight_layout()
    fig.savefig(OUT/"manufactured.png",dpi=120)
    plt.close(fig)


def summary(rows):
    out={}
    for case, entries in rows.items():
        group={}
        for label in ("clean","noisy"):
            selected=[r for r in entries if (r["noise"]==0.)==(label=="clean")]
            paths=[r for r in selected if r["trace"]["primary"]["reason"]=="traced"]
            children=[r for r in selected if "child" in r["trace"] and r["trace"]["child"]["reason"]=="traced"]
            attached=[r for r in selected if r["branch"]["attached"]]
            primary_err=[r["trace"]["primary"]["path_p90_truth_offset_fwhm"] for r in paths]
            child_err=[r["trace"]["child"]["path_p90_truth_offset_fwhm"] for r in attached]
            group[label]={"total":len(selected),"primary_traced":len(paths),"child_traced":len(children),
                          "attached":len(attached),"maximum_primary_p90_error_fwhm":max(primary_err,default=None),
                          "maximum_attached_child_p90_error_fwhm":max(child_err,default=None)}
        out[case]=group
    return out


def main():
    results, control_images = {}, {}
    for beam in (200,220):
        rows={}
        for case in CASES:
            rows[case]=[]
            for noise in (0., .025, .05):
                for repeat in range(1 if noise==0 else REPEATS):
                    result,plotted = run_case(case,beam,noise,repeat)
                    rows[case].append({"noise":noise,"repeat":repeat,**result})
                    if beam==200 and noise==0.:
                        control_images[case]=plotted
            print(beam,case,flush=True)
        results[str(beam)]={"per_run":rows,"summary":summary(rows)}
    figure(control_images)
    results["input_dependencies"]={"preregistration_sha256":digest(OUT/"preregistration.md"),
                                   "script_sha256":digest(Path(__file__))}
    (OUT/"report.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
