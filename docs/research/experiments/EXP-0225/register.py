"""Register author GPLOT vector strokes without opening a science raster."""
from collections import defaultdict,Counter
import csv,json,re,sys
from hashlib import sha256
from pathlib import Path
import warnings
from xml.etree import ElementTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from scipy.optimize import least_squares,minimize_scalar,linear_sum_assignment
from scipy.spatial import cKDTree
from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS,FITSFixedWarning

OUT=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1]).resolve()
EPS=(OUT/"figure3-author.eps",OUT/"figure5b-author.eps",OUT/"figure5d-author.eps")
SVG=OUT/"figure3-page.svg"
COS=np.cos(np.deg2rad(47+12/60+40/3600.))
TOKEN=re.compile(r"[-+]?\d+|[a-zA-Z]+")
CAL_BAND=(3825,7800)
RED=2
BLUE=4


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Drawing:
    """Read GPLOT stroke operators as records. This does not execute PostScript."""
    def __init__(self,path):
        raw=path.read_text("ascii")
        body=raw.split("%%EndPageSetup\n",1)[1].split("showpage",1)[0]
        self.moves=defaultdict(list)
        self.operators=Counter()
        t=TOKEN.findall(body)
        stack=[]
        color,width=1,1
        point=None
        for x in t:
            if re.fullmatch(r"[-+]?\d+",x):
                stack.append(int(x))
                continue
            if x=="SCI":
                assert len(stack)==1
                color=stack[0]
            elif x=="SLW":
                assert len(stack)==1
                width=stack[0]
            elif x in ("l","c","d"):
                need=4 if x=="l" else 2
                assert len(stack)==need,(x,stack)
                if x=="l":
                    point=np.array(stack[2:])
                elif x=="d":
                    point=np.array(stack)
                start=point.copy()
                if x!="d":
                    point=point+np.array(stack[:2])
                self.moves[color,width].append([start,point])
            else:
                raise ValueError(f"Unexpected GPLOT operation {x!r}; no PostScript was evaluated")
            self.operators[x]+=1
            stack.clear()
        assert not stack
        self.moves={k:np.array(v,dtype=float) for k,v in self.moves.items()}


def key_ticks(d,bounds):
    x0,y0,x1,y1=bounds
    a=d.moves[1,2]
    dz=a[:,1]-a[:,0]
    bot=np.sort(a[(a[:,0,1]==y0)&(dz[:,0]==0)&(dz[:,1]==66),0,0])
    lft=np.sort(a[(a[:,0,0]==x0)&(dz[:,1]==0)&(dz[:,0]==66),0,1])
    top=np.sort(a[(a[:,0,1]==y1)&(dz[:,0]==0)&(dz[:,1]==-65),0,0])
    rgt=np.sort(a[(a[:,0,0]==x1)&(dz[:,1]==0)&(dz[:,0]==-66),0,1])
    assert len(bot)==len(top) and len(lft)==len(rgt)
    return bot,lft,top,rgt


def y_axis(tick,y):
    return 30.+(y-tick[0])*20./(tick[-1]-tick[0])


def from_f5(p,x,y):
    return np.column_stack(((56.-(p[:,0]-x[0])*8./(x[-1]-x[0])-50.)*15.*COS,
                            y_axis(y,p[:,1])-40.))


def to_sky(tangent):
    ra=13.*15.+29.*15/60.+(50.+tangent[...,0]/(15.*COS))*15./3600.
    de=47.+12./60.+(40.+tangent[...,1])/3600.
    return SkyCoord(ra, de, unit="deg",frame="fk5").icrs


def coordinate_error(d):
    return {"count":int(len(d)),"median_arcsec":float(np.median(d)),
            "rms_arcsec":float(np.sqrt(np.mean(d*d))),"maximum_arcsec":float(np.max(d)),
            "p90_arcsec":float(np.quantile(d,.9))}


def read_labels(path):
    with path.open() as f:
        r=list(csv.DictReader(f))
    right=SkyCoord([float(x["ra_deg"]) for x in r],[float(x["dec_deg"]) for x in r],unit="deg",frame="fk5")
    tangent=np.column_stack(((right.ra.hour-13-29./60.)*3600.0-50.,
                             (right.dec.deg-47-12/60.)*3600.-40.))
    tangent[:,0]*=15.*COS
    return [int(x["id"]) for x in r],tangent


def marker_check(d,x,y,color,table):
    marks=d.moves[color,4]  # drawn crosses, alternating diagonals from the published body
    assert len(marks)%2==0
    pairs=marks.reshape(-1,2,2,2)
    assert np.all(np.linalg.norm(pairs[:,0].mean(axis=1)-pairs[:,1].mean(axis=1),axis=1)<=1)
    observed=from_f5(pairs.mean(axis=(1,2)),x,y)
    ids,catalog=read_labels(table)
    distances=np.linalg.norm(observed[:,None,:]-catalog[None,:,:],axis=2)
    a,b=linear_sum_assignment(distances)
    assert observed.shape==catalog.shape
    closest=distances[a,b]
    ambiguous=int(sum(np.count_nonzero(distances[i] <= closest[j]+.3)>1 for j,i in enumerate(a)))
    return {"colour":color,"fiducials_used_in_fit":0,"ambiguous_within_0_30_arcsec":ambiguous,
            "residuals":coordinate_error(closest),
            "positions":[{"catalogue_id":ids[j],"residual_arcsec":float(distances[i,j]),
                          "eps_reconstructed_east_north_arcsec":observed[i].tolist()} for i,j in zip(a,b)]}


def vertices(paths):
    arr=np.unique(paths.reshape(-1,2),axis=0)
    return arr


def compare_pdf(svg,eps):
    root=ElementTree.parse(svg).getroot()
    assert not list(root.iter("{http://www.w3.org/2000/svg}image"))
    node="{http://www.w3.org/2000/svg}path"
    color={RED:"rgb(100%, 0%, 0%)",BLUE:"rgb(0%, 0%, 100%)"}
    prob={}
    seen=Counter()
    for name,k in color.items():
        vectors=[]
        possible=[p for p in root.iter(node) if p.attrib.get("stroke")==k]
        for p in possible:
            seen[name,p.attrib.get("stroke-width")]+=1
        if not possible:
            continue
        widths=Counter(n.attrib.get("stroke-width") for n in possible)
        chosen=widths.most_common(1)[0][0]
        for p in possible:
            if p.attrib.get("stroke-width")!=chosen:
                continue
            z=[float(q) for q in re.findall(r"-?\d*\.?\d+",p.attrib["d"])]
            assert len(z)==4,(len(z),p.attrib)
            assert p.attrib["transform"]=="matrix(0.1, 0, 0, -0.1, 0, 792)"
            vectors.append(np.array(z).reshape(2,2)*[.1,-.1]+[0.,792.])
        e=eps.moves[name,3]
        observed=np.array(vectors)
        assert e.shape==observed.shape,(name,e.shape,observed.shape,seen)
        src=e.reshape(-1,2)
        pix=observed.reshape(-1,2)
        def split(x):
            return x<np.quantile(x,.7)
        ok=split(src[:,0])
        lm=np.linalg.lstsq(np.column_stack((src[ok],np.ones(ok.sum()))),pix[ok],rcond=None)[0]
        pred=np.column_stack((src[~ok],np.ones((~ok).sum())))@lm
        resid=np.linalg.norm(pred-pix[~ok],axis=1)
        prob[name]={"edge_count":len(e),"pdf_stroke_width_fixed":chosen,"held_vertices":int((~ok).sum()),
                    "held_rms_pdf_points":float(np.sqrt(np.mean(resid**2))),
                    "held_max_pdf_points":float(np.max(resid))}
    return prob


def line_components(segments):
    edges=np.unique(np.sort(np.array(segments,dtype=int).view([("x",int),("y",int)]).reshape(-1,2),axis=1),axis=0)
    edges=edges.view(int).reshape(-1,2,2)
    links=defaultdict(set)
    for a,b in edges:
        a,b=tuple(a),tuple(b)
        if a!=b:
            links[a].add(b);links[b].add(a)
    TODO=set(links)
    comp=[]
    while TODO:
        pending=[min(TODO)]
        component=set()
        while pending:
            n=pending.pop()
            if n in TODO:
                TODO.remove(n)
                component.add(n)
                pending.extend(links[n]&TODO)
        points=np.array(sorted(component),dtype=float)
        leaves=sorted(n for n in component if len(links[n])==1)
        unique_edges=np.array([(a,b) for a in sorted(component) for b in sorted(links[a]) if a<b],dtype=float)
        comp.append((points,leaves,unique_edges))
    return sorted(comp,key=lambda v:(-len(v[0]),v[0][0,0],v[0][0,1]))


def plot(fig3,tangent,labels):
    fig,axs=plt.subplots(2,1,figsize=(11,6),sharex=True,sharey=True)
    axs[0].add_collection(LineCollection(tangent(fig3.moves[1,3].reshape(-1,2)).reshape(-1,2,2),
                                        colors="#c4c4c4",linewidths=.32))
    for ax in axs:
        for color,k in ((RED,"#ba422e"),(BLUE,"#315dba")):
            lines=tangent(fig3.moves[color,3].reshape(-1,2)).reshape(-1,2,2)
            ax.add_collection(LineCollection(lines,colors=k,linewidths=.9))
        for name,p in labels:
            q=tangent(np.array([p]))[0]
            ax.annotate(name,q+[0.,1.1],color="#972b1c",fontsize=9)
        ax.autoscale()
        ax.set_aspect("equal")
    axs[0].set_title("Author overlays on their published CO contour vectors")
    axs[1].set_title("Recovered labelled region paths only")
    fig.supxlabel("East offset (arcsec)")
    fig.supylabel("North offset (arcsec)")
    fig.tight_layout()
    fig.savefig(OUT/"registered-vector-review.png",dpi=135)
    plt.close(fig)


def main():
    a,b,d=(Drawing(p) for p in EPS)
    k3=key_ticks(a,(1378,1181,10161,4512))
    k5=key_ticks(b,(1378,1181,9941,4429))
    k5d=key_ticks(d,(1378,1181,9941,4429))
    assert all(np.array_equal(q,r) for q,r in zip(k5,k5d))
    f5x,f5y=k5[:2]
    f3x,f3y=k3[:2]
    assert f5x.tolist()==[1443.,3449.,5455.,7461.,9467.]
    assert f3x.tolist()==[2130.,3502.,4874.,6245.,7617.,8988.]
    hold_f5_dec=float(y_axis(f5y,f5y[1])-40.)
    hold_f3_dec=float(y_axis(f3y,f3y[1])-40.)
    held_x=np.abs((56.-(f5x[1:-1]-f5x[0])*8/(f5x[-1]-f5x[0])-[54.,52.,50.])*15*COS)
    markers={"spur":marker_check(b,f5x,f5y,2,OUT/"hii-spurs.csv"),
             "arm":marker_check(b,f5x,f5y,4,OUT/"hii-arm.csv")}
    scale=20/(f3y[-1]-f3y[0])
    def nominal(p):
        p=np.array(p)
        return np.column_stack(((7617.-p[:,0])*scale, y_axis(f3y,p[:,1])-40.))
    common3=vertices(a.moves[1,3]);common5=vertices(b.moves[15,3])
    p3,p5=nominal(common3),from_f5(common5,f5x,f5y)
    prepared=cKDTree(p5)
    train=(common3[:,0]>=CAL_BAND[0])&(common3[:,0]<=CAL_BAND[1])
    def objective(x):
        residual=prepared.query(p3[train]+[x,0.])[0]
        return np.mean(np.minimum(residual,.3)**2)
    # Bounds encompass the rounding interval of the printed RA mark.
    x_trials=np.arange(-5.,5.001,.05)
    pivot=x_trials[np.argmin([objective(s) for s in x_trials])]
    sol=minimize_scalar(objective,bounds=(pivot-.05,pivot+.05),method="bounded")
    best=float(sol.x)
    def registered(p):
        return nominal(p)+[best,0.]
    co_delta=prepared.query(registered(common3))[0]
    held=(~train)&(common3[:,0]>1550)&(common3[:,0]<9860)&(common3[:,1]>1230)&(common3[:,1]<4400)
    pdf_compare=compare_pdf(SVG,a)
    prior=json.loads((OUT/"admission-0215.json").read_text())
    src=ROOT/"docs/research/experiments/EXP-0136/moment.header"
    assert digest(src)==prior["verified_local_fits_header_sha256"]
    raw=Header.fromstring(src.read_text())
    del raw["BLANK"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",FITSFixedWarning)
        w=WCS(raw,naxis=2)
    x0,y0,x1,y1=prior["figure_with_common_beam_padding"]["source_x_y_half_open"]
    region={}
    for name,color in (("spur",RED),("arm",BLUE)):
        paths=a.moves[color,3]
        components=line_components(paths)
        physical=to_sky(registered(paths.reshape(-1,2)))
        projected=np.column_stack(w.world_to_pixel(physical))
        margin=float(np.min(np.r_[projected.min(axis=0)-[x0,y0],np.array([x1,y1])-projected.max(axis=0)]))
        assert margin>0
        region[name]={"segments":len(paths),"margin_to_admitted_padded_edge_native_pixel":margin,
                      "registered_native_xy_min":projected.min(axis=0).tolist(),
                      "registered_native_xy_max":projected.max(axis=0).tolist(),"components":[
            {"vertices":len(nodes),"tips":len(tips),"bounds_eps":[nodes.min(axis=0).tolist(),nodes.max(axis=0).tolist()],
             "touches_panel_edge":bool(((nodes[:,0]==1378)|(nodes[:,0]==10161)|(nodes[:,1]==1181)|(nodes[:,1]==4512)).any())}
            for nodes,tips,edges in components]}
    polygon={"parent_arm_author_eps_segments":a.moves[BLUE,3].tolist(),
             "all_nine_spur_author_eps_segments":a.moves[RED,3].tolist()}
    (OUT/"author-paths.json").write_text(json.dumps(polygon,indent=1)+"\n")
    labels=[("S1",(2300,2720)),("S2",(2530,3500)),("S3",(3330,3400)),("S4",(4020,3650)),
            ("S5",(4450,3990)),("S6",(5340,4390)),("S7",(6430,3860)),("S8",(7530,4160)),("S9",(8870,3620))]
    plot(a,registered,labels)
    report={"source_hashes":{p.name:digest(p) for p in EPS+(SVG,) if p.exists()},
            "held_ticks":{"fig3_dec40_arcsec":hold_f3_dec,"fig5_dec40_arcsec":hold_f5_dec,
                          "fig5_inner_ra_arcsec":held_x.tolist(),"fig3_ra_labels_round_to_time_seconds":True},
            "markers":markers,"fig3_horizontal_offset_arcsec":best,
            "fit_co_contour_residual":coordinate_error(co_delta[train]),
            "held_co_contour_residual":coordinate_error(co_delta[held]),
            "held_nominal_co_contour_residual":coordinate_error(prepared.query(p3[held])[0]),
            "pdf_vs_eps":pdf_compare,"ranges":region,
            "assessment_scope":{"label_admission_bounds_xy_half_open":[x0,y0,x1,y1],"science_pixel_values_read":0,
                "observing_raster_objects_in_pdf_page46":0,"figure4_raster_decoded":False}}
    (OUT/"registration-report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:report[k] for k in ("held_ticks","fig3_horizontal_offset_arcsec","held_co_contour_residual","pdf_vs_eps","ranges")},indent=2))


if __name__=="__main__":
    main()
