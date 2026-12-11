"""EXP-0122 source-centre eligibility and beam-geometry sensitivity. CPU only."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent
M61_CENTER=SkyCoord(185.47888,4.47374,unit="deg")
M61_PA,M61_INC=np.deg2rad([312.4,23.5])
ARCMAP=17.e6*np.deg2rad(1/3600)
BEAM=.78*ARCMAP
ANGLE_STEPS=np.arange(0.,360.,22.5)
WINDOWS=[(2.7,5.),(3.8,5.)]
FWHM_TO_SIGMA=np.sqrt(8*np.log(2))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def quant(v):
    a=np.asarray(v)
    return np.quantile(a,[.16,.50,.84]).tolist() if a.size else None

def sky_points(z):
    u_=np.asarray(z)
    east=u_[:,0]*np.sin(M61_PA)-u_[:,1]*np.cos(M61_PA)
    north=u_[:,0]*np.cos(M61_PA)+u_[:,1]*np.sin(M61_PA)
    sky=M61_CENTER.directional_offset_by(np.arctan2(east,north)*u.rad,
                                      (np.linalg.norm(u_,axis=1)/ARCMAP)*u.arcsec)
    return sky

class Footprint:
    def __init__(self, splat, gate):
        self.centre=SkyCoord(*gate["centre_icrs_deg"],unit="deg")
        self.p=gate["catalogue_max_sky_radius_arcsec"]
        self.guard=gate["prospective_containment_margin_arcsec"]
        self.path=splat/"datasets/splat_realism_bench/iteration16_takeover/m61_matched_resolved_continuum/m61-dr10-south-r.fits"
        assert digest(self.path)==gate["exp0084_fits_sha256"]
        with fits.open(self.path) as f:
            im,ivar,bits=[hd.data for hd in f]
            self.w=WCS(f[0].header).celestial
            good=np.isfinite(im)&np.isfinite(ivar)&(ivar>0)&((bits&sum(1<<i for i in (1,3,6,11)))==0)
        self.clearance=distance_transform_edt(good)*.30-.30

    def accept(self, sky):
        x,y=self.w.world_to_pixel(sky)
        distance=map_coordinates(self.clearance,(y,x),order=0,mode="constant",cval=-np.inf)
        accept=(distance>=self.guard)&(self.centre.separation(sky).arcsec<=self.p)
        return accept

    def observations(self, path):
        rows=np.genfromtxt(path,delimiter=",",names=True,dtype=None,encoding="utf-8")
        sky=SkyCoord(rows["RAJ2000"],rows["DECJ2000"],unit="deg")
        field=sky.transform_to(M61_CENTER.skyoffset_frame())
        e,n=field.lon.arcsec*ARCMAP,field.lat.arcsec*ARCMAP
        u=np.column_stack((e*np.sin(M61_PA)+n*np.cos(M61_PA),-e*np.cos(M61_PA)+n*np.sin(M61_PA)))
        v=u/np.array([1.,np.cos(M61_INC)])
        classification=(rows["FLAG_EDGE"]==0)&(rows["FLAG_STAR"]==0)
        for field in ("BPT_NII","BPT_SII","BPT_OI"):
            classification&=rows[field]==0
        a,b=rows["HA6562_FLUX"],rows["HA6562_FLUX_ERR"]
        good=np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)&np.isfinite(rows["HA6562_VEL"])
        good&=np.isfinite(rows["HA6562_VEL_ERR"])&(rows["HA6562_VEL_ERR"]>0)
        good&=np.isfinite(rows["REGION_AREA"])&(rows["REGION_AREA"]>0)
        ratio=np.divide(a,b,out=np.zeros_like(a),where=good)
        selected=self.accept(sky)&classification&good&(ratio>=5)
        log=np.log10(np.where(rows["HA6562_LUM_CORR"]>0,rows["HA6562_LUM_CORR"],np.nan))
        return u[selected],v[selected],log[selected],rows["ENVIRONMENT"][selected],rows["REGION_AREA"][selected]

def dist_stats(sky,disk):
    if len(sky)<2:
        return {"n":len(sky)}
    sky_tree=cKDTree(sky)
    nns=sky_tree.query(sky,k=2)[0][:,1]
    distances=cKDTree(disk).query(disk,k=2)[0][:,1]
    fractions={}
    for num in [1,2]:
        maxdist=num*BEAM
        pairs=sky_tree.query_pairs(maxdist,output_type='ndarray')
        row=np.r_[pairs[:,0],pairs[:,1]]
        col=np.r_[pairs[:,1],pairs[:,0]]
        graph=csr_matrix((np.ones(len(row)),(row,col)),shape=(len(sky),len(sky)))
        groups=connected_components(graph,directed=False,return_labels=False)
        fractions[str(num)]={"nn_fraction_below_beam_multiple":float((nns<maxdist).mean()),
                             "proximity_connected_groups":int(groups),
                             "pair_count":len(pairs)}
    return {"n":len(sky),"sky_nearest_neighbour_pc_16_50_84":quant(nns),
            "disk_nearest_neighbour_pc_16_50_84":quant(distances),
            "sky_nearest_neighbour_pc_min":float(nns.min()),"beam_geometry":fractions}

def kernel_stats(details, H):
    sigma=np.array([r['sigma'] for r in details])*H
    rotation=Rotation.from_quat([r['q'] for r in details]).as_matrix()
    cov=(rotation*sigma[:,None,:]**2) @ rotation.transpose(0,2,1)
    P=np.array([[1,0,0],[0,np.cos(M61_INC),-np.sin(M61_INC)]])
    vals=np.linalg.eigvalsh(P@cov@P.T)
    geom=np.sqrt(np.sqrt(np.prod(vals,axis=1)))*FWHM_TO_SIGMA
    vals_matched=vals+(BEAM/FWHM_TO_SIGMA)**2
    matched=np.sqrt(np.sqrt(np.prod(vals_matched,axis=1)))*FWHM_TO_SIGMA
    return geom,matched

def main():
    po=argparse.ArgumentParser(description=__doc__)
    po.add_argument("worktree",type=Path)
    po.add_argument("observation",type=Path)
    a=po.parse_args()
    observation=a.observation.resolve()
    splat=a.worktree.resolve()
    dataset=splat/"datasets/splat_realism_bench/iteration16_takeover"
    syn=dataset/"synthetic_m51_profiles"
    parent=splat/"docs/research/experiments/EXP-0067"
    third=dataset/"spiral_source_witness/source-input.json.gz"
    with gzip.open(third,'rt') as f:
        prior=json.load(f)
    inputs={k:digest(v) for k,v in {
        "EXP0067 capture manifest":syn/"manifest.json",
        "EXP0067 source manifest":parent/"control-source.sha256",
        "EXP0079 packed witness":third,
        "EXP0118 signed report":splat/"docs/research/experiments/EXP-0118/trace-report.json",
        "EXP0119 bounds":observation/"gate.json",
        "EXP0119 raw catalogue":observation/"m61-nebulae-65arcsec.csv",
        "EXP0119 measurement":observation/"measurement.json",
    }.items()}
    m=json.loads((syn/"manifest.json").read_text())
    centres=json.loads((ROOT/"centres.json").read_text())
    assert centres["camera_manifest_sha256"]==inputs["EXP0067 capture manifest"]
    assert centres["source_manifest_sha256"]==inputs["EXP0067 source manifest"]
    for seed,exp in m["captures"]["probe"].items():
        h=digest(syn/"probe"/f"{seed}.f32")
        assert h==exp
        inputs[f'EXP0067 synthetic probe bytes {seed}']=h
    gate=json.loads((observation/"gate.json").read_text())
    frozen=json.loads((observation/"measurement.json").read_text())
    p=Footprint(splat,gate)
    assert frozen["catalogue_hash"]==inputs["EXP0119 raw catalogue"]
    osky,odisk,lum,env,area=p.observations(observation/"m61-nebulae-65arcsec.csv")
    assert len(osky)==frozen["counts"]["qualify_centroid_and_3FWHM_continuum_mask_margin"]==1066
    assert np.isin(env,[5,6]).sum()==609
    orad=np.linalg.norm(odisk,axis=1)/1000
    results={"input_sha256":inputs,"metadata":{"observation_beam_pc":BEAM,
        "matched_detected_object_score_permitted":False,
        "source_scale_prior_pc_per_hr":3700,"archived_scene_pc_per_px":m["scenePixelArcsec"]*(8.58e6*np.deg2rad(1/3600)),"f657n_source_raster_stage":"byte hashes only, no pixel extraction",
        "exact_3d_camera_6_7":m['camera'],"run_angle_deg":ANGLE_STEPS.tolist(),
        "raw_macro_centres_sha256":digest(ROOT/"centres.json"),
        "nonequivalence":"Bright H-alpha weighted observed region centroids vs geometry of authored macro emitters."},
        "windows":{},"generator":{}}
    for low,high in WINDOWS:
        j=(orad>=low)&(orad<high)
        window={"observed":{},"synthetic":{}}
        for k,l in {"all":j,"arm_labels_5_6":j&np.isin(env,[5,6]),
                    "Halpha_logL_corrected_38p5_sensitivity":j&(lum>=38.5)}.items():
            window["observed"][k]=dist_stats(osky[l],odisk[l])
            window["observed"][k]["catalogue_equivalent_area_diameter_pc_16_50_84"] = quant(
                2*np.sqrt(area[l]/np.pi)*.2*ARCMAP)
        results["windows"][f"{low}-{high}"]=window
    f,aa=plt.subplots(1,4,figsize=(13,3.7),constrained_layout=True)
    j=(orad>=3.8)&(orad<5.0)
    aa[0].scatter(*(odisk[j].T/1000),c=np.where(np.isin(env[j],[5,6]),"#bf7436","#44899b"),s=7)
    aa[0].set_title(f"M61 qualified points ({j.sum()})")
    for panel,(seed,s0) in enumerate(centres["rows"].items(),1):
        assert s0["full_packed_sha256"]==prior["rows"][seed]["allPackedMacroSha256"]
        detail=s0["centres"]
        old_hii={x['id']:x for x in prior['rows'][seed]['packed'] if x['group']=='hii'}
        assert set(old_hii)=={v['id'] for v in detail}
        assert all(old_hii[r['id']]['xyz']==r['xyz'] for r in detail)
        xyz=np.array([r["xyz"] for r in detail])
        geom,matched=kernel_stats(detail,3700.)
        half=m["side"]/2
        pix_pc=m["scenePixelArcsec"]*(8.58e6*np.deg2rad(1/3600))
        old_projection=(np.array([r["projection"] for r in detail])-half)*pix_pc/3700.
        geometric=xyz[:,0:2].copy()
        geometric[:,1]-=xyz[:,2]*np.tan(np.deg2rad(m["camera"]["inclDeg"]))
        rebuilt=old_projection/np.array([1.,np.cos(np.deg2rad(m["camera"]["inclDeg"]))])
        err=np.max(np.abs(rebuilt-geometric))
        assert err<2e-7
        results["generator"][seed]={"macro_count":s0["macro_count"],"generated_HII_centres":len(detail),
            "kind2_anchor_subset_count":s0["giant_anchor_subset_count"],
            "full_packed_sha256":s0["full_packed_sha256"],
            "capture_projection_replay_max_error_hr":float(err),
            "height_projection_offset_from_face_on_pc_16_50_84":quant(np.linalg.norm((geometric-xyz[:,0:2])*3700,axis=1)),
            "kernel_projected_geometric_FWHM_pc_16_50_84":quant(geom),
            "kernel_geometric_FWHM_with_64pc_PSF_pc_16_50_84":quant(matched),
            "positive_intrinsic_selected_diffuse_tabular_nebular_sum_over_hii_sum":(
               sum(x['line'] for x in prior["rows"][seed]['packed'] if x['group']!='hii')/
               sum(x['line'] for x in prior["rows"][seed]['packed'] if x['group']=='hii'))}
        for low,high in WINDOWS:
            payload={}
            for H in [3300.,3700.,4100.]:
                angles={}
                for angle in ANGLE_STEPS:
                    phi=np.deg2rad(angle)
                    rotation=np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
                    disc0=xyz[:,:2]@rotation.T
                    sky=(disc0*np.array([1.,np.cos(M61_INC)])) * H
                    sky[:,1]-=xyz[:,2]*np.sin(M61_INC)*H
                    disk=sky/np.array([1.,np.cos(M61_INC)])
                    radial=np.linalg.norm(disk,axis=1)/1000
                    eligible=(radial>=low)&(radial<high)
                    use=p.accept(sky_points(sky))&eligible
                    angles[str(angle)]={**dist_stats(sky[use],disk[use]),"pre_mask_n":int(eligible.sum())}
                    if H==3700 and (low,high)==(3.8,5.) and angle==0:
                        aa[panel].scatter(*(disk[use].T/1000),c="#b085c2",s=7)
                        aa[panel].set_title(f"Seed {seed} macro centres ({use.sum()})")
                payload[str(H)]={"active_count_range":[min(a["n"] for a in angles.values()),max(a["n"] for a in angles.values())],
                                 "angular_rotations":angles}
            results["windows"][f"{low}-{high}"]["synthetic"][seed]=payload
    for ax in aa:
        ax.set(xlim=(-5.3,5.3),ylim=(-5.3,5.3),aspect='equal',xlabel="Disk kpc")
        for rad in (3.8,5.0):
            c=plt.Circle((0,0),rad,fill=False,color='gray',alpha=.8,lw=.6,ls=':')
            ax.add_patch(c)
    f.suptitle("DEV geometry only • fixed 3.8–5.0 kpc annulus • known optical mask")
    f.savefig(ROOT/"centres_support.png",dpi=140)
    (ROOT/"report.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")

if __name__=="__main__": main()
