"""Screen metadata for positively eligible nearby GZ2 unbarred two-arm sources."""
import hashlib
import json
from pathlib import Path
import os
import sys

from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM
import numpy as np
import pandas as pd

ROOT=Path.cwd()
CORPUS=Path(os.environ["ROSSE_GZ2_PROBE_ROOT"])
WORKTREE=ROOT/".worktrees/s0-splats"
OUT=Path(__file__).resolve().parent
B=WORKTREE/"datasets/splat_realism_bench"
sys.path.insert(0,str(ROOT/"src"))
from galaxy_jepa.data.metadata import GZ2_TREE
from galaxy_jepa.data.splits import assignment_unit

TASKS={k:v for k,v in GZ2_TREE.items() if k[:3] in {"t01","t02","t03","t04","t10","t11"}}
RULES={'t01_smooth_or_features_a02_features_or_disk_fraction':.75,
       't02_edgeon_a05_no_fraction':.75,'t03_bar_a07_no_bar_fraction':.70,
       't04_spiral_a08_spiral_fraction':.8,'t11_arms_number_a32_2_fraction':.75}
REACH={'t01':25,'t02':15,'t03':15,'t04':15,'t11':15}
ARTIFACT='t01_smooth_or_features_a03_star_or_artifact_fraction'
IDS=('object_id','dr7objid','specobjid')
COLUMNS=(*IDS,'ra','dec','specz','expAB_r','psfWidth_r','petroRad_r','modelMag_r',
         'petrorad_suspect','total_classifications')
COSMO=FlatLambdaCDM(H0=70,Om0=.3)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    src=CORPUS/"metadata.csv"
    cols=[*COLUMNS,*RULES,ARTIFACT,
          *[f'{k}_{a}_count' for k,answers in TASKS.items() for a in answers]]
    first=[]
    for frame in pd.read_csv(src,usecols=cols,dtype={k:'string' for k in IDS},chunksize=40000):
        mask = frame.specz.between(.001,.025) & (frame.petroRad_r > 6)
        mask &= frame.expAB_r.between(.63,1) & (frame.petrorad_suspect==0)
        mask &= (frame[ARTIFACT]<.10) & (frame.total_classifications>=25)
        for task,answers in TASKS.items():
            key=task[:3]
            if key in REACH:
                mask &= frame[[f'{task}_{a}_count' for a in answers]].sum(axis=1)>=REACH[key]
        for n,value in RULES.items():
            mask &= frame[n]>=value
        first.append(frame.loc[mask,list(COLUMNS)+list(RULES)])
    selection=pd.concat(first)
    n_full=len(selection)
    selection=selection[
        selection.object_id.map(lambda x:assignment_unit(x,0,salt='probe')<.7)
        & selection.object_id.map(lambda x:assignment_unit(x,1729,salt='s0_splats_gz2')<.5)]
    meta=[]
    ids=set()
    for fn,key in [('manifest.json','entries'),('manifest_iter13_extended.json','extended_cutouts')]:
        p=B/fn
        rows=json.loads(p.read_text())[key]
        meta.append((p,rows))
        ids|={str(r.get('object_id','')) for r in rows}
    candidates=[]
    for _,row in selection.iterrows():
        if any(str(row[k]) in ids for k in IDS):
            continue
        center=SkyCoord(row.ra,row.dec,unit='deg')
        safe=[]
        for p,rows in meta:
            if any(any(str(row[k]) in str(rr.get('target',''))+" "+str(rr.get('id','')) for k in IDS)
                   for rr in rows):
                break
            sky=SkyCoord([r['ra'] for r in rows],[r['dec'] for r in rows],unit='deg')
            edge=float(np.min(center.separation(sky).arcsec-
                           np.array([r['fov_deg'] for r in rows])*3600/np.sqrt(2))-72)
            if edge<=120: break
            safe.append(edge)
        if len(safe)!=len(meta):
            continue
        d_da=COSMO.angular_diameter_distance(row.specz).value
        pc_per_arcsec=d_da*1e6*np.deg2rad(1/3600)
        candidate=row.to_dict()
        candidate.update({"positive_split":"probe-train / Splat DEV",
                          "min_existing_manifest_clearance_after_72arcsec_envelope_arcsec":min(safe),
                          "angular_diameter_distance_mpc_model":d_da,
                          "pc_per_arcsec_model":pc_per_arcsec,
                          "native_sdss_fwhm_pc_model":pc_per_arcsec*row.psfWidth_r,
                          "radius_2p7_to_6p2_kpc_arcsec_model":[2700/pc_per_arcsec,6200/pc_per_arcsec],
                          "local_stamp_radius_arcsec":50.688})
        candidates.append(candidate)
    candidates.sort(key=lambda x:(x['native_sdss_fwhm_pc_model'],x['object_id']))
    stage={"metadata_source":str(src),"source_manifest_sha256":digest(CORPUS/"manifest.json"),
           "frozen_manifests_sha256":{p.name:digest(p) for p,_ in meta},"successful_rows":len(candidates),
           "morphology_redshift_preeligible_rows":n_full, "candidate_metadata":candidates}
    (OUT/"gz2_near_shortlist.json").write_text(json.dumps(stage,indent=2)+"\n")
    print(n_full,len(candidates))
    for x in candidates[:12]:
        print(x['object_id'],x['specz'],x['ra'],x['dec'],round(x['native_sdss_fwhm_pc_model']),
              x['radius_2p7_to_6p2_kpc_arcsec_model'],x['petroRad_r'],x['expAB_r'])
if __name__=='__main__':
    main()
