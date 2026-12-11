"""Choose a recorded DEV SDSS field with full conservative sky separation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
import numpy as np
import pandas as pd


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def split(oid,seed,salt):
    return int.from_bytes(sha256(f'{seed}:{salt}:{int(oid)}'.encode()).digest()[:8],'big')/2**64


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('worktree',type=Path)
    p.add_argument('source',type=Path)
    p.add_argument('--permit-no-candidate',action='store_true')
    a=p.parse_args()
    root=a.worktree/'datasets/splat_realism_bench'
    observed=root/'iteration16_takeover/gz2_grand_design_2arm'
    cohort=observed/'dev_sample_manifest.json'
    record=json.loads(cohort.read_text())
    assert digest(a.source/'manifest.json')==record['source_manifest_sha256']
    cols=['object_id','ra','dec','run','rerun','camcol','field']
    df=pd.read_csv(a.source/'metadata.csv',usecols=cols,dtype={'object_id':str})
    assert len(df)==record['source_metadata_rows']
    assert np.all(np.isfinite(df[['ra','dec']]))
    catalog=SkyCoord(df.ra,df.dec,unit='deg')
    guarded=[]
    for name in ('manifest.json','manifest_iter13_extended.json'):
        path=root/name
        j=json.loads(path.read_text())
        entries=j.get('entries',[])+j.get('extended_cutouts',[])+j.get('roman_first_images',[])
        rows=[x for x in entries if x.get('split')=='HOLDOUT']
        coords=SkyCoord([d['ra'] for d in rows],[d['dec'] for d in rows],unit='deg')
        extent=np.asarray([d['fov_deg'] for d in rows])*3600/np.sqrt(2)
        identities={str(d.get('object_id') or d.get('target') or '').lower() for d in rows}
        guarded.append((name,digest(path),coords,extent,identities))
    assert guarded[0][1]==record['splat_frozen_manifest_sha256']
    # Any target within a 2048×1489 detector field is at most one diagonal from its far corner.
    # 0.400″ rather than 0.396″ and additional 5″ pad make this a conservative pre-header plane cap.
    bound=np.hypot(2048,1489)*.4+5
    stamp=np.sqrt(2)*101.376/2
    output={'source_cohort_sha256':digest(cohort),'corpus_manifest_sha256':record['source_manifest_sha256'],
            'metadata_count':len(df),'candidate_frame_bound_arcsec':bound,'guard_arcsec':120.,
            'corpus_protected_cutout_corner_bound_arcsec':stamp,'tested':[]}
    strong=[]
    for row in record['entries']:
        oid=row['object_id']
        assert row['split']=='DEV' and row['probe_split']=='train'
        assert split(oid,0,'probe')<.7 and split(oid,1729,'s0_splats_gz2')<.5
        exact=df[df.object_id==oid]
        assert len(exact)==1
        for key in ('run','rerun','camcol','field'):
            assert int(exact.iloc[0][key])==row[key]
        assert abs(exact.iloc[0]['ra']-row['ra'])<1e-7 and abs(exact.iloc[0]['dec']-row['dec'])<1e-7
        ctr=SkyCoord(row['ra'],row['dec'],unit='deg')
        safe={}
        for name,sha,sky,extent,ids in guarded:
            assert not {str(row[k]).lower() for k in ('object_id','dr7objid','specobjid')} & ids
            safe[name]={'sha256':sha,'frame_clearance_arcsec':float(np.min(ctr.separation(sky).arcsec-extent-bound))}
        nearby=ctr.separation(catalog).arcsec
        ids=np.flatnonzero(nearby<2500)
        protected_ids=[i for i in ids if split(df.object_id[i],0,'probe')>=.7 or split(df.object_id[i],1729,'s0_splats_gz2')>=.5]
        minimum=float(np.min(nearby[protected_ids]-bound-stamp)) if protected_ids else 2500-bound-stamp
        description={k:row[k] for k in ('object_id','dr7objid','ra','dec','rerun','run','camcol','field','psfWidth_r','split','probe_split','u_probe','u_splat')}
        description.update(margins=safe,minimum_corpus_angular_clearance_arcsec=minimum,conservative_bound_pass=minimum>120 and all(x['frame_clearance_arcsec']>120 for x in safe.values()))
        output['tested'].append(description)
        if description['conservative_bound_pass']:
            strong.append((min(minimum,*[x['frame_clearance_arcsec'] for x in safe.values()]),row,description))
    if not strong and not a.permit_no_candidate:
        raise ValueError('No conservative full-frame scope passed')
    if strong:
        _, row, description=max(strong,key=lambda x:x[0])
        stamp_path=observed/row['native_path']
        assert digest(stamp_path)==row['native_sha256']
        output['selected']={**description,'native_sha256':row['native_sha256'],'native_path':str(stamp_path.relative_to(a.worktree))}
    print(json.dumps(output,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
