"""Screen candidate identity and sky metadata without opening images or object rows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from astropy.coordinates import SkyCoord
import numpy as np

NGC1566_PATTERNS=[r'ngc0*1566(?!\d)',r'(led[aa]|pgc)0*14897(?!\d)',r'eso0*1570*20(?!\d)',r'spanishdancer',r'irasf?0418[89]5503',r'hipassj041954',r'dorado0*53(?!\d)',r'(srga|rx|vv2010c)?j042000[57]?54561[367]']
TARGETS={
    'NGC 1566':([65.00179,-54.93794],NGC1566_PATTERNS),
    'NGC 1672':([71.427083,-59.247194],[r'ngc0*1672(?!\d)',r'(leda|pgc)0*15941(?!\d)',r'eso(lv)?0*1180*43(?:0)?(?!\d)',r'irasf?044495920',r'hipassj044559',r'vv0*826',r'j044542(?:55|2)?59145[017]']),
    'NGC 3627':([170.062333,12.991528],[r'ngc0*3627(?!\d)',r'(messier|m)0*66(?!\d)',r'(leda|pgc)0*34695(?!\d)',r'ugc0*6346(?!\d)',r'(arp|apg)0*16(?!\d)',r'j11201502?1259286',r'irasf111761315',r'ark0*288',r'cgcg0*0670*057',r'arp0*317a',r'mcg0*020*290*019'])
}

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('worktree',type=Path)
p.add_argument('--target',choices=TARGETS,default='NGC 1566')
a=p.parse_args()
root=a.worktree/'datasets/splat_realism_bench'
CENTRE,PATTERNS=TARGETS[a.target]
center=SkyCoord(*CENTRE,unit='deg')
results={}
for filename in ('manifest.json','manifest_iter13_extended.json'):
    manifest=root/filename
    raw=manifest.read_bytes(); v=json.loads(raw)
    rows=v.get('entries',[])+v.get('extended_cutouts',[])+v.get('roman_first_images',[])
    matches={'DEV':0,'HOLDOUT':0,'other':0}
    for e in rows:
        labels=[str(e.get(k,'')) for k in ('object_id','target','name','canonical_id')]
        alias_strings=[re.sub('[^a-z0-9]+','',x.lower()) for x in labels]
        if any(re.search(p,tag) for p in PATTERNS for tag in alias_strings):
            split=e.get('split','other')
            matches[split]=matches.get(split,0)+1
    h=[e for e in rows if e.get('split')=='HOLDOUT' and e.get('ra') is not None and e.get('dec') is not None and e.get('fov_deg')]
    protected=SkyCoord([e['ra'] for e in h],[e['dec'] for e in h],unit='deg')
    half_diag=np.asarray([e['fov_deg'] for e in h])*3600/np.sqrt(2)
    dd=center.separation(protected).arcsec-half_diag
    results[filename]={'sha256':sha256(raw).hexdigest(),'matches':matches,
                       'minimum_protected_footprint_clearance_at_centre_arcsec':float(dd.min()),
                       'protected_footprints_intersecting_10arcmin_candidate_cap':int(np.count_nonzero(dd<600.))}
positive=any(e['matches']['DEV']>0 for e in results.values())
protected=any(e['matches']['HOLDOUT']>0 or e['minimum_protected_footprint_clearance_at_centre_arcsec']<=120. for e in results.values())
print(json.dumps({'candidate':a.target,'centre_icrs_deg':CENTRE,'metadata_only':True,'positive_DEV_identity':positive,
                  'protected_identity_or_core_geometry':protected,'split_results':results},indent=2))
