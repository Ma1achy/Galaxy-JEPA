"""Metadata-only eligibility for Orion Bar templates and nested source queries."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from astropy.coordinates import SkyCoord
import numpy as np

tree = Path(sys.argv[1])
path = tree/'datasets/splat_realism_bench'
hashes = {
    'manifest.json':'c1e6343c9e01da6b73ee19ff67172c902faae082b6ff91112aecb654602a0dbd',
    'manifest_iter13_extended.json':'c4853c817356cf3c0513c55c7b8cc299d98ebe21fbef6967cc47897897dfeb53',
}
patterns = (
    r'orionm42',r'(?:messier|^m)0*42$',r'ngc0*1976(?!\d)',r'lbn0*974(?!\d)',
    r'orion(?:nebula|bar|a$|molecularcloud1)',r'omc0*1(?!\d)',r'trapezium',
    r'^(?:m0*43|ngc0*1982|de?mairanebula|cta0*37|3c0*145|pks05320?5[24]?)$',
)
parent_uid = 's5_nebula_2mass_orion_m42_p0'
from astropy import units as u
apertures = {
    'hii':SkyCoord('05h35m20.1545s', '-05d24m59.646s',frame='icrs'),
    'df3':SkyCoord('05h35m20.7095s', '-05d25m20.351s',frame='icrs'),
    'bar_reference':SkyCoord('05h35m20.4749s', '-05d25m10.45s',frame='icrs'),
}
caps = {'hii':6.,'df3':6.,'bar_reference':120.}
result = {}
for name, expected in hashes.items():
    content = (path/name).read_bytes()
    assert sha256(content).hexdigest() == expected
    doc = json.loads(content)
    entries = doc.get('entries',[])+doc.get('extended_cutouts',[])+doc.get('roman_first_images',[])
    if name=='manifest.json':
        parent, = (d for d in entries if d.get('uid')==parent_uid)
        assert parent['split']=='DEV' and parent['object_id']=='orion_m42'
    alias_splits = {'HOLDOUT':0,'DEV':0,'other':0}
    for d in entries:
        # Candidate aliases are compared against frozen metadata only.
        tags = [d.get(k,'') for k in ('object_id','uid','target','name','canonical_id')]
        tags.append(d.get('extra',{}).get('target_name',''))
        aliases = [re.sub('[^a-z0-9]','',str(x).lower()) for x in tags]
        if any(re.search(p,alias) for alias in aliases for p in patterns):
            partition = d.get('split','other')
            alias_splits[partition] = alias_splits.get(partition,0)+1
    protected = [d for d in entries if d.get('split')=='HOLDOUT' and all(d.get(k) is not None for k in ('ra','dec','fov_deg'))]
    centres = SkyCoord([d['ra'] for d in protected],[d['dec'] for d in protected],unit='deg')
    radii = np.array([d['fov_deg'] for d in protected])*3600/np.sqrt(2)
    margins = {k:float((v.separation(centres).arcsec-radii-caps[k]).min()) for k,v in apertures.items()}
    result[name] = {'sha256':expected,'alias_matches':alias_splits,'protected_footprints_screened':len(protected),
                    'protected_clearance_arcsec':margins}
    assert alias_splits['HOLDOUT']==0, 'Conflicting protected alias'
    assert min(margins.values())>120, 'Protected sky overlap or inadequate margin'

pcoord = SkyCoord(parent['ra'],parent['dec'],unit='deg')
ap = {k:{'center_icrs_deg':[v.ra.deg,v.dec.deg],'cap_arcsec':caps[k],
         'parent_inscribed_circle_margin_arcsec':float(parent['fov_deg']*1800-pcoord.separation(v).arcsec-caps[k])}
      for k,v in apertures.items()}
assert min(g['parent_inscribed_circle_margin_arcsec'] for g in ap.values())>0
assert apertures['hii'].separation(apertures['df3']).arcsec>sum(caps[k] for k in ('hii','df3'))
print(json.dumps({'state':'metadata and aggregate counts only','parent_uid':parent_uid,
                  'parent_fov_deg':parent['fov_deg'],'cones':ap,'partitions':result,
                  'template_separation_arcsec':apertures['hii'].separation(apertures['df3']).arcsec},indent=2))
