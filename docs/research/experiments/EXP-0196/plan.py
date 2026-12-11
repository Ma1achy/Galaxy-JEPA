"""Certify and price complete Orion IFU plane ranges using cached headers only."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS
import numpy as np

worktree, obs, design_dir, cache = map(Path,sys.argv[1:5])
frozen = json.loads((obs/'gate.json').read_text())
design = json.loads((design_dir/'design.json').read_text())
metadata = json.loads((cache/'headers.json').read_text())
narrow = json.loads((cache/'range-plan.json').read_text())
bands = {'t-g140h':'G140H','t-g235h':'G235H','t-g395h':'G395H'}
exts = ('SCI','ERR','DQ','WMAP')
bounds = {}
for name, expected in frozen['partitions'].items():
    raw = (worktree/'datasets/splat_realism_bench'/name).read_bytes()
    assert sha256(raw).hexdigest()==expected['sha256']
    catalogue = json.loads(raw)
    rows = catalogue.get('entries',[])+catalogue.get('extended_cutouts',[])+catalogue.get('roman_first_images',[])
    if name=='manifest.json':
        parent, = [r for r in rows if r.get('uid')==frozen['parent_uid']]
        assert parent['split']=='DEV' and parent['object_id']=='orion_m42'
    protected = [r for r in rows if r.get('split')=='HOLDOUT']
    with_geometry = [r for r in protected if all(r.get(k) is not None for k in ('ra','dec','fov_deg'))]
    assert len(with_geometry)==len(protected)==expected['protected_footprints_screened']
    centres = SkyCoord([r['ra'] for r in with_geometry],[r['dec'] for r in with_geometry],unit='deg')
    radius = np.array([r['fov_deg'] for r in with_geometry])*3600/np.sqrt(2)
    bounds[name]=(centres,radius)
parent_centre = SkyCoord(parent['ra'],parent['dec'],unit='deg')
parent_radius = parent['fov_deg']*1800
cap = frozen['cones']['bar_reference']
cap_centre = SkyCoord(*cap['center_icrs_deg'],unit='deg')
cap_radius = cap['cap_arcsec']
certificates={}
requests=[]

for band,record in metadata.items():
    assert record['state']=='complete header read only' and record['etag']
    hdu = {h['keywords'].get('EXTNAME','PRIMARY'):h for h in record['hdus']}
    path = cache/'fits-headers'/f'{band}-01-SCI.header'
    hbuf = path.read_bytes()
    assert hdu['SCI']['sha256']==sha256(hbuf).hexdigest()
    h = Header.fromstring(hbuf.decode('ascii'))
    nx,ny,nz = [h[f'NAXIS{i}'] for i in range(1,4)]
    assert h['CTYPE1']=='RA---TAN' and h['CTYPE2']=='DEC--TAN' and h['CTYPE3']=='WAVE'
    assert h['CUNIT3']=='um' and h['CDELT3']>0 and h['PC3_3']==1
    assert all(h[f'PC{i}_{j}']==0 for i,j in ((1,3),(2,3),(3,1),(3,2)))
    assert not any(key.startswith(('PV','SIP','A_','B_','AP_','BP_','CPDIS','D2IM')) for key in h)
    celestial = WCS(h,fix=False).celestial
    assert not celestial.has_distortion
    corners = celestial.pixel_to_world([-.5,nx-.5,nx-.5,-.5],[-.5,-.5,ny-.5,ny-.5])
    centre = celestial.pixel_to_world((nx-1)/2,(ny-1)/2)
    u = corners.cartesian.xyz.value.T
    c = centre.cartesian.xyz.value
    signed = np.cross(u,np.roll(u,-1,axis=0))@c
    assert np.all(signed>0) or np.all(signed<0)
    assert np.all((u@c)>0), 'Full TAN quadrilateral must stay inside a hemisphere'
    # TAN is the gnomonic projection: every pixel boundary edge back-projects
    # to a great-circle arc. Small geodesically convex caps containing all
    # vertices therefore contain the whole detector footprint, including edges.
    parent_seps = parent_centre.separation(corners).arcsec
    cap_seps = cap_centre.separation(corners).arcsec
    outer_radius = float(centre.separation(corners).arcsec.max())
    protected_clearance={name:float(np.min(centre.separation(cs).arcsec-rad)-outer_radius)
                         for name,(cs,rad) in bounds.items()}
    assert float(parent_seps.max())<parent_radius and float(cap_seps.max())<cap_radius
    assert min(protected_clearance.values())>120
    certificates[band]={
        'centre_icrs_deg':[float(centre.ra.deg),float(centre.dec.deg)],
        'corners_icrs_deg':list(zip(corners.ra.deg.tolist(),corners.dec.deg.tolist())),
        'corner_separations_from_dev_parent_arcsec':parent_seps.tolist(),
        'minimum_clearance_from_parent_inscribed_cap_arcsec':float(parent_radius-parent_seps.max()),
        'minimum_clearance_from_preexisting_120arcsec_geometric_cap_arcsec':float(cap_radius-cap_seps.max()),
        'full_plane_bounding_radius_arcsec':outer_radius,
        'minimum_clearance_to_protected_footprint_caps_arcsec':protected_clearance,
        'shape_zyx':[nz,ny,nx],'plane_bytes_per_extension':4*nx*ny,
    }
    wave = h['CRVAL3']+(np.arange(nz)+1-h['CRPIX3'])*h['CDELT3']
    for target in (t for t in design['targets'] if bands[t['spectrum_table']]==band):
        name = target['transition']
        match = re.search(r'BETWEEN ([0-9.]+) AND ([0-9.]+)',target['spectrum_query'])
        lo,hi = map(float,match.groups())
        indices = np.flatnonzero((wave>=lo)&(wave<=hi))
        assert len(indices)>0 and np.all(np.diff(indices)==1)
        z0,z1 = int(indices[0]),int(indices[-1])
        assert [z0,z1]==narrow['windows'][name]['zero_based_inclusive_planes']
        for ext in exts:
            e = hdu[ext]
            q = e['keywords']
            assert (q['NAXIS'],q['NAXIS1'],q['NAXIS2'],q['NAXIS3'],abs(q['BITPIX']))==(3,nx,ny,nz,32)
            expected = 4*nx*ny*nz
            assert q['XTENSION'].strip()=='IMAGE' and e['data_bytes']==expected
            for k in ('CTYPE1','CTYPE2','CTYPE3','CDELT1','CDELT2','CDELT3','CRVAL1','CRVAL2','CRVAL3','CRPIX1','CRPIX2','CRPIX3'):
                assert k not in q or q[k]==h[k]
            plane_bytes = 4*nx*ny
            start = e['data_start']+z0*plane_bytes
            stop = e['data_start']+(z1+1)*plane_bytes-1
            assert e['data_start']<=start<=stop<e['data_start']+expected<=record['file_bytes']
            requests.append({'line':name,'grating':band,'extension':ext,'url':record['url'],'etag':record['etag'],
                             'if_match':record['etag'],'file_bytes':record['file_bytes'],
                             'zero_based_inclusive_planes':[z0,z1],
                             'expected_content_range':f"bytes {start}-{stop}/{record['file_bytes']}",
                             'http_range':f'bytes={start}-{stop}','start':start,'end_inclusive':stop,
                             'payload_bytes':stop-start+1,'requested_wave_centre_bounds_um':[lo,hi],
                             'covered_wave_centres_first_last_um':[float(wave[z0]),float(wave[z1])]})

for band in metadata:
    same = sorted((r['start'],r['end_inclusive']) for r in requests if r['grating']==band)
    assert all(a[1]+1<b[0] for a,b in zip(same,same[1:])), 'Unexpected adjacent or overlapping requests'
assert len(requests)==len(design['targets'])*len(exts)
whole_bytes=sum(r['payload_bytes'] for r in requests)
print(json.dumps({
    'state':'whole planes pass frozen geographic admission; metadata and transfer feasibility only',
    'authorization':'No science request issued',
    'parent_uid':parent['uid'],'parent_inscribed_radius_arcsec':parent_radius,
    'parent_existing_positive_cap_footprint_proof':certificates,
    'request_comparison':{
        'strict_template_rows':{'requests':narrow['total_requests'],'payload_bytes':narrow['total_bytes']},
        'complete_spatial_planes':{'requests':len(requests),'payload_bytes':whole_bytes},
        'additional_spatial_payload_bytes':whole_bytes-narrow['total_bytes'],
        'fraction_of_payload_outside_guarded_template_ranges':1-narrow['total_bytes']/whole_bytes,
        'additional_planes_or_fits_padding_bytes':0,
    },
    'complete_plane_requests':requests,
},indent=2))
