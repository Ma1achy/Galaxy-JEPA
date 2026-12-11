"""Merger metadata gate. Never opens, hashes or reads any image or cube."""
from hashlib import sha256
import json
from pathlib import Path
import math
import re
import sys

from astropy.coordinates import SkyCoord
import numpy as np

root=Path(sys.argv[1]).resolve()
out=Path(__file__).resolve().parent
base=root/'datasets/splat_realism_bench'
exp=root/'docs/research/experiments'
main_path=base/'manifest.json'
legacy_path=base/'manifest_iter13_extended.json'
ref_path=exp/'EXP-0060/m51_candidate_manifest.json'

def digest(path):return sha256(path.read_bytes()).hexdigest()

def read(path):return json.loads(path.read_text())

def match(e,patterns):
    n=re.sub(r'[^a-z0-9]','',str(e.get('object_id') or e.get('target') or '').lower())
    return any(re.search(p,n) for p in patterns)

def centre(e):return SkyCoord(e['ra'],e['dec'],unit='deg')

def row_summary(e):
    keep=('uid','id','object_id','target','split','survey','bands','flux_units','fov_deg','shape','cutout_px','pixel_scale_arcsec','calibration_allowed')
    details={k:e[k] for k in keep if k in e}
    if e.get('split')=='DEV':
        path = e.get('npy_path',e.get('file'))
        details['local_path_exists']=(base/path).is_file() if path else None
    if e.get('survey') in WIDE_SUITES:
        details['loader_survey_sources']=WIDE_SUITES[e['survey']]
    return details

WIDE_SUITES={
    'wise_allwise':['CDS/P/allWISE/W1','CDS/P/allWISE/W2','CDS/P/allWISE/W3'],
    'twomass_nir':['CDS/P/2MASS/J','CDS/P/2MASS/H','CDS/P/2MASS/K'],
    'herschel_fir':['ESAVO/P/HERSCHEL/PACS-color'],
    'hst_wide':['CDS/P/HST/EPO'],
}
ALIASES={
    'Antennae':[r'(?:apg|arp)0*244',r'ngc0*403[89]',r'antennae',r'pgc0*(37867|37869)'],
    'Mice':[r'(?:apg|arp)0*242',r'ngc0*4676',r'(?<![a-z])mice',r'mice$',r'pgc0*(43062|43065)'],
    'M51 pair':[r'ngc0*519[45](?![0-9])',r'(messier|m)0*51(?![0-9])',r'whirlpool|questionmarkgalaxy|rossegalaxy|arp0*85|apg0*85',r'(leda|pgc)0*(47404|47413)',r'ugc0*849[34]|kpg0*379|holm0*526|vv0*(403|1ab|1a|1b)',r'mcg0*80250*1[24]|cgcg0*2460*0[89]'],
    'Arp 256':[r'(?:apg|arp)0*256',r'mcg0*20*10*5[12]'],
    'NGC 1512/1510':[r'ngc0*151[02]',r'hipassj040343',r'eso0*2500*4'],
    'Arp 269':[r'(?:apg|arp)0*269',r'ngc0*(4485|4490)',r'(leda|pgc)0*(41326|41333)',r'ugc0*765[14]'],
    'Arp 240':[r'(?:apg|arp)0*240',r'ngc0*525[78]',r'kpg0*389'],
    'Arp 86':[r'(?:apg|arp)0*86(?![0-9])',r'ngc0*775[23]',r'kpg0*591'],
    'NGC 7771/7770':[r'ngc0*777[01]',r'pgc0*(72635|72638)',r'irasf?23488149'],
}
main=read(main_path)
legacy=read(legacy_path)
ref=read(ref_path)
registries={main_path.name:main['entries'],legacy_path.name:legacy['extended_cutouts']+legacy['roman_first_images']}
observed={k: digest(base/k) for k in registries}
expected={name:data['sha256'] for name,data in ref['split_checks'].items()}
assert observed==expected
protected={k:[e for e in rows if e.get('split')=='HOLDOUT'] for k,rows in registries.items()}
assert {k:len(v) for k,v in protected.items()}=={main_path.name:2151,legacy_path.name:129}
assert all(e.get('ra') is not None and e.get('dec') is not None and e.get('fov_deg') for v in protected.values() for e in v)

def geometric_margins(point,radius):
    margins={}
    for name,rows in protected.items():
        centers=SkyCoord([e['ra'] for e in rows],[e['dec'] for e in rows],unit='deg')
        extents=np.array([e['fov_deg']*3600/math.sqrt(2) for e in rows])
        sep=point.separation(centers).arcsec
        margins[name]=float((sep-extents-radius).min())
    return margins

summary={}
for name,patterns in ALIASES.items():
    summary[name]={}
    for key,rows in registries.items():
        source_matches=[e for e in rows if match(e,patterns)]
        positives=[e for e in source_matches if e.get('split')=='DEV']
        positives_info=[]
        for e in positives:
            sky=centre(e)
            cap=e['fov_deg']*3600./math.sqrt(2)
            info=row_summary(e)
            info['nominal_cutout_containing_cap_arcsec']=cap
            info['catalogue_angular_clearance_arcsec']=geometric_margins(sky,cap)
            positives_info.append(info)
        summary[name][key]={'DEV_metadata_count':len(positives),
                            'protected_alias_metadata_count':sum(e.get('split')=='HOLDOUT' for e in source_matches),
                            'DEV_only_rows':positives_info}

miceProtected=next(e for e in protected[main_path.name] if e['object_id']=='arp242_mice')
miceLegacy=next(e for e in registries[legacy_path.name] if e.get('target')=='NGC4676_Mice' and e.get('split')=='DEV')
sep=float(centre(miceProtected).separation(centre(miceLegacy)).arcsec)
mice_caps={'same_object_center_offset_arcsec':sep, 'protected_square_half_side_arcsec':miceProtected['fov_deg']*1800,
           'legacy_square_half_side_arcsec':miceLegacy['fov_deg']*1800,
           'protected_circumradius_plus_offset_arcsec':miceProtected['fov_deg']*3600/math.sqrt(2)+sep,
           'whole_protected_centered_circle_90arcsec_inside_legacy_square':miceProtected['fov_deg']*1800+sep < miceLegacy['fov_deg']*1800}
assert len(summary['Mice'][legacy_path.name]['DEV_only_rows'])==4
assert summary['Mice'][main_path.name]['protected_alias_metadata_count']>=1

# These are catalogue-centre screens only. No product rectangles or physical grouping inferred.
candidates={
    'NGC 1512 nucleus':SkyCoord(60.976167,-43.348861,unit='deg'),
    'NGC 4490 nucleus':SkyCoord('12h30m34.5s','+41d38m26s'),
    'NGC 4485 nucleus':SkyCoord('12h30m31.113s','+41d42m04.22s'),
    'Arp 240 GOALS centre':SkyCoord('13h39m55.3s','+00d50m07s'),
    'Arp 86 SIMBAD centre':SkyCoord('23h47m01.7s','+29d28m16s'),
    'NGC 7771 nucleus':SkyCoord('23h51m24.880s','+20d06m42.57s'),
    'NGC 7770 nucleus':SkyCoord('23h51m22.610s','+20d05m48.56s'),
}
centers={k:{'center_margin_cap_0_arcsec':geometric_margins(c,0), 'product_gate':'unadmitted_no_product_WCS_mask_or_pair_COS'} for k,c in candidates.items()}
m51=read(exp/'EXP-0060/sings_analysis_provenance.json')
result={'science_bytes_read':False,'observed_manifests_sha256':observed,'same_frozen_manifest_hashes':observed==expected,
        'protected_row_counts':{k:len(v) for k,v in protected.items()},'nominal_clearance_threshold_arcsec':120,
        'geometry_candidates':centers,'named_split_evidence':summary,'mice_cross_split_geom':mice_caps,
        'M51_actual_pair_product_guard':{'distance_mpc':m51['distance_mpc'],'line_blend':m51['line_blend'],
             'analysed_annulus_arcsec':ref['annulus_radius_deg_in_sky_not_deprojected'][0]*3600,
             'outer_mask_arcsec':ref['annulus_radius_deg_in_sky_not_deprojected'][1]*3600,
             'full_sings_header_envelope_arcsec':ref['full_sings_envelope_radius_arcsec'],
             'already_approved_measurement_scope':'disc annulus and fixed subregions only; no common interaction bridge/tail analysis validated'},
        'source_evidence':read(out/'source-evidence.json')}
assert result['source_evidence']['stable_metadata_source_hashes']=={str(f.relative_to(root)):digest(f) for f in (ref_path,exp/'EXP-0060/sings_analysis_provenance.json')}
(out/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
