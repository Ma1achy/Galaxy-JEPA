"""Existing metadata only. Never open the FITS data products or source arrays."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import math

root=Path(sys.argv[1]).resolve()
out=Path(__file__).resolve().parent
exp=root/'docs/research/experiments'
seen={}

def local(name):
    path=exp/name
    payload=path.read_bytes()
    seen[name]=sha256(payload).hexdigest()
    return payload

sings=json.loads(local('EXP-0060/sings_analysis_provenance.json'))
legus=json.loads(local('EXP-0160/archive.json'))
phat=json.loads(local('EXP-0242/report.json'))['PHAT_DEV']['entry']
feast=json.loads(local('EXP-0141/headers.json'))
optics=local('EXP-0051/protocol.md').decode()
assert 'd09d51358aa69f8adf85d180a3c6a8eb18d770812cd9db6f0bba5c243836c503' in optics
assert phat['split']=='DEV' and phat['uid']=='modea_hst_m31_phat_dev_p0'
assert phat['bands'][2]=='hst.F814W'
assert feast['F187N']['metadata'][0]['FILTER']=='F187N'
legus_val=legus['headers']['F814W']['values']
assert legus_val['WCSNAME']=='DRZWCS' and legus_val['FILTER2']=='F814W'
assert legus['headers']['F814W']['header_sha256']==sha256(local('EXP-0160/F814W.header')).hexdigest()
pc=1e6*sings['distance_mpc']*math.pi/(180*3600)
i_psf=sings['diagnostics']['R_I_gaussian_fwhm_arcsec']['I']['q16_50_84'][1]
data={
    'science_pixels_accessed':False,'eligible':False, 'source_sha256':seen,
    'sings_I':{'distance_mpc':sings['distance_mpc'],'I_empirical_median_FWHM_arcsec':i_psf,'I_empirical_median_FWHM_pc':i_psf*pc,'blocker':'native calibrated scene too broad for 26 pc'},
    'legus_M51_F814W':{'filename':legus['mosaics']['F814W'],'native_product_sampling_arcsec':abs(legus_val['CD1_1'])*3600,
         'scaled_sampling_pc_at_comparison_distance':abs(legus_val['CD1_1'])*3600*pc,'distance_mpc_comparison':sings['distance_mpc'],
         'native_WCS_name':legus_val['WCSNAME'],'blocker':'admitted metadata and separate catalogue only; specific mosaic scene pixels and local post-drizzle ePSF not admitted'},
    'phat_M31_F814W':{'nominal_sampling_arcsec':phat['pixel_scale_arcsec'],'receipt':phat['uid'],
         'blocker':'resampled HiPS floats lack usable detector ePSF, chip/exposure provenance and validity weights for this test'},
    'FEAST_M51_JWST':{'F187N_native_output_pixel_arcsec':feast['F187N']['metadata'][1]['CDELT1']*3600,
              'physical_pixel_pc_at_comparison_distance':feast['F187N']['metadata'][1]['CDELT1']*3600*pc,
              'blocker':'known nominal image scale but exact local ePSF for released resampled images unmeasured; line and NIR diagnostics are not stellar F814W'},
    'ACS_F814W_library':{'instrument_sampling_arcsec':.05,'blocker':'native detector templates lack independent corresponding calibrated science scene/camera metadata for this test'},
}
(out/'metadata-report.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
