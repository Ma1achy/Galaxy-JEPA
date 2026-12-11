"""Compare received FITS header metadata to the static South exposure and frozen bands."""
from hashlib import sha256
import json
from pathlib import Path
import warnings

from astropy.io.fits import Header
from astropy.wcs import WCS, FITSFixedWarning
import numpy as np

from plan import get_cards

OUT=Path(__file__).resolve().parent
BAND_LABELS={'soda_blue_HEAD':'blue','soda_line_HEAD':'line','soda_red_HEAD':'red','soda_blue_vacuum_candidate_HEAD':'blue'}


def hdr(path,expected):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==expected
    return Header.fromstring(raw.decode('ascii'))


def xy_samples(nx,ny):
    # Entire boundary plus area probes in the returned CIRCLE bounding rectangle.
    y=np.linspace(0,ny-1,1001);x=np.linspace(0,nx-1,1001)
    xgrid,ygrid=np.meshgrid(np.linspace(0,nx-1,11),np.linspace(0,ny-1,11))
    return (np.r_[x,x,0*y,np.full_like(y,nx-1),xgrid.ravel()],
            np.r_[0*x,np.full_like(x,ny-1),y,y,ygrid.ravel()])


def native_wav(header,channel):
    if header.get('CD3_3') is not None:step=header['CD3_3']
    else:step=header.get('PC3_3',1.)*header['CDELT3']
    assert header['CTYPE3']=='AWAV' and str(header['CUNIT3']).lower()=='angstrom'
    assert step>0.
    return header['CRVAL3']+(np.asarray(channel)+1-header['CRPIX3'])*step,step


def main():
    source,fits_data,_=get_cards(OUT/'arp256-south-combined-hdr.html')
    plan=json.loads((OUT/'plan.json').read_text())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',FITSFixedWarning)
        base=WCS(fits_data).celestial
    result={}
    for variant,band in BAND_LABELS.items():
        raw=OUT/f'{variant}-ranges.json'
        if not raw.exists():continue
        row=json.loads(raw.read_text())
        if len(row['hdu_headers'])!=3:
            result[variant]={'blocked':row.get('obstruction'),'verified_header_blocks':row['exact_header_blocks_actually_read']}
            continue
        stable_identity=row['disposition']=='headers_verified_no_payload'
        matches={(v['role']):v for v in row['hdu_headers']}
        primary,data,stat=(hdr(OUT/f'{variant}-{label}.header',matches[label]['header_sha256']) for label in ('PRIMARY','DATA','STAT'))
        assert primary.get('ARCFILE')==source.get('ARCFILE') or primary.get('ORIGFILE')==source.get('ORIGFILE') or primary.get('OBJECT')==source.get('OBJECT')
        requested=np.array(plan['windows'][band]['channel_half_open'])
        axes=[f'{axis}{i}' for axis in ('NAXIS','CTYPE','CRPIX','CUNIT','CRVAL') for i in range(1,4)]
        axes+=['CD1_1','CD1_2','CD2_1','CD2_2','CD3_3','CDELT3','PC3_3','RADESYS','SPECSYS']
        same_data_stat=all(data.get(k)==stat.get(k) for k in axes)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',FITSFixedWarning)
            sky=WCS(data).celestial
        nx,ny,nv=(data[f'NAXIS{i}'] for i in (1,2,3))
        x,y=xy_samples(nx,ny)
        parent_xy=np.stack(base.world_to_pixel(sky.pixel_to_world(x,y)),axis=-1)
        translates=parent_xy-np.column_stack((x,y))
        measured_offset=np.rint(np.median(translates,axis=0)).astype(int)
        spatial_match=float(np.max(abs(translates-measured_offset)))
        observed_xy=np.array([*measured_offset,*(measured_offset+np.array([nx,ny]))])
        admissible=np.array(plan['future_circle_bbox_plus_2pix_xy_half_open'])
        guarded=np.array(plan['guarded_south_xy_half_open'])
        def includes(region,query): return (query[:2]>=region[:2]).all() and (query[2:]<=region[2:]).all()
        wavelengths,_=native_wav(data,np.arange(nv))
        old_ref,step=native_wav(fits_data,0)
        original=(wavelengths-old_ref)/step
        original_idx=np.rint(original).astype(int)
        residual=float(np.max(abs(original-original_idx)))
        same_band=[int(original_idx[0]),int(original_idx[-1]+1)]
        correct_band=np.array_equal(original_idx,np.arange(*requested))
        overlap=max(0,min(same_band[1],requested[1])-max(same_band[0],requested[0]))
        result[variant]={'stable_identity':stable_identity,'diagnostic_only':not stable_identity,'obstruction':row.get('obstruction'),'native_integer_translation_xy':measured_offset.tolist(),
            'max_alignment_error_px':spatial_match,'native_footprint_xy_half_open':observed_xy.tolist(),
            'inside_frozen_bbox':includes(admissible,observed_xy),'inside_parent_guard':includes(guarded,observed_xy),
            'same_DATA_STAT_wcs':same_data_stat,'observed_native_band_half_open':same_band,
            'desired_native_band_half_open':requested.tolist(),'matched_native_channels':overlap,
            'same_channel_set':correct_band,'max_residual_native_channel_px':residual,'first_last_air_A':wavelengths[[0,-1]].tolist(),
            'header_counts':row['exact_header_blocks_actually_read'],
            'no_science_receipt':row['bytes_of_science_payload_read']==0,
            'passes_exact_geometry_and_channel_match':bool(stable_identity and same_data_stat and spatial_match<1e-5 and residual<1e-5 and correct_band
                                                           and includes(admissible,observed_xy) and includes(guarded,observed_xy))}
    combined={'local_effective_PSF_verified':False,'science_masks_verified':False,'scientific_pixel_access_granted':False,'products':result}
    (OUT/'metadata-comparison.json').write_text(json.dumps(combined,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')

if __name__=='__main__':main()
