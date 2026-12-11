"""Arp 256 MUSE provenance, WCS rectangles, and spectral planning from HTML headers only."""
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
import astropy.units as u
import numpy as np

from geometry import OUT, registries, clearance, edge_sky, parse_eso, spatial_wcs, hash_file, covered, GUARD_AS, SIDE_WINDOWS

SOUTH=SkyCoord('00h18m50.898s','-10d22m36.49s')
NORTH=SkyCoord('00h18m50.53s','-10d22m05.3s')
NOMINAL=SkyCoord('00h18m50.90s','-10d22m36.49s')
CENTERS=SkyCoord([SOUTH,NORTH])
REDSHIFT=.02722


def main():
    records=registries(r'(?:arp|apg)0*256|mcg0*20*10*5[12]|irasf?0*01630*1039|vv0*352')
    names=json.loads((OUT/'followup-product-ids.json').read_text())
    cubes={}
    geometry={}
    for name in ('arp256-south-combined','arp256-north'):
        adp=names[name]
        file=OUT/f'{name}-hdr.html'
        primary,h,stat=parse_eso(file,adp)
        assert all(h[k]==stat[k] for k in ('NAXIS1','NAXIS2','NAXIS3','CRVAL1','CRVAL2','CRVAL3','CRPIX1','CRPIX2','CRPIX3','CD3_3'))
        assert h['CTYPE3']=='AWAV' and h['CUNIT3']=='Angstrom'
        w=spatial_wcs(h)
        cap=NOMINAL.separation(edge_sky(h,w)).arcsec.max()+GUARD_AS+1
        pixel=w.proj_plane_pixel_scales()[0].to_value(u.arcsec)
        a,b=w.world_to_pixel(CENTERS)
        size=h['NAXIS1'],h['NAXIS2'];border=GUARD_AS/pixel
        wav=h['CRVAL3']+(np.arange(h['NAXIS3'])+1.-h['CRPIX3'])*h['CD3_3']
        windows=[]
        for lo,hi in SIDE_WINDOWS:
            sel=np.flatnonzero((wav>=lo*(1+REDSHIFT))&(wav<hi*(1+REDSHIFT)))
            windows.append({'rest_air_half_open_A':[lo,hi],'spectral_index_half_open':[int(sel[0]),int(sel[-1])+1],
                'nominal_channels':int(len(sel))})
        flux=h['BUNIT']; provisional_line_target=6562.8*(1+REDSHIFT)
        cubes[name]={'ADP':adp,'exact_header_html_sha256':hash_file(file),'BUNIT':flux,
                'program':primary.get('PROG_ID',primary.get('ESO OBS PROG ID')), 'TEXPTIME_s':primary.get('TEXPTIME'),
                'conditions_header_IA_FWHM_arcsec':primary.get('ESO TEL IA FWHM'),'pixel_arcsec':pixel, 'shape':[int(q) for q in size]+[h['NAXIS3']],
                'wavelength_min_max_step_A':[float(wav[0]),float(wav[-1]),h['CD3_3']],'Halpha_nominal_A':provisional_line_target,
                'Halpha_nearest_channel_index':int(np.argmin(abs(wav-provisional_line_target))), 'continuum_windows':windows,
                'south_north_xy':np.column_stack((a,b)).tolist(),'south_north_has_10arcsec_border':covered(a,b,*size,border).tolist(),
                'matched_DATA_STAT_fields':True,'protected_clearance':clearance(records,NOMINAL,cap)}
        geometry[name]=(w,size,border)
    ws,ss,bs=geometry['arp256-south-combined']; wn,sn,bn=geometry['arp256-north']
    yy,xx=np.indices(ss[::-1],dtype=float)
    src=ws.pixel_to_world(xx,yy)
    nx,ny=wn.world_to_pixel(src)
    southern=covered(xx,yy,*ss,bs)
    northern=covered(nx,ny,*sn,bn)
    x0,y0=ws.world_to_pixel(CENTERS)
    line=np.array([x0[1]-x0[0],y0[1]-y0[0]])
    length=np.linalg.norm(line)
    direction=line/length
    displacement=(xx-x0[0]),(yy-y0[0])
    along=displacement[0]*direction[0]+displacement[1]*direction[1]
    cross=displacement[0]*(-direction[1])+displacement[1]*direction[0]
    # The southern rectangle includes both anchors for this pilot. Values are centre-sample eligibility only.
    bridge=(along>=-bs)&(along<=length+bs)&(abs(cross)<=bs)
    validity={'south_only':southern,'north_only':northern,'both':southern&northern,'either':southern|northern}
    overlap={}
    for name,valid in validity.items():
        yx=np.argwhere(valid)
        lo=np.min(yx,axis=0);hi=np.max(yx,axis=0)+1
        y0,x0=lo;y1,x1=hi
        overlap[name]={'AIP_unrelated_not_used':True,'valid_centres_in_south_frame':int(valid.sum()),
            'south_frame_bbox_xy_half_open':[int(q) for q in (x0,y0,x1,y1)],
            'entire_bbox_passes_this_WCS_area_test':bool(valid[y0:y1,x0:x1].all()),
            'guarded_bridge_fixture_centres_covered':int((bridge&valid).sum())}
    result={'cube_metadata':cubes,'south_north_anchor_sep_arcsec':float(SOUTH.separation(NORTH).arcsec),
        'guarded_bridge_fixture_centres_on_south_substrate_total':int(bridge.sum()),'metadata_regions':overlap,
        'images_or_cube_voxels_read':0,'north_south_common_angular_psf_measured':False, 'exact_HST_WCS':None}
    (OUT/'arp-geometry-report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
