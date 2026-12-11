"""Assess secure broad age-bin support in fixed M51 LEGUS arm corridors."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.io.fits import Header
from astropy.wcs import WCS
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def q3(values):
    return np.quantile(values,[.16,.50,.84]).tolist() if len(values) else None


def ages(m,lo,hi,age,a0,a1,delta):
    b=m&(age>=lo)&(age<hi)
    secure=b&(a0>=lo)&(a1<hi)
    return {'nominal_n':int(b.sum()),'full68_interval_n':int(secure.sum()),
            'signed_nearest_track_arcsec_16_50_84':q3(delta[b]),
            'secure_signed_nearest_track_arcsec_16_50_84':q3(delta[secure]),
            'absolute_nearest_track_arcsec_16_50_84':q3(np.abs(delta[b]))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('package','fits','tracks','prior'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    root=a.package
    gate=json.loads((root/'gate.json').read_text())
    acq=json.loads((root/'acquisition.json').read_text())
    prior=json.loads(a.prior.read_text())
    assert digest(a.prior)==gate['EXP0133_report_sha256']
    assert digest(a.tracks)==gate['preexisting_tracks_sha256'] and digest(a.fits)==prior['fits_sha256']
    assert digest(root/'gate.json')==acq['gate_sha256'] and digest(root/'DESIGN.md')==acq['frozen_design_sha256']
    f=root/'local-raw/m51_legus_deterministic.tab'
    assert digest(f)==acq['sha256'] and f.stat().st_size==acq['bytes']
    rows=np.loadtxt(f,comments='#')
    assert rows.ndim==2 and rows.shape[1]==35, rows.shape
    assert np.all(np.isfinite(rows[:,:5])) and len(np.unique(rows[:,0]))==len(rows)
    ra,dec=rows[:,3:5].T
    sky=SkyCoord(ra,dec,unit='deg')
    center=SkyCoord(202.469575,47.195258,unit='deg')
    sky_radius=center.separation(sky).arcsec
    assert sky_radius.max()<gate['the_full_field_envelope_arcsec']
    legus_h=Header.fromstring((root/'F555W.header').read_text('ascii'))
    lw=WCS(legus_h)
    px,py=lw.world_to_pixel(sky)
    assert np.all((px>=-.5)&(px<legus_h['NAXIS1']-.5)&(py>=-.5)&(py<legus_h['NAXIS2']-.5))
    # The tabular pixel reference may use the IRAF/DS9 one-based centre convention.
    fitted_offsets=[]
    for origin in [0.,1.]:
        predicted=lw.pixel_to_world(rows[:,1]-origin,rows[:,2]-origin)
        fitted_offsets.append(sky.separation(predicted).arcsec)
    idx=int(np.argmin([np.median(q) for q in fitted_offsets]))
    native_error=fitted_offsets[idx]
    with fits.open(a.fits,checksum=True) as h:
        mask=h['ANALYSIS_ANNULUS'].data.astype(float)
        sw=WCS(h['I'].header)
    ix,iy=sw.world_to_pixel(sky)
    geom=map_coordinates(mask,[iy,ix],order=0,mode='constant',cval=0.)>0
    px0,py0=sw.world_to_pixel(center)
    east=-(ix-px0)*.305
    north=(iy-py0)*.305
    pa,inc=np.deg2rad([173.,22.])
    x=east*np.sin(pa)+north*np.cos(pa)
    y=(-east*np.cos(pa)+north*np.sin(pa))/np.cos(inc)
    r=np.hypot(x,y)
    with np.load(a.tracks) as t:
        radii=t['radius_arcsec']; phases=t['arm_angle_rad']
    bank=np.arange(53.,137.01,.04)
    pp=np.array([np.interp(bank,radii,np.unwrap(phi)) for phi in phases])
    tx=bank*np.cos(pp);ty=bank*np.sin(pp)
    txd=np.gradient(tx,bank,axis=1);tyd=np.gradient(ty,bank,axis=1)
    path=np.stack([tx,ty],axis=-1)
    length=path.shape[1]
    d,k=cKDTree(path.reshape(-1,2)).query(np.c_[x,y])
    arm=k//length
    point=k%length
    delta=(txd[arm,point]*(y-ty[arm,point])-tyd[arm,point]*(x-tx[arm,point]))
    signed=d*np.sign(delta)
    base=geom&(r>=65)&(r<125)&(d<=20)&(native_error<=.25)
    v=rows[:,5:15:2];e=rows[:,6:15:2]
    phot_valid=np.isfinite(v)&np.isfinite(e)&(v<40)&(e>0)&(e<40)
    nfilter=rows[:,32]
    ci=rows[:,15]
    age=rows[:,16]/1e6; a1=rows[:,17]/1e6; a0=rows[:,18]/1e6
    mass=rows[:,19]; m1=rows[:,20]; m0=rows[:,21]
    ebv=rows[:,22]
    q=rows[:,31]
    human=rows[:,33];ml=rows[:,34]
    physical=(np.isfinite(age)&np.isfinite(a0)&np.isfinite(a1)&(a1>=age)&(age>=a0)&(a0>0)
              &np.isfinite(mass)&np.isfinite(m0)&np.isfinite(m1)&(m1>=mass)&(mass>=m0)&(m0>0))
    cluster_select=base&(nfilter>=4)&(phot_valid.sum(1)>=4)&(ci>=1.35)&(v[:,3]<=23.4)&physical&(age>=1)&(age<200)
    visual=np.isin(human,[1,2])
    machine=np.isin(ml,[1,2])&(human==0)
    clean5=(nfilter==5)&np.all(phot_valid&(e<=.20),axis=1)
    main_gate=cluster_select&visual&(mass>=5000)
    choices={'primary_human_class12':main_gate,'human_class12_mass10000':main_gate&(mass>=10000),
             'human_class12_mass68lower5000':main_gate&(m0>=5000),
             'human_class12_strong5band':main_gate&clean5,'ML_only_class12_sensitivity':cluster_select&machine&(mass>=5000),
             'human_association_class3_excluded_from_primary':cluster_select&(human==3)&(mass>=5000)}
    windows={}
    for label,selection in choices.items():
        win={}
        for which_arm in [0,1]:
            then={}
            for lo,hi in [(65,95),(95,125)]:
                select=selection&(arm==which_arm)&(r>=lo)&(r<hi)
                then[f'{lo}-{hi}']={'n':int(select.sum()),'mass_quantiles':q3(mass[select]),'ebv_quantiles':q3(ebv[select]),
                                    'Q_quantiles':q3(q[select]),'n_full5_direct':int((select&clean5).sum()),
                                    'age_interval_width_dex_quantiles':q3(np.log10(a1[select]/a0[select])),
                                    'ages':{f'{a}-{b}':ages(select,a,b,age,a0,a1,signed) for a,b in [(1,10),(10,50),(50,200)]}}
            win[str(which_arm)]=then
        windows[label]=win
    report={'exact_gate_sha256':digest(root/'gate.json'),'source_sha256':acq['sha256'],'frozen_design_sha256':acq['frozen_design_sha256'],
            'format_columns':int(rows.shape[1]),'verified_total_rows_in_release':len(rows),
            'verified_max_position_from_existing_M51_centre_arcsec':float(sky_radius.max()),
            'catalogue_xy_pixel_origin_selected_using_independent_sky_columns':idx,
            'catalogue_to_F555W_radec_residual_arcsec_q16_50_84':q3(native_error),
            'catalogue_to_F555W_radec_max_residual_arcsec':float(native_error.max()),
            'candidate_rows_in_fixed_arm_support_before_quality':int(base.sum()),'selections':windows}
    (root/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
