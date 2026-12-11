"""Read-only GLIMPSE postage-stamp PSF/relative astrometry on bounded catalog seeds."""
import argparse
import json
from pathlib import Path
from hashlib import sha256

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

BANDS={'I1':('3_6',8.5,15), 'I4':('8_0',5.5,8)}
ALLOWED_FLAGS=sum(2**(i-1) for i in (7,10,11,16))
CLEAN_FLAGS=sum(2**(i-1) for i in (10,11))
BOOTSTRAP_N=10000
SUBSAMPLES=np.array([(x,y) for x in (-1/3,0,1/3) for y in (-1/3,0,1/3)])


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fit_source(im, xp, yp, radius=7, family='moffat'):
    ix, iy = round(float(xp)), round(float(yp))
    n = radius+1
    yy,xx=np.mgrid[-n:n+1,-n:n+1]
    stamp=im[iy-n:iy+n+1,ix-n:ix+n+1].astype(float)
    rho=np.hypot(xx-(xp-ix),yy-(yp-iy))
    ann=(rho>=radius-1)&(rho<=radius+0.8)
    if stamp.shape!=xx.shape or not np.isfinite(stamp).all():
        return None
    x,y,z=[a[rho<=radius] for a in (xx,yy,stamp)]
    bg_init=float(np.median(stamp[ann]))
    noise=max(1.4826*float(np.median(abs(stamp[ann]-bg_init))),0.05)
    peak=float(np.max(stamp[rho<2])-bg_init)
    if peak<=6*noise:
        return None
    subsx=x[None,:]+SUBSAMPLES[:,0,None]
    subsy=y[None,:]+SUBSAMPLES[:,1,None]
    use_beta=(family=='moffat')

    def predict(q, bg_only=False):
        amp,cx,cy,w1,w2,theta,b,dx,dy=q[:9]
        bkg=b+dx*x+dy*y
        if bg_only:
            return bkg
        x0,y0=subsx-cx,subsy-cy
        ar,br=np.cos(theta)*x0+np.sin(theta)*y0,-np.sin(theta)*x0+np.cos(theta)*y0
        r2=(ar/w1)**2+(br/w2)**2
        centre=(1+4*(2**(1/q[9])-1)*r2)**(-q[9]) if use_beta else np.exp(-4*np.log(2)*r2)
        return bkg+amp*centre.mean(axis=0)
    q0=[peak*1.2,xp-ix,yp-iy,3,3,0,bg_init,0,0]
    lower=[0,q0[1]-1.2,q0[2]-1.2,1.8,1.8,-np.pi,-np.inf,-np.inf,-np.inf]
    upper=[np.inf,q0[1]+1.2,q0[2]+1.2,5.5,5.5,np.pi,np.inf,np.inf,np.inf]
    if use_beta:
        q0+=[3]; lower+=[1.4]; upper+=[10]
    result=least_squares(lambda q:(predict(q)-z)/noise,q0,bounds=(lower,upper),loss='soft_l1',max_nfev=240)
    amp,cx,cy,fw1,fw2,theta,background,slopex,slopey=result.x[:9]
    pull=predict(result.x)-z
    core=(np.hypot(x-cx,y-cy)<=3.8)
    core_frac_rms=np.sqrt(np.mean(pull[core]**2))/amp
    neighbour_mask=(np.hypot(x-cx,y-cy)>3.4)&(np.hypot(x-cx,y-cy)<=min(6.0,radius))
    neighbour_max=float(np.max((-pull)[neighbour_mask]))/amp
    return {'success':bool(result.success),'x':float(ix+cx),'y':float(iy+cy),
            'fwhm_px':float(np.sqrt(fw1*fw2)),'minor_px':float(min(fw1,fw2)),'major_px':float(max(fw1,fw2)),
            'amp_over_annulus_mad':float(amp/noise),'fractional_residual_core_rms':float(core_frac_rms),
            'positive_residual_3p4_to_6px_fraction':neighbour_max,
            'centroid_displacement_from_catalog_px':float(np.hypot(ix+cx-xp,iy+cy-yp)),
            'local_background':float(background),'beta':float(result.x[9]) if use_beta else None}


def accepted(f,strict=False):
    return (f is not None and f['success'] and 2.1<f['minor_px']<=f['major_px']<4.8
            and f['minor_px']/f['major_px']>(0.78 if strict else 0.68)
            and f['amp_over_annulus_mad']>(14 if strict else 10)
            and f['fractional_residual_core_rms']<(0.08 if strict else 0.12)
            and f['positive_residual_3p4_to_6px_fraction']<(0.12 if strict else 0.18)
            and f['centroid_displacement_from_catalog_px']<0.95)


def summary(values,seed=8123):
    a=np.asarray(values,float)
    if len(a)==0:
        return None
    boot=np.median(a[np.random.default_rng(seed).integers(len(a),size=(BOOTSTRAP_N,len(a)))],axis=1)
    return {'n':len(a),'median':float(np.median(a)), 'p16_p84':np.percentile(a,[16,84]).tolist(),
            'conditional_bootstrap_median_95pct':np.percentile(boot,[2.5,97.5]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Verified DEV cutouts and provenance.json')
    parser.add_argument('catalogue', type=Path, help='IRSA TAP CSV')
    parser.add_argument('output', type=Path, help='Local results directory')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    provenance=json.loads((args.input/'provenance.json').read_text())
    assert 'DEV' in provenance['state'] and all(x['min_bounding_circle_separation_arcsec']>120 for x in provenance['split_checks'].values())
    images={}
    wcs={}
    scales={}
    for band in BANDS:
        path=args.input/f'{band}.fits'
        assert digest(path)==provenance['products'][band]['sha256']
        with fits.open(path) as h:
            assert h[0].header['BUNIT']=='MJy/sr'
            images[band]=h[0].data.copy()
            wcs[band]=WCS(h[0].header)
            scales[band]=float(np.sqrt(np.prod(proj_plane_pixel_scales(wcs[band])))*3600)
    cat=pd.read_csv(args.catalogue)
    sky=SkyCoord(cat.ra,cat.dec,unit='deg')
    xy={b:np.array(wcs[b].world_to_pixel(sky)).T for b in BANDS}
    grid_delta=float(np.max(abs(xy['I1']-xy['I4'])))
    assert grid_delta<1e-7 and len(cat)<4000 and cat.designation.is_unique
    nn=cKDTree(xy['I1']).query(xy['I1'],k=2)[0][:,1]
    report={'n_catalogue':len(cat),'catalogue_sha256':digest(args.catalogue),'grid_delta_px_at_seeds':grid_delta,
            'input_sha256':{b:digest(args.input/f'{b}.fits') for b in BANDS},
            'input_provenance_sha256':digest(args.input/'provenance.json'),'bands':{},'relative_alignment':{}}
    source_rows=[]
    fits_by_band={}
    for band,(suffix,minmag,minsnr) in BANDS.items():
        flags=cat[f'sqf_{suffix}'].fillna(2**31).astype(int).to_numpy()
        mask=((cat.csf==0)&(nn>=7)&(cat[f'mag{suffix}']>minmag)&
              (cat[f'sn_{suffix}']>=minsnr)&((flags&~ALLOWED_FLAGS)==0))
        fits_by_band[band]={}
        for i in np.flatnonzero(mask):
            results={}
            for label,r,family in [('moffat7',7,'moffat'),('moffat6',6,'moffat'),('gauss7',7,'gaussian')]:
                z=fit_source(images[band],*xy[band][i],radius=r,family=family)
                if z is not None:
                    results[label]=z
            f=results.get('moffat7')
            if f is None:
                continue
            row={'band':band,'index':int(i),'id':cat.designation[i],'catalogue_magnitude':float(cat[f'mag{suffix}'][i]),
                'sqf':int(flags[i]),'catalogue_neighbour_px':float(nn[i]),'pass':bool(accepted(f)),
                'strict':bool(accepted(f,True) and (flags[i]&~CLEAN_FLAGS)==0),'fit':results}
            source_rows.append(row); fits_by_band[band][int(i)]=row
        rows=[r for r in fits_by_band[band].values() if r['pass']]
        report['bands'][band]={'catalogue_passed':int(mask.sum()),'fit_passed':len(rows)}
        for selection,sub in [('primary',rows),('clean_flags_strict_fit',[r for r in rows if r['strict']])]:
            report['bands'][band][selection]={
                label:summary([scales[band]*r['fit'][label]['fwhm_px'] for r in sub if label in r['fit'] and r['fit'][label]['success']])
                for label in ('moffat7','moffat6','gauss7')}
            for value in ('major_px','minor_px'):
                report['bands'][band][selection][value.replace('_px','_arcsec')]=summary([scales[band]*r['fit']['moffat7'][value] for r in sub])
    common=[(fits_by_band['I1'][i],fits_by_band['I4'][i]) for i in sorted(fits_by_band['I1'].keys() & fits_by_band['I4'].keys()) if fits_by_band['I1'][i]['pass'] and fits_by_band['I4'][i]['pass']]
    for selection,sub in [('primary',common),('clean_flags_strict_fit',[(a,b) for a,b in common if a['strict'] and b['strict']])]:
        offsets={}
        for label in ('moffat7','moffat6','gauss7'):
            vals=[]
            for a,b in sub:
                if label not in a['fit'] or label not in b['fit']:
                    continue
                a0,b0=a['fit'][label],b['fit'][label]
                c1=wcs['I1'].pixel_to_world(a0['x'],a0['y']).icrs
                c4=wcs['I4'].pixel_to_world(b0['x'],b0['y']).icrs
                east,north=c1.spherical_offsets_to(c4)
                vals.append([b0['x']-a0['x'],b0['y']-a0['y'],east.arcsec,north.arcsec,c1.separation(c4).arcsec])
            offsets[label]={key:summary([v[j] for v in vals]) for j,key in enumerate(('dx_pixels','dy_pixels','east_arcsec','north_arcsec','radial_arcsec'))}
        report['relative_alignment'][selection]=offsets
    (args.output/'source_fits.json').write_text(json.dumps(source_rows,indent=2,allow_nan=False)+'\n')
    (args.output/'measurement.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for b,value in report['bands'].items(): print(b,value)
    print('I4-I1',report['relative_alignment'])


if __name__=='__main__':
    main()
