"""Evaluate signed JWST compact Paα excess in the predeclared windows."""
import argparse
import itertools
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS
import numpy as np
from scipy.ndimage import gaussian_filter, label, map_coordinates, shift
from scipy.signal import fftconvolve

from gate import digest

STEP=.03125
BANDS={'F150W':.051,'F187N':.064,'F200W':.066}
SHIFTS=[(0,0),(1,0),(-1,0),(0,1),(0,-1)]
WEIGHT=(1.874-1.501)/(1.990-1.501)


def valid_convolution(image,valid,sigma):
    if sigma==0:
        return np.where(valid,image,np.nan)
    norm=gaussian_filter(valid.astype(float),sigma,mode='constant')
    values=gaussian_filter(np.where(valid,image,0.),sigma,mode='constant')
    return np.where(norm>1-1e-7,values,np.nan)


def subtract(a,n,b,ratio):
    return (n-(1-WEIGHT)*a-WEIGHT*b)/(1-WEIGHT*ratio)


def region_array(name,directory,band,cut,extracted,sky,beam):
    h=Header.fromstring((directory/f'{band}-hdu1.header').read_text('ascii'))
    w=WCS(h)
    x0,y0=cut['bands'][band]['bounds'][0]
    x,y=np.asarray(w.world_to_pixel(sky))-np.array([x0,y0])[:,None,None]
    data={}
    for part in ('SCI','ERR','WHT'):
        label_name=f'{name}-{band}-{part}.npy'
        file=directory/'local-raw'/label_name
        assert digest(file)==extracted['products'][label_name]['file_sha256']
        data[part]=np.load(file)
    valid=np.isfinite(data['SCI'])&np.isfinite(data['ERR'])&(data['ERR']>0)&np.isfinite(data['WHT'])&(data['WHT']>0)
    sigma=np.sqrt(beam**2-BANDS[band]**2)/(2.354820045*abs(h['CDELT1']*3600)) if beam else 0
    filtered=valid_convolution(data['SCI'],valid,sigma)
    coord=[y,x]
    return (map_coordinates(filtered,coord,order=1,mode='constant',cval=np.nan),
            map_coordinates(np.where(valid,data['ERR'],np.nan),coord,order=1,mode='constant',cval=np.nan),
            map_coordinates(np.where(valid,data['WHT'],np.nan),coord,order=1,mode='constant',cval=np.nan))


def compensated_kernel():
    x=np.arange(-12,13)*STEP
    radius=np.hypot(x[:,None],x)
    core=(radius<=.12).astype(float)
    annulus=((radius>=.22)&(radius<=.34)).astype(float)
    return (core/core.sum())-(annulus/annulus.sum())


def compact_response(img,kernel,use):
    finite=np.isfinite(img)
    out=fftconvolve(np.where(finite,img,0.),kernel,mode='same')
    support=fftconvolve(finite.astype(float),(kernel!=0).astype(float),mode='same')
    measured=use&(support>(kernel!=0).sum()-.01)
    values=out[measured]
    background=np.median(values)
    mad=np.median(np.abs(values-background))*1.482602218
    assert np.all(np.isfinite((background,mad))) and mad>0
    clean=np.where(measured,(out-background)/mad,np.nan)
    return clean, mad, background


def produce(directory, extracted, cell, cut):
    axis=np.arange(-5.,5.0001,STEP)
    yy,xx=np.meshgrid(axis,axis,indexing='ij')
    pivot=SkyCoord(*cut['centre_icrs_deg'],unit='deg')
    sky=SkyCoord(lon=xx,lat=yy,unit='arcsec',frame=pivot.skyoffset_frame()).icrs
    within=np.hypot(xx,yy)<=4.
    co_response=compensated_kernel()
    controls=[]
    original=region_array(cell,directory,'F187N',cut,extracted,sky,.15)[0]
    native_raw=[region_array(cell,directory,b,cut,extracted,sky,0.)[0] for b in BANDS]
    native_residual=subtract(*native_raw,.08)
    native_sign,_,_=compact_response(native_residual,co_response,within)
    for beam in [.12,.15,.18]:
        arrays={b:region_array(cell,directory,b,cut,extracted,sky,beam) for b in BANDS}
        a,n,b=(arrays[key][0] for key in BANDS)
        for leakage,(dy,dx) in itertools.product([.04,.08,.12], SHIFTS):
            ai=shift(a,(dy,dx),order=1,mode='constant',cval=np.nan,prefilter=False)
            bi=shift(b,(dy,dx),order=1,mode='constant',cval=np.nan,prefilter=False)
            raw=subtract(ai,n,bi,leakage)
            snr,noise,bg=compact_response(raw,co_response,within)
            controls.append((beam,leakage,dy,dx,snr,noise,bg))
            if (beam,leakage,dy,dx)==(.15,.08,0,0):
                nominal=raw.copy()
                nominal_score=snr.copy()
                formal=np.sqrt(sum(c*c*arrays[key][1]**2 for c,key in zip([1-WEIGHT,1.,WEIGHT],BANDS)))/(1-WEIGHT*leakage)
                all_wht={key:float(np.nanmedian(arrays[key][2][within])) for key in BANDS}
    scores=np.stack([x[4] for x in controls])
    threshold=np.min(np.where(np.isfinite(scores),scores,-np.inf),axis=0)
    sign_sup=(np.isfinite(native_sign)&(native_sign>0))
    core=(threshold>=5.)&sign_sup
    labels,count=label(core,structure=np.ones((3,3),dtype=bool))
    found=[]
    for i in range(1,count+1):
        comp=(labels==i)
        if comp.sum()<3:
            continue
        masked=np.where(comp,threshold,-np.inf)
        iy,ix=np.unravel_index(np.argmax(masked),masked.shape)
        where=sky[iy,ix]
        found.append({'east_north_arcsec':[float(xx[iy,ix]),float(yy[iy,ix])],
                      'ICRS_deg':[float(where.ra.deg),float(where.dec.deg)],
                      'positive_component_grid_pixels':int(comp.sum()),
                      'lowest_robust_local_sigma':float(threshold[iy,ix]),
                      'highest_robust_local_sigma':float(np.max(scores[:,iy,ix])),
                      'nominal_Pa_alpha_excess_MJy_sr':float(nominal[iy,ix]),
                      'nominal_F187N_MJy_sr':float(original[iy,ix]),
                      'native_residual_compensated_sign':float(native_sign[iy,ix])})
    found.sort(key=lambda row:row['lowest_robust_local_sigma'],reverse=True)
    summary={'pivots_icrs_deg':cut['centre_icrs_deg'], 'common_valid_fraction_search':float(np.isfinite(nominal[within]).mean()),
             'nominal_formal_ERR_median_MJy_sr_descriptive':float(np.nanmedian(formal[within])),
             'median_native_weight_descriptive':all_wht,'contrast_scatter_MJy_sr_min_max':[float(min(c[5] for c in controls)),float(max(c[5] for c in controls))],
             'compact_candidates':found}
    return summary,original,nominal,nominal_score,found


def figure(path, windows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,3,figsize=(11,11),layout='constrained',sharex=True,sharey=True)
    for (name,(_,raw,signal,score,found)),row in zip(windows.items(),axes,strict=True):
        for ax,im,title,cm in zip(row,[raw,signal,score],['F187N','Paα excess','Compensated response'],['gray','coolwarm','magma']):
            finite=im[np.isfinite(im)]
            extremes=np.quantile(finite,[.02,.99])
            if title=='Paα excess':
                view_max=np.max(np.abs(extremes)); extremes=np.array([-view_max,view_max])
            img=ax.imshow(im,origin='lower',extent=(-5,5,-5,5),cmap=cm,vmin=extremes[0],vmax=extremes[1])
            ax.add_artist(plt.Circle((0,0),4.,fill=False,color='#777777',ls=':',lw=1))
            if found:
                pts=np.asarray([r['east_north_arcsec'] for r in found])
                ax.scatter(*pts.T,s=26,facecolor='none',edgecolor='#40d6c0',linewidth=.8)
            ax.set_title(f'{name} pc · {title}',fontsize=9)
            ax.set_xlim(-5,5); ax.set_ylim(-5,5)
            fig.colorbar(img,ax=ax,shrink=.64,label='local scatter' if title=='Compensated response' else 'MJy/sr')
    fig.supxlabel('East of fixed pivot (arcsec)')
    fig.supylabel('North of fixed pivot (arcsec)')
    fig.suptitle('M51 FEAST · Bounded Paα pilot at 0.15″ FWHM',fontsize=14)
    fig.savefig(path,dpi=140)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('package',type=Path)
    args=p.parse_args()
    root=args.package
    plan=json.loads((root/'cutout_plan.json').read_text())
    assert digest(root/'DESIGN.md')==plan['frozen_design_sha256']
    extracted=json.loads((root/'extraction.json').read_text())
    assert digest(root/'cutout_plan.json')==extracted['plan_sha256']
    result={k:produce(root,extracted,k,plan['windows'][k]) for k in ('4625.0','4875.0','5125.0')}
    report={'design_sha256':plan['frozen_design_sha256'],'extraction_sha256':digest(root/'extraction.json'),
             'nominal_native_psf_fwhm_arcsec':BANDS,'F200W_continuum_interpolation_weight':WEIGHT,
             'line_continuum_response_bracket':[.04,.12],'sensitivity_cases':45,
             'formal_ERR_not_a_covariance_map':True,'cells':{k:v[0] for k,v in result.items()}}
    (root/'compact.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    figure(root/'compact.png',result)


if __name__=='__main__':
    main()
