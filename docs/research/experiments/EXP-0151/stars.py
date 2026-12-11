"""Screen sampled point-like profiles in previously admitted linear DEV stamps."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from astropy.io import fits
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import least_squares


def fit(stamp):
    xy=np.arange(-7.,8.)
    y,x=np.meshgrid(xy,xy,indexing='ij')
    background=(np.hypot(x,y)>=6)
    sky=float(np.median(stamp[background]))
    sky_sigma=float(1.4826*np.median(np.abs(stamp[background]-sky)))
    if sky_sigma<=0:
        return None
    peak=float(stamp[7,7]-sky)
    p=np.array([peak,0.,0.,2.6,2.6,2.5,0.,sky,0.,0.])
    lo=[0.,-1.7,-1.7,.6,.6,1.25,-np.pi,sky-peak,-sky_sigma, -sky_sigma]
    hi=[3*peak,1.7,1.7,12.,12.,7.,np.pi,sky+peak, sky_sigma,sky_sigma]
    if peak/sky_sigma<12.:
        return None
    def model(a):
        amp,cx,cy,sx,sy,beta,pa,c,bx,by=a
        xr=(x-cx)*np.cos(pa)+(y-cy)*np.sin(pa)
        yr=-(x-cx)*np.sin(pa)+(y-cy)*np.cos(pa)
        return amp*(1+(xr/sx)**2+(yr/sy)**2)**(-beta)+c+bx*x+by*y
    result=least_squares(lambda a:(model(a)-stamp).ravel()/sky_sigma,p,bounds=(lo,hi),loss='soft_l1',max_nfev=150)
    a=result.x
    width=2*np.sqrt(2**(1.0/a[5])-1)*a[3:5]*.396
    return {'fitted_offsets_xy_px':a[1:3].tolist(),'FWHM_axes_arcsec':sorted(width.tolist()),'core_peak_over_local_MAD':peak/sky_sigma,
            'local_sky_MAD_nmgy':sky_sigma,'fitted_axis_ratio':float(np.min(width)/np.max(width)),
            'rmse_over_core_peak':float(np.sqrt(np.mean((model(a)-stamp)**2))/peak),'beta':float(a[5])}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('worktree',type=Path)
    p.add_argument('--object-id')
    a=p.parse_args()
    folder=a.worktree/'datasets/splat_realism_bench/iteration16_takeover/gz2_grand_design_2arm'
    rows=json.loads((folder/'dev_sample_manifest.json').read_text())['entries']
    result={}
    for row in rows:
        oid=row['object_id']
        if a.object_id is not None and oid!=a.object_id:
            continue
        assert row['probe_split']=='train' and row['split']=='DEV'
        path=folder/row['native_path']
        raw=path.read_bytes()
        assert sha256(raw).hexdigest()==row['native_sha256']
        with fits.open(path) as h:
            data=h[0].data.astype(float)
            assert data.shape==(3,256,256) and np.all(np.isfinite(data))
        r=data[1]
        mask=(r==maximum_filter(r,size=17))
        y,x=np.mgrid[:256,:256]
        mask&=(np.hypot(x-127.5,y-127.5)>2.5*row['petroRad_r_px'])
        mask&=(x>=10)&(y>=10)&(x<246)&(y<246)
        indices=np.argwhere(mask)
        indices=indices[np.argsort(r[mask])[-24:][::-1]]
        accepted=[]
        for y,x in indices:
            layers=[fit(layer[y-7:y+8,x-7:x+8]) for layer in data]
            if any(f is None for f in layers): continue
            f=layers[1]; width=np.sqrt(np.prod(f['FWHM_axes_arcsec']))
            if not (f['core_peak_over_local_MAD']>=20 and .65<width<2.6 and f['fitted_axis_ratio']>.55 and f['rmse_over_core_peak']<.045): continue
            positions=np.asarray([v['fitted_offsets_xy_px'] for v in layers])
            if max(np.hypot(*(positions-positions[1]).T))>1.75:continue
            accepted.append({'xy_stamp_px_0_indexed':[int(x),int(y)],'radius_from_target_arcsec':float(np.hypot(x-127.5,y-127.5)*.396),
                             'r_geom_FWHM_arcsec':float(width),'bands':dict(zip(['g','r','i'],layers))})
        result[oid]={'source_stamp_sha256':row['native_sha256'],'r_field_FWHM_CAS_arcsec':row['psfWidth_r'],
                     'profile_candidates':accepted}
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
