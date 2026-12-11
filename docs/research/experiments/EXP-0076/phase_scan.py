"""CPU-only arm winding and sector-aligned radial-ridge measurements on approved DEV planes."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks
from scipy.stats import theilslopes


RADIUS = np.arange(65., 152.0001, 2.5)
PHI = np.arange(360) * np.pi / 180
U = np.log(RADIUS)
FWHM = 2.5
STRATA = ((65., 95.), (95., 125.), (125., 152.))
PA, INC = 173., 22.
ARCSEC_PER_HR = 88.94869267065927
DISK_X = RADIUS[:,None] * np.cos(PHI)
DISK_Y = RADIUS[:,None] * np.sin(PHI)
BLOCK_ID = np.floor((RADIUS-RADIUS[0])/5.).astype(int)
HARMONICS = np.column_stack([np.ones(len(PHI))] + [
    value for m in range(1, 7) for value in (np.cos(m*PHI), np.sin(m*PHI))
])
M51_CENTRE = SkyCoord(202.469575, 47.195258, unit='deg')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def observed_xy(x, y, centre, scale, pa=PA, inc=INC):
    p, i = np.deg2rad([pa, inc])
    east = x*np.sin(p) - y*np.cos(p)*np.cos(i)
    north = x*np.cos(p) + y*np.sin(p)*np.cos(i)
    return centre[0] - east/scale, centre[1] + north/scale


def synthetic_xy(x, y, centre, scale, inc=INC):
    return centre[0]+x/scale, centre[1]+y*np.cos(np.deg2rad(inc))/scale


def sample(image, px, py, order=1):
    return map_coordinates(image, np.array([py, px]), order=order, mode='constant', cval=np.nan)


def analysis_image(values, mask, extra_fwhm, scale):
    if extra_fwhm <= 0:
        return np.where(mask, values, np.nan), mask
    size = extra_fwhm / (np.sqrt(8*np.log(2))*scale)
    w = gaussian_filter(mask.astype(float), size, mode='constant')
    x = gaussian_filter(np.where(mask, values, 0.), size, mode='constant')
    full_kernel = w >= .995
    return np.divide(x, w, out=np.full_like(x, np.nan), where=full_kernel), full_kernel


def polar(values, mask, coords):
    x, y = coords
    v = sample(values, x, y)
    return v, np.isfinite(v) & (sample(mask.astype(float), x, y) >= .995)


def robust_range(x):
    q = np.quantile(x, [.05, .95])
    return max(float(q[1]-q[0]), np.finfo(float).tiny)


def pitch(slope):
    return np.sign(slope) * np.rad2deg(np.arctan2(1., abs(slope))) if slope != 0 else 90.


def cross_validated_coherence(z, phase, keep, robust=True):
    results = []
    for held in (0, 1):
        train = keep & (BLOCK_ID%2 != held)
        test = keep & (BLOCK_ID%2 == held)
        if min(train.sum(), test.sum()) < 4:
            continue
        slope = theilslopes(phase[train], U[train]).slope if robust else np.polyfit(U[train], phase[train], 1)[0]
        de_wound = z[test] * np.exp(2j*slope*(U[test]-U[keep].mean()))
        results.append({'n_test_bins':int(test.sum()), 'pitch_deg':float(pitch(slope)),
                        'coherence':float(min(1.,abs(de_wound.sum()) / np.abs(de_wound).sum()))})
    return results


def radial_ridge(field, valid, mean, support):
    # The radial band is already larger than the analysis beam. Do not
    # interpolate radial holes: a ring candidate needs supported shoulders.
    smooth_mask = gaussian_filter1d(support.astype(float), 3.2)
    background = gaussian_filter1d(np.where(support, mean, 0), 3.2)/np.maximum(smooth_mask,1e-9)
    residual = mean-background
    scale = robust_range(field[valid])
    eligible=np.flatnonzero(support & (smooth_mask>.98) & np.isfinite(residual))
    peaks, _ = find_peaks(np.where(support & (smooth_mask>.98),residual,-np.inf))
    index_candidates=[]
    for i in peaks:
        if 4 <= i < len(RADIUS)-4 and residual[i] > .02*scale and np.all(support[i-4:i+5]):
            index_candidates.append(i)
    sector_profile = np.full((8,len(RADIUS)),np.nan)
    for j in range(8):
        cols = (np.arange(len(PHI))//45)==j
        rows=np.flatnonzero(valid[:,cols].mean(axis=1)>=.75)
        for i in rows:
            sector_profile[j,i]=np.median(field[i, cols & valid[i]])
    result=[]
    for i in index_candidates:
        same=0
        avail=0
        for curve in sector_profile:
            if not np.isfinite(curve[i-4:i+5]).all():
                continue
            avail+=1
            # Test the radius of the strongest positive local peak above a
            # straight line between the +/-10 arcsec endpoints.
            residual_sector=curve[i-4:i+5]-np.linspace(curve[i-4],curve[i+4],9)
            p=np.argmax(residual_sector)
            same+= int(abs(p-4)<=1 and residual_sector[p]>.015*scale)
        result.append({'radius_arcsec':float(RADIUS[i]), 'excess_over_scale':float(residual[i]/scale),
                       'matching_sectors':same, 'eligible_sectors':avail, 'annular_witness':same>=4})
    return sorted(result,key=lambda row:-row['excess_over_scale']), residual/scale, len(eligible)


def measure(field, valid, winsorize, amp_floor=.005):
    scale = robust_range(field[valid])
    z=np.full(len(RADIUS),np.nan+1j*np.nan)
    intercept=np.full(len(RADIUS),np.nan)
    q=np.full(len(RADIUS),np.nan)
    relative=np.full(len(RADIUS),np.nan)
    higher=np.full(len(RADIUS),np.nan)
    support = valid.mean(axis=1) >= .75
    for i in np.flatnonzero(support):
        design=HARMONICS[valid[i]]
        if np.linalg.cond(design)>30.:
            support[i]=False
            continue
        v=field[i,valid[i]]
        if winsorize:
            v=np.clip(v,*np.quantile(v,[.02,.98]))
        b=np.linalg.lstsq(design,v,rcond=None)[0]
        intercept[i]=b[0]
        z[i]=b[3]-1j*b[4]
        rms=np.sqrt(np.mean((v-b[0])**2))
        q[i]=abs(z[i])/max(np.sqrt(2)*rms,1e-30)
        relative[i]=abs(z[i])/scale
        mode_power=np.sum(b[1:].reshape(6,2)**2,axis=1)
        higher[i]=sum(mode_power[3:])/max(sum(mode_power),1e-30)
    reliable = support & (q>=.15) & (relative>=amp_floor)
    phase = np.full(len(RADIUS),np.nan)
    # Anchor each segment to a branch of the previous valid segment only
    # when no more than one radial sample is missing. Avoid long-gap forcing.
    runs = np.split(np.flatnonzero(reliable),np.flatnonzero(np.diff(np.flatnonzero(reliable))>2)+1)
    local=np.full(len(RADIUS), np.nan)
    slopes=np.full(len(RADIUS), np.nan)
    for inds in runs:
        if len(inds)<3:
            continue
        phase[inds]=-.5*np.unwrap(np.angle(z[inds]))
        for i in inds:
            near=inds[np.abs(U[inds]-U[i])<=.13]
            if len(near)>=5 and np.ptp(U[near])>=.12:
                slopes[i]=theilslopes(phase[near],U[near]).slope
                local[i]=pitch(slopes[i])
    longest=max(runs,key=len,default=np.array([],int))
    keep=np.isin(np.arange(len(RADIUS)),longest) & np.isfinite(phase)
    rings, residual, n_radial=radial_ridge(field,valid,intercept,support)
    def quant(v):
        v=v[np.isfinite(v)]
        return np.quantile(v,[.10,.50,.90]).tolist() if len(v) else None
    def serialize(a):
        return [float(v) if np.isfinite(v) else None for v in a]
    return {
        'unmasked_fraction':valid.mean(axis=1).tolist(),
        'n_supported_radial_bins':int(support.sum()), 'n_reliable_phase_bins':int(reliable.sum()),
        'n_local_pitch_bins':int(np.isfinite(local).sum()), 'n_radial_excess_bins':n_radial,
        'local_pitch_deg_q10_q50_q90':quant(local),
        'local_m2_phase_slope_rad_per_ln_radius_q10_q50_q90':quant(slopes),
        'local_m2_phase_slope_rad_per_ln_radius':serialize(slopes),
        'n_local_negative_winding_bins':int((slopes<0).sum()),
        'phase_rad_unwrapped_within_runs':serialize(phase),
        'local_pitch_deg':serialize(local),
        'phase_m2_amplitude_over_map_robust_range':serialize(relative),
        'phase_m2_amplitude_over_map_robust_range_q10_q50_q90':quant(relative),
        'phase_m2_over_angular_rms_q10_q50_q90':quant(q),
        'higher_modes_fraction_q10_q50_q90':quant(higher),
        'cross_validated_main_run':cross_validated_coherence(z,phase,keep),
        'radial_excess_over_map_robust_range':serialize(residual),
        'candidate_sector_aligned_radial_ridges':rings,
        'strata':[{'range_arcsec':[lo,hi], 'local_pitch_deg_q10_q50_q90':quant(local[(RADIUS>=lo)&(RADIUS<hi)])}
                  for lo,hi in STRATA],
    }


def manufactured(mask):
    r=RADIUS[:,None]
    phi=PHI[None,:]
    base=np.exp(-r/120) + np.zeros_like(phi)
    ring=base+np.exp(-.5*((r-105.)/4.5)**2)
    exact_pitch=17.5
    winding=1/np.tan(np.deg2rad(exact_pitch))
    spiral=base*(1+.5*np.cos(2*(phi-.6-winding*np.log(r/100.))))
    # An inclined analytic image is deliberately evaluated once with correct
    # and once with wrong inclination; no renderer is used.
    x=np.arange(1101)*.305
    xx,yy=np.meshgrid(x-x[550],x-x[550])
    i22=np.cos(np.deg2rad(22))
    sky_r=np.maximum(np.hypot(xx,yy/i22),.001)
    sky_phi=np.arctan2(yy/i22,xx)
    sky_spiral=np.exp(-sky_r/120)*(1+.5*np.cos(2*(sky_phi-.6-winding*np.log(sky_r/100.))))
    correct,_=polar(sky_spiral,np.ones_like(sky_spiral,bool),synthetic_xy(DISK_X,DISK_Y,(550,550),.305,22))
    wrong,_=polar(sky_spiral,np.ones_like(sky_spiral,bool),synthetic_xy(DISK_X,DISK_Y,(550,550),.305,0))
    output={k:measure(v,mask,False) for k,v in [('circular',ring),('known_pitch',spiral),
            ('inclined_deprojected',correct),('inclined_no_deprojection',wrong)]}
    assert output['circular']['n_reliable_phase_bins'] == 0
    assert any(x['annular_witness'] and abs(x['radius_arcsec']-105)<=2.5
               for x in output['circular']['candidate_sector_aligned_radial_ridges'])
    missing_sector = mask & ~((PHI>=np.deg2rad(70)) & (PHI<np.deg2rad(124)))[None,:]
    output['masked_known_pitch']=measure(spiral,missing_sector,False)
    output['masked_circular']=measure(ring,missing_sector,False)
    assert output['masked_circular']['n_reliable_phase_bins'] == 0
    assert any(x['annular_witness'] and abs(x['radius_arcsec']-105)<=2.5
               for x in output['masked_circular']['candidate_sector_aligned_radial_ridges'])
    for k in ('known_pitch','inclined_deprojected','masked_known_pitch'):
        assert abs(output[k]['local_pitch_deg_q10_q50_q90'][1]-exact_pitch)<.25
        assert all(x['coherence']>.99 for x in output[k]['cross_validated_main_run'])
        assert not any(x['annular_witness'] for x in output[k]['candidate_sector_aligned_radial_ridges'])
    return output


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('m51_fits',type=Path)
    cli.add_argument('m51_provenance',type=Path)
    cli.add_argument('synthetic_root',type=Path)
    args=cli.parse_args()
    m51_prov=json.loads(args.m51_provenance.read_text())
    m51_sha=digest(args.m51_fits)
    assert m51_sha==m51_prov['common_artifact_sha256']
    files={'m51_common_fits':m51_sha,'m51_provenance':digest(args.m51_provenance)}
    with fits.open(args.m51_fits,checksum=True) as hdus:
        w=WCS(hdus['I'].header)
        centre=w.world_to_pixel(M51_CENTRE)
        observed_mask=hdus['ANALYSIS_ANNULUS'].data.astype(bool)
        real={k:hdus[k].data.astype(float) for k in ('I','R','HA_SUB')}
    real_inputs={'I':1.553,'R':1.596,'HA_SUB':1.6}
    mapping = observed_xy(DISK_X,DISK_Y,centre,.305)
    contexts={}
    for key, values in real.items():
        v,m=analysis_image(values,observed_mask & np.isfinite(values),np.sqrt(FWHM**2-real_inputs[key]**2),.305)
        contexts[f'M51_{key}']=polar(v,m,mapping)
    p=args.synthetic_root/'manifest.json'
    manifest=json.loads(p.read_text())
    assert manifest['camera']['inclDeg']==INC and manifest['camera']['persp']==0 and not manifest['camera']['autoPersp']
    assert manifest['scenePixelArcsec']==.305 and manifest['camera']['paDeg']==manifest['camera']['azDeg']==0
    files['synthetic_manifest']=digest(p)
    side=manifest['side']
    syn_cent=((side-1)/2,)*2
    mapping_syn=synthetic_xy(DISK_X,DISK_Y,syn_cent,.305)
    for seed,expected in manifest['captures']['probe'].items():
        rawp=args.synthetic_root/'probe'/f'{seed}.f32'
        raw=rawp.read_bytes()
        actual=sha256(raw).hexdigest()
        assert actual==expected
        files[f'synthetic_probe_{seed}']=actual
        planes=np.frombuffer(raw,dtype='<f4').reshape(3,side,side).astype(float)
        for key,pixels in zip(('nebular','continuum'),planes[[1,2]],strict=True):
            v,m=analysis_image(pixels,np.isfinite(pixels),FWHM,.305)
            contexts[f'synthetic_{seed}_{key}']=polar(v,m,mapping_syn)
    coherent_mask=np.logical_and.reduce([m for _,m in contexts.values()])
    wedge = ~((PHI>=np.deg2rad(70)) & (PHI<np.deg2rad(124)))[None,:]
    output={k:{'raw':measure(v,coherent_mask,False), 'winsorized':measure(v,coherent_mask,True),
               'masked_54deg_winsorized': measure(v,coherent_mask & wedge,True)}
            for k,(v,m) in contexts.items()}
    for key in ('I','HA_SUB'):
        # Projection perturbation uses the same real linear image and applies
        # only the common retained intersection. This is a geometry sensitivity.
        angles={}
        coords=[(0.,0.),(-3.,0.),(3.,0.),(0.,-5.),(0.,5.)]
        v,m=analysis_image(real[key],observed_mask & np.isfinite(real[key]),np.sqrt(FWHM**2-real_inputs[key]**2),.305)
        variants={str((di,dp)):polar(v,m,observed_xy(DISK_X,DISK_Y,centre,.305,PA+dp,INC+di)) for di,dp in coords}
        use=coherent_mask & np.logical_and.reduce([mask for _,mask in variants.values()])
        for k,(z,_) in variants.items():
            angles[k]=measure(z,use,True)
        output[f'M51_{key}']['orientation_sensitivity_common_support']=angles
    print(json.dumps({
        'input_sha256':files,'radius_arcsec':RADIUS.tolist(),'radial_step_arcsec':2.5,
        'sky_analysis_psf_fwhm_arcsec':FWHM,'arcsec_per_disc_scale':ARCSEC_PER_HR,
        'radial_support_min_max_in_hR':[float(RADIUS.min()/ARCSEC_PER_HR),float(RADIUS.max()/ARCSEC_PER_HR)],
        'common_unmasked_fraction_by_radius':coherent_mask.mean(axis=1).tolist(),
        'manufactured_controls':manufactured(coherent_mask),
        'maps':output,
    },indent=2,allow_nan=False))


if __name__=='__main__':
    main()
