"""Continuum-frozen M51 arm tracks and independent line-proxy profiles."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

parser=argparse.ArgumentParser(__doc__)
parser.add_argument('data',type=Path)
parser.add_argument('provenance',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
out=args.output
out.mkdir(parents=True,exist_ok=True)
provenance=json.loads(args.provenance.read_text())
p=args.data
source_hash=sha256(p.read_bytes()).hexdigest()
assert source_hash==provenance['common_artifact_sha256']
with fits.open(p, checksum=True) as hdus:
    continuum=hdus['I'].data.astype(float)
    eligible=hdus['ANALYSIS_ANNULUS'].data.astype(bool)
    w=WCS(hdus['I'].header)
assert np.isfinite(continuum[eligible]).all()
scale=.305
D=8.58e6
centre=SkyCoord(202.469575,47.195258,unit='deg')
xc,yc=w.world_to_pixel(centre)
pa,inc=np.radians([173,22])
rad=np.arange(36.,159.01,.5)
theta=np.linspace(0,2*np.pi,720,endpoint=False)
angle_step=theta[1]
def disk_to_pixels(x,y):
    east=x*np.sin(pa)-y*np.cos(pa)*np.cos(inc)
    north=x*np.cos(pa)+y*np.sin(pa)*np.cos(inc)
    return xc-east/scale,yc+north/scale

def sample(a,x,y,ord=1):
    px,py=disk_to_pixels(x,y)
    return map_coordinates(a,np.array([py,px]),order=ord,mode='constant',cval=np.nan)

x=rad[:,None]*np.cos(theta)
y=rad[:,None]*np.sin(theta)
image=gaussian_filter(continuum,1.6)
A=sample(image,x,y)
A0=A-np.nanmedian(A,axis=1,keepdims=True)
lo,hi=np.nanquantile(A0,[.07,.94],axis=1)
processed=gaussian_filter1d(np.clip(A0,lo[:,None],hi[:,None]),8,axis=1,mode='wrap')
processed=gaussian_filter1d(processed,2.5,axis=0,mode='nearest')
m2=gaussian_filter1d((processed*np.exp(2j*theta)).mean(axis=1),3,axis=0)
phase=np.unwrap(np.angle(m2))/2
# Two separate tracks, each allowed into a disjoint sector around an I-only bisymmetric seed.
# Penalize slope relative to the seed. Do not let narrow local residuals reset phase.
deg=np.arange(-42.,42.1,1.)
choice=np.radians(deg)
transition=(deg[:,None]-deg[None,:])**2*.075
tracks=[]
for a in (0,1):
    trial=phase[:,None]+a*np.pi+choice[None,:]
    rank=sample(image,rad[:,None]*np.cos(trial),rad[:,None]*np.sin(trial))
    radial_median=np.median(A,axis=1,keepdims=True)
    spread=(np.quantile(A,.9,axis=1)-np.quantile(A,.1,axis=1))[:,None]
    score=gaussian_filter1d(np.clip((rank-radial_median)/np.maximum(spread,1e-9),-1,2.5),3,axis=0)
    score-=.3*(deg[None,:]/42)**2
    back=np.zeros_like(score,dtype=np.int16)
    v=score[0]
    for i in range(1,len(rad)):
        candidates=v[:,None]-transition
        back[i]=np.argmax(candidates,axis=0)
        v=score[i]+np.max(candidates,axis=0)
    best=np.zeros(len(rad),dtype=int)
    best[-1]=int(np.argmax(v))
    for i in range(len(rad)-1,0,-1): best[i-1]=back[i,best[i]]
    track=phase+a*np.pi+choice[best]
    tracks.append(gaussian_filter1d(track,3,mode='nearest'))
tracks=np.stack(tracks)
np.savez_compressed(out/'continuum_tracks.npz',radius_arcsec=rad,arm_angle_rad=tracks)
# Keep tracking immutable when the line is read.
with fits.open(p) as hdus:
    line=hdus['HA_SUB'].data.astype(float)
assert np.isfinite(line[eligible]).all()
cx=rad[None,:]*np.cos(tracks)
cy=rad[None,:]*np.sin(tracks)
tx=np.gradient(cx,rad,axis=1)
ty=np.gradient(cy,rad,axis=1)
norm=np.hypot(tx,ty)
nx=-ty/norm
ny=tx/norm
orientation=np.sign(nx*(-np.sin(tracks))+ny*np.cos(tracks))
nx*=orientation
ny*=orientation
cross=np.arange(-25,25.01,.5)
dl=cross[None,None,:]
crossx=cx[:,:,None]+nx[:,:,None]*dl
crossy=cy[:,:,None]+ny[:,:,None]*dl
dtheta=np.radians(np.arange(-25,25.01,.5))
phi_grid=tracks[:,:,None]+dtheta[None,None,:]
angx=rad[None,:,None]*np.cos(phi_grid)
angy=rad[None,:,None]*np.sin(phi_grid)
mask=sample(eligible.astype(float),crossx,crossy,0)==1
angmask=sample(eligible.astype(float),angx,angy,0)==1
# Primary radial bands are buffered from the frame edges. Keep the 35–65″ zone as transition context.
strata=[(65,95),(95,125),(125,152)]
sky_medians={}
Y,X=np.indices(eligible.shape)
rsky=np.hypot(X-xc,Y-yc)*scale
offsky=(rsky>195)&(rsky<217)&(Y-yc<0)
for key,pixels in [('I',continuum),('HA_SUB',line)]:
    sky_medians[key]=float(np.median(pixels[offsky]))

def blur(arr,fwhm_in,fwhm_out):
    sigma=np.sqrt(fwhm_out**2-fwhm_in**2)/(2.35482*scale)
    return gaussian_filter(arr,sigma)
def profile(arr,key):
    value=sample(arr,crossx,crossy)-sky_medians[key]
    angular=sample(arr,angx,angy)-sky_medians[key]
    return value,angular
def summarize_cross(prof):
    side_left=(cross>=-24)&(cross<=-16)
    side_right=(cross>=16)&(cross<=24)
    yl=float(np.median(prof[side_left])); yr=float(np.median(prof[side_right]))
    base=np.interp(cross,[-20,20],[yl,yr])
    smoothed=gaussian_filter1d(prof-base,1.)
    loc=np.flatnonzero(abs(cross)<=11)
    peak=loc[np.argmax(smoothed[loc])]
    amplitude=smoothed[peak]
    half=amplitude/2
    l=peak
    r=peak
    while l>0 and smoothed[l]>half:l-=1
    while r<len(cross)-1 and smoothed[r]>half:r+=1
    valid=bool(amplitude>0 and l>0 and r<len(cross)-1 and l<peak<r)
    left=float(np.interp(half,[smoothed[l],smoothed[l+1]],[cross[l],cross[l+1]])) if valid else np.nan
    right=float(np.interp(half,[smoothed[r],smoothed[r-1]],[cross[r],cross[r-1]])) if valid else np.nan
    normalized=float(amplitude/(abs(amplitude+base[peak])+abs(base[peak]))) if amplitude>0 else np.nan
    return [right-left, normalized, float(cross[peak]), float(amplitude), float(base[peak])]
def summarize_angle(v):
    smooth=gaussian_filter1d(v,1.)
    n=np.flatnonzero(abs(np.degrees(dtheta))<=13)
    idx=int(n[np.argmax(smooth[n])])
    return float(np.degrees(dtheta[idx]))
def safe_float(x):
    return float(x) if np.isfinite(x) else None

def run(fwhm,assumed_line=1.6):
    group={}
    for b,arr,fwhm_in in [('I',continuum,1.553),('HA_SUB',line,assumed_line)]:
        B=blur(arr,fwhm_in,fwhm)
        v,q=profile(B,b)
        ok=mask.all(axis=2)&angmask.all(axis=2)&np.isfinite(v).all(axis=2)&np.isfinite(q).all(axis=2)
        group[b]={'cross':v,'angle':q,'valid':ok}
    use=group['I']['valid'] & group['HA_SUB']['valid']
    return group,use

names=['fwhm_arcsec','bounded_contrast','cross_peak_arcsec','amplitude','background_at_peak','angular_peak_deg']
def metrics(group,rows):
    result={}
    for b,z in group.items():
        cross_profiles=np.stack([z['cross'][a,i] for a,i in rows])
        angular_profiles=np.stack([z['angle'][a,i] for a,i in rows])
        result[b]=np.array(summarize_cross(np.median(cross_profiles,axis=0))+[summarize_angle(np.median(angular_profiles,axis=0))])
    return result

def format_metrics(m):
    return {b:{k:safe_float(v) for k,v in zip(names,A)} for b,A in m.items()}

def block_sets(use,lo,hi):
    result=[]
    for a in (0,1):
        bins=[]
        for start in range(lo,hi,5):
            ids=np.flatnonzero(use[a]&(rad>=start)&(rad<min(hi,start+5)))
            if len(ids)>=5:
                bins.append([(a,i) for i in ids])
        result.append(bins)
    return result

def comparable_delta(result):
    difference=result['HA_SUB']-result['I']
    difference[3:5]=np.nan  # Native DN units across different bands are not a physical subtraction.
    return difference

def stratum(group,use,lo,hi,nboot):
    blocks=block_sets(use,lo,hi)
    per_arm=[[a for block in arm for a in block] for arm in blocks]
    rows=per_arm[0]+per_arm[1]
    if any(len(arm)<2 for arm in blocks):
        raise ValueError(f'Insufficient support for {lo}–{hi}: {list(map(len,blocks))}')
    result=metrics(group,rows)
    vals={'I':[],'HA_SUB':[],'line_minus_continuum':[]}
    prng=np.random.default_rng(60851+lo)
    for _ in range(nboot):
        sample_rows=[i for arm in blocks for idx in prng.integers(len(arm),size=len(arm)) for i in arm[idx]]
        z=metrics(group,sample_rows)
        for b in group: vals[b].append(z[b])
        vals['line_minus_continuum'].append(comparable_delta(z))
    intervals={b:{n:[safe_float(x) for x in np.nanpercentile(np.asarray(v)[:,idx],[2.5,97.5])]
                  for idx,n in enumerate(names) if b!='line_minus_continuum' or idx not in (3,4)} for b,v in vals.items() if len(v)}
    return {'radial_band_arcsec':[lo,hi],'n_per_arm':[len(a) for a in per_arm],
            'n_radial_blocks_per_arm':[len(a) for a in blocks],
            'measurements':format_metrics({**result,'line_minus_continuum':comparable_delta(result)}),
            'single_arm_sensitivity':{str(i+1):format_metrics(metrics(group,A)) for i,A in enumerate(per_arm)},
            'radial_block_bootstrap_median_ci_95pct':intervals},rows

nominal=2.5
products={}
for target,line_width in ((2.05,1.6),(2.5,1.6),(3.0,1.6),(2.5,1.4),(2.5,2.0)):
    group,use=run(target,line_width)
    products[f'common_{target}_line_in_{line_width}']=[stratum(group,use,lo,hi,1200 if (target,line_width)==(nominal,1.6) else 0)[0] for lo,hi in strata]
    if (target,line_width)==(nominal,1.6):nom_group,nom_use=group,use

fig,ax=plt.subplots(2,3,figsize=(12,9),constrained_layout=True)
for a,arr,label in zip(ax[0][:2],(continuum,line),('I continuum, native','Continuum-subtracted Hα + [N II], native')):
    zoom=560
    Xc,Yc=int(round(float(xc))),int(round(float(yc)))
    image=arr[Yc-zoom:Yc+zoom,Xc-zoom:Xc+zoom]
    lo,hi=np.percentile(image,[10,99.8])
    display=np.arcsinh(np.maximum((image-lo)/(hi-lo),0)*12)/np.arcsinh(12)
    a.imshow(display,origin='lower',cmap='gray',vmin=0,vmax=1,extent=[Xc-zoom,Xc+zoom,Yc-zoom,Yc+zoom])
    for aa,c in enumerate(('cyan','orange')):
        m=(rad>=65)&(rad<=152)
        px,py=disk_to_pixels(cx[aa,m],cy[aa,m])
        a.plot(px,py,color=c,alpha=.8,linewidth=1)
    a.set_title(label,fontsize=10); a.set_xticks([]);a.set_yticks([])
a=ax[0,2]
a.imshow((A-np.median(A,axis=1,keepdims=True)),origin='lower',aspect='auto',extent=(0,360,rad[0],rad[-1]),
         vmin=np.percentile(A0,5),vmax=np.percentile(A0,97),cmap='gray')
for aa,c in enumerate(('cyan','orange')):
    z=np.degrees(tracks[aa]%(2*np.pi))
    breaks=np.r_[False,abs(np.diff(z))>180]
    z[breaks]=np.nan
    a.plot(z,rad,color=c,linewidth=1.2)
a.set_xlabel('Disk azimuth (deg)');a.set_ylabel('Disk radius (arcsec)');a.set_title('I-only track construction',fontsize=10)
for a,(lo,hi) in zip(ax[1],strata):
    _,rows=stratum(nom_group,nom_use,lo,hi,0)
    for b,color in [('I','#4477AA'),('HA_SUB','#CC6677')]:
        z=nom_group[b]['cross']
        v=np.median(np.stack([z[i,j] for i,j in rows]),axis=0)
        l=np.median(v[(cross>=-24)&(cross<=-16)]); r=np.median(v[(cross>=16)&(cross<=24)])
        residual=v-np.interp(cross,[-20,20],[l,r])
        a.plot(cross,residual/np.max(abs(residual)),label=b,color=color)
    a.axvline(0,color='grey',linestyle='--',linewidth=.8)
    a.axhline(0,color='grey',linewidth=.5)
    a.set_title(f'{lo}–{hi}″ radius',fontsize=10)
    a.set(xlabel='Signed arm-normal distance (arcsec)',ylabel='Relative baseline-subtracted excess')
    a.legend(fontsize=8)
fig.savefig(out/'m51_profiles.png',dpi=150)
report={'data_sha256':source_hash,'source_provenance':'docs/research/experiments/EXP-0060/sings_analysis_provenance.json',
        'centre_icrs_deg':[202.469575,47.195258],'major_axis_pa_east_of_north_deg':173,'inclination_deg':22,'distance_mpc':8.58,
        'arcsec_to_pc':D/206264.806,'pinning':'Tracks fixed by I-band only before opening the line data. The annulus is the fixed approved file mask.',
        'strata':products,'notes':['Signed distance increases toward increasing disk azimuth, common PSF in sky angular units before planar deprojection.',
                                 'FWHM is a contiguous half maximum of the stacked nonparametric baseline-subtracted arm-normal profile, with local side medians at ±16–24 arcsec and 0.5 arcsec computational smoothing.',
                                 'Bounded contrast is peak minus interpolated local sideband baseline divided by sum of absolute peak and baseline, after independent robust remote sky medians. Constant sky residuals matter most for the line.',
                                 'Angular peak is the offset from the frozen continuum track in the radial ring, rank of the stacked angular maxima within ±13°, not a physical age lag. Differences do not imply causation.',
                                 'The 95% percentile bootstrap is conditional on this galaxy, with 5 arcsec within-arm radial blocks and fixed tracks. It excludes viewing-, calibration- and seeing-systematics; the PSF sweep supplies separate sensitivity.',
                                 'Parent HA_SUB line PSF remains a published approximate value without line-star registration. Pure Hα, age inference and full-disk morphology remain outside this proxy.']}
(out/'measurements.json').write_text(json.dumps(report,indent=2)+'\n')
for z in products['common_2.5_line_in_1.6']:
    print(z['radial_band_arcsec'],z['n_per_arm'],z['n_radial_blocks_per_arm'])
    for b,R in z['measurements'].items():print(b,R)
