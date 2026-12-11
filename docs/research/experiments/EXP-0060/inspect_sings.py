"""Verify acquired M51 pixels, estimate R/I registration and noise, and stage a DEV annulus."""
from hashlib import sha256
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import least_squares

out=Path(__file__).parent
downloads=json.loads((out/'sings_downloads.json').read_text())
candidate=json.loads((out/'m51_candidate_manifest.json').read_text())
centre=SkyCoord(*candidate['centre_icrs_deg'],unit='deg')
dataset={}
for b in ('HA_SUB','R','I'):
 n=f'sings_{b}'
 p=Path(downloads[n]['path'])
 assert sha256(p.read_bytes()).hexdigest()==downloads[n]['sha256']
 with fits.open(p) as f:
  assert len(f)==1 and f[0].data.shape==(2822,2013) and f[0].header['BUNIT']=='DN/PIXEL/SEC'
  dataset[b]=(f[0].data.astype('f4'),WCS(f[0].header),f[0].header.copy())
w=dataset['I'][1]
px,py=w.world_to_pixel(centre)
t=780
ix=int(round(float(px)))
iy=int(round(float(py)))
x0,y0=ix-t,iy-t
xc,yc=px-x0,py-y0
cuts={b:a[y0:iy+t+1,x0:ix+t+1] for b,(a,wb,hdr) in dataset.items()}
assert all(a.shape==(t*2+1,t*2+1) for a in cuts.values())
grid=w.pixel_to_world(np.array([ix-700,ix,ix+700]),np.array([iy-700,iy,iy+700]))
for b,(_,wb,_) in dataset.items():
 x1,y1=wb.world_to_pixel(grid)
 assert np.max(abs(x1-np.array([ix-700,ix,ix+700])))<1e-6
 assert np.max(abs(y1-np.array([iy-700,iy,iy+700])))<1e-6
scale=.305
Y,X=np.indices(cuts['I'].shape,dtype='f4')
E=-(X-xc)*scale
N=(Y-yc)*scale
pa,inc=np.radians([173,22])
major=E*np.sin(pa)+N*np.cos(pa)
minor=(-E*np.cos(pa)+N*np.sin(pa))/np.cos(inc)
radius=np.hypot(major,minor)
sky_r=np.hypot(E,N)
annulus=(radius>=35)&(radius<=160)
companion=SkyCoord(202.4983,47.2661,unit='deg')
cx,cy=w.world_to_pixel(companion)
off_companion=(X-(cx-x0))**2+(Y-(cy-y0))**2>(75/scale)**2
common=np.logical_and.reduce([np.isfinite(a) for a in cuts.values()])
H=WCS(dataset['I'][2]).slice((slice(y0,iy+t+1),slice(x0,ix+t+1))).to_header()
H['BUNIT']='DN/PIXEL/SEC'
H.add_history('SINGS DR4 M51 matched WCS native crops. No interpolation or PSF homogenization.')
fits.HDUList([fits.PrimaryHDU(),*[fits.ImageHDU(a,H.copy(),name=b) for b,a in cuts.items()],
              fits.ImageHDU((annulus&common&off_companion).astype('uint8'),WCS(H).to_header(),name='ANALYSIS_ANNULUS')
              ]).writeto(out/'m51_sings_dev_common.fits',overwrite=True,checksum=True)

def noise(blank):
  noise_samples=[]
  for y in range(24,blank.shape[0]-32,32):
   for x in range(24,blank.shape[1]-32,32):
    sl=(slice(y,y+32),slice(x,x+32))
    if not (np.all((sky_r[sl]>180)&(sky_r[sl]<225)&off_companion[sl]&common[sl])): continue
    a=blank[sl]
    xx,yy=np.meshgrid(np.arange(32),np.arange(32))
    design=np.column_stack([np.ones(32*32),xx.ravel(),yy.ravel()])
    residual=(a.ravel()-design@np.linalg.lstsq(design,a.ravel(),rcond=None)[0])
    noise_samples.append(float(1.4826*np.median(abs(residual-np.median(residual)))))
  return {'n_tiles':len(noise_samples),'tile_mad_sigma_q16_50_84':np.quantile(noise_samples,[.16,.5,.84]).tolist()}

noise_by_band={b:noise(a) for b,a in cuts.items()}

def fit(a,x,y):
  z=a[y-10:y+11,x-10:x+11].astype(float)
  if z.shape!=(21,21) or not np.isfinite(z).all(): return None
  yy,xx=np.mgrid[-10:11,-10:11]
  area=(xx**2+yy**2)<=9.5**2
  border=(xx**2+yy**2)>=7**2
  background=np.median(z[border])
  amplitude=float(z[10,10]-background)
  if amplitude <= 0: return None
  data=(z-background)/amplitude
  pixnoise=max(1.4826*np.median(np.abs(data[border]-np.median(data[border]))),1e-5)
  def model(p):
   A,dx,dy,sx,sy,angle,c,bx,by=p
   dx0=xx-dx;dy0=yy-dy
   X=dx0*np.cos(angle)+dy0*np.sin(angle)
   Y=dy0*np.cos(angle)-dx0*np.sin(angle)
   return A*np.exp(-.5*((X/sx)**2+(Y/sy)**2))+c+bx*xx+by*yy
  q=least_squares(lambda p:(model(p)-data)[area],
                  [1,0,0,2.3,2.2,0,0,0,0],loss='soft_l1',f_scale=max(pixnoise,.015),max_nfev=70,
                  bounds=([.25,-1.7,-1.7,.7,.7,-4,-.5,-.1,-.1],[3,1.7,1.7,5,5,4,.5,.1,.1]))
  A,dx,dy,sx,sy,angle,c,bx,by=q.x
  core=(xx**2+yy**2)<=25
  residual=float(np.sqrt(np.mean((model(q.x)[core]-data[core])**2))/A)
  max_neighbor=float(np.max((data-model(q.x))[(xx**2+yy**2)>=16])/A)
  width=2.35482*np.sqrt(sx*sy)*scale
  valid=q.success and max_neighbor < .16 and residual < .10 and A/pixnoise>20 and .6 < width < 3 and min(sx,sy)/max(sx,sy)>.68 and np.hypot(dx,dy)<1.5
  return {'x':float(x+dx),'y':float(y+dy),'width_arcsec':float(width),'peak_mad':float(A/pixnoise),'core_residual_frac':residual,'accepted':bool(valid)}

I=cuts['I'].astype(float)
flat=gaussian_filter(np.nan_to_num(I),.85)-gaussian_filter(np.nan_to_num(I),6)
clear=(sky_r>150)&(sky_r<222)&off_companion&common
is_peak=(flat==maximum_filter(flat,size=17))&clear
ys,xs=np.where(is_peak)
order=np.argsort(flat[ys,xs])[::-1][:90]
fits_pairs=[]
for j in order:
 x,y=int(xs[j]),int(ys[j])
 ri={b:fit(cuts[b],x,y) for b in ('R','I')}
 if all(f and f['accepted'] for f in ri.values()):
  dx=(ri['I']['x']-ri['R']['x'])
  dy=(ri['I']['y']-ri['R']['y'])
  fits_pairs.append({'seed_x_y':[x,y],'bands':ri,'i_minus_r_xy_pixels':[dx,dy]})

def robust_interval(values):
 a=np.asarray(values,float); n=len(a)
 if not len(a):return {'n':0}
 draws=a[np.random.default_rng(491516).integers(n,size=(5000,n))]
 return {'n':n,'q16_50_84':np.quantile(a,[.16,.5,.84]).tolist(),'source_bootstrap_median_95pct':np.quantile(np.median(draws,axis=1),[.025,.975]).tolist()}
r_i={a:robust_interval([s['bands'][a]['width_arcsec'] for s in fits_pairs]) for a in ('R','I')}
offsets={key:robust_interval([np.dot(s['i_minus_r_xy_pixels'],coord)*scale for s in fits_pairs])
         for key,coord in [('west_arcsec',[1,0]),('north_arcsec',[0,1])]}
artifact=out/'m51_sings_dev_common.fits'
report={'products':downloads,'footprint_manifest':str(out/'m51_candidate_manifest.json'),
        'common_artifact':str(artifact),'common_artifact_sha256':sha256(artifact.read_bytes()).hexdigest(),
        'distance_ref':'https://arxiv.org/abs/1606.04120','distance_mpc':8.58,'deprojection_ref':'https://arxiv.org/abs/1401.3759',
        'geometry':{'pa_deg':173,'inclination_deg':22,'analysis_r_arcsec':[35,160],'native_pixel_arcsec':scale,
         'fraction_finite_and_companion_excluded':float((annulus&common&off_companion).sum()/annulus.sum())},
        'line_blend':'SINGS delivered continuum-subtracted KP1563 narrowband Hα + [N II]; relative morphology only. Native value unit DN/PIXEL/SEC.',
        'line_psf_published_arcsec_round':1.6,'line_psf_and_relative_registration':'Not empirically derived from the star-subtracted input. Avoid reusing R/I stellar centroid shifts as line calibration.',
        'diagnostics':{'noise_by_band_blank_tiles':noise_by_band,'n_candidates':len(order),'R_I_gaussian_fwhm_arcsec':r_i,
           'I_minus_R':offsets,'fits':fits_pairs,
           'noise_limits':'MAD across detrended finite 32px outer tiles, after companion mask. This does not recover sky model, source shot noise, continuum-subtraction covariance or band calibration uncertainty.',
           'registration_limits':'Local Gaussian cores after source cuts, no absolute Gaia ties. Common header WCS is provisional relative registration.'}}
(out/'sings_analysis_provenance.json').write_text(json.dumps(report,indent=2)+'\n')
sheet=Image.new('RGB',(1014,365),(20,21,26)); draw=ImageDraw.Draw(sheet)
for i,(b,a) in enumerate(cuts.items()):
 region=(sky_r<225)&common
 lo,hi=np.quantile(a[region],[.11,.998])
 v=np.arcsinh(6*np.clip((a-lo)/(hi-lo),0,1))/np.arcsinh(6)
 v[~np.isfinite(v)]=0
 im=Image.fromarray(np.uint8(255*v[::-1])).resize((330,330),Image.Resampling.LANCZOS)
 sheet.paste(im,(6+i*336,24)); draw.text((6+i*336,4),b+' separate display stretch',fill='white')
sheet.save(out/'sings_m51_preview.png')
print(json.dumps({'annular_coverage':report['geometry'],'r_i_psf':r_i,'offsets':offsets,'noise':noise_by_band},indent=2))
