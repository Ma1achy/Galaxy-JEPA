"""EXP-0090, fixed DEV matched compact residual and arm-width witness."""
import argparse
import ast
from hashlib import sha256
import json
import sys
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from scipy.ndimage import (binary_erosion, convolve, gaussian_filter,
                           gaussian_filter1d, maximum_filter)
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "EXP-0076"))
from phase_scan import (M51_CENTRE, analysis_image, digest, observed_xy,
                        sample, synthetic_xy)

PIX = .305
PSF = 2.5
SMOOTHS = (4.5, 6., 8.)
STRATA = ((65, 95), (95, 125), (125, 152))
CUTS = (.10, .20, .30, .40, .60)
INJECT_CONTRAST = (.25, .5, 1., 2., 4.)
INJECT_WIDTH = (PSF, 1.5*PSF, 2*PSF)
N_INJECT = 48
CROSS = np.arange(-25,25.01,.5)
DTHETA = np.deg2rad(CROSS)
FWHM_TO_SIGMA = np.sqrt(8*np.log(2))
KINDS = ('arm', 'side')
N_BOOTSTRAP = 1200
KPC_PER_ARCSEC = 8.58e3/206264.806


def circle(radius):
    axis = np.arange(-int(np.ceil(radius)), int(np.ceil(radius))+1)
    return np.hypot(axis[:,None], axis[None,:]) <= radius


APERTURE = circle(1.25/PIX)
APERTURE = APERTURE/APERTURE.sum()
NMS = circle(PSF/PIX)
EXTRACT_MARGIN = NMS.shape[0]//2 + APERTURE.shape[0]//2
MATCH = PSF/(2*PIX)


def profile_helper(path):
    source = ast.parse(path.read_text())
    func = [node for node in source.body
            if isinstance(node,ast.FunctionDef) and node.name == 'summarize_cross']
    assert len(func) == 1
    namespace = {'np':np, 'cross':CROSS, 'gaussian_filter1d':gaussian_filter1d}
    exec(compile(ast.Module(body=func,type_ignores=[]), str(path), 'exec'),namespace)
    return namespace['summarize_cross']


def model_sigma(fwhm):
    return fwhm/(FWHM_TO_SIGMA*PIX)


def mapped_image(data, mask, fwhm_from, fwhm_to):
    return analysis_image(data,mask,np.sqrt(fwhm_to**2-fwhm_from**2),PIX)


def exact_distances(query, polyline):
    """Simple local nearest segment search seeded by dense polyline vertices."""
    _, nearest = cKDTree(polyline).query(query, k=8)
    starts = np.clip(np.concatenate((nearest-1, nearest), axis=1), 0, len(polyline)-2)
    lhs = polyline[starts]
    delta = polyline[starts+1]-lhs
    t = np.clip(np.sum((query[:,None,:]-lhs)*delta,axis=2)/np.sum(delta**2,axis=2),0,1)
    d = np.linalg.norm(query[:,None,:]-(lhs+delta*t[:,:,None]),axis=2)
    best = np.argmin(d, axis=1)
    return d[np.arange(len(query)),best], (starts+t)[np.arange(len(query)),best]


class Frame:
    def __init__(self, name, raw, mask, native_psf, centre, track_path, is_real):
        self.name = name
        self.center = np.asarray(centre)
        self.real = is_real
        with np.load(track_path) as tracks:
            self.rad = tracks['radius_arcsec'].copy()
            self.theta = tracks['arm_angle_rad'].copy()
        assert np.array_equal(self.rad, np.arange(36.,159.01,.5))
        self.bands = {}
        p, i = np.deg2rad([173,22])
        if is_real:
            self.matrix=np.array([[-np.sin(p), np.cos(p)*np.cos(i)],
                                  [np.cos(p),np.sin(p)*np.cos(i)]])/PIX
        else:
            self.matrix=np.diag([1.,np.cos(i)])/PIX
        self.map = observed_xy if is_real else synthetic_xy
        self.inverse = np.linalg.inv(self.matrix)
        self.primary = np.stack((self.rad*np.cos(self.theta),
                                 self.rad*np.sin(self.theta)),axis=-1)
        self.sky = 0.
        if is_real:
            y, x = np.indices(raw.shape)
            r = np.hypot(x-centre[0],y-centre[1])*PIX
            offsky = (r>195) & (r<217) & (y<centre[1])
            self.sky = float(np.median(raw[offsky & np.isfinite(raw)]))
        self.base,self.mask = mapped_image(raw-self.sky,mask,native_psf,PSF)
        tau = np.gradient(self.primary,self.rad,axis=1)
        self.length = np.linalg.norm(tau,axis=-1)*.5
        self.normal = np.stack((-tau[:,:,1],tau[:,:,0]),axis=-1)/np.linalg.norm(tau,axis=-1)[:,:,None]
        orient = np.stack((-np.sin(self.theta),np.cos(self.theta)),axis=-1)
        self.normal *= np.sign(np.sum(self.normal*orient,axis=-1))[:,:,None]
        self.cross_grid = self.primary[:,:,None,:]+self.normal[:,:,None,:]*CROSS[None,None,:,None]
        angle = self.theta[:,:,None]+DTHETA
        self.angle_grid = np.stack((self.rad[None,:,None]*np.cos(angle),
                                    self.rad[None,:,None]*np.sin(angle)),axis=-1)
        self.floor = 1e-4*np.quantile(self.base[self.mask], .95)
        assert self.floor > 0

    def extract(self, smooth_psf):
        smooth,mask = mapped_image(self.base,self.mask,PSF,smooth_psf)
        residual = convolve(np.where(mask,self.base-smooth,0.),APERTURE,mode='constant')
        score = np.divide(residual,np.maximum(smooth,self.floor))
        valid = binary_erosion(mask, iterations=EXTRACT_MARGIN)
        # A candidate cannot sit on a floor-dominated background or near unavailable PSF support.
        valid &= np.isfinite(score) & (smooth>self.floor)
        field = np.where(valid,score,-np.inf)
        peaks = valid & (field>=CUTS[0]) & (field==maximum_filter(field,footprint=NMS,mode='constant',cval=-np.inf))
        yy, xx = np.nonzero(peaks)
        query = (np.column_stack((xx,yy))-self.center)@self.inverse.T
        distances, indices = zip(*(exact_distances(query,line) for line in self.primary))
        arm = np.argmin(distances,axis=0)
        distance = np.choose(arm,distances)
        row = np.rint(np.choose(arm,indices)).astype(int)
        self.bands[smooth_psf] = {'smooth':smooth,'mask':mask,'residual':residual,'field':field,
                                 'valid':valid,'yy':yy,'xx':xx,'arm':arm,'row':row,'distance':distance}
        return mask

    def on_grid(self, image, grid, order=1):
        return sample(image,*self.map(grid[...,0],grid[...,1],self.center,PIX),order=order)

    def get_profiles(self):
        r = {'matched':self.base}
        r.update({str(k):v['smooth'] for k,v in self.bands.items()})
        all_profiles = {}
        support = {}
        for label, img in r.items():
            values = self.on_grid(img,self.cross_grid)
            ang = self.on_grid(img,self.angle_grid)
            all_profiles[label] = values
            support[label] = np.isfinite(values).all(axis=-1) & np.isfinite(ang).all(axis=-1)
        return all_profiles,support

    def density_support(self):
        padded = (CROSS>=-20.5)&(CROSS<=20.5)
        support = np.ones(self.length.shape,dtype=bool)
        for band in self.bands.values():
            geometric = binary_erosion(band['mask'],iterations=EXTRACT_MARGIN)
            have = self.on_grid(geometric.astype(float),self.cross_grid[:,:,padded])
            support &= (have>=.995).all(axis=-1)
        return support

    def peak_density(self, use, blocks, select, smooth_psf, cut, kind):
        band = self.bands[smooth_psf]
        arm, row = band['arm'],band['row']
        d = band['distance']
        okay = (d<=6.) if kind=='arm' else ((d>=12.) & (d<=20.))
        okay &= use[arm,row] & (band['field'][band['yy'],band['xx']]>=cut)
        all_counts = np.zeros_like(self.length)
        np.add.at(all_counts,(arm[okay],row[okay]),1)
        counts = np.asarray([all_counts[a,ind].sum() for a,ind in blocks])
        lengths = np.asarray([self.length[a,ind].sum() for a,ind in blocks])*KPC_PER_ARCSEC
        draws = counts[select].sum(axis=1)/lengths[select].sum(axis=1)
        return {'count':int(counts.sum()),'usable_primary_kpc':float(lengths.sum()),
                'peaks_per_primary_kpc':float(counts.sum()/lengths.sum()),
                'ci95':np.percentile(draws,[2.5,97.5]).tolist()}

    def injection_positions(self, use, kind):
        band = self.bands[6.]
        # Draw one spot at a time, uniformly along the retained 0.5-arcsec radial
        # rows, weighting by local arc length. Independently vary normal offset.
        # Balance each draw equally among arm-by-radial-stratum cells.
        rng=np.random.default_rng(900148+KINDS.index(kind))
        positions=[]
        for arm in (0,1):
            for lo,hi in STRATA:
                rows=np.flatnonzero(use[arm] & (self.rad>=lo) & (self.rad<hi))
                if len(rows)==0:
                    continue
                weight=self.length[arm,rows]
                quota=N_INJECT//(2*len(STRATA))
                added=0
                for _ in range(600):
                    j=rng.choice(rows,p=weight/weight.sum())
                    offset=rng.uniform(-5,5) if kind=='arm' else rng.choice([-1,1])*rng.uniform(13,19)
                    loc=self.primary[arm,j]+offset*self.normal[arm,j]
                    x,y=np.rint(self.map(*loc,self.center,PIX)).astype(int)
                    dy,dx=np.ogrid[-int(np.ceil(MATCH)):int(np.ceil(MATCH))+1,
                                   -int(np.ceil(MATCH)):int(np.ceil(MATCH))+1]
                    near=dx**2+dy**2<=MATCH**2
                    if not band['valid'][y-EXTRACT_MARGIN:y+EXTRACT_MARGIN+1,x-EXTRACT_MARGIN:x+EXTRACT_MARGIN+1].all():
                        continue
                    z=band['field'][y+dy,x+dx]
                    if z[near].max()>=CUTS[0]:
                        continue
                    if any(np.hypot(x-px,y-py)<PSF/PIX for px,py in positions):
                        continue
                    positions.append((int(x),int(y)))
                    added+=1
                    if added==quota:
                        break
        return positions

    def recovery(self, use, kind):
        positions=self.injection_positions(use,kind)
        band=self.bands[6.]
        extra=np.sqrt(6.**2-PSF**2)
        radius=36
        pix=np.arange(-radius,radius+1)
        d2=pix[:,None]**2+pix[None,:]**2
        match=d2<=MATCH**2
        results=[]
        for fwhm in INJECT_WIDTH:
            sigma=model_sigma(fwhm)
            sm_sigma=np.hypot(sigma,model_sigma(extra))
            core=np.exp(-d2/(2*sigma**2))
            broad=(sigma/sm_sigma)**2*np.exp(-d2/(2*sm_sigma**2))
            np.testing.assert_allclose(np.sum(core),2*np.pi*sigma**2,rtol=1e-5)
            np.testing.assert_allclose(np.sum(broad),np.sum(core),rtol=5e-3)
            spread=convolve(core-broad,APERTURE,mode='constant')
            for contrast in INJECT_CONTRAST:
                recovered = np.zeros(len(CUTS),dtype=int)
                for x,y in positions:
                    z=(slice(y-radius,y+radius+1),slice(x-radius,x+radius+1))
                    peak=contrast*band['smooth'][y,x]
                    field=(band['residual'][z]+spread*peak)/np.maximum(band['smooth'][z]+broad*peak,self.floor)
                    field=np.where(band['valid'][z],field,-np.inf)
                    local=(field==maximum_filter(field,footprint=NMS,mode='constant',cval=-np.inf))
                    local &= match & np.isfinite(field)
                    if local.any():
                        recovered+=(field[local].max()>=CUTS)
                results.append({'fwhm_arcsec':fwhm,'injected_peak_over_smooth':contrast,
                                'n_recovered_by_cut':recovered.tolist()})
        return {'n_sites':len(positions),'positions_xy':positions,'cells':results}


def block_draws(rad,use,lo,hi):
    per_arm=[]
    for a in (0,1):
        rows=[np.flatnonzero(use[a] & (rad>=start)&(rad<min(hi,start+5)))
              for start in range(lo,hi,5)]
        per_arm.append([(a,ind) for ind in rows if len(ind)>=5])
    rng=np.random.default_rng(60851+lo)
    n_first,n_second=map(len,per_arm)
    if min(n_first,n_second)<2:
        return [n_first,n_second],per_arm[0]+per_arm[1],None
    select=np.array([np.concatenate((rng.integers(n_first,size=n_first),
                       n_first+rng.integers(n_second,size=n_second)))
                     for _ in range(N_BOOTSTRAP)])
    return [n_first,n_second],per_arm[0]+per_arm[1],select


def measures(frame, profiles, width_use, density_use, width):
    result=[]
    for lo,hi in STRATA:
        widths={}
        for smooth in SMOOTHS:
            label=str(smooth)
            n_blocks,blocks,select=block_draws(frame.rad,width_use[label],lo,hi)
            widths[label]={'n_blocks_per_arm':n_blocks}
            if select is None:
                continue
            rows={key:[profiles[key][a,ind] for a,ind in blocks] for key in ('matched',label)}
            samples={}
            for key,values in rows.items():
                mid=width(np.median(np.concatenate(values),axis=0))[0]
                draws=[width(np.median(np.concatenate([values[i] for i in ids]),axis=0))[0] for ids in select]
                samples[key]=np.asarray(draws)
                widths[label][key]={'arcsec':float(mid),'ci95':np.nanpercentile(draws,[2.5,97.5]).tolist()}
            widths[label]['smooth_minus_matched_arcsec']=widths[label][label]['arcsec']-widths[label]['matched']['arcsec']
            widths[label]['smooth_minus_matched_ci95']=np.nanpercentile(samples[label]-samples['matched'],[2.5,97.5]).tolist()
        n_blocks,blocks,select=block_draws(frame.rad,density_use,lo,hi)
        counts={}
        if select is not None:
            counts = {str(fwhm):{str(c):{kind:frame.peak_density(density_use,blocks,select,fwhm,c,kind)
                      for kind in KINDS} for c in CUTS} for fwhm in SMOOTHS}
        result.append({'range_arcsec':[lo,hi],'density_blocks_per_arm':n_blocks,
                       'width':widths,'counts':counts})
    return result


def load(root):
    experiment=root/'docs/research/experiments'
    data=root/'datasets/splat_realism_bench/iteration16_takeover'
    science=data/'m51_sings_dev/m51_sings_dev_common.fits'
    approved=experiment/'EXP-0060/sings_analysis_provenance.json'
    real_trk=data/'m51_arm_profiles/continuum_tracks.npz'
    syn=data/'synthetic_m51_profiles'
    manifest_path=syn/'manifest.json'
    width_src=experiment/'EXP-0065/measure.py'
    files={str(p):digest(p) for p in [science,approved,real_trk,manifest_path,width_src]}
    assert files[str(science)]==json.loads(approved.read_text())['common_artifact_sha256']
    manifest=json.loads(manifest_path.read_text())
    camera=manifest['camera']
    assert [camera[k] for k in ['inclDeg','azDeg','paDeg','persp','autoPersp']]==[22,0,0,0,False]
    assert manifest['scenePixelArcsec']==PIX and manifest['filters'][2]=='hst.acs.f814w'
    frames={}
    with fits.open(science,checksum=True) as hdus:
        centre=WCS(hdus['I'].header).world_to_pixel(M51_CENTRE)
        mask=hdus['ANALYSIS_ANNULUS'].data.astype(bool)
        for key,native in [('I',1.553),('R',1.596)]:
            raw=hdus[key].data.astype(float)
            frames['M51_'+key]=Frame('M51_'+key,raw,mask & np.isfinite(raw),native,centre,real_trk,True)
    side=manifest['side']
    for seed in ('7','628','941'):
        path=syn/'probe'/f'{seed}.f32'
        trk=syn/f'analysis-{seed}'/'continuum_tracks.npz'
        raw=path.read_bytes()
        files[str(path)]=sha256(raw).hexdigest()
        assert files[str(path)]==manifest['captures']['probe'][seed]
        files[str(trk)]=digest(trk)
        f814w=np.frombuffer(raw,dtype='<f4').reshape(3,side,side)[2].astype(float)
        name='synthetic_'+seed
        frames[name]=Frame(name,f814w,np.isfinite(f814w),0,((side-1)/2,)*2,trk,False)
    for frame in frames.values():
        x,y=frame.map(14.,21.,frame.center,PIX)
        np.testing.assert_allclose(frame.inverse@(np.array([x,y])-frame.center),[14.,21.])
    return frames,files,width_src


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worktree',type=Path)
    args=parser.parse_args()
    frames,files,width_src=load(args.worktree)
    files = {Path(path).relative_to(args.worktree).as_posix(): value for path, value in files.items()}
    frame_profiles={}
    for name,frame in frames.items():
        for smooth in SMOOTHS:
            frame.extract(smooth)
        frame_profiles[name]=frame.get_profiles()
        print('profiles: '+name,file=sys.stderr,flush=True)
    width_use={str(smooth):np.logical_and.reduce([support[str(smooth)] & support['matched']
               for _,support in frame_profiles.values()]) for smooth in SMOOTHS}
    use=np.logical_and.reduce([frame.density_support() for frame in frames.values()])
    width=profile_helper(width_src)
    gaussian=2.1+np.exp(-CROSS**2/(2*(10/FWHM_TO_SIGMA)**2))
    assert abs(width(gaussian)[0]-10)<.2
    summary = {}
    for name,(profile,_) in frame_profiles.items():
        frame=frames[name]
        summary[name]={'sky_background_raw':frame.sky,'denominator_floor':frame.floor,
                       'strata':measures(frame,profile,width_use,use,width),
                       'nominal_6arcsec_recovery':{kind:frame.recovery(use,kind) for kind in KINDS}}
        print('finished: '+name,file=sys.stderr,flush=True)
    # R is an independent-band check using the same observational primary tracks.
    i,r=frames['M51_I'],frames['M51_R']
    count_rows=np.zeros_like(use)
    for lo,hi in STRATA:
        _,blocks,select=block_draws(i.rad,use,lo,hi)
        if select is not None:
            for arm,row in blocks:
                count_rows[arm,row]=True
    match={}
    for cut in CUTS:
        def points(frame):
            z=frame.bands[6.]
            a,j=z['arm'],z['row']
            take=count_rows[a,j] & (z['distance']<=6)
            take &= z['field'][z['yy'],z['xx']]>=cut
            return np.column_stack((z['xx'][take],z['yy'][take]))
        pi,pr=points(i),points(r)
        d,nearest=cKDTree(pr).query(pi)
        keep=d<=MATCH
        match[str(cut)]={'I':len(pi),'R':len(pr),'I_with_R_within_half_beam':int(keep.sum()),
                         'distinct_R_partners':int(np.unique(nearest[keep]).size)}
    print(json.dumps({'input_sha256':files,'pixel_arcsec':PIX,'common_sky_fwhm_arcsec':PSF,
        'smooth_sky_fwhm_arcsec':SMOOTHS,'strata_arcsec':STRATA,'cuts':CUTS,
        'nominal_recovery_fixed_cells':{'width_arcsec':INJECT_WIDTH,'peak_contrast':INJECT_CONTRAST},
        'arcsec_to_kpc':KPC_PER_ARCSEC,'blocked_percentile_draws':N_BOOTSTRAP,
        'nominal_observed_cross_band_peak_repeats':match,'maps':summary},indent=2,allow_nan=False))


if __name__=='__main__':
    main()
