"""Read a bounded PAWS moment-0 section and match the approved M51 arm strips."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import warnings

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve

from gate import digest

CO_SHA = '358f7d5f41f46c80d163689cadd28916f2dd94974cff5fd999814f92fb09f8b7'


def read_header_bytes(path):
    return path.read_bytes()


def bounded_raw(path, raw_header, wcs, corners):
    dx,dy = wcs.world_to_pixel(corners)
    first_x,last_x = int(np.floor(dx.min())),int(np.ceil(dx.max()))
    first_y,last_y = int(np.floor(dy.min())),int(np.ceil(dy.max()))
    with gzip.open(path,'rb') as archive:
        assert archive.read(len(raw_header)) == raw_header
        h = fits.Header.fromstring(raw_header.decode('ascii'))
        assert h['NAXIS'] == 2 and h['BITPIX'] == -32 and h['BSCALE'] == 1 and h['BZERO'] == 0
        assert 0 < first_x < last_x < h['NAXIS1'] and 0 < first_y < last_y < h['NAXIS2']
        image = []
        for y in range(first_y,last_y+1):
            archive.seek(len(raw_header) + 4*(y*h['NAXIS1'] + first_x))
            row = archive.read(4*(last_x-first_x+1))
            assert len(row) == 4*(last_x-first_x+1)
            image.append(np.frombuffer(row,dtype='>f4').astype(float))
    return np.stack(image), (first_x,first_y), (last_x,last_y)


def kernel(target, major, minor, pa, pixel):
    # image x is west, y north, and beam PA is east of north.
    angle = np.radians(pa)
    first = np.array([-np.sin(angle), np.cos(angle)])
    second = np.array([np.cos(angle), np.sin(angle)])
    native = major**2*np.outer(first,first) + minor**2*np.outer(second,second)
    covariance = (np.eye(2)*target**2-native)/(2.354820045*pixel)**2
    reach = int(np.ceil(4*np.sqrt(np.linalg.eigvalsh(covariance).max())))
    y,x = np.mgrid[-reach:reach+1,-reach:reach+1]
    plane = np.stack([x,y],axis=-1)
    blob = np.exp(-.5*np.einsum('...j,jk,...k->...',plane,np.linalg.inv(covariance),plane))
    return blob/blob.sum()


def cell_stats(profiles, raw_profiles, overlap, cross):
    cell = overlap > 0
    output = {}
    for core, inner, outer in [(8,12,20),(11,16,24)]:
        central = np.abs(cross)<=core
        flank = (np.abs(cross)>=inner) & (np.abs(cross)<=outer)
        region = {}
        for name, mask in [('core',central),('flanks',flank)]:
            values = profiles[cell][:,mask]
            native = raw_profiles[cell][:,mask]
            valid = np.all(np.isfinite(values))
            region[name] = {'valid_convolved_samples': int(np.isfinite(values).sum()), 'n_cross_sample_sites': int(values.size),
                'measured_native_positive_fraction': float(np.average((native>0).mean(axis=1),weights=overlap[cell])),
                'measured_native_nonfinite_fraction': float(np.average((~np.isfinite(native)).mean(axis=1),weights=overlap[cell])),
                'mean_measured_integrated_CO_K_km_s': float(np.average(values.mean(axis=1),weights=overlap[cell])) if valid else None,
                'median_sampled_integrated_CO_K_km_s': float(np.median(values)) if valid else None,
            }
        left,right = [region[k]['mean_measured_integrated_CO_K_km_s'] for k in ('core','flanks')]
        region['core_minus_flanks_K_km_s'] = left-right if left is not None and right is not None else None
        output[str(core)] = region
    return output


def run(config):
    gate = json.loads(config.gate.read_text())
    assert gate['gate_status'] == 'PAWS exact native footprints pass frozen split; valid sensitivity remains separate'
    assert digest(config.co) == CO_SHA
    assert digest(config.header) == gate['archive']['file_header_release_metadata']['moment']['clean_header_sha256']
    prior = json.loads(config.exp0133.read_text())
    assert digest(config.exp0133) == gate['exp0133_report_sha256']
    assert digest(config.fits) == prior['fits_sha256']
    assert digest(config.tracks) == prior['tracks_sha256']
    raw_header = read_header_bytes(config.header)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FITSFixedWarning)
        # The as-delivered file has a textual NAN in the reserved integer BLANK card.
        header = fits.Header.fromstring(raw_header.decode('ascii'))
        del header['BLANK']
        w = WCS(header,naxis=2)
    c = np.array(gate['candidate']['exact_box_corners_icrs_deg']).T
    region,lower,upper = bounded_raw(config.co,raw_header,w,SkyCoord(*c,unit='deg'))
    with np.load(config.tracks) as archive:
        r = archive['radius_arcsec']
        theta = archive['arm_angle_rad'][1]
    with fits.open(config.fits) as optical:
        wcs = WCS(optical['I'].header)
    select = (r>=65)&(r<=152)
    cx = r*np.cos(theta)
    cy = r*np.sin(theta)
    dx = np.gradient(cx,r)
    dy = np.gradient(cy,r)
    norm = np.hypot(dx,dy)
    steps = prior['pc_per_arcsec'] * np.hypot(np.diff(cx[select]),np.diff(cy[select]))
    along = np.r_[0.,np.cumsum(steps)]
    edges = np.r_[0.,(along[:-1]+along[1:])/2,along[-1]]
    cross = np.arange(-24.,24.01,.5)
    xx = cx[select,None] - dy[select,None]*cross/norm[select,None]
    yy = cy[select,None] + dx[select,None]*cross/norm[select,None]
    pa,inc = np.radians([173.,22.])
    px0,py0 = wcs.world_to_pixel(SkyCoord(202.469575,47.195258,unit='deg'))
    px = px0-(xx*np.sin(pa)-yy*np.cos(pa)*np.cos(inc))/.305
    py = py0+(xx*np.cos(pa)+yy*np.sin(pa)*np.cos(inc))/.305
    fitx,fity = w.world_to_pixel(wcs.pixel_to_world(px,py).icrs)
    localx,localy = fitx-lower[0],fity-lower[1]
    raw_profiles = map_coordinates(region,[localy,localx],order=0,mode='constant',cval=np.nan)
    result = {'co_sha256':digest(config.co), 'exact_CO_header_sha256':sha256(raw_header).hexdigest(),
              'gate_sha256':digest(config.gate), 'native_pixels_section_xy_inclusive':[lower,upper],
              'native_section_shape_yx': list(region.shape), 'native_section_finite_fraction':float(np.isfinite(region).mean()),
              'native_section_positive_fraction':float((region>0).mean()), 'cell_stats': {},
              'unmeasured_cross_registration_shift_sensitivity': {}}
    pivot = SkyCoord(*gate['candidate']['centre_icrs_deg'],unit='deg')
    ix,iy = np.rint(w.world_to_pixel(pivot)).astype(int) - np.array(lower)
    result['pivot_native_nearest_pixel_integrated_CO_K_km_s'] = float(region[iy,ix])
    major,minor,pa = header['BMAJ']*3600,header['BMIN']*3600,header['BPA']
    pivot_start = gate['candidate']['arclength_cells_starts_pc'][1]
    pivot_overlap = np.maximum(0.,np.minimum(edges[1:],pivot_start+250)-np.maximum(edges[:-1],pivot_start))
    pixel_scale = abs(header['CDELT1']*3600)
    for fwhm in [2.05,2.5,3.0]:
        psf = kernel(fwhm,major,minor,pa,abs(header['CDELT1']*3600))
        support = fftconvolve(np.isfinite(region),psf,mode='same')
        co = fftconvolve(np.nan_to_num(region,nan=0.),psf,mode='same')
        co[support < 1-2e-7] = np.nan
        profile = map_coordinates(co,[localy,localx],order=1,mode='constant',cval=np.nan)
        result['cell_stats'][str(fwhm)] = {
            str(start):cell_stats(profile,raw_profiles,np.maximum(0.,np.minimum(edges[1:],start+250)-np.maximum(edges[:-1],start)),cross)
            for start in gate['candidate']['arclength_cells_starts_pc']
        }
        contrast_shift = []
        for sx in [-1.,0.,1.]:
            for sy in [-1.,0.,1.]:
                shifted = map_coordinates(co,[localy + sy/pixel_scale, localx + sx/pixel_scale],
                                          order=1,mode='constant',cval=np.nan)
                sensitivity = cell_stats(shifted,raw_profiles,pivot_overlap,cross)
                contrast_shift.append([sx,sy,*[sensitivity[c]['core_minus_flanks_K_km_s'] for c in ['8','11']]])
        result['unmeasured_cross_registration_shift_sensitivity'][str(fwhm)] = contrast_shift
    if config.plot is not None:
        plot_field(config.plot, config.fits, w, lower, upper, co, support, wcs, pivot,
                   gate['candidate']['exact_box_corners_icrs_deg'])
    return result



def plot_field(path, original_fits, co_wcs, lower, upper, co, support, optw, pivot, corners):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter

    y,x = np.mgrid[lower[1]:upper[1]+1,lower[0]:upper[0]+1]
    world = co_wcs.pixel_to_world(x,y)
    ox,oy = optw.world_to_pixel(world)
    offset = world.transform_to(pivot.skyoffset_frame())
    ref = SkyCoord(*np.asarray(corners).T,unit='deg').transform_to(pivot.skyoffset_frame())
    west = -offset.lon.wrap_at('180d').arcsec
    east_limits = sorted(-ref.lon.wrap_at('180d').arcsec)
    north_limits = sorted(ref.lat.arcsec)
    extent = (float(west.min()),float(west.max()),float(offset.lat.arcsec.min()),float(offset.lat.arcsec.max()))
    layers = []
    with fits.open(original_fits) as cube:
        for band, fwhm in [('I',1.553),('HA_SUB',1.6)]:
            blur = np.sqrt(3.0**2-fwhm**2)/(2.354820045*.305)
            image = gaussian_filter(cube[band].data,blur)
            layers.append(map_coordinates(image,[oy,ox],order=1,mode='constant',cval=np.nan))
    layers.append(np.where(support >= 1-2e-7,co,np.nan))
    captions = ['SINGS I continuum','SINGS Hα+[N II]','PAWS CO(1–0) moment 0']
    colours = ['gray','magma','viridis']
    units = ['DN/pixel/s','DN/pixel/s','K km/s']
    fig, axes = plt.subplots(1,3,figsize=(12,4.9),layout='constrained')
    for ax,layer,title,cmap,unit in zip(axes,layers,captions,colours,units,strict=True):
        tail = np.nanquantile(layer,[.06,.995])
        image = ax.imshow(layer,origin='lower',extent=extent,interpolation='nearest',cmap=cmap,
                          vmin=tail[0],vmax=tail[1])
        ax.scatter(0,0,marker='+',c='white',linewidths=1.3,s=50)
        ax.set_title(title,fontsize=11)
        ax.set_xlabel('West of pivot (arcsec)')
        ax.set_xlim(east_limits[0],east_limits[-1]); ax.set_ylim(north_limits[0],north_limits[-1])
        fig.colorbar(image,ax=ax,orientation='horizontal',label=unit,pad=.1,shrink=.85)
    axes[0].set_ylabel('North of pivot (arcsec)')
    fig.suptitle('M51 DEV · Fixed weak-line field at 3″ common FWHM',fontsize=14)
    fig.savefig(path,dpi=132)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('gate','co','header','exp0133','fits','tracks'):
        p.add_argument(name,type=Path)
    p.add_argument('--plot',type=Path)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
