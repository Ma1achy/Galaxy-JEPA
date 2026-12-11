"""Construct and test exact native stencils for the frozen Orion cut geometry."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from astropy.io.fits import Header
from astropy.wcs import WCS
from scipy.sparse import csr_matrix

step_root = Path(__file__).resolve().parent
p0186,p0205,p0208 = map(Path,sys.argv[1:4])
sys.path.insert(0,str(p0208))
from geometry import geometry

design = json.loads((p0208/"design.json").read_text())
prior = json.loads((p0208/"plan.json").read_text())
headers = json.loads((p0205/"headers.json").read_text())
specs,sky = geometry(p0205,p0186,design)

xcol = np.array(design["cut_centres_relative_x_arcsec"])
xfine = np.array(design["samples_per_cut_x_relative_arcsec"])
ya,yb,dy = design["sample_y_arcsec"]
ycol = np.linspace(ya,yb,round((yb-ya)/dy)+1)
names = tuple(specs)
centres = np.stack([specs[name]["centre_xy_arcsec"] for name in names])
xrel,yrel = np.broadcast_arrays(centres[:,0,None,None,None]+xcol[None,:,None,None]+xfine[None,None,None,:],
                               centres[:,1,None,None,None]+ycol[None,None,:,None])
sample_shape = xrel.shape
targets = design["common_psf_fwhm_arcsec"]
coords = design["registration_sensitivity"]
shifts = {"F212N":((0.,0.),), "F210M":tuple(product([0.],coords["y_arcsec"])),
          "F770W":tuple(product(coords["x_arcsec"],coords["y_arcsec"]))}
bands = tuple(shifts)

@dataclass
class Native:
    band: str
    nx: int
    ny: int
    wcs: WCS
    native_sampling: float
    nominal_beam: float

    @classmethod
    def from_headers(cls,band):
        raw = (p0205/"fits-headers"/f"{band}-01-SCI.header").read_bytes()
        assert sha256(raw).hexdigest() == headers[band]["hdus"][1]["sha256"]
        h = Header.fromstring(raw.decode("ascii"))
        w = WCS(h,fix=False).celestial
        assert not w.has_distortion and h["CTYPE1"] == "RA---TAN" and h["CTYPE2"] == "DEC--TAN"
        assert abs(abs(np.linalg.det(w.pixel_scale_matrix)) / abs(h["CDELT1"]*h["CDELT2"]) - 1) < 1e-8
        assert abs(h["CDELT1"]/h["CDELT2"]-1) < 1e-8
        return cls(band,h["NAXIS1"],h["NAXIS2"],w,abs(h["CDELT1"])*3600,design["native_fwhm_arcsec"][band])

    def kernel(self,target):
        sigma = np.sqrt(target**2-self.nominal_beam**2)/(2.354820045*self.native_sampling)
        radius = int(np.floor(5*sigma))
        t = np.arange(-radius,radius+1)
        tx,ty = np.meshgrid(t,t)
        k = np.exp(-.5*(tx**2+ty**2)/sigma**2)*(tx**2+ty**2 <= (5*sigma)**2)
        return k/k.sum()

    def positions(self,dx,dy):
        # Shifts apply to the displayed map. To evaluate that shifted map,
        # inverse-map through its original celestial WCS.
        world = sky(xrel.ravel()-dx,yrel.ravel()-dy)
        px,py = self.wcs.world_to_pixel(world)
        xi,yi = np.floor(px).astype(int),np.floor(py).astype(int)
        return xi,yi,px-xi,py-yi

    def prepare(self,target,dx,dy):
        xi,yi,dxp,dyp = self.positions(dx,dy)
        kernel = self.kernel(target)
        ky,kx = np.nonzero(kernel)
        k0 = kernel.shape[0]//2
        kx,ky = kx-k0,ky-k0
        kw = kernel[ky+k0,kx+k0]
        weights,indices = [],[]
        template_index = np.repeat(np.arange(len(names)),np.prod(sample_shape[1:]))
        for a,b in product((0,1),repeat=2):
            i = xi[:,None]+a+kx
            j = yi[:,None]+b+ky
            for t,name in enumerate(names):
                xmin,ymin,xmax,ymax = prior["bands"][self.band][name]["native_bbox_inclusive_xyxy"]
                group = template_index==t
                assert i[group].min()>=xmin and i[group].max()<=xmax
                assert j[group].min()>=ymin and j[group].max()<=ymax
            assert i.min()>=0 and i.max()<self.nx
            assert j.min()>=0 and j.max()<self.ny
            indices.append(j*self.nx+i)
            weights.append(((dxp if a else 1-dxp)*(dyp if b else 1-dyp))[:,None]*kw)
        rows,values = np.concatenate(indices,axis=1),np.concatenate(weights,axis=1)
        packed,inverse = np.unique(rows,return_inverse=True)
        inv = inverse.ravel()
        csr = csr_matrix((values.ravel(),inv,np.arange(rows.shape[0]+1)*rows.shape[1]),
                         shape=(rows.shape[0],len(packed)))
        csr.sum_duplicates()
        csr.eliminate_zeros()
        support = csr.copy()
        support.data.fill(1)
        column_used = np.diff(support.tocsc().indptr)>0
        packed = packed[column_used]
        csr = csr[:,column_used]
        assert np.max(np.abs(np.asarray(csr.sum(axis=1)).ravel()-1))<1e-12
        assert csr.indices.size and np.all(np.diff(csr.indptr)>0)
        return packed,csr

def complete_support(csr,wht,con):
    """Count invalid native contributors, with integers unaffected by kernel weights."""
    assert wht.shape == con.shape == (csr.shape[1],)
    invalid = ~np.isfinite(wht) | (wht<=0) | (con==0)
    contains = np.add.reduceat(invalid[csr.indices].astype(np.int32),csr.indptr[:-1])
    return contains==0

def run():
    native_models = {band:Native.from_headers(band) for band in bands}
    required = {}
    samples = {}
    checks = {}
    for band,data in native_models.items():
        variants = []
        union = np.array([],dtype=np.int64)
        for target in targets:
            for dx,dy in shifts[band]:
                pixels,csr = data.prepare(target,dx,dy)
                union = np.union1d(union,pixels)
                pxi,pyi = pixels%data.nx,pixels//data.nx
                x0,x1 = int(pxi.min()),int(pxi.max())
                y0,y1 = int(pyi.min()),int(pyi.max())
                variants.append({"target_psf":target,"map_shift_xy_arcsec":[dx,dy],
                                 "native_pixels":len(pixels),"nonzero_kernel_coefficients":csr.nnz,
                                 "exact_required_indices_sha256":sha256(pixels.astype(">i8").tobytes()).hexdigest(),
                                 "bounding_xyxy":[x0,y0,x1,y1]})
                if (target,dx,dy) == (targets[0],0.,0.):
                    samples[band] = (pixels,csr)
        required[band] = union
        checks[band] = {"native_wcs_shape_yx":[data.ny,data.nx],"all_registered_native_pixels":len(union),
                        "all_registered_indices_sha256":sha256(union.astype(">i8").tobytes()).hexdigest(),
                        "variants":variants}
    return native_models,required,samples,checks

if __name__ == "__main__":
    models,required,samples,checks = run()
    print(json.dumps({"state":"metadata and manufactured inputs only","sample_shape":list(sample_shape),
                      "exact_template_geometry":specs,"instruments":checks},indent=2))
