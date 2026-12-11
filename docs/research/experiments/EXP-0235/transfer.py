"""Pack fixed post-cull historical buffers and compare finite vs centre-sorted CPU transport."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import ndtr

here = Path(__file__).resolve().parent
work, historical, p0231 = map(Path,sys.argv[1:4])
sys.path.insert(0,str(work/"tools/realism_loop"))
from detector_psf_reference import integrate_detector_pixels

def file_check(base,name):
    data = (base/name).read_bytes()
    assert f"{sha256(data).hexdigest()}  {name}" in (base/"manifest.sha256").read_text().splitlines()
    return data

def own_design():
    raw = (here/"design.json").read_bytes()
    assert sha256(raw).hexdigest()==(here/"design.sha256").read_text().split()[0]
    return json.loads(raw)

d = own_design()
scene = json.loads(file_check(p0231,"design.json"))
reference = json.loads(file_check(p0231,"report.json"))
raster = file_check(historical,"raster.wgsl")
types = file_check(historical,"types.wgsl")
source_head = file_check(historical,"source-head.txt").decode().strip()
assert source_head.startswith(d["historical_source_revision_short"])
assert b"unpack2x16float(ksi.x)" in raster and b"p_ymin4" in raster and b"env_tau = g;" in raster
assert b"dot(dt, dt)" in raster and b"if (is_pinhole && is_full_scene)" in raster
root = Path(sys.argv[4]) if len(sys.argv)>4 else None
if root is not None:
    root.mkdir(exist_ok=True,parents=True)
packing = d["packing"]
n = packing["viewport_size_xy"][0]
fine = packing["native_pixel_spacing_arcsec"]
assert n == scene["fine_stamp_side_samples"] and fine==scene["fine_sampling_arcsec"]
origin = n//2
x = (np.arange(n)-origin)*fine
y = x.copy()
xx,yy = np.meshgrid(x,y)
veil_axes = np.array(scene["screen_gaussian_sigma_xyz_scene_units"])
tau = d["scope"]["infinite_veil_tau"]
sigma_x,sigma_z = packing["emitter_x_kernel_sigma_arcsec"],packing["emitter_z_sigma_scene_units"]
sigma_y = scene["sheet_intrinsic_cross_fwhm_arcsec"]/2.354820045
sheet_y = np.array(scene["sheet_projected_ridge_y_arcsec"])
yenv = np.exp(-.5*((y[None,:]-sheet_y[:,None])/sigma_y)**2)
xenv = np.exp(-.5*(x/scene["sheet_intrinsic_along_sigma_arcsec"])**2)
bend = scene["sheet_depth_half_range_scene_units"]*np.tanh(x/scene["sheet_depth_tanh_scale_arcsec"])
active_depth = {"crossing":np.stack((bend,-bend)),"fixed_order":np.stack((-abs(bend),abs(bend)))}
nodes,w = hermgauss(packing["emitter_depth_quadrature_points"])
z_offsets = nodes*np.sqrt(2)*scene["sheet_depth_sigma_scene_units"]
w /= np.sqrt(np.pi)
assert d["packing"]["radius_sigma"]==8 and d["camera"]["world_to_view_rotation_diagonal"]==[1,-1,-1]
qmax = packing["radius_sigma"]**2
kappa = float(np.float16(tau/veil_axes[2]))
full_veil = kappa * veil_axes[2] * np.exp(-.5*((xx/veil_axes[0])**2+(yy/veil_axes[1])**2))
scale_px = 1/fine
tiles = (n+15)//16

def pack_bounds(x0,y0,sx,sy):
    xmid,ymid = origin+x0*scale_px,origin-y0*scale_px
    xmin = max(0,int(np.floor(xmid-8*sx*scale_px)))
    xmax = min(n-1,int(np.ceil(xmid+8*sx*scale_px)))
    ymin = max(0,int(np.floor(ymid-8*sy*scale_px)))
    ymax = min(n-1,int(np.ceil(ymid+8*sy*scale_px)))
    return xmin,xmax,ymin,ymax

def write_record(row,slot,x0,y0,z0,sx,sy,sz,flux,extinction):
    f = row.view("<f4")
    # Historical .w metadata overrides the general ABI comment for a_row0/1.
    f[0:4] = [x0,-y0,-4.-z0,qmax]
    f[[4,9,14]] = [1/sx,1/sy,1/sz]
    row[7] = int(np.float16(extinction).view(np.uint16))
    a,b,c,e = pack_bounds(x0,y0,sx,sy)
    row[11] = (a+16384)|((b+16384)<<16)
    row[15] = slot
    f[16:19] = flux
    row[19] = ((c>>2)<<3)|((e>>2)<<13)
    return a,b,c,e

def make_fixture(branch):
    order = active_depth[branch]
    row_count = 1+2*n*len(w)
    payload = np.zeros((row_count,20),dtype="<u4")
    bounds = [write_record(payload[0],0,0.,0.,0.,*veil_axes,0.,kappa)]
    for s,m,l in np.ndindex(2,n,len(w)):
        idx = 1+((s*n+m)*len(w)+l)
        weight = xenv[m]*fine*w[l]/(np.sqrt(2*np.pi)*sigma_x)
        bounds.append(write_record(payload[idx],idx,x[m],sheet_y[s],order[s,m]+z_offsets[l],
                                   sigma_x,sigma_y,sigma_z,weight/sigma_z,0.))
    opacity = payload[:,7]&0xffff
    assert np.count_nonzero(opacity)==1 and opacity[0] and not np.any(payload[0,16:19])
    assert not np.any(payload[:,19] & (1<<23))
    z = payload.view("<f4")[:,2]
    # Debug reader uses frozen assigned pair order. The first word is a
    # monotone control depth key, preserving map from slot to the second word.
    dz = np.rint(((-z)-3)*2000).astype(np.uint32)
    assert np.all(dz<8191)
    buckets = [[] for _ in range(tiles*tiles)]
    for slot,(a,b,c,e) in enumerate(bounds):
        for ty,tx in product_indices(c//16,e//16,a//16,b//16):
            buckets[ty*tiles+tx].append(slot)
    flat,offsets,caps = [],[],[]
    for members in buckets:
        assert len(set(members))==len(members) and members.count(0)==1 and len(members)<=packing["tile_capacity"]
        ordered = sorted(members,key=lambda slot:(int(dz[slot]),slot))
        offsets.append(len(flat))
        caps.append(len(ordered))
        flat.extend((int(dz[slot]),slot) for slot in ordered)
    entries = np.array(flat,dtype="<u4")
    counts = np.column_stack((caps,np.zeros(len(caps),dtype="<u4"))).astype("<u4")
    arrays = {"projected":payload,"offsets":np.array(offsets,dtype="<u4"),"caps":np.array(caps,dtype="<u4"),
              "entries":entries,"counts":counts}
    return arrays,bounds,dz

def product_indices(ty0,ty1,tx0,tx1):
    for ty in range(ty0,ty1+1):
        for tx in range(tx0,tx1+1):
            yield ty,tx

def camera_uniform(owner_count):
    obs = np.zeros(64,dtype="<f4")
    obs[0:4]=[1.,0.,0.,origin+.5]
    obs[4:8]=[0.,-1.,0.,origin+.5]
    obs[8:12]=[0.,0.,-1.,scale_px]
    obs[12:15]=[1.,0.,0.]
    obs[16:19]=[0.,-1.,0.]
    obs[20:23]=[0.,0.,-1.]
    obs[24:28]=[n,n,0.,0.]
    obs[28:32]=[1.,0.,0.,1.]
    obs[32:36]=[tiles,tiles,tiles*tiles,packing["tile_capacity"]]
    obs[36:40]=[1.,1.,1.,-1.]
    obs[48:52]=[0.,0.,.001,1.]
    obs.view("<u4")[60:64]=[owner_count,0,0,0]
    return obs

def unpack_render(payload,keys,screen_before_ties):
    f = payload.view("<f4")
    out_finite,out_sort,out_clear = (np.zeros((n,n)) for _ in range(3))
    for slot in range(1,len(payload)):
        x0,y0,z0 = float(f[slot,0]),-float(f[slot,1]),-float(f[slot,2])-4.
        sx,sy,sz = [1/float(f[slot,i]) for i in (4,9,14)]
        amp = float(f[slot,16])*sz
        ix = np.searchsorted(x,[x0-8*sx-1e-8,x0+8*sx+1e-8])
        iy = np.searchsorted(y,[y0-8*sy-1e-8,y0+8*sy+1e-8])
        part = (slice(*iy),slice(*ix))
        xq = ((x[part[1]]-x0)/sx)**2
        yq = ((y[part[0]]-y0)/sy)**2
        q = yq[:,None]+xq[None,:]
        gain = np.where(q<=float(f[slot,3]),amp*np.exp(-.5*q),0.)
        tau_field = full_veil[part]
        # For this linear Gaussian branch the screen submits its whole chord
        # once. Ties resolve by slot with the zero-id screen first.
        screen_precedes = keys[0]<keys[slot] or (keys[0]==keys[slot] and screen_before_ties)
        sort_tau = tau_field if screen_precedes else 0.
        out_sort[part] += gain*np.exp(-sort_tau)
        out_clear[part] += gain
        # Preserve each packed owner's nonzero thickness under direct rays.
        trans = np.zeros_like(tau_field)
        for node,mass in zip(nodes,w):
            trans += mass*np.exp(-tau_field*ndtr((z0+node*np.sqrt(2)*sz)/veil_axes[2]))
        out_finite[part] += gain*trans
    return out_finite,out_sort,out_clear

def exact_source(branch):
    out = np.zeros((n,n))
    for k in range(2):
        trans = 0.
        tau0 = tau*np.exp(-.5*((xx/veil_axes[0])**2+(yy/veil_axes[1])**2))
        for dz,mass in zip(z_offsets,w):
            trans += mass*np.exp(-tau0*ndtr((active_depth[branch][k][None,:]+dz)/veil_axes[2]))
        out += yenv[k,:,None]*xenv[None,:]*trans
    return out

def detector(image):
    psf = d["scope"]["requested_common_psf_fwhm_arcsec"]
    pix = scene["detector_sampling_arcsec"]
    sigma = np.sqrt((psf/2.354820045)**2-pix**2/12)
    optical = gaussian_filter(image,sigma/fine,mode="constant",truncate=5)
    return integrate_detector_pixels(optical*fine**2,pix/fine)/pix**2

def profiles(image):
    data = []
    pix = scene["detector_sampling_arcsec"]
    y0,y1,step = scene["profile_y_arcsec"]
    cut_y = np.linspace(y0,y1,round((y1-y0)/step)+1)
    bands = [((cut_y>=a-1e-10)&(cut_y<=b+1e-10)) for a,b in scene["primary_ridge_windows_y_arcsec"]]
    side = np.abs(cut_y)>=1-1e-8
    for x0 in scene["fixed_cut_x_arcsec"]:
        xs = x0+np.array(scene["fixed_cut_x_samples_relative_arcsec"])-scene["centre_x_arcsec"]
        sx,sy = np.meshgrid(xs,cut_y)
        values = map_coordinates(image,[origin+sy/pix,origin+sx/pix],order=1).mean(axis=1)
        res = values-np.polyval(np.polyfit(cut_y[side],values[side],1),cut_y)
        peaks = [float(np.max(res[choose])) for choose in bands]
        data.append({"x":x0,"y":cut_y.tolist(),"brightness":values.tolist(),"residual":res.tolist(),
                     "log_upper_to_lower":float(np.log(peaks[1]/peaks[0]))})
    return data

def l1(a,b,mask):
    return float(np.sum(np.abs(a[mask]-b[mask]))/np.sum(np.abs(a[mask])))

report = {}
fixtures = {}
images = {}
for branch in active_depth:
    arrays,bounds,keys = make_fixture(branch)
    bins = arrays["caps"]
    finite,old,clear = unpack_render(arrays["projected"],keys,True)
    _,opposite_ties,_ = unpack_render(arrays["projected"],keys,False)
    exact = exact_source(branch)
    detectors = {k:detector(img) for k,img in {"exact":exact,"packed_finite":finite,"historical":old,"clear":clear}.items()}
    images.update({branch+"_"+k:a for k,a in detectors.items()})
    ix = (np.arange(n)-origin)*scene["detector_sampling_arcsec"]
    px,py = np.meshgrid(ix,ix)
    roi = (np.abs(px)<=.5+1e-8)&(np.abs(py)<=1.3+1e-8)
    readbacks = {k:profiles(img) for k,img in detectors.items()}
    min_cut_sample_by_case = {key:min(min(row["brightness"]) for row in scans) for key,scans in readbacks.items()}
    assert min(min_cut_sample_by_case.values())>0
    cached = next(c for c in reference["fixed_cut_results"] if c["tau"]==tau and c["eye_z"]==-4 and c["psf"]==.30 and c["phase_xy"]==[0,0])
    assert max(abs(np.array([r["log_upper_to_lower"] for r in readbacks["exact"]])-
                   np.array([r["log_upper_to_lower"] for r in cached["branches"][branch]])))<1e-12
    # Historical projected tile offerings must include every physically
    # relevant pair in the fixed central tile box; support encoding audited here.
    relevant_px = np.where(abs(x)<=.8)[0]
    relevant_py = np.where(abs(y)<=1.6)[0]
    required_tiles = {int(ty//16*tiles+tx//16) for ty in relevant_py for tx in relevant_px}
    cut_offer = [int(bins[i]) for i in required_tiles]
    x_cover_by_ridge = []
    for q_y in sheet_y:
        yp = int(round(origin-q_y*scale_px))
        covered = []
        for xp in relevant_px:
            t = yp//16*tiles+xp//16
            start,cap = arrays["offsets"][t],bins[t]
            offered = arrays["entries"][start:start+cap,1]
            contains = [slot for slot in offered if slot and bounds[slot][0]<=xp<=bounds[slot][1]
                        and abs(float(arrays["projected"].view("<f4")[slot,1])+q_y)<1e-6
                        and abs(float(arrays["projected"].view("<f4")[slot,0])-x[xp])<1e-6]
            covered.append(len(contains))
        x_cover_by_ridge.append(min(covered))
    assert x_cover_by_ridge==[5,5]
    zero = arrays["projected"].copy()
    zero[0,7] = 0
    changed = np.flatnonzero(zero.ravel()!=arrays["projected"].ravel())
    assert changed.tolist()==[7]
    arrays["projected_clear"] = zero
    arrays["obs"] = camera_uniform(len(zero))
    arrays["volume"] = np.zeros(256,dtype="<f4")
    arrays["lights"] = np.zeros((len(zero),16),dtype="<f4")
    fixtures[branch] = arrays
    reports = {key:[r["log_upper_to_lower"] for r in rows] for key,rows in readbacks.items()}
    report[branch] = {"owner_count":len(zero),"emission_owners":len(zero)-1,"veil_owners":1,
                      "full_flat_tile_pairs":len(arrays["entries"]),"maximum_tile_entries":int(bins.max()),
                      "min_central_tile_offers":min(cut_offer),"central_exact_x_nodes_per_ridge":x_cover_by_ridge,
                      "screen_equal_quantized_depth_emitter_ties":int(np.count_nonzero(keys[1:]==keys[0])),
                      "packed_exact_intrinsic_versus_continuous_roi_relative_l1":l1(detectors["exact"],detectors["packed_finite"],roi),
                      "historical_versus_packed_finite_roi_relative_l1":l1(detectors["packed_finite"],detectors["historical"],roi),
                      "minimum_positive_detector_cut_sample":min_cut_sample_by_case,
                      "opposite_screen_tie_order_secondary_roi_relative_l1":l1(detectors["packed_finite"],detector(opposite_ties),roi),
                      "log_ratios":reports,"profiles":readbacks,
                      "packed_buffer_sha256":{key:sha256(arr.tobytes()).hexdigest() for key,arr in arrays.items()}}
    if root is not None:
        for key,arr in arrays.items():
            (root/f"{branch}-{key}.bin").write_bytes(arr.tobytes())

a,b = [fixtures[branch]["projected"] for branch in ("crossing","fixed_order")]
indices = np.where(a!=b)
assert np.array_equal(np.unique(indices[1]),[2]) and np.all(indices[0]>0)
assert np.array_equal(images["crossing_clear"],images["fixed_order_clear"])
veil_bytes = a[0].tobytes()
analytic_limit = d["acceptance"]["analytic_exact_to_packed_same_source_normalized_l1_ceiling"]
historical_limit = d["acceptance"]["historical_to_same_packed_finite_source_l1_ceiling"]
good_pack = all(r["packed_exact_intrinsic_versus_continuous_roi_relative_l1"]<analytic_limit for r in report.values())
history_matched = all(r["historical_versus_packed_finite_roi_relative_l1"]<historical_limit for r in report.values())
assert good_pack
assert not history_matched
threshold = d["acceptance"]["min_abs_log_ratio"]
for selector in ("exact","packed_finite","historical"):
    ab = report["crossing"]["log_ratios"][selector]
    bb = report["fixed_order"]["log_ratios"][selector]
    assert ab[0]<-threshold and ab[1]>threshold and bb[0]<-threshold and bb[1]<-threshold
if root is not None:
    np.savez_compressed(root/"manufactured-planes.npz",**images)
print(json.dumps({"state":"CPU-generated post-cull fixture only; no historical device dispatch",
                  "historical_head":source_head,"historical_shader_hashes":{"types.wgsl":sha256(types).hexdigest(),
                  "raster.wgsl":sha256(raster).hexdigest()},
                  "single_shared_veil_sha256":sha256(veil_bytes).hexdigest(),
                  "encoded_veil_full_central_tau":kappa*veil_axes[2],
                  "only_movable_prelit_word_is_view_z":True,
                  "clear_pair_images_exact":True,
                  "comparator_roi_sky_world_x_arcsec":[-.25,.75],"comparator_roi_sky_y_arcsec":[-1.3,1.3],
                  "same_source_discretization_passes":good_pack,
                  "historical_finite_source_equivalence_passes":history_matched,
                  "conclusion":"historical screen centre ordering passes coarse rank contrast but fails source-matched finite transport",
                  "branches":report},indent=2))
