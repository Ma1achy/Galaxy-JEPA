"""Read actual historical GPU planes, independently check single-owner Beer law and finite error."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

work, p35 = map(Path,sys.argv[1:3])
sys.path.insert(0,str(work/"tools/realism_loop"))
from detector_psf_reference import integrate_detector_pixels

root = Path(__file__).resolve().parent
raw_root = Path(sys.argv[4]) if len(sys.argv)>4 else root
traces = json.loads((root/"native-report.json").read_text())["nativeRepeats"]
assert len(traces)==2 and traces[0]==traces[1]
primary = traces[0]
plan = json.loads((root/"plan.json").read_text())
records = {r["label"]:r for r in primary["captures"]}
assert list(records)==plan["run_order"]
for branch,data in primary["custody"].items():
    assert data=={k:entry["sha256"] for k,entry in plan["buffers"][branch].items()}
assert primary["shaderHashes"]==plan["shader_hashes"]
cpu_meta = json.loads((p35/"report.json").read_text())
cpu_root = Path(sys.argv[5]) if len(sys.argv)>5 else p35/"local-inputs"
cpu = np.load(cpu_root/"manufactured-planes.npz")
n = 401
origin = n//2
fine,pixel,psf = .025,.1,.30
x = (np.arange(n)-origin)*fine
xx,yy = np.meshgrid(x,x)
clear_tau = cpu_meta["encoded_veil_full_central_tau"]*np.exp(-.5*((xx/3.5)**2+(yy/2.5)**2))
ix = (np.arange(n)-origin)*pixel
px,py = np.meshgrid(ix,ix)
roi = (np.abs(px)<=.5+1e-8)&(np.abs(py)<=1.3+1e-8)

def download_verify(label,lane):
    raw = (raw_root/f"{label}-{lane}.f32").read_bytes()
    assert len(raw)==n*n*16
    assert sha256(raw).hexdigest()==records[label][lane+"SHA"]
    grid = np.frombuffer(raw,dtype="<f4").reshape(n,n,4)[::-1]
    assert np.isfinite(grid).all()
    return grid.astype(np.float64)

def detector(image):
    sigma = np.sqrt((psf/2.354820045)**2-pixel**2/12)
    optical = gaussian_filter(image,sigma/fine,mode="constant",truncate=5)
    return integrate_detector_pixels(optical*fine**2,pixel/fine)/pixel**2

def ratios(image):
    ys = np.linspace(-1.3,1.3,27)
    side = np.abs(ys)>=1-1e-8
    windows = [((ys>=a-1e-10)&(ys<=b+1e-10)) for a,b in ((-.50,-.10),(.10,.50))]
    answers = []
    for x0 in (0.,.5):
        xx0,yy0 = np.meshgrid(x0-.25+np.array([-.1,0,.1]),ys)
        vals = map_coordinates(image,[origin+yy0/pixel,origin+xx0/pixel],order=1).mean(axis=-1)
        res = vals-np.polyval(np.polyfit(ys[side],vals[side],1),ys)
        assert np.all(vals>0)
        peak = [float(np.max(res[w])) for w in windows]
        answers.append(float(np.log(peak[1]/peak[0])))
    return answers

def l1(a,b):
    return float(np.sum(np.abs(a[roi]-b[roi]))/np.sum(np.abs(a[roi])))

reports,images,clear = {},{},{}
for branch in ("crossing","fixed_order"):
    em = download_verify(branch+"_A","emission")
    tr = download_verify(branch+"_A","transmission")
    e0 = download_verify(branch+"_clear","emission")
    t0 = download_verify(branch+"_clear","transmission")
    assert np.array_equal(em[...,0],em[...,1]) and np.array_equal(em[...,0],em[...,2])
    assert np.all(e0[...,3]==0.) and np.all(t0[...,:3]==1.)
    assert np.all(t0[...,3]==tr[...,3]) and tr[...,3].max()<=331
    double = float(np.max(np.abs(np.exp(-2*clear_tau)-tr[...,0])))
    err_tau = float(np.max(np.abs(clear_tau-em[...,3])))
    err_t = float(np.max(np.abs(np.exp(-clear_tau)[...,None]-tr[...,:3])))
    assert err_tau<1e-5 and err_t<1e-5 and double>.05
    native = detector(em[...,0])
    unattenuated = detector(e0[...,0])
    finite = cpu[branch+"_packed_finite"]
    history = cpu[branch+"_historical"]
    assert l1(history,native)<2e-5 and l1(cpu[branch+"_clear"],unattenuated)<2e-5
    reports[branch] = {"native_to_one_veil_analytic_max_tau_error":err_tau,
                       "native_to_one_veil_analytic_max_transmission_error":err_t,
                       "native_to_duplicated_veil_max_transmission_difference":double,
                       "native_to_cpu_matched_historical_relative_roi_L1":l1(history,native),
                       "native_to_independent_finite_relative_roi_L1":l1(finite,native),
                       "native_clear_to_cpu_projected_relative_roi_L1":l1(cpu[branch+"_clear"],unattenuated),
                       "native_log_upper_to_lower":ratios(native),"finite_log_upper_to_lower":ratios(finite),
                       "maximum_native_overdraw":int(np.max(tr[...,3]))}
    images[branch]=dict(native=native,finite=finite,cpu_history=history)
    clear[branch]=unattenuated
assert reports["fixed_order"]["native_to_independent_finite_relative_roi_L1"] > .01
assert reports["crossing"]["native_log_upper_to_lower"][0]<0<reports["crossing"]["native_log_upper_to_lower"][1]
assert max(reports["fixed_order"]["native_log_upper_to_lower"])<0
a=clear["crossing"];b=clear["fixed_order"]
clear_difference = l1(a,b)
assert clear_difference<2e-6
if len(sys.argv)>3 and sys.argv[3]!="-":
    np.savez_compressed(sys.argv[3],**{branch+"_"+k:v for branch,d in images.items() for k,v in d.items()})
print(json.dumps({"result":"native isolated historical path reproduces the CPU centre-order result; fixed-order fails finite parity",
                  "repeat_context_and_stock_restoration_match_bytes":True,
                  "native_upload_matches_every_frozen_buffer":True,
                  "independent_single_veil_verified":True,
                  "clear_cross_branch_relative_roi_L1":clear_difference,
                  "branches":reports},indent=2))
