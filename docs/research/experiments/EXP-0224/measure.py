"""Receipt-verified native DF2 diagnostics and matched signed profile inspection."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

p0186,p0205,p0208,p0214,p0220,raw,receipts = map(Path,sys.argv[1:8])
sys.path.insert(0,str(p0214))
from support import bands, design, Native, names, sample_shape, shifts, targets, xcol, ycol
from audit_payloads import exact_headers, verify_bytes
from profiles import profile_cut, offset

plan = json.loads((p0220/"plan.json").read_text())
manifest = (p0220/"manifest.sha256").read_text().splitlines()
assert f"{sha256((p0220/'plan.json').read_bytes()).hexdigest()}  plan.json" in manifest
ranges = plan["transfer_plan"]["ranges"]
consumed = json.loads(receipts.read_text())
recv = {r["filename"]:r for r in consumed}
assert len(ranges)==len(consumed)==len(recv)==422
assert set(recv)=={r["filename"] for r in ranges}

selected = np.arange(np.prod(sample_shape)).reshape(sample_shape)[names.index("DF2"),[1,2]].ravel()
assert selected.size==162 and np.array_equal(xcol[[1,2]],[0.,.5])
samples_per_profile = len(ycol)
x_average = csr_matrix((np.full(len(selected),1/3),np.arange(len(selected)),np.arange(0,len(selected)+1,3)),
                       shape=(len(selected)//3,len(selected)))

def read_native():
    values = {}
    error_validity = {}
    total = 0
    for band in bands:
        data = {}
        inds = {}
        for ext in ("SCI","ERR"):
            scans,indices = [],[]
            for line in ranges:
                if (line["band"],line["extension"]) != (band,ext):
                    continue
                name = line["filename"]
                r = recv[name]
                exact_headers(line,r)
                path = raw/name
                assert path.is_file() and not path.is_symlink()
                body = path.read_bytes()
                verify_bytes(line,r,body)
                a,b = line["native_flat_indices_inclusive"]
                assert len(body)==4*(b-a+1)
                total += len(body)
                scans.append(np.frombuffer(body,dtype=">f4").astype(np.float64))
                indices.append(np.arange(a,b+1))
            data[ext] = np.concatenate(scans)
            inds[ext] = np.concatenate(indices)
        assert np.array_equal(inds["SCI"],inds["ERR"])
        assert np.all(np.diff(inds["SCI"])>0)
        wanted = plan["transfer_plan"]["bands"][band]
        assert len(inds["SCI"])==wanted["native_union_pixels"]
        assert sha256(inds["SCI"].astype(">i8").tobytes()).hexdigest()==wanted["native_union_sha256_flat_big_endian_int64"]
        valid_sci = np.isfinite(data["SCI"])
        valid_err = np.isfinite(data["ERR"]) & (data["ERR"] > 0)
        summary = {"native_count":len(valid_err),"valid_finite_sci":int(valid_sci.sum()),
                   "valid_finite_positive_err":int(valid_err.sum()),
                   "positive_err_mjy_sr_min_median_max":np.percentile(data["ERR"][valid_err],[0,50,100]).tolist() if valid_err.any() else [],
                   "science_range_finite_mjy_sr":np.percentile(data["SCI"][valid_sci],[0,50,100]).tolist() if valid_sci.any() else []}
        error_validity[band] = summary
        values[band] = (inds["SCI"],data["SCI"],data["ERR"])
    assert total==143904
    return values,error_validity

def transform(values):
    maps = {}
    for band,(indices,signal,error) in values.items():
        m = Native.from_headers(band)
        for target in targets:
            for dx,dy in shifts[band]:
                variants,A = m.prepare(target,dx,dy)
                B = x_average@A[selected]
                active = np.unique(B.indices)
                native = np.searchsorted(indices,variants[active])
                assert np.array_equal(indices[native],variants[active])
                B = B[:,active].tocsr()
                matrix = B.multiply(error[native]).tocsr()
                maps[(band,target,dx,dy)] = {"values":(B @ signal[native]).reshape(2,-1),
                                             "independent_sigma":np.sqrt(np.asarray(matrix.power(2).sum(axis=1)).ravel()).reshape(2,-1),
                                             "matrix":matrix,"native_flat":indices[native]}
    return maps

def collect(maps):
    y = ycol
    side = np.abs(y)>=design["background_sideband_min_absolute_y_arcsec"]-1e-8
    after = np.eye(len(y))
    columns = np.stack([y,np.ones_like(y)],axis=1)
    after[:,side] -= columns @ np.linalg.pinv(columns[side])
    rows = []
    native_conditional = {}
    for key, maps_for_variant in maps.items():
        native_conditional[key] = []
        for ci in range(2):
            pos = slice(ci*len(y),(ci+1)*len(y))
            deviations = after @ maps_for_variant["matrix"][pos].toarray()
            native_conditional[key].append(np.sum(deviations**2,axis=1))
    for target,(dx,dy),(_,dm),alpha in product(targets,shifts["F770W"],shifts["F210M"],design["alpha_sensitivity_nominal_first"]):
        narrow = maps["F212N",target,0.,0.]
        medium = maps["F210M",target,0.,dm]
        miri = maps["F770W",target,dx,dy]
        for ci,cx in enumerate(xcol[[1,2]]):
            a,b,c = narrow["values"][ci],medium["values"][ci],miri["values"][ci]
            valid = np.isfinite(a)&np.isfinite(b)&np.isfinite(c)
            diff = a-alpha*b
            filtered = [profile_cut(y,d,valid,design) for d in (a,b,diff,c)]
            # Preserve native ERR covariance induced by convolution/sampling and
            # baseline subtraction in this independent-native diagnostic.
            ea = native_conditional["F212N",target,0.,0.][ci]
            eb = native_conditional["F210M",target,0.,dm][ci]
            ec = native_conditional["F770W",target,dx,dy][ci]
            sig_d = np.sqrt(ea+alpha**2*eb)
            sig_c = np.sqrt(ec)
            peak_snr = []
            for item,sigma in zip(filtered[2:],[sig_d,sig_c]):
                if item["status"]=="ok":
                    peak_snr.append(float(item["amplitude"]/np.interp(item["centre_arcsec"],y,sigma)))
                else:
                    peak_snr.append(None)
            rows.append({"psf":target,"miri_shift_xy_arcsec":[dx,dy],"medium_shift_y_arcsec":dm,"alpha":alpha,
                         "x_arcsec":float(cx),"fits":dict(zip(("F212N","F210M","signed_contrast","F770W"),filtered)),
                         "offset_f770w_minus_signed":offset(filtered[2],filtered[3]),
                         "independent_native_baseline_corrected_peak_over_conditional_sigma":peak_snr})
    return rows

def main():
    native,validity = read_native()
    start = {"state":"decoded exact admitted SCI and ERR only",
             "native_validity_before_profile":validity}
    valid = all(x["native_count"]==x["valid_finite_sci"]==x["valid_finite_positive_err"] for x in validity.values())
    start["native_inputs_valid_all_kernels"] = valid
    if len(sys.argv) > 8:
        Path(sys.argv[8]).write_text(json.dumps(start,indent=2)+"\n")
    if not valid:
        print(json.dumps({**start,"profiling":"unsupported before any measurement: invalid native science or error support"},indent=2))
        return
    maps = transform(native)
    rows = collect(maps)
    basic = {}
    for target in targets:
        for x in range(2):
            n,m,c = [maps[band,target,0.,0.] for band in bands]
            basic[(target,x)] = [n["values"][x],m["values"][x],n["values"][x]-m["values"][x],c["values"][x]]
    start["raw_profile_points_mjy_sr"] = [{"target":target,"x_arcsec":float(xcol[[1,2]][i]),"y_arcsec":ycol.tolist(),
                                            "matched_F212N":v[0].tolist(),"matched_F210M":v[1].tolist(),
                                            "signed_difference":v[2].tolist(),"matched_F770W":v[3].tolist()}
                                           for (target,i),v in basic.items()]
    start["all_frozen_variant_profile_diagnostics"] = rows
    start["status_grid_summary"] = {key:{s:sum(r["fits"][key]["status"]==s for r in rows)
                                         for s in sorted({r["fits"][key]["status"] for r in rows})} for key in rows[0]["fits"]}
    selectors = [r for r in rows if r["psf"]==targets[0] and r["miri_shift_xy_arcsec"]==[0.,0.]
                 and r["medium_shift_y_arcsec"]==0. and r["alpha"]==1.]
    assert len(selectors)==2
    start["primary_diagnostics"] = selectors
    print(json.dumps(start,indent=2))

if __name__=="__main__":
    main()
