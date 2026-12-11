"""Independent bounded native replay for EXP-0304. Reads only the paired fixture."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

PAIRS = {"off": "restore", "dust-only": "dust-only-repeat", "emitters": "emitters-repeat",
         "combined": "combined-repeat"}
PRODUCER = ("time", "macroHash", "residualHash", "baseHash", "lutHash", "weightsHash",
            "macroCount", "baseCount", "activeSlots", "budget", "params", "obs")


def read(root, frame, name, digest, shape, dtype):
    item = (root / frame[name]).read_bytes()
    if sha256(item).hexdigest() != frame[digest]:
        raise ValueError(f"Archive hash mismatch {root}/{frame[name]}")
    arr = np.frombuffer(item, dtype=dtype).reshape(shape)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Nonfinite archive field {frame[name]}")
    return arr


def aperture(size, excluded):
    mask = np.ones((size, size), dtype=bool)
    for tile in excluded:
        y, x = divmod(tile, size//16)
        mask[y*16:(y+1)*16, x*16:(x+1)*16] = False
    return mask


def blocks(array, reduction):
    shape = array.shape
    return reduction(array.reshape(*shape[:-2], shape[-2]//3, 3, shape[-1]//3, 3),
                     axis=(-3, -1))


def archive(root, size):
    data = json.loads((root / "result.json").read_text())
    assert data["runnerComplete"] and not data["errors"] and data["size"] == size
    frames = {f["tag"]: f for f in data["frames"]}
    assert len(frames) == 8
    n = (size//16)**2
    payload = {}
    for tag, f in frames.items():
        t = read(root, f, "censusFile", "metaHash", (5*n,), "<u4")
        cap, cursor = t[2*n:3*n] & 8191, t[3*n:4*n]
        assert np.array_equal(t[2*n:3*n] >> 13, np.minimum(cap, cursor))
        actual = np.flatnonzero(cursor>cap).tolist()
        assert actual == f["pressure"]
        multi, single = t[:2*n].reshape(n, 2).T
        reserve = np.minimum(single, np.minimum(cap>>1, 1024))
        keep_m = np.minimum(multi, cap-reserve)
        keep_s = np.minimum(single, np.minimum(cap-keep_m, 1024))
        thinning = np.flatnonzero((multi>keep_m)|(single>keep_s)).tolist()
        crop = f.get("crop", {"y":0,"x":0,"width":size,"height":size})
        w = np.s_[crop["y"]:crop["y"]+crop["height"], crop["x"]:crop["x"]+crop["width"]]
        shape = (crop["height"], crop["width"], 4)
        values = {
            "raster": read(root, f, "file", "rasterSha256", (3,size,size), "<f4"),
            "emission": read(root, f, "emissionFile", "emissionHash", shape, "<f4"),
            "transmission": read(root, f, "transmissionFile", "transmissionHash", shape, "<f4"),
        }
        area = np.float32(256./size)**np.float32(2.)
        reconstructed = (np.maximum(values["emission"][...,:3],0)*area).transpose(2,0,1)
        assert np.array_equal(reconstructed, values["raster"][:,w[0],w[1]])
        payload[tag] = {**values, "pressure": actual, "thinning": thinning, "crop": crop, "window": w, "meta": t}
    for tag, repeat in PAIRS.items():
        a, b = frames[tag], frames[repeat]
        p, q = payload[tag], payload[repeat]
        assert all(a[k] == b[k] for k in (*PRODUCER, "camera", "obsHash"))
        assert p["crop"] == q["crop"] and np.array_equal(p["meta"], q["meta"])
        valid = aperture(size, set(p["pressure"])|set(q["pressure"]))
        assert np.array_equal(p["raster"][:,valid], q["raster"][:,valid])
        for kind in ("emission", "transmission"):
            assert np.array_equal(p[kind][valid[p["window"]]], q[kind][valid[p["window"]]])
    return frames, payload


def crop_comparison(low, fine, mask):
    f = fine["crop"]
    x0, y0 = (f["x"]+2)//3, (f["y"]+2)//3
    x1, y1 = (f["x"]+f["width"])//3, (f["y"]+f["height"])//3
    low_window = np.s_[y0:y1,x0:x1]
    cropped_mask = mask[low_window]
    crop = np.s_[3*y0-f["y"]:3*y1-f["y"],3*x0-f["x"]:3*x1-f["x"]]
    pair = {}
    for name in ("emission", "transmission"):
        base = low[name][low_window].astype(np.float64).transpose(2,0,1)
        ob = fine[name][crop].astype(np.float64).transpose(2,0,1)
        averaged = blocks(ob,np.mean)
        pair[name] = (base[:,cropped_mask], averaged[:,cropped_mask])
    ar, br = pair["emission"]
    ta, tb = pair["transmission"]
    rel = ((br[:3]-ar[:3]).sum(axis=1)/ar[:3].sum(axis=1))
    with np.errstate(invalid="ignore"):
        correlation = [float(np.corrcoef((tb-ta)[band], (br-ar)[band])[0,1])
                       for band in range(3)]
    return {
        "low_pixel_window_xyxy": [x0,y0,x1,y1], "eligible_pixels": int(cropped_mask.sum()),
        "fine_relative_radiance": rel.tolist(),
        "low_fine_mean_tau_v": [float(ar[3].mean()), float(br[3].mean())],
        "low_fine_mean_terminal_RGB": [ta[:3].mean(axis=1).tolist(),tb[:3].mean(axis=1).tolist()],
        "low_fine_mean_overdraw": [float(ta[3].mean()),float(tb[3].mean())],
        "terminal_transmission_vs_radiance_delta_correlation": correlation,
    }


def verify_native(low_path: Path, fine_path: Path, exp0303: Path):
    fl, low = archive(low_path,448)
    fh, high = archive(fine_path,1344)
    for arm in PAIRS:
        assert all(fl[arm][k]==fh[arm][k] for k in PRODUCER)
        assert {**fl[arm]["camera"],"width":1344,"height":1344}==fh[arm]["camera"]
    targets = json.loads(exp0303.read_text())
    lp = sorted({tile for f in low.values() for tile in f["pressure"]})
    fp = sorted({tile for f in high.values() for tile in f["pressure"]})
    lt = sorted(set(lp)|{tile for f in low.values() for tile in f["thinning"]})
    ft = sorted(set(fp)|{tile for f in high.values() for tile in f["thinning"]})
    assert lp==targets["low_pressure_tiles"] and fp==targets["fine_pressure_tiles"]
    ordinary = aperture(448,lp) & blocks(aperture(1344,fp),np.all)
    strict = aperture(448,lt) & blocks(aperture(1344,ft),np.all)
    assert int(ordinary.sum())==targets["common_pixels"]
    assert not np.any(strict & ~ordinary)
    result = {"ordinary_pixels":int(ordinary.sum()),"strict_pixels":int(strict.sum()),
              "low_overflow":lp,"fine_overflow":fp,"low_thinning_or_overflow":lt,
              "fine_thinning_or_overflow":ft,"arms":{}}
    for arm in PAIRS:
        a = low[arm]["raster"].astype(np.float64)
        hf = high[arm]["raster"].astype(np.float64)
        b = blocks(hf,np.sum)
        np.testing.assert_allclose(b.sum(axis=(1,2)),hf.sum(axis=(1,2)),rtol=1e-13,atol=1e-13)
        basic = (b-a)[:,ordinary].sum(axis=1)/a[:,ordinary].sum(axis=1)
        np.testing.assert_allclose(basic, targets["matched_aperture"][arm]["signed_flux_change_vs_low"],
                                   rtol=1e-13,atol=1e-13)
        result["arms"][arm] = {
            "relative_gain":basic.tolist(),
            "relative_gain_no_budget_thinning":((b-a)[:,strict].sum(axis=1)/a[:,strict].sum(axis=1)).tolist(),
            "cropped_rgba":crop_comparison(low[arm],high[arm],ordinary),
        }
    return result
