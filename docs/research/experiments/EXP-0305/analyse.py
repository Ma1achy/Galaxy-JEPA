"""Fixed physical seed 2207 windows and exact same-arm native repeats."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from tools.realism_loop import verify_native_capture as canonical

import numpy as np
from scipy.ndimage import map_coordinates

PAIRS={"off":"restore","dust":"dust-repeat"}
SEQUENCE=["off","dust","dust-repeat","restore"]
MEMBERS={"raster":("file","rasterSha256"),"emission":("emissionFile","emissionHash"),
         "transmission":("transmissionFile","transmissionHash")}

def pressure_mask(n,tiles):
    result=np.ones((n,n),bool)
    for t in tiles:
        if not isinstance(t,int) or not 0<=t<(n//16)**2:
            raise ValueError("Invalid native pressure tile")
        y,x=divmod(t,n//16)
        result[y*16:(y+1)*16,x*16:(x+1)*16]=False
    return result

def strict_footprint(m,p):
    """Require every interpolation neighbor with nonzero weight to be valid."""
    lo=np.floor(p).astype(int)
    hi=np.ceil(p).astype(int)
    safe=(lo>=0).all(axis=-1)&(hi<np.array([m.shape[1],m.shape[0]])).all(axis=-1)
    out=np.zeros(safe.shape,dtype=bool)
    x0,y0=lo[safe].T
    x1,y1=hi[safe].T
    out[safe]=m[y0,x0]&m[y0,x1]&m[y1,x0]&m[y1,x1]
    return out

def read(root,record,kind,n,crop):
    name,digest=MEMBERS[kind]
    if kind=="raster":
        layout=(3,n,n)
    else:
        if record["crop"]!=crop:
            raise ValueError("Unexpected fixed sideband crop "+record[name])
        layout=(crop["height"],crop["width"],4)
    a=canonical.read_words(root,record,name,digest,int(np.prod(layout))).view("<f4").reshape(layout)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite artifact "+record[name])
    return a if kind=="raster" else a.transpose(2,0,1)


def gates(root,frames,n,crop,native_pairs):
    verifier_sha=Path(__file__).with_name("canonical-verifier.sha256").read_text().strip()
    if sha256(Path(canonical.__file__).read_bytes()).hexdigest()!=verifier_sha:
        raise ValueError("Canonical native verifier source differs from the preregistration")
    checks={a:canonical.verify_pair(root,a,root,b,required_buffers=("foreground","transmission"))
            for a,b in PAIRS.items()}
    tiles=(n//16)**2
    for frame in frames.values():
        if frame["crop"]!=crop:
            raise ValueError("Unexpected fixed sideband crop")
        words,_=canonical.census(root,frame,n)
        if np.any(words[4*tiles:].astype(np.uint64)+(words[2*tiles:3*tiles]&0x1fff)>native_pairs):
            raise ValueError("Native census exceeds the live arena bound")
    return checks,all(row["exact_replay"] for row in checks.values())


def registered_points(geometry, values):
    theta = np.linspace(0, 2*np.pi, geometry["angles_count"], endpoint=False)
    return (np.asarray(geometry["center_texel_index"]) +
            np.asarray(values)[:, None, None] *
            (np.column_stack([np.cos(theta), np.sin(theta)]) @
             np.asarray(geometry["projection_matrix_px_per_rd"]).T)[None, :, :])


def crop_bounds(crop):
    return np.s_[crop["y"]:crop["y"]+crop["height"], crop["x"]:crop["x"]+crop["width"]]


def sample(view, xy):
    return np.stack([map_coordinates(b, [xy[..., 1], xy[..., 0]], order=1, prefilter=False)
                     for b in np.asarray(view, dtype=float)])


def contrast_summary(array):
    contrast = array[:, 0] - (array[:, 1]+array[:, 2])/2
    return {
        "mean_center": array[:, 0].mean(axis=-1).tolist(),
        "mean_shoulders": ((array[:, 1]+array[:, 2])/2).mean(axis=-1).tolist(),
        "mean_contrast": contrast.mean(axis=-1).tolist(),
        "sectors_mean_contrast": [sector.mean(axis=-1).tolist()
                                  for sector in np.array_split(contrast, 8, axis=-1)],
    }


def log_array(a):
    return np.log(a) if np.all(a > 0) else None


def measure(root, meta, geometry, fixture):
    n = fixture["size"]
    crop = geometry["crop"]
    rows = meta["frames"]
    if (meta.get("runnerComplete") is not True or meta.get("errors") != [] or meta.get("fatal") or
        [f["tag"] for f in rows] != SEQUENCE or meta["size"] != n or
        meta["fixture"] != fixture["scene"] or meta["bands"] != fixture["bands"] or
        meta["adapterCaps"].get("supported") is not True):
        raise ValueError("Incomplete or incompatible sealed capture")
    frames = {row["tag"]:row for row in rows}
    for row in rows:
        is_dust = row["tag"] in ("dust","dust-repeat")
        arm = "dust" if is_dust else "off"
        target = fixture["expected"][arm]
        expected_params = dict(fixture["pinned"]["params"])
        if is_dust:
            expected_params["diagnosticMergerGasSheet"] = "dust"
        if (row["time"] != 0 or row["params"] != expected_params or
            row["obs"] != fixture["pinned"]["obs"] or row["camera"] != fixture["pinned"]["camera"] or
            row["shape"] != [3,n,n] or row.get("liveFrames") is not False or
            row["baseCount"] != target["baseCount"] or row["macroCount"] != target["macroCount"] or
            row["budget"] != target["ledger"] or row["macroHash"] != target["macro"] or
            row["residualHash"] != target["residual"] or row["baseHash"] != target["base"] or
            any(row[k] != rows[0][k] for k in ("obsHash","lutHash","weightsHash","activeSlots"))):
            raise ValueError("Failed independent fixture verification " + row["tag"])
    checks, valid = gates(root, frames, n, crop, meta["adapterCaps"]["nativePairs"])
    if not valid:
        return {"status":"rejected exact native repeat gate","repeat_checks":checks}
    tiles = sorted(set().union(*(set(row["excluded_tiles"]) for row in checks.values())))
    mask = pressure_mask(n, tiles)
    result = {"status":"measured", "repeat_checks":checks,"same_mask_pressure_tiles":tiles,"windows":{}}
    decoded = {
        arm: {kind:read(root,frames[arm],kind,n,crop) for kind in MEMBERS}
        for arm in PAIRS
    }
    crop_origin = np.array([crop["x"],crop["y"]])
    for name, rad in geometry["windows_center_inner_outer_rd"].items():
        xy = registered_points(geometry,rad)
        crop_xy = xy-crop_origin
        valid_azimuth = (strict_footprint(mask,xy)&strict_footprint(mask[crop_bounds(crop)],crop_xy)).all(axis=0)
        invalid = np.flatnonzero(~valid_azimuth).tolist()
        row = {"status":"unsupported pressure/crop footprint" if invalid else "measured",
               "valid_angles":int(valid_azimuth.sum()),"excluded_angle_indices":invalid}
        result["windows"][name]=row
        if invalid:
            continue
        data = {}
        for arm, fields in decoded.items():
            raster = sample(fields["raster"],xy)
            emission = sample(fields["emission"],crop_xy)
            trans = sample(fields["transmission"][:3],crop_xy)
            data[arm] = {
                "raster_radiance":raster,
                "native_foreground_emission":emission[:3],
                "native_accumulated_tau_v":emission[3:],
                "native_transmission":trans,
                "log_raster_radiance":log_array(raster),
                "log_native_transmission":log_array(trans),
            }
        row["metrics"]={}
        for metric,a in data["off"].items():
            b = data["dust"][metric]
            row["metrics"][metric] = ({"status":"unavailable due nonpositive inputs"} if a is None or b is None
                                       else {"off":contrast_summary(a),"dust":contrast_summary(b),
                                             "dust_minus_off":contrast_summary(b-a)})
    if result["windows"]["collar"]["status"] != "measured":
        result["status"] = "collar unavailable at registered extent"
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    geo = json.loads(Path("geometry.json").read_text())
    fix = json.loads(Path("fixture.json").read_text())
    res = measure(root,json.loads((root/"result.json").read_text()),geo,fix)
    print(json.dumps(res,indent=2,allow_nan=False))
    raise SystemExit(0 if res["status"] == "measured" else 1)
