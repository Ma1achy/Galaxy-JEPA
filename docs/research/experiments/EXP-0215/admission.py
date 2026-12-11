"""EXP-0215 PAWS exact-header, labelled-region and frozen DEV audit."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import zlib

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS

OUT=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1]).resolve()
REPO=ROOT/"docs/research/experiments"
ARCH=ROOT/"datasets/splat_realism_bench"
PRIOR=REPO/"EXP-0136"
M51=REPO/"EXP-0060/m51_candidate_manifest.json"
LOCAL=ARCH/"iteration16_takeover/paws_co_fixed_trough/m51_paws_mom0.fits.gz"
NATIVE=PRIOR/"native_probe.json"
READ_ME="https://www.iram.fr/ILPA/LP003/readme.txt"
LABEL_SOURCE="https://arxiv.org/pdf/1701.02184#page=46"
COMMITTED_COMPRESSED_SHA="358f7d5f41f46c80d163689cadd28916f2dd94974cff5fd999814f92fb09f8b7"


def digest(p):
    with p.open("rb") as stream:
        h=sha256()
        while block:=stream.read(65536):
            h.update(block)
    return h.hexdigest()


def verify_manifest(path,old,centre,radii,patterns):
    assert digest(path)==old["sha256"]
    j=json.loads(path.read_text())
    rows=j.get("entries",[])+j.get("extended_cutouts",[])+j.get("roman_first_images",[])
    def named(record):
        txt=re.sub("[^a-z0-9]","",str(record.get("object_id") or record.get("target") or "").lower())
        return any(re.search(p,txt) for p in patterns)
    positive=[r for r in rows if r.get("split")=="DEV" and named(r)]
    assert len(positive)==old["positive_dev_object_or_alias_rows"]>0
    protected=[r for r in rows if r.get("split")=="HOLDOUT"]
    assert len(protected)==old["protected_metadata_rows_checked"]
    assert not any(map(named,protected))
    coords=SkyCoord([r["ra"] for r in protected],[r["dec"] for r in protected],unit="deg")
    diagonals=np.array([r["fov_deg"] for r in protected])*3600/np.sqrt(2.)
    edges=centre.separation(coords).arcsec-diagonals
    margins={n:float(min(edges)-radius) for n,radius in radii.items()}
    assert min(margins.values())>120.
    return {"sha256":digest(path),"positive_dev_alias_rows":len(positive),"protected_aliases":0,
            "protected_metadata_rows":len(protected),"co_to_protected_bounds_arcsec":margins}


def box(c,low,high,n=129):
    xs=np.linspace(low[0],high[0],n)
    ys=np.linspace(low[1],high[1],n)
    east=np.r_[xs,xs,np.full(n,low[0]),np.full(n,high[0])]
    north=np.r_[np.full(n,low[1]),np.full(n,high[1]),ys,ys]
    return SkyCoord(lon=east,lat=north,unit="arcsec",frame=c.skyoffset_frame()).icrs


def extent(world,grid,galaxy,nx,ny):
    coords=np.column_stack(grid.world_to_pixel(world))
    lo=np.floor(coords.min(axis=0)).astype(int)
    hi=np.ceil(coords.max(axis=0)).astype(int)+1
    min_margin_px=float(np.min(np.r_[coords.min(axis=0)+.5,np.array([nx,ny])-.5-coords.max(axis=0)]))
    x0,y0=lo
    x1,y1=hi
    assert 0<=x0<x1<=nx and 0<=y0<y1<=ny
    pixel_corners=grid.pixel_to_world([x0-.5,x1-.5,x1-.5,x0-.5],[y0-.5,y0-.5,y1-.5,y1-.5]).icrs
    return {"source_x_y_half_open":[int(x0),int(y0),int(x1),int(y1)],
            "pixel_dims_xy":(hi-lo).tolist(),
            "rounded_raster_corners_icrs_deg":np.column_stack((pixel_corners.ra.deg,pixel_corners.dec.deg)).tolist(),
            "min_source_boundary_px":min_margin_px,
            "max_policy_envelope_arcsec":float(max(galaxy.separation(world).arcsec.max(),galaxy.separation(pixel_corners).arcsec.max())+1.),
            "bytes_sole_plane_float32":int(4*np.prod(hi-lo))}


def main():
    native=json.loads(NATIVE.read_text())
    prior=json.loads(M51.read_text())
    moment,cube=native["moment"],native["cube"]
    old=json.loads((PRIOR/"gate.json").read_text())
    assert digest(M51)==old["previous_DEV_admission_manifest_sha256"]
    assert LOCAL.stat().st_size==moment["compressed_object_size_bytes"]
    assert digest(LOCAL)==COMMITTED_COMPRESSED_SHA
    header_bytes=(PRIOR/"moment.header").read_bytes()
    assert digest(PRIOR/"moment.header")==moment["clean_header_sha256"]
    assert digest(PRIOR/"cube.header")==cube["clean_header_sha256"]
    with LOCAL.open("rb") as stream:
        prefix=stream.read(moment["compressed_prefix_bytes_requested"])
    extractor=zlib.decompressobj(wbits=31)
    decoded=extractor.decompress(prefix,moment["header_bytes"])
    assert decoded==header_bytes and len(decoded)==moment["header_bytes"]
    assert any(decoded[k:k+8].strip()==b"END" for k in range(0,len(decoded),80))
    map_header=Header.fromstring(decoded.decode("ascii"))
    cube_header=Header.fromstring((PRIOR/"cube.header").read_text())
    map_wcs=WCS(map_header,naxis=2)
    cube_wcs=WCS(cube_header,naxis=2)
    assert map_wcs.wcs.compare(cube_wcs.wcs,tolerance=1e-10)
    nx,ny=[map_header[k] for k in ("NAXIS1","NAXIS2")]
    assert (nx,ny)==(935,601)
    assert (cube_header["NAXIS3"],cube_header["NAXIS4"])==(120,1)
    assert map_header["BITPIX"]==-32 and cube_header["BITPIX"]==32
    m51=SkyCoord(*prior["centre_icrs_deg"],unit="deg")
    x=np.linspace(-.5,nx-.5,4097)
    y=np.linspace(-.5,ny-.5,4097)
    sky=map_wcs.pixel_to_world(np.r_[x,x,np.full_like(y,-.5),np.full_like(y,nx-.5)],
             np.r_[np.full_like(x,-.5),np.full_like(x,ny-.5),y,y]).icrs
    native_radius=float(m51.separation(sky).arcsec.max())
    padded_radius=old["archive"]["published_spatial_grid_conservative_cap_arcsec_from_M51_centre"]
    assert native_radius+1 < padded_radius < prior["full_sings_envelope_radius_arcsec"]
    # Fig. 3 ticks 49–55s / 30–50arcsec; bracket Fig.4 adjacent wider tick set, conservatively.
    bounds=(SkyCoord("13:29:47","+47:12:22",unit=("hourangle","deg"),frame="fk5"),
            SkyCoord("13:29:57","+47:12:55",unit=("hourangle","deg"),frame="fk5"))
    region=SkyCoord("13:29:52","+47:12:38.5",unit=("hourangle","deg"),frame="fk5").icrs
    corners=SkyCoord(ra=[q.ra for q in bounds],dec=[q.dec for q in bounds],frame="fk5").icrs
    offset=corners.transform_to(region.skyoffset_frame())
    lo=np.floor([min(offset.lon.wrap_at("180d").arcsec),min(offset.lat.arcsec)])
    hi=np.ceil([max(offset.lon.wrap_at("180d").arcsec),max(offset.lat.arcsec)])
    arc_pc=8.58e6*np.deg2rad(1./3600.)
    pad=3*220./arc_pc
    core=extent(box(region,lo,hi),map_wcs,m51,nx,ny)
    padded=extent(box(region,lo-pad,hi+pad),map_wcs,m51,nx,ny)
    assert core["min_source_boundary_px"]>0 and padded["min_source_boundary_px"]>0
    radii={"full_release_guarded":padded_radius,"figure_core":core["max_policy_envelope_arcsec"],
           "figure_with_common_beam_padding":padded["max_policy_envelope_arcsec"]}
    assert max(radii.values())<=padded_radius
    split={k:verify_manifest(ARCH/k,v,m51,radii,prior["alias_regex"])
           for k,v in prior["split_checks"].items()}
    # Published PAWS moment is classic gzip. Native section bytes describe RAM/output, not transfer size.
    full_payload=4*nx*ny
    fits_block=lambda bytes: int(np.ceil(bytes/2880))*2880
    for a in (core,padded):
        a["normalized_minimum_FITS_bytes_for_float32_primary_with_5760B_header"]=5760+fits_block(a["bytes_sole_plane_float32"])
        a["coalesced_uncompressed_row_span_bytes_in_parent"]=4*((a["pixel_dims_xy"][1]-1)*nx+a["pixel_dims_xy"][0])
    channels=25 # candidate exploratory bound |v_offset| <= 60 km/s, if scientifically and product authorized
    payload={"mask_or_sensitivity_planes":0,
            "moment_local_compressed_verified_bytes":LOCAL.stat().st_size,
            "moment_full_array_float32_bytes":full_payload,
            "moment_full_minimum_aligned_FITS_bytes":moment["header_bytes"]+fits_block(full_payload),
            "cube_published_compressed_bytes":cube["compressed_object_size_bytes"],
            "cube_full_stored_int32_data_bytes":full_payload*cube_header["NAXIS3"],
            "cube_padded_native_box_one_stored_channel_bytes":padded["bytes_sole_plane_float32"],
            "cube_padded_native_box_25_channel_estimated_subarray_bytes":padded["bytes_sole_plane_float32"]*channels,
            "cube_padded_native_box_120_channel_estimated_subarray_bytes":padded["bytes_sole_plane_float32"]*120,
            "metadata_decompressed_bytes":len(decoded),
            "metadata_local_gzip_prefix_bytes_requested":len(prefix),
            "new_network_payload_bytes":0,
            "download_scope_if_no_server_cutout":"The source is classic gzip. Spatial subset size is storage, not a partial HTTP transport guarantee."}
    h_native={k:map_header.get(k) for k in ("OBJECT","BUNIT","BMAJ","BMIN","BPA","BSCALE","BZERO","BLANK","ORIGIN","DATE","DATE-OBS","EQUINOX")}
    h_spectral={k:cube_header.get(k) for k in ("CTYPE3","CRPIX3","CRVAL3","CDELT3","CUNIT3","VELREF","RESTFREQ","BUNIT","BSCALE","BZERO","BLANK")}
    def card_safe(x):
        return str(x) if not isinstance(x,(int,float,bool,type(None))) else x
    h_native={k:card_safe(v) for k,v in h_native.items()}
    h_spectral={k:card_safe(v) for k,v in h_spectral.items()}
    out={"release_date":"2013-04-08 (first release notes)","product_urls":{"moment":moment["url"],"cube":cube["url"],"official_note":READ_ME,"source_label_figure":LABEL_SOURCE},
         "local_compressed_sha256":digest(LOCAL),"verified_local_fits_header_sha256":sha256(decoded).hexdigest(),
         "cube_saved_header_sha256":cube["clean_header_sha256"],"source_map_header":h_native,"cube_spectral_header":h_spectral,
         "same_spatial_WCS_for_archived_header_pair":True,
         "footprint_source":"Published Fig. 3/4 axis labels and conservative predeclared box, not registered contour vectors.",
         "figure_icrs_centre_deg":[region.ra.deg,region.dec.deg],
         "figure_core_offsets_arcsec":[lo.tolist(),hi.tolist()],"one_side_beam_padding_arcsec":pad,
         "full_source_exact_outer_radius_arcsec":native_radius,"full_source_screened_outer_radius_arcsec":padded_radius,
         "figure_core":core,"figure_with_common_beam_padding":padded,
         "partition":split,"payload":payload,"verified_valid_science_footprint":False,
         "science_array_values_read":0,
         "scope":"Header metadata admission only; no new science-array decoding and no new archive downloads."}
    (OUT/"admission.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"core":core,"padded":padded,"split":split,"payload":payload},indent=2))


if __name__=="__main__":
    main()
