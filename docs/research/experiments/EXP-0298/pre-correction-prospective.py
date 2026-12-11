"""Predeclare the doubled/expanded detector geometry without touching WebGPU."""
import json
from math import ceil
from pathlib import Path

import numpy as np

old=json.loads(Path("layout-448.json").read_text())
native_cap=33_554_432
tile_cap=4096
dim=16
center=np.asarray(old["screen_core"])
radii=np.asarray(old["radii_eq_px"])
full=[]
for K in [1,2,3,4]:
    size=448*K
    n=ceil(size/dim)**2
    pixels=size*size
    rows_256=ceil(size*16/256)*256
    # Exact inherited producer buffers. The transient linear texture and staging
    # can coexist with both foreground buffers and two half-size rgba16f targets.
    viewport=2*pixels*16+2*ceil(size/2)**2*8
    transient=pixels*16+rows_256*size
    crop_side=96
    crop_census=2*crop_side**2*16+n*20
    full.append({"detector_size":size,"subsampling_factor":K,"tile_count":n,
       "worst_screen_tile_words":n*tile_cap,"recorded_native_allocation_words":native_cap,
       "no_global_tile_scaling_by_count_upper_bound":n*tile_cap<=native_cap,
       "foreground_each_bytes":pixels*16,"viewport_planes_and_halves_bytes":viewport,
       "native_linear_texture_readback_bytes":transient,"small_crop_plus_census_bytes":crop_census,
       "metadata_bytes":n*20,"planar_raster_capture_bytes":pixels*12,
       "viewport_plus_transient_upper_bound_bytes":viewport+max(transient,crop_census)})
# Select 3× prospectively: maximum candidate integer factor whose worst
# screen-local capacities still fit the recorded native arena. This selection
# is based on resource geometry, not new pressure observations or outcomes.
s=next(row for row in full if row["subsampling_factor"]==3)
K=s["subsampling_factor"]
camera0=old["camera"]
camera={**camera0,"width":s["detector_size"],"height":s["detector_size"]}
np.testing.assert_allclose([camera["baseScale256"],camera["zoom"]],
    [camera0["baseScale256"],camera0["zoom"]],rtol=0,atol=0)
world_to_pixel_at_448=camera0["baseScale256"]*camera0["zoom"]*448/256
sky_center=K*center
side=96
crop={"x":int(np.floor(sky_center[0]))-side//2,"y":int(np.floor(sky_center[1]))-side//2,
      "width":side,"height":side}
R=np.array(old["rotation"]).reshape(3,3)[:2]
axes=np.array([old["gals"][0]["e1"],old["gals"][0]["e2"]]).T
M=R@axes
theta=np.linspace(0,2*np.pi,720,endpoint=False)
ray=np.column_stack([np.cos(theta),np.sin(theta)])@M.T
collar=radii[0]+np.array([-1,0,1])
shoulders=np.array([4.,5.,6.,11.,12.,13.])
footprint=sky_center+(K*np.r_[collar,shoulders])[:,None,None]*ray[None,:,:]
assert np.all(footprint[:,:,0]>=crop["x"]+1) and np.all(footprint[:,:,0]<=crop["x"]+side-2)
assert np.all(footprint[:,:,1]>=crop["y"]+1) and np.all(footprint[:,:,1]<=crop["y"]+side-2)
print(json.dumps({"selection":s,"alternatives":full,"camera":camera,"projected_core_new":sky_center.tolist(),
    "scene_aperture_h_R":float(radii[0]/world_to_pixel_at_448),
    "fixed_crop_for_collar_sidebands":crop,
    "windows":{"collar_radius_px":float(K*radii[0]),"collar_crest_px":(K*collar).tolist(),
      "collar_shoulders_px":(K*shoulders).tolist(),"first_midpoint_px":float(K*(radii[1]+radii[2])*.5),
      "outer_ring_px":float(K*radii[7]),"all_old_inner_rings_px":(K*radii[1:9]).tolist(),
      "target_reference_angular_samples":404},
    "upper_bound_note":"known pixel-dependent buffers only. Native entry arena and inherited scene resources excluded. Small optional transport crop plus census can follow after render buffers released.",
    "gpu_actions":0,"future_runs":0},indent=2))
