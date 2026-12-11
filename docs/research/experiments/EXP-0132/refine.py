"""Refine the detector integration and the voxel averaging cases selected after pilot."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from finite_volume import SCENES, DIRECTIONS, bake_brick, line_metrics, map_metrics, map_project, trace, volume_reference, verify_trace
from quadrature import source_witnesses
from ray_reference import evaluate_gl, gauss_setup, ray_origins

ROOT=Path(__file__).resolve().parent
table=np.load(ROOT/"turbulence.npy",mmap_mode='r')
verify_trace()
report=[]
maps={}
configs=((64,2),(96,2),(128,2))
ray_nodes=8192
ray_setup=gauss_setup(ray_nodes,True)
ref_power=21
for seed,scale in SCENES:
    source=next(r for r in source_witnesses() if r["galaxy_seed"]==seed)
    phase=source["phase_xyz"]
    mass, reference, morphology_gate=volume_reference(table,phase,scale,ref_power,32)
    ray_ref=[]
    for d in DIRECTIONS:
        origins,zmax,local_d=ray_origins(6,d)
        raw,*_=evaluate_gl(table,phase,scale,origins,local_d,zmax,ray_nodes,prepared=ray_setup)
        ray_ref.append((origins,local_d,raw/mass))
    experiments={}
    for n,s in configs:
        brick,gain,diagnostic=bake_brick(table,phase,scale,n,s)
        diagnostic["raw_intrinsic_flux_error"]=(np.array(diagnostic["volume_mass_before_normalization"])/mass-1).tolist()
        case=[]
        for j,d in enumerate(DIRECTIONS):
            coarse=map_project(brick,gain,d,32,4)
            image=map_project(brick,gain,d,32,8)
            compare=map_metrics(coarse,image)
            if max(compare["map_l1"])>0.0425:
                final=map_project(brick,gain,d,32,16)
                compare16=map_metrics(image,final)
                image=final
            else:
                compare16=None
            origins,local_d,rt=ray_ref[j]
            rs,ncross,nactive=trace(brick,gain,origins,local_d)
            case.append({"direction":d,"final_subpixels_per_side":16 if compare16 else 8,
                         "candidate_map":map_metrics(image,reference[j]),"candidate_ray":line_metrics(rs,rt),
                         "subpixel_4_to_8":compare,"subpixel_8_to_16":compare16,
                         "cell_accesses":{"mean":float(ncross.mean()),"p95":float(np.percentile(ncross,95)),
                                          "mean_nonempty":float(nactive.mean())}})
            if seed==628 and j==0:
                maps["reference"]=reference[j]
                maps[f"{n}_s{s**3}"]=image
        experiments[f"{n}_s{s**3}"]={"volume":diagnostic,"views":case}
    report.append({"source_seed":seed,"scale":scale,"reference_qmc_volume":mass.tolist(),
                   "reference_map_split":morphology_gate,"formats":experiments})
np.savez_compressed(ROOT/"refined-maps.npz",**maps)
print(json.dumps({"pinned_head":(ROOT/"source-head.txt").read_text().strip(),
                  "texture_raw_sha256":sha256(table.tobytes()).hexdigest(),
                  "reference_qmc_power":ref_power,"ray_nodes":ray_nodes,"cases":report},indent=2))
