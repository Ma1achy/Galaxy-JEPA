from pathlib import Path
import json, math, sys

import numpy as np
from scipy.integrate import quad
from scipy.spatial.transform import Rotation
from scipy.special import ndtr

src = Path(sys.argv[1])
sys.path.insert(0, str(src))
import stock
from rotation import rotated_grid

root = json.loads((src / 'trilinear.json').read_text())
rot_errors = []
ray_data = []
cov_ref_resid = []
for case in root['finite_columns']:
    n = case['cells_per_axis']
    basis = Rotation.from_euler('y', case['rotation_degrees'], degrees=True).as_matrix()
    axes = np.array([0.23,0.12,0.07])
    cyc=[2,0,1]
    cycle_data = []
    for old,(a,b) in zip(case['encodings'],((axes,basis),(axes[cyc],basis[:,cyc]))):
        packed=np.zeros(16,dtype=np.float32)
        words=packed.view(np.uint32)
        words[3]=(5<<14)|(7<<8)|(1<<20)
        packed[4:7]=a
        packed[8:12]=Rotation.from_matrix(b).as_quat()
        words[14]=np.array([0.6,1.3],dtype='<f2').view('<u4')[0]
        fixture=stock.decode_raw_splat_buffer(packed.tobytes())
        actual=Rotation.from_quat(fixture.quat[0]).as_matrix()
        s=np.float64(fixture.scale[0])
        cov=actual @ np.diag(np.square(s)) @ actual.T
        inv=np.linalg.inv(cov)
        peak=float(fixture.tau_v0[0])/(math.sqrt(2*math.pi)*s.min())
        offsets = np.array([[0,.017,.019],[.016,0,.018],[.019,.018,0]])
        ref = np.array([quad(lambda t: peak*np.exp(-.5*((o+t*v)@inv@(o+t*v))),
                             -1,1,epsabs=1e-13,epsrel=1e-13)[0]
                        for o,v in zip(offsets,np.eye(3))])
        cov_ref_resid.extend(np.abs(ref-old['reference_columns']))
        columns={}
        for name,builder in (('stock',stock.build_3d_dust_extinction_grid),('rotated',rotated_grid)):
            grid,*spacing=builder(fixture,n,n,n,1,1)
            exact=[]
            for axis in range(3):
                o=offsets[axis]
                g=np.moveaxis(grid.astype(float),axis,0)
                cross=np.delete((o+1)/spacing-.5,axis)
                ii,jj=np.floor(cross).astype(int)
                f,h=cross-[ii,jj]
                col=((1-f)*(1-h)*g[:,ii,jj]+f*(1-h)*g[:,ii+1,jj]
                     +(1-f)*h*g[:,ii,jj+1]+f*h*g[:,ii+1,jj+1])
                sec=spacing[axis]*(col.sum()-.125*(col[0]+col[-1]))
                exact.append(sec)
            np.testing.assert_allclose(exact,old[name]['trilinear_columns'],rtol=0,atol=2e-9)
            columns[name]=exact
            if name=='rotated':
                rot_errors.append((n,float(np.mean(np.abs(exact/ref-1)))))
        cycle_data.append(columns)
    ray_data.append({'cells':n,'rot_deg':case['rotation_degrees'],'columns':cycle_data})

d=root['dust_emission']
tau=d['line_centre_tau_at_band']
series=lambda t: sum((-t)**i/(math.factorial(i)*(i+1)**2) for i in range(20))
mean=series(tau)
sigma=.12
second=series(2*tau)
analytic_se=math.sqrt((second-mean*mean)/32768)
# Infinite vs finite extinction box, retaining the unbounded photon generation.
# For rays inside the transverse box missing front/back opacity is <= 2*tau*Q(1/sigma).
# For the transverse tails bound the change by their union probability.
finite_box_absolute_bound=(4+2*tau)*float(ndtr(-1/sigma))
five_sigma_absolute_bound=(4+2*tau)*float(ndtr(-5))
print(json.dumps({
    'independent_covariance_max_abs_column_delta':float(max(cov_ref_resid)),
    'axis_ray_exact_piecewise_linear_columns':ray_data,
    'max_mean_trilinear_error_by_n':{n:max(err for ni,err in rot_errors if ni==n) for n in (64,128)},
    'analytic_series':mean,'analytic_series_minus_reference':mean-d['analytic_direct_fraction'],
    'analytic_per_replication_mc_std_error':analytic_se,
    'residuals_sigma':[(x-mean)/analytic_se for x in d['restored_direct_fractions']],
    'finite_box_absolute_escape_error_bound':finite_box_absolute_bound,
    'box_at_five_sigma_conservative_escape_error_bound':five_sigma_absolute_bound,
}, indent=2))
