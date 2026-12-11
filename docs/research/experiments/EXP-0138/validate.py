"""Independent mixed-leaf interval fixture and coarsening budget invariants."""
import numpy as np

from adaptive import adaptive_bake, build_coarse_tables, measured_layout, trace_leaves
from finite_volume import RAD, trace

n=32
w=np.ones((n,n,n),dtype=np.uint8)
g=np.zeros((n,n,n,2),dtype=np.float16)
lo=(0,8,12)
sz=(8,4,2)
values=((2.0,1.0),(3.5,5.0),(8.0,2.0))
for i,a,b in zip(lo,sz,values):
    w[i:i+a,:a,:a]=a
    g[i:i+a,:a,:a]=b
g[21,1,1]=[1.5,2.5]
gain=np.array([0.125,0.75])
x0=-RAD+3*RAD/n
path=np.array([[0,x0,x0]])
dx=2*RAD/n
mass=(sum(a*np.array(b) for a,b in zip(sz,values))+g[21,1,1])*dx*gain
for d in ([-1.0,0,0],[1.0,0,0]):
    adaptive,nv,npay=trace_leaves(g,w,gain,path,d)
    dense,dv,_=trace(g,gain,path,d)
    np.testing.assert_allclose(adaptive[0],mass,atol=2e-13,rtol=0)
    np.testing.assert_allclose(dense,adaptive,atol=2e-13,rtol=0)
    assert nv[0]==21 and dv[0]==32 and npay[0]==4
assert measured_layout(g,w)["nonzero_leaves"]=={"8":1,"4":1,"2":1,"1":1}

# Different quantized values exercise the budget proof and conditional merging.
x=np.linspace(1,1.3,n,dtype=np.float16)
input_field=np.broadcast_to(x[:,None,None,None],(n,n,n,2)).copy()
mass=np.sum(input_field,axis=(0,1,2),dtype=np.float64)*dx**3
gain=1/mass
table=build_coarse_tables(input_field,gain)
for budget in (0,0.001,0.005):
    new,new_w,correction,meta=adaptive_bake(input_field,gain,table,budget,0.35)
    np.testing.assert_allclose(new.sum(axis=(0,1,2),dtype=np.float64)*dx**3*correction,1,rtol=0,atol=3e-16)
    assert np.all(np.array(meta["actual_band_integral_l1_after_f16"])<=budget+2e-14)
print("Known mixed-leaf path, storage counts, and quantized coarsening budget invariants pass.")
