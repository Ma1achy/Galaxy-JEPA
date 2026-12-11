"""Independent finite-volume path test on nonuniform half-float cells."""
import numpy as np
from finite_volume import RAD, trace, verify_trace

verify_trace()
n=32
dx=2*RAD/n
i,j,k=np.ogrid[:n,:n,:n]
weights = np.stack((0.25+0.5*i+0.125*j+0.0625*k,
                    4.0+0.5*i+0.25*j+0.03125*k),axis=-1).astype(np.float16)
centers = -RAD+dx*(np.arange(n)+0.5)
gain=np.array([0.375,1.25])
for d in (-1,1):
    x_axis,_count,_valid=trace(weights,gain,np.array([[0.0,centers[4],centers[17]]]),np.array([d,0.0,0.0]))
    y_axis,_count,_valid=trace(weights,gain,np.array([[centers[4],0.0,centers[17]]]),np.array([0.0,d,0.0]))
    z_axis,_count,_valid=trace(weights,gain,np.array([[centers[4],centers[17],0.0]]),np.array([0.0,0.0,d]))
    for answer,row in ((x_axis,weights[:,4,17,:]),(y_axis,weights[4,:,17,:]),(z_axis,weights[4,17,:,:])):
        np.testing.assert_allclose(answer[0],row.astype(float).sum(axis=0)*dx*gain,atol=5e-13,rtol=0)
print("Uniform cube chords and asymmetric two-band cell paths agree with independent exact integrals.")
