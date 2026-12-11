# EXP-0298 · Fixed physical collar at finer detector sampling

The preregistered 1344² observation keeps the original physical aperture and camera and triples radial offsets in pixel units. The corrected projection uses texel centres and preserves all 404 original directions. The stored physical projection independently reproduces the original centre. The 448² replay still has only 81 valid collar directions after masking. The new view has no measured coverage and no GPU execution.

The corrected detector centre is (662.80299, 1214.67654). At the fixed native tile cap, the worst-case 1344² request fits the previously recorded arena on the same adapter. The 1344² render still needs live adapter and local-pressure checks. The earlier incorrect projection remains in the packet as a negative preflight. [Protocol](PREREGISTRATION.md) · [Texel-centre correction](PIXEL_CENTER_CORRECTION.md)
