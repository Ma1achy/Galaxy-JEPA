# EXP-0298 · Fixed physical collar at finer detector sampling

The preregistered 1344² observation keeps the original physical aperture and camera and triples radial offsets in pixel units. The corrected projection uses texel centres and preserves all 404 original directions. The stored physical projection independently reproduces the original centre. The 448² replay still has only 81 valid collar directions after masking. The later sealed run measured all 404 directions at the original physical collar.

The corrected detector centre is (662.80299, 1214.67654). At the fixed native tile cap, the worst-case 1344² request fits the previously recorded arena on the same adapter. The adapter accepted the fixed detector and tile arena. The sole pressured tile lay outside every measurement window. The earlier incorrect projection remains in the packet as a negative preflight. [Protocol](PREREGISTRATION.md) · [Texel-centre correction](PIXEL_CENTER_CORRECTION.md)

## Native measurement and independent checks

Eight frames passed the exact replay gate. In the fixed 96² crop, both emitter relocation comparisons preserved every accumulated optical depth and RGB transmittance word. At the collar, dust relocation increased pooled V-band optical depth contrast by 1.379 and decreased transmittance contrast across all three bands. The dust-only intensity shift varies across sectors. Emitter-only darkens the fixed collar contrast across the five sampled sectors. A common stretch shows a broadened luminous centre with relocated dust, while the fixed collar and its shoulders capture distinct spatial changes. The first midpoint remains dust-dominated, and moving emitters still strengthens the outer trough at 3× sampling. [Native results](NATIVE_RESULTS.md) · [Contact sheet](native-collar.png)

The exploratory superposition check adds the two separate arm changes in linear intensity before recomputing the collar statistic. It predicts the F657N pooled combined contrast within 0.0032 log units, despite a 28.3% relative L1 error across the fixed F657N samples and 12 nonpositive predictions. The pooled interaction therefore has limited power to distinguish transport mechanisms. Holding the legacy floor fixed, the combined arm brightens the central-ring and inner-shoulder samples while dimming the outer shoulder in all three bands. F657N is a mixed band. The actual result validates the held experiment and leaves the accepted renderer unchanged. [Exploratory replay](collar-superposition.json)

The exact source and readback packets are retained in the ignored Iteration 16 evidence directory under `EXP-0298/`. The tracked frame manifest copies `capture/result.json`. Running `python analyse.py /path/to/EXP-0298/capture` reproduces the primary fixed-window measurement.

The tracked launcher log has trailing whitespace normalized. The original packet checksum applies to the exact log in the ignored evidence directory.
