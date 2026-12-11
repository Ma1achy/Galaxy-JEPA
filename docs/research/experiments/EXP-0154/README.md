# EXP-0154 · Bounded occupancy mask for stellar shells

On the pinned [EXP-0137](../EXP-0137/README.md) shader, enumerate the seven seeded voxel populations and measure preliminary feasibility of an occupancy mask. The first mask uses the existing spawn guard with an outward-rounded threshold. The exploratory second mask also uses the CPU jittered voxel position and a ±0.002 expansion of the original radial support. It contains all retained geometry in the CPU arithmetic check. Runtime use of this narrower mask needs an independent cross-implementation error proof.

One seven-shell dense bitset uses 759,880 bytes including word padding for these camera grids. Across seeds 7, 628 and 941, the narrower mask leaves 7,927–7,983 marked cells. In 20,000 uniformly spaced test directions, the large target grid retains about 0.69 candidates per 27-cell neighborhood versus about 1.82–1.85 spawn-only. The foreground bright grid retains about 1.22–1.35 versus 3.48–3.94. These directions and neighborhoods are an upper-size exposure proxy. They differ from the fragment shader's actual footprint and say nothing directly about elapsed time, hardware cache or rendered parity.

## Replay

Run `python probe.py PATH_TO_EXP0137_CANDIDATE_SHADER PATH_TO_EXP0130_ORBIT_AUDIT > report.json` with NumPy. It verifies the seven exact site definitions and records source hashes. The decision is to benchmark a conservative spawn-only mask first, while preserving the original shader branch for the surviving cells. No renderer promotion or protected data access accompanied the sizing test.
