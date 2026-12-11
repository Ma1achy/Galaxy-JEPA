# EXP-0237 · Aligned historical GPU replay confirms the finite-column gap

The authorized isolated historical Rosse shader reproduced the CPU centre-order result. It preserved the projected ridge-rank pattern in both branches, while the fixed-order null exceeded the frozen 1% same-source finite transport tolerance. It does not qualify the historical result as a finite-column equivalent or promote a renderer change.

## Controls and outcome

The observer, registered sky cuts, nominal 0.30″ detector PSF, phase, packed sources and unit shared material are fixed by EXP-0235. The exact historical 3f2a2d7 raster and types from EXP-0223 were re-used. The original route-isolated headless Chrome wrapper was adapted only to bind the frozen multi-owner lists and capture complete raw RGBA emission and transmission outputs. Two browser contexts and separate Apple Metal-3 devices reproduced complete output hashes, including the A/A and recompiled restoration after both clear controls. Every buffer was copied back and independently matched its frozen SHA-256. No extinction atlas, alternate historical material, GPU scene generator, cull, LOD, or source scheduling enters this diagnostic.

The screen is the sole opacity owner in both branches, with zero RGB, and all 4,010 other records have opacity zero. Native τ matches the independent one-screen value to 2.46e−7 absolute, and native RGB transmission matches exp(−τ) to 1.52e−7. A twice-counted veil would differ from the measured transmission by up to 0.25. Zero-opacity controls preserve the original screen allocation, produce exactly τ=0 and unit RGB transmission, and agree between both branches to 3.17e−8 relative ROI L1. Floating point accumulation order accounts for the displayed tolerance rather than a bitwise clear-emission equality. Native clear and the separately packed CPU projected brightness agree within 9e−8 relative L1 at fixed sky coordinates.

| Same registered detector ROI | Depth crossover | Fixed-order null |
| --- | ---: | ---: |
| Native vs CPU implementation of the historical ordering | 9.54e−8 | 8.42e−8 |
| Native vs independent finite transport on the same packed emitters/veil | 0.6735% | 2.0269% |
| Native cut log upper/lower at x=0.0″, +0.5″ | −0.968, +0.968 | −1.112, −1.112 |
| Finite cut log upper/lower | −0.957, +0.957 | −1.069, −1.069 |

The inspected native-vs-finite.png shows matching dominant ridges in the shared stretch. The signed residual isolates the fixed-order null's localized extra lower-ridge intensity and corresponding upper-ridge deficit near x≈0.25″, where source depths approach the absorbing sheet. This is direct evidence of the expected centre-order error in this fixed manufactured geometry.

The nominal scope excludes off-axis and wavelength dependence, alternate texture materials, ordinary H II populations, GPU atlas sampling, full production end-to-end transfer and performance. This is a pure Gaussian optical diagnostic rather than an observed Orion comparison. EXP-0224's failed paired result remains in force.

## Reproduction

The eight complete emission/transmission planes are checksummed and held in the ignored Splat worktree directory recorded in custody.json. The SHA record covers the figure, native output hashes and compact result. Run replay.sh with the Galaxy-JEPA root, worktree, CPU EXP-0235 package and optional ignored native plane directory to reproduce the numeric result without a GPU. The EXP-0235 replay can reconstruct exact projected buffer binaries and its independent finite detector images. Using freeze.py with the extracted EXP-0223 archive reconstructs the preflight inputs, with checked source and buffer hashes. A repeat invocation of the native wrapper requires separate GPU authorization. The session's GPU was released after readback.

Offline replay accepts the retained raw plane directory as its third argument and an optional manufactured input directory as its fourth. Its default is `manufactured-inputs` under the raw plane directory. Regenerate those arrays with EXP-0235's `transfer.py` rather than relying on an extracted working copy.
