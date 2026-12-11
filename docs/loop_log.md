# Loop log

One line per trial: date | sha | cell | hypothesis | key deltas (gain in real-vs-real noise units) | verdict. Kept trials also have a commit.

- 2026-12-11 | eaff11f | S2-spiral-isolated-sdss | field content on (viewer defaults) vs off; smoke of loop.py | no metric moved: renderer field ~4 nMgy/frame, far fainter than SDSS fields; stays on by policy | DROP
- 2026-12-11 | eaff11f | S2-spiral-isolated-sdss | deepFieldDensity 0.35 -> 2.5 | c4.energy_distance 49.2->47.8 (+0.2σ), c4.sliced_wasserstein 4.5->4.43 (+0.1σ) | DROP
- 2026-12-11 | eaff11f | S2-spiral-isolated-sdss | nFgStars 0 -> 8 (galaxy-scale test stars) | c4.energy_distance 49.2->44.4 (+0.6σ), c4.sliced_wasserstein 4.5->4.32 (+0.3σ), morph.g_r 0.294->0.331 (+0.2σ), morph.r50_arcsec 3.5->3.83 (+0.2σ) | DROP
- 2026-12-11 | eaff11f | S2-spiral-isolated-sdss | camera baseScale256 x1.45 (planted positive: discs too compact) | c4.energy_distance 49.2->37.7 (+1.5σ), c4.sliced_wasserstein 4.5->4.09 (+0.6σ), morph.r50_arcsec 3.5->4.74 (+0.6σ) | DROP
