# Realism loop state
Last updated: 2026-12-10 | Iteration: 1 | Last milestone: none

## Setup checklist (do these before any tuning, in order)
- [x] Research notes (one file per topic under docs/realism_research/)
- [ ] Reference library + manifest (DEV / HOLDOUT splits per category)
- [ ] Mode B forward model (per-survey PSF, pixel scale, noise, sky,
      stretch, format)
- [ ] Scale checkpoint camera paths S1–S6 (frozen once written)
- [ ] Quantitative metric suite
- [ ] Automated physics test suite
- [ ] Performance suite + baseline at S1–S6
- [ ] Blind judge harness (frozen prompt, metadata stripping, 2AFC)
- [ ] Approximations register (docs/realism_approximations.md)

## Baselines
_Pending setup completion (will record S1–S6 performance per pass, initial DEV/milestone quantitative metric distributions, and initial automated physics test results before any tuning)._

## Scorecard
| Feature / Category | Survey | Mode | Visual Severity (1–5) | Physics Verdict | Key Metrics Status | Fool Rate | 2AFC Acc | Real-vs-Fake CNN Acc | Current Threshold / Tier | Trend |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Spiral arms | SDSS / DECaLS / HST / JWST | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Bars, ansae, rings | SDSS / DECaLS / HST / JWST | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Bulges and ellipticals | SDSS / DECaLS / HST / JWST | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Dust lanes & volumetric dust (edge-on / inclined / face-on) | SDSS / DECaLS / HST / JWST | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Gas and nebulae (HII, DIG, HI) | HST / JWST / GALEX | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Star-forming regions | HST / JWST / GALEX / SDSS | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Foreground stars (PSF, halos, spikes, bleed) | SDSS / DECaLS / HST / JWST | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Other artefacts & background field | SDSS / DECaLS / HST / JWST | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Multi-band appearance (UV / Opt / NIR / MIR) | GALEX / SDSS / DECaLS / HST / JWST / Euclid | A & B | — | — | — | — | — | — | Tier 1 (≥33% / ≤75% / ≤85%) | — |
| Mergers / interactions | SDSS / DECaLS / HST | A & B | — | — | — | — | — | — | Reported separately (start Tier 1) | — |
| Shells and streams | DECaLS LSB / SDSS / Euclid | A & B | — | — | — | — | — | — | Reported separately (start Tier 1) | — |
| Strong lensing | SLACS / DECaLS / HST / Euclid | A & B | — | — | — | — | — | — | Reported separately (start Tier 1) | — |
| Interior views (S5) | Milky Way panoramas / 2MASS / Planck / HST nebulae | A | — | — | — | — | — | — | Visual + Physics review | — |

## Performance
Target: 60 FPS (`≤ 16.67 ms`) at `1920×1080` on Apple Silicon MacBook Chrome/WebGPU across all scale checkpoints `S1–S6` (hard floor: never `< 30 FPS` / `> 33.33 ms`).

| Checkpoint | Resolution | p50 Frame (ms) | p95 Frame (ms) | p99 Frame (ms) | CPU (ms) | GPU Splats/Cull/Sort (ms) | GPU Raster (ms) | GPU Volumetrics/Dust (ms) | GPU Compose (ms) | Budget Met (y/n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 Distant | 1920×1080 | — | — | — | — | — | — | — | — | — |
| S2 Galaxy-filling | 1920×1080 | — | — | — | — | — | — | — | — | — |
| S3 Arm-scale | 1920×1080 | — | — | — | — | — | — | — | — | — |
| S4 Complex-scale | 1920×1080 | — | — | — | — | — | — | — | — | — |
| S5 Interior | 1920×1080 | — | — | — | — | — | — | — | — | — |
| S6 Fly-through (S1↔S5) | 1920×1080 | — | — | — | — | — | — | — | — | — |

## Top open issues
_Preliminary theoretical/codebase candidates surfaced during Phase 1 research (to be verified against DEV references, automated physics tests, and S1–S6 1080p timestamps before tuning):_
1. **Volumetric high-$\tau$ step integration (`06_realtime_volumetrics.md`):** Linear $\Delta\tau_\lambda$ in-scattering factor instead of Hillaire (2015) closed-form $(1 - e^{-\Delta\tau_\lambda})$ can over-brighten high-$k_{\text{ext}}$ UV dust lanes near the $2175\,\text{\AA}$ bump.
2. **UV presentation palette & foreground star Wien suppression (`09_stellar_populations_and_dust_templates.md`):** `galex_uv` display mapping (`R = NUV`, `Q = 8.8`) and fixed-band foreground star colours risk leaking warm tan/yellow hues into UV views where old bulges and cool K/M field dwarfs should drop by $10^{-3}\text{--}10^{-6}$.
3. **Multi-phase DIG + extended H I & tidal-tail covariance stretching (`08_ism_physics_and_galaxy_dynamics.md`):** Spiral arms need thicker diffuse ionised gas (DIG, 25–45% of H$\alpha$, Zurita+00 / PHANGS-MUSE) + noise-driven Jeans clumping/gaps, and KDK merger tracers need strain-aligned anisotropic covariance to form smooth tidal ribbons rather than beads.
4. **Per-tile $t^*_{\text{tile}}$ depth key & off-CPU `lodWeight` evaluation (`03_splat_rasterisation_and_culling.md`, `04_webgpu_splat_viewers.md`):** Candidate optimisations if 1080p `S1–S6` profiling shows sort-order popping or CPU traversal $>2\,\text{ms}$.

## Judge tells
| Tell | First Seen | Frequency | Status | Fixed in Iteration |
| --- | --- | --- | --- | --- |
| _None yet (feedback judge begins after setup completion)_ | — | — | — | — |

## Next target
Complete Setup checklist item 2: **Reference library + manifest (DEV / HOLDOUT splits per category)** — build the reproducible, provenance-tracked calibrated survey cutout builder (`SDSS DR17`, `DESI Legacy Surveys DR10`, `HSC DR3`, `GALEX`, `HST`, `JWST`, `Euclid`, `2MASS/Planck` `S5` Milky Way & close-up nebulae) with $\ge 50$ frozen `HOLDOUT` cutouts per category where data allows and zero sky-coordinate overlap ($>120''$) between `DEV` and `HOLDOUT`.

## Decisions
_Decisions made autonomously during unattended operation (newest first):_
- _None yet._

## Blockers
| Blocker | First Seen | Retry Count | Status |
| --- | --- | --- | --- |
| _None_ | — | 0 | — |

## Iteration log
- **Iteration 1 (2026-12-10):** Completed Phase 1 Research notes (Setup checklist item 1), authoring 9 per-topic literature and open-source codebase surveys under `docs/realism_research/` (`01_splat_lod_and_hierarchy.md` through `09_stellar_populations_and_dust_templates.md`) with verified licences, reusable equations/techniques, adoption rationale, and concrete Phase 4 hypotheses. No engine code modified.
- **Iteration 0 (2026-12-10):** Initialised frozen goal specification (`docs/realism_goal.md`), working-memory state file (`docs/realism_state.md`), empty research directory (`docs/realism_research/`), and approximations register header (`docs/realism_approximations.md`). No engine code modified.

## Milestone log
_No milestones evaluated yet._
