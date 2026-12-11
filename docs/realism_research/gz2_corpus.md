# Galaxy Zoo 2 (SDSS DR7 / DR17 Native FITS) Reference Corpus Notes

Last inspected (READ-ONLY): 2026-12-10
External SSD path: `/Volumes/X10 Pro/galaxy-jepa/raw/`
Authoritative loader & schema code: `src/galaxy_jepa/data/` (`sources.py`, `metadata.py`, `pull.py`, `splits.py`, `transforms.py`, `orchestrate.py`) and `configs/` (`pretrain_v2.yaml`, `probe.yaml`).

---

## 1. Read-Only Safety & Active-Training Constraints

1. **Strictly READ-ONLY**: Never write, move, rename, re-encode, or backfill any file or cache under `/Volumes/X10 Pro/`. Active Galaxy-JEPA runs consume this corpus directly.
2. **Low-I/O Subset Sampling**: Never scan all 230k/827k FITS files on `/Volumes/X10 Pro/` while a Galaxy-JEPA training run is active. Filter and stratify rows purely from `metadata.csv` in memory, then copy only small selected reference subsets (e.g. `30–60 DEV + 50 HOLDOUT` stamps per morphological class, `< 100 MB` total) into `datasets/reference_library/` with full provenance manifests.
3. **RAW Vote Fractions Only**: Debiased vote fractions (`*_debiased`) and clean-sample flags (`*_flag`) are **strictly forbidden** (redshift-debiased targets inject $z$ into morphological labels). `galaxy_jepa.data.metadata._DISQUALIFIED_VOTE_VARIANTS = ("debiased", "flag")` structurally excludes them from the corpus on disk.

---

## 2. Directory Layout on `/Volumes/X10 Pro/galaxy-jepa/`

- `/Volumes/X10 Pro/galaxy-jepa/raw/probe_v2/` — **Primary GZ2 Spectroscopic Reference Corpus (`zoo2MainSpecz`)**
  - `manifest.json`: `n = 230,349` galaxies (`data_snapshot = "manifest:2e054ad48f8c4fc1b5ecaad4de16ed2dea2f61c077c63b70fbd961efedda5656"`), deterministic `ORDER BY g.dr8objid` join across `zoo2MainSpecz AS g`, `PhotoObjAll AS p ON p.objID = g.dr8objid`, `Field AS f ON f.fieldID = p.fieldID`, and `SpecObj AS s ON s.specObjID = g.specobjid`.
  - `metadata.csv` (`125,322,625` bytes / `119.5 MB`, `132` columns): one row per galaxy keyed on 64-bit SDSS DR8/DR17 `object_id` (`dr8objid`), plus `dr7objid` and `specobjid`.
  - `<object_id>.fits`: `230,349` per-galaxy calibrated multi-band FITS cutouts (~30 GB total).
- `/Volumes/X10 Pro/galaxy-jepa/raw/pretrain_v2/` — **Unlabelled SDSS DR17 Pretraining Corpus**
  - `826,968` unlabelled `PhotoPrimary` galaxy stamps ($14.0 \le \text{modelMag}_r \le 19.0$, $5.0'' < R_{\text{Petro},r} \le 25.0''$), strictly disjoint from `probe_v2` via `splits.exclude_probe_from_pretrain`.
- `/Volumes/X10 Pro/galaxy-jepa/runs/`, `artifacts_out/`, `sciserver-work/` — Active/historical Galaxy-JEPA experiment outputs and caches (do not touch).

---

## 3. File Format, Bands, Cutout Framing, Pixel Scale & Stretch

1. **FITS Array Layout (`<object_id>.fits`)**:
   - Single Primary HDU (`SIMPLE = T`, `BITPIX = -32`, `NAXIS = 3`, `NAXIS1 = 256`, `NAXIS2 = 256`, `NAXIS3 = 3`), IEEE-754 big-endian `float32` (`>f4`), `786,432` payload bytes per stamp.
   - Shape: **`(3, 256, 256)` channels-first**, ordered **`(g, r, i)`**:
     - Channel `0`: **SDSS `g`** ($\lambda_{\text{eff}} = 0.4686\,\mu\text{m}$)
     - Channel `1`: **SDSS `r`** ($\lambda_{\text{eff}} = 0.6166\,\mu\text{m}$)
     - Channel `2`: **SDSS `i`** ($\lambda_{\text{eff}} = 0.7480\,\mu\text{m}$)
     - *(Note channel-order convention: FITS disk storage is `(g, r, i)` = short-to-long `[B, G, R]`, whereas our WebGPU `SURVEY_PRESETS.sdss_opt` orders `[R=sdss.i, G=sdss.r, B=sdss.g]`. Always map `R <- FITS[2] (i)`, `G <- FITS[1] (r)`, `B <- FITS[0] (g)` when forming RGB composites or comparing with `presentMode=0/2`!)*
2. **Radiometric Units**:
   - Calibrated linear **SDSS nanomaggies per `0.396″` pixel** (`1 nMgy = 3.631e-6 Jy`, AB zero-point `22.5 mag`), cut directly from sky-subtracted calibrated SDSS DR17 SAS `frame-{band}-{run:06d}-{camcol}-{field:04d}.fits.bz2` frames via `astropy.nddata.Cutout2D(..., size=256, mode="partial", fill_value=0.0)`.
3. **Pixel Scale & Framing Rule (CRITICAL Distinction vs Legacy GZ2 Grizzly JPEGs)**:
   - Unlike Willett et al. (2013) citizen-science web JPEGs (which zoomed each galaxy to `0.024 * petroR90_r` arcsec/px), **`probe_v2` FITS cutouts are NOT rescaled per galaxy**: every stamp is at the **fixed native SDSS pixel scale `0.396″/px`**, covering a fixed **`101.376″ × 101.376″` (`256 × 256 px`)** sky box centred on `(ra, dec)` (`sources.py:35, 130, 226`).
   - Apparent angular size in the stamp is directly $R_{\text{Petro,px}} = \text{petroRad\_r} / 0.396$. Galaxies with `petroRad_r > 25.0″` (`> 63.1 px` radius, wider than half-stamp) carry `petrorad_suspect = 1`.
   - Galaxy-JEPA's objective masking box (`configs/pretrain_v2.yaml:75`) uses half-width `2.5 * petroRad_r` (fallback `0.4 * 256 px` when missing).
4. **Canonical Stretch & Colour Mapping**:
   - **Linear / JEPA Tensor Space (`transforms.py:45-79`, `pretrain_v2.yaml:36, 46-64`)**:
     - Per-channel `AsinhStretch(q=4.0, flux_scale=(1.0, 1.0, 1.0))`: $y_c = \operatorname{arcsinh}(4.0\,x_c) / \operatorname{arcsinh}(4.0)$ on `(g, r, i)` nanomaggies.
     - Frozen `NormalisationFreeze` (`pretrain_v2`, 826,141 stamps): `mean = (0.00945965, 0.01631342, 0.02315848)`, `std = (0.08040294, 0.11002027, 0.14313120)` in `(g, r, i)` order.
   - **RGB Visual / Blind-Judge Display Space (Mode B SDSS Forward Model)**:
     - Both real `(3, 256, 256)` `(g, r, i)` FITS stamps and Mode B SDSS-degraded copies of Mode A splat renders MUST pass through the **identical** Lupton et al. (2004, PASP 116, 133) colour-preserving `(R=i, G=r, B=g)` asinh composite function (same per-band weights, softening $Q$, sky floor, bit depth, and lossless PNG output) so zero pipeline differences exist between real GZ2 cutouts and Mode B renders.

---

## 4. Metadata & RAW Vote Table (`probe_v2/metadata.csv`, 132 Columns)

### 4.1 Photometric, Astrometric & Spectroscopic Metadata (21 Columns)
- **Identifiers & Sky Position**: `object_id` (64-bit DR8/DR17 `objID`, FITS filename stem), `dr7objid`, `specobjid`, `ra`, `dec`, `run`, `camcol`, `field`, `rerun`.
- **Distance & Physical Scale**: `specz` (`SpecObj.z` spectroscopic redshift), `petroRad_r` ($r$-band Petrosian radius in arcsec), `petroRadErr_r`, `petrorad_suspect` (`1` iff `!(0 < petroRad_r <= 25.0)`).
- **Brightness, Seeing & Image SNR**: `modelMag_r`, `modelMagErr_r`, `snr_r` (`1.0857 / modelMagErr_r`, image-domain photometric SNR), `psfWidth_r` (`Field.psfWidth_r` $r$-band seeing PSF FWHM in arcsec — median $\sim 1.32'' = 3.33\text{ px}$).
- **Photometric Axis Ratios (Inclination Proxy)**:
  - `expAB_r`: SDSS 2D exponential disc fit minor-to-major axis ratio $(b/a)_{\text{exp},r} \in [0.05, 1.0]$ (primary inclination proxy for featured/spiral discs via Holmberg thick-disc relation $\cos^2 i = \frac{(b/a)^2 - q_0^2}{1 - q_0^2}$, $q_0 \approx 0.18$).
  - `deVAB_r`: SDSS 2D de Vaucouleurs profile fit axis ratio $(b/a)_{\text{deV},r}$ (primary ellipticity proxy for smooth ellipticals: $e = 1 - b/a$).

### 4.2 RAW GZ2 Decision-Tree Vote Columns (111 Columns + 2 Totals)
- Global denominators: `total_classifications`, `total_votes`.
- All **37 answers** across the **11 GZ2 tasks** (`t01_smooth_or_features` through `t11_arms_number`, Willett et al. 2013 Table 2), each stored purely in RAW form as `{_count, _fraction, _weighted_fraction}`:
  - `t01_smooth_or_features`: `a01_smooth`, `a02_features_or_disk`, `a03_star_or_artifact`
  - `t02_edgeon`: `a04_yes`, `a05_no`
  - `t03_bar`: `a06_bar`, `a07_no_bar`
  - `t04_spiral`: `a08_spiral`, `a09_no_spiral`
  - `t05_bulge_prominence`: `a10_no_bulge`, `a11_just_noticeable`, `a12_obvious`, `a13_dominant`
  - `t06_odd`: `a14_yes`, `a15_no`
  - `t07_rounded`: `a16_completely_round`, `a17_in_between`, `a18_cigar_shaped`
  - `t08_odd_feature`: `a19_ring`, `a20_lens_or_arc`, `a21_disturbed`, `a22_irregular`, `a23_other`, `a24_merger`, `a38_dust_lane`
  - `t09_bulge_shape` (edge-on): `a25_rounded`, `a26_boxy`, `a27_no_bulge`
  - `t10_arms_winding`: `a28_tight`, `a29_medium`, `a30_loose`
  - `t11_arms_number`: `a31_1`, `a32_2`, `a33_3`, `a34_4`, `a36_more_than_4`, `a37_cant_tell`
- **Important GZ2 Zero-Vote Encoding Note (`configs/probe.yaml:24-27`)**: Unreached downstream questions store literal `0.0` in `*_fraction`. Always compute per-question reach $N_{q} = \sum_{a \in q} \text{count}_{q,a}$ and require explicit minimum question vote count $N_q \ge N_{q,\min}$ (never treat $N_q = 0$ as a negative!).

---

## 5. Non-Overlapping Split Policy (`DEV` vs `HOLDOUT` vs Galaxy-JEPA Evaluation Firewall)

In `galaxy_jepa/data/orchestrate.py:112-128` and `configs/probe.yaml:11-12`, Galaxy-JEPA deterministically partitions `probe_v2` using `splits.assignment_unit(object_id, seed=0, salt="probe")` (SHA-256 of `"0:probe:<objID>"`) with ratios `[0.70, 0.15, 0.15]`:
- `u_probe in [0.00, 0.70)` $\to$ Galaxy-JEPA **probe `train`** (`~161,244` galaxies)
- `u_probe in [0.70, 0.85)` $\to$ Galaxy-JEPA **probe `val`** (`~34,552` galaxies — **OFF-LIMITS**)
- `u_probe in [0.85, 1.00)` $\to$ Galaxy-JEPA **probe `test`** (`~34,553` galaxies — **OFF-LIMITS**)

To guarantee **zero overlap with Galaxy-JEPA's `val` and `test` evaluation splits**:
1. Restrict all `s0-splats` GZ2 reference selection strictly to **`assignment_unit(object_id, seed=0, salt="probe") < 0.70`** (plus clean stamp criteria `petrorad_suspect == 0`, `t01_a03_star_or_artifact_fraction < 0.15`, `total_classifications >= 20`).
2. Partition eligible galaxies by `u_splat = assignment_unit(object_id, seed=1729, salt="s0_splats_gz2")`:
   - **`DEV` split** (`u_splat < 0.50`, `~80k` pool): accessible to visual critics, colour/profile calibration, and iterative tuning.
   - **`HOLDOUT` split** (`u_splat >= 0.50`, `~80k` pool, further sharded into rotation slices `0, 1, 2, 3` via `floor((u_splat - 0.50) * 8)`): **frozen**, never viewed during tuning, used strictly for milestone Mode B blind-judge tests and quantitative consistency gates.

---

## 6. Like-for-Like Morphological Reference Classes (RAW Vote Fractions + Minimum Reach)

All classes below require `petrorad_suspect == 0`, `14.0 <= modelMag_r <= 17.6`, `6.0 <= petroRad_r <= 22.0` (`15–55 px` radius in the `256×256` `0.396″/px` stamp), and `t01_a03_star_or_artifact_fraction < 0.10`:

| Class ID | Description | RAW Vote-Fraction & Reach Criteria | Photometric Conditioning (`PhotoObj`) |
| :--- | :--- | :--- | :--- |
| `gz2_smooth_round` | Round smooth elliptical | `N_t01 >= 25`, `a01_smooth >= 0.80`, `N_t07 >= 15`, `a16_completely_round >= 0.65` | Match `deVAB_r` ($> 0.80$), `petroRad_r`, `modelMag_r` |
| `gz2_smooth_cigar` | Elongated / lenticular smooth | `N_t01 >= 25`, `a01_smooth >= 0.75`, `N_t07 >= 15`, `a18_cigar_shaped >= 0.60` | Match `deVAB_r` ($0.30\text{–}0.60$), `petroRad_r` |
| `gz2_edgeon_boxy` | Edge-on disc with boxy/peanut bulge | `N_t02 >= 15`, `a04_yes >= 0.80`, `N_t09 >= 10`, `a26_boxy >= 0.50` | Match `expAB_r` ($< 0.30$), `a38_dust_lane` |
| `gz2_edgeon_rounded` | Edge-on disc with classical/rounded bulge | `N_t02 >= 15`, `a04_yes >= 0.80`, `N_t09 >= 12`, `a25_rounded >= 0.65` | Match `expAB_r` ($< 0.30$), `a38_dust_lane` |
| `gz2_grand_design_2arm` | Unbarred 2-arm grand-design spiral | `a02_features >= 0.75`, `a05_no >= 0.75`, `a07_no_bar >= 0.70`, `a08_spiral >= 0.80`, `N_t11 >= 15`, `a32_2 >= 0.75` | Sub-stratify by `t10` (`tight/medium/loose`) + `expAB_r` |
| `gz2_barred_2arm` | Strongly barred 2-arm spiral | `a02_features >= 0.75`, `a05_no >= 0.75`, `N_t03 >= 15`, `a06_bar >= 0.75`, `a08_spiral >= 0.75`, `a32_2 >= 0.65` | Sub-stratify by `t10` winding + `t05` bulge + `expAB_r` |
| `gz2_multi_arm` | Multi-arm / flocculent spiral (`3, 4, >4` arms) | `a02_features >= 0.75`, `a05_no >= 0.75`, `a08_spiral >= 0.75`, `N_t11 >= 15`, `a33_3 + a34_4 + a36_more_than_4 >= 0.65` | Match `expAB_r`, `petroRad_r`, `t05` bulge |
| `gz2_ringed` | Ringed disc / resonance ring galaxy | `N_t06 >= 15`, `a14_yes >= 0.50`, `N_t08 >= 10`, `a19_ring >= 0.55` | Match `expAB_r`, `a06_bar`, `petroRad_r` |
| `gz2_merger` | Interacting / merging system | `N_t06 >= 15`, `a14_yes >= 0.60`, `N_t08 >= 10`, `a24_merger >= 0.55` | Match `petroRad_r`, `modelMag_r`, `specz` |
| `gz2_dust_lane` | Prominent inclined/edge-on dust lane | `N_t08 >= 8`, `a38_dust_lane >= 0.50` | Match `expAB_r`, `petroRad_r`, `psfWidth_r` |

---

## 7. Reusable SDSS Forward Model (`Mode B` & Synthetic-Depth Degradation)

To match `probe_v2` `(3, 256, 256)` `(g, r, i)` nanomaggy FITS stamps cleanly without ever modifying Mode A:
1. Render **Mode A** linear calibrated flux (`presentMode = 2`, `bandIds = ['sdss.i', 'sdss.r', 'sdss.g']`) at oversampled native resolution (`e.g. 1024×1024`, `0.099″/px`, covering the exact `101.376″ × 101.376″` sky box with the rendered galaxy scaled to the matched `petroRad_r`, inclination $i(\text{expAB\_r})$, and `modelMag_r`).
2. On a **copy** of the linear `(g, r, i)` tensor:
   - Convolve each band with the SDSS 2.5m double-Gaussian + Kolmogorov atmospheric seeing PSF matched to the target stamp's `psfWidth_r` (scaling $\text{FWHM}_g / \text{FWHM}_r = (0.4686/0.6166)^{-0.2} = 1.056$, $\text{FWHM}_i / \text{FWHM}_r = 0.962$).
   - Integrate / area-downsample $4\times 4 \to 256\times 256$ (`0.396″/px`) with sub-pixel centroid jitter $\Delta x, \Delta y \in [-0.5, +0.5]\,\text{px}$.
   - Inject calibrated SDSS drift-scan sky + source Poisson shot noise in nanomaggies matched to `(snr_r, modelMag_r)` ($\sigma_{\text{sky},g,r,i} \approx (0.022, 0.032, 0.048)\,\text{nMgy/px}$ + source shot variance) and `165,000 e-` CCD full-well bleed on bright stars.
   - Output **both** `(3, 256, 256)` `float32` FITS (consumable directly by Galaxy-JEPA's `AsinhStretch(q=4.0) + Normalise` pipeline for CPU diagnostic embeddings and future synthetic-depth experiments!) and identical Lupton/asinh PNGs for Mode B visual critics and blind judges.
