# Frozen LeJEPA survey-scale DEV diagnostic

This pilot measures global optical observables in Regime A. See [scale-dependent supervision](SCALE_DEPENDENT_VALIDATION.md) for resolved and fine-scale evidence and [EXP-0010 and EXP-0012](EXPERIMENT_INDEX.md) for results. The [frozen goal](../realism_goal.md) governs prerequisites and excludes the encoder from the judge and pass/fail criteria.

The verified real-only C4 export is `c4_lejepa_d4`, step 101200, SHA-256 `a2f0df46ecc3031b1a0c1bf72bea70ecf42bd6dccfbcc670f81b439d40887906`. The CPU diagnostic uses 384-D penultimate mean features. Its exact pipeline is the original `AsinhStretch` and the frozen channel normalization from `configs/pretrain_v2.yaml`, followed by the same float16 cache round trip used during training. Supply 256² CHW calibrated SDSS `g,r,i` nanomaggies per pixel at 0.396 arcsec/pixel. A native display RGB composite is a separate product.

Confirm no Galaxy-JEPA training jobs are active using the available local process monitor. From the S0 worktree, use the project Python environment and paths from the approved DEV acquisition. The bank builder verifies the frozen manifest revision, both assignment functions, actual separation from frozen catalogue centres, native image checksums, and synthetic forward-product checksums. It opens only the approved pairs. The output and sidecar are local artifacts.

```sh
PYTHONPATH=src python -m tools.realism_loop.lejepa_dev_bank "$cohort/dev_sample_manifest.json" \
  --frozen-manifest datasets/splat_realism_bench/manifest.json \
  --synthetic "$cohort/synthetic_mode_b" --forward-manifest "$cohort/synthetic_photometry.json" \
  --checkpoint "$encoder" --config configs/pretrain_v2.yaml --out "$cohort/lejepa_c4_dev.npz"
python -m tools.realism_loop.lejepa_distribution_dev "$cohort/lejepa_c4_dev.npz" \
  --out "$cohort/lejepa_c4_discrepancy.json"
```

When changing only synthetic observing settings, `--observed-bank` reuses verified native feature rows if checkpoint, preprocessing, dataset and source hashes match. Keep raw FITS, synthetic products, manifests and output banks in the ignored evidence root. Measures work in the full embedding space. Sliced Wasserstein uses fixed projections, energy distance uses a weighted V-statistic and coverage uses a real leave-one-out radius. Paired empirical intervals are descriptive at 12 cases. A single nearest real neighbour for all synthetic cases can coexist with apparently high synthetic precision at a wide radius.

The pilot uses the same seeds for baseline, centered PSF, and centered PSF plus camera-size matching. Its persistent scene and generator are held fixed. The existing forward model has a measurable centering defect, and the centered comparison uses an isolated detector-overlap reference. It does not alter the frozen evaluator. Keep centered optics, measured light profiles, variance, foreground contamination and visual appearance as separate comparisons. Followup tests should include independent real-to-real controls and nuisance-matched fields.
