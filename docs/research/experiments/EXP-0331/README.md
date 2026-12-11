# EXP-0331 · Real-to-real LeJEPA half-split reference

All 462 registered splits use six approved DEV galaxies per arm. Median sliced Wasserstein is 2.144 for real to real, 4.191 for the archived synthetic baseline and 3.257 after angular-size matching. The matched-size condition improves both metrics in every split, but both remain above their corresponding real-to-real reference in every split. This supports size matching as a useful diagnostic control and leaves a morphology or observing-domain gap. Overlapping splits of a single 12-galaxy optical cohort provide no independent significance or parity test.

Replay the [registered comparison](PREREGISTRATION.md) with `python -m docs.research.experiments.EXP-0331.controls /path/to/approved/banks`. The [numeric result](results.json) identifies the cached bank hashes. No source images, model weights, or HOLDOUT were opened.

A separately spawned adjudicator independently checked complementary splits, the shares and the scope of the saved results. The adjudicator noted that the refined distribution overlaps the upper end of the pooled real range. The 100% comparisons refer to the matching split only. The script now pins the originally used projection count and seed explicitly.
