# EXP-0319 · Reproducible DEV baseline seed schedule

**Decision.** Accept the versioned DEV seeding repair. A fresh quantitative morphology baseline remains an independent evaluation task.

The source-level audit found three sampling streams in the DEV runner derived from Python's process-salted hash of the galaxy category. Using the same program and global NumPy seed could still produce different physical scenes, detector noise and CNN training seeds after restarting Python. A separately authored source witness executed the exact expressions across different PYTHONHASHSEED processes with no data or GPU access. All 108 scene seeds, 108 detector seeds and nine CNN seeds changed between the two historical salt values tested.

The repair uses stable SHA-256-derived unsigned 32-bit values, with independent namespaces for scene, detector and CNN and a sample ordinal. All streams reproduced exactly across three process hash seeds in the same witness. The 225 generated values are unique within their tested stream schedules. The new output and protocol are separately versioned so the historical results are preserved. The change touches the DEV runner only and requires fresh comparability runs rather than reinterpreting the old FID values.

For a data-free replay, export `tools/realism_loop/run_dev_baseline.py` from `e97df668d830b2488d54606335f1f4c36e77221b` as `accepted.py` and from `16743eeab67d6de40795cf5279cb663e4837abd3` as `candidate.py` in a scratch directory. Run `python /path/to/verify-seeds.py` there and compare against [the measured proof](seed-proof.json). Wavelength, scene knobs, frozen camera paths and evaluation cutoffs are outside this change.
