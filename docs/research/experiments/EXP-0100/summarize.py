"""Summarize EXP-0100 in the two supported radial strata."""
import json
from pathlib import Path
import sys

def ranges(values):
    return [min(values), max(values)]

source = json.loads(Path(sys.argv[1]).read_text())
seeds = source['counts']
variants = next(iter(seeds.values()))['variants']
out = {}
for name in variants:
    cases = [(str(seed), trial) for seed, record in seeds.items() for trial in record['variants'][name]]
    arm = [r['counts']['6.0']['0.2']['arm'] for _, r in cases]
    side = [r['counts']['6.0']['0.2']['side'] for _, r in cases]
    width_delta = {
        'matched': [r['width_arcsec']['6.0']['matched'] - b['width_arcsec']['6.0']['matched']
                    for seed, r in cases for b in seeds[seed]['variants']['unchanged']
                    if b['range_arcsec'] == r['range_arcsec']],
        '6arcsec': [r['width_arcsec']['6.0']['6.0'] - b['width_arcsec']['6.0']['6.0']
                    for seed, r in cases for b in seeds[seed]['variants']['unchanged']
                    if b['range_arcsec'] == r['range_arcsec']],
    }
    out[name] = {
        'nominal_6arcsec_score0.20_arm_counts': sum(r['count'] for r in arm),
        'nominal_6arcsec_score0.20_side_counts': sum(r['count'] for r in side),
        'nominal_archive_arm_matches': sum(r['archive_matches']['recall_count'] for r in arm),
        'nominal_unchanged_proxy_arm_matches': sum(r['proxy_baseline_matches']['recall_count'] for r in arm),
        'nominal_arm_counts_by_seed_and_stratum': [[i, trial['range_arcsec'], r['count']]
                                                  for (i, trial), r in zip(cases, arm, strict=True)],
        'nominal_arm_density_range_by_stratum': [
            ranges([r['counts']['6.0']['0.2']['arm']['counts_per_primary_kpc']
                    for _, r in cases if tuple(r['range_arcsec']) == limits])
            for limits in ((65, 95), (95, 125))
        ],
        'nominal_arm_count_differences_range': ranges([r['count'] - r['baseline_count'] for r in arm]),
        'nominal_side_count_differences_range': ranges([r['count'] - r['baseline_count'] for r in side]),
        'nominal_count_paired_ci_strictly_negative': {
            key: sum(r['paired_delta_ci95'][1] < 0 for r in v)
            for key, v in [('arm', arm), ('side', side)]
        },
        'width_median_profile_delta_arcsec_range': {k: ranges(v) for k, v in width_delta.items()},
        'aggregate_arm_counts': {
            smooth: {cut: sum(r['counts'][smooth][cut]['arm']['count'] for _, r in cases)
                     for cut in cases[0][1]['counts'][smooth]}
            for smooth in cases[0][1]['counts']
        },
    }
print(json.dumps(out, indent=2, allow_nan=False))
