"""Produce compact held counts, pairwise gates, and immutable reporting metadata."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
report = json.loads((ROOT/'report.json').read_text())
summary = {k: report[k] for k in ('protocol_sha256','source_sha256','num_stamps','bounded_invariants','blank_background','oversampling','held_ground_truth')}
summary['held_conditions'] = []
comparison = [('single', 'smooth_diffuse'), ('association', 'same_covariance_diffuse'), ('association', 'blend')]
for entry in report['held_results']:
    cond = {name: entry[name] for name in ('nominal_flux','crowded','detection_threshold','blank_pair_aperture_correlation')}
    cond['scorers'] = {}
    for method, head in entry['scorers'].items():
        cond['scorers'][method] = {k: head[k] for k in ('training_detected','calibration_detected_by_class')}
        counts = {name:{**row['counts'], 'n':row['n'], 'correct_interval':row['wilson_95']['unique_and_correct'],
                 'wrong_interval':row['wilson_95']['unique_and_wrong']} for name,row in head['cases'].items()}
        cond['scorers'][method]['case_counts'] = counts
        cond['scorers'][method]['critical_pairwise_qualified'] = {
            ' vs '.join(pair):all(counts[c]['unique_and_correct']/counts[c]['n']>=.70 and counts[c]['unique_and_wrong']/counts[c]['n']<=.10 for c in pair)
            for pair in comparison}
    summary['held_conditions'].append(cond)
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
