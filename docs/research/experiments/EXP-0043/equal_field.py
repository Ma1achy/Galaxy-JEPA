"""Check actual legacy and candidate Mode B outputs on matching native fields."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from tools.realism_loop import forward_model as live

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('legacy', type=Path, help='Pre-change forward model in its original repository layout')
path = parser.parse_args().legacy
spec = importlib.util.spec_from_file_location('legacy_forward_model', path)
legacy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = legacy
spec.loader.exec_module(legacy)

rng = np.random.default_rng(821)
report = []
for survey_id, size in [
    ('hst_archival',384), ('sdss_dr17',384), ('roman_wfi',384),
    ('galex_gr6_7',384), ('hst_archival',512), ('sdss_dr17',256),
]:
    prof = legacy.SURVEY_PROFILES[survey_id]
    scale = prof.cutout_px * prof.pixel_scale_arcsec / size
    channels = len(prof.band_ids)
    scene = rng.random((channels, size, size), dtype=np.float32) * .08
    scene[:, size // 2 + 1, size // 2] += [5.0, 7.0, 9.0][:channels]
    scene[:, 1, size // 2] += 3
    before = legacy.apply_mode_b_forward_model(scene, scale, survey_id, rng=29)
    after = live.apply_mode_b_forward_model(scene, scale, survey_id, rng=29)
    report.append({
        'survey': survey_id, 'input_size':size, 'out_size':prof.cutout_px,
        'equals':bool(np.array_equal(before,after)),
        'sha_before':hashlib.sha256(before.tobytes()).hexdigest(),
        'sha_after':hashlib.sha256(after.tobytes()).hexdigest(),
        'max_abs_diff':float(abs(before-after).max()),
    })
print(json.dumps(report, indent=2))
assert all(item['equals'] for item in report)
