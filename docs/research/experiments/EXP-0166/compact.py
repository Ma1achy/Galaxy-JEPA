"""Print all cell counts and worst errors from the independent budget screen."""
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
for scope, policies in report["summary"].items():
    print(scope)
    for policy, targets in policies.items():
        for target, row in targets.items():
            highest = row["worst_all_six_case"]
            print(
                f"  {policy:<31} {target:<21} "
                f'{row["primary_cells_pass"]:>2}/{row["root_profile_cells"]:<2} primary, '
                f'{row["all_six_cells_pass"]:>2}/{row["root_profile_cells"]:<2} all-six, '
                f'{100 * row["worst_primary"]:>6.3f}/{100 * row["worst_all_six"]:>6.3f}% worst, '
                f'slot {highest["slot"]}, q8 {highest["q8_code"]}, '
                f'{highest["wavelength_um"]} um, '
                f'{len(row["failed_band_cases"])} failed band values'
            )
