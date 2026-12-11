"""Exercise complete local range decoding with fake WHT/CON buffers and metadata."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from audit_payloads import support_report

plan_file = Path(sys.argv[4])
plan = json.loads(plan_file.read_text())["exact_2d_plan"]
with TemporaryDirectory(prefix="orion-wht-con-manufactured-") as path:
    base = Path(path)
    receipts = []
    for line in plan["ranges"]:
        size = line["expected_content_length"]
        unit = bytes.fromhex("3f800000" if line["extension"] == "WHT" else "80000000")
        buf = unit * (size//4)
        (base/line["filename"]).write_bytes(buf)
        receipts.append({"filename":line["filename"],"status":206,"url":line["url"],
                         "etag":line["if_match"],"content_range":line["expected_content_range"],
                         "content_length":size,"content_encoding":"identity","redirected":False,
                         "sha256":sha256(buf).hexdigest()})
    receipt_path = base/"receipts.json"
    receipt_path.write_text(json.dumps(receipts))
    good = support_report(base,plan_file,receipt_path)
    assert good["eligible_continuation_coverage"]
    assert all(all(cuts) for cuts in good["all_variant_common_cut_complete"].values())
    # Zero all the manufactured MIRI context bytes to test a real coverage failure path.
    for line,receipt in zip(plan["ranges"],receipts):
        if line["band"] == "F770W" and line["extension"] == "CON":
            zeros = bytes(line["expected_content_length"])
            (base/line["filename"]).write_bytes(zeros)
            receipt["sha256"] = sha256(zeros).hexdigest()
    receipt_path.write_text(json.dumps(receipts))
    bad = support_report(base,plan_file,receipt_path)
    assert not bad["eligible_continuation_coverage"]
    assert not any(any(cuts) for cuts in bad["all_variant_common_cut_complete"].values())
print(json.dumps({"state":"manufactured local transfer payloads only",
                  "manufactured_payload_request_count":good["request_count"],
                  "manufactured_payload_bytes":good["bytes"],
                  "all_valid_fixture":good["all_variant_common_cut_complete"],
                  "zero_miri_con_fixture":bad["all_variant_common_cut_complete"]},indent=2))
