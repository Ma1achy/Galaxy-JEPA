"""Bind local metadata qualification to the approved one-response receipt."""
from hashlib import file_digest, sha256
import json
import os
import sys
from pathlib import Path

from contract import BYTES, ROOT, URL, FIELDS, require
from qualify_header import qualify


def qualify_staged(quarantine: Path, supervisor_path: Path):
    supervisor_data = supervisor_path.read_bytes()
    transfer_data = (quarantine / "staging-receipt.json").read_bytes()
    supervisor = json.loads(supervisor_data)
    transfer = json.loads(transfer_data)
    archive = quarantine / "archive.fits"
    require(supervisor["accepted_as_local_archive"] is True and
            supervisor["quarantined_file"] == archive.name and supervisor["quarantined_file_bytes"] == BYTES and
            transfer["disposition"] == "complete_quarantine_only" and transfer["status"] == 200 and
            transfer["method"] == "GET" and transfer["exact_url"] == transfer["response_url"] == URL and
            all(transfer["headers"][key] == value for key, value in FIELDS.items()) and
            transfer["bytes_staged"] == BYTES and
            supervisor["approved_review"] == transfer["review_reference"] and
            supervisor["validated_envelope_monotonic_s"] == transfer["validated_envelope_monotonic_s"],
            "qualification missing matched accepted transport and supervisor receipts")
    require(not archive.is_symlink() and archive.stat().st_size == BYTES, "unexpected local archive scope")
    with archive.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    require(digest == transfer["archive_sha256"], "local archive hash differs from transport receipt")
    return {"archive_sha256": digest, "stage_receipt_sha256": sha256(transfer_data).hexdigest(),
            "supervisor_receipt_sha256": sha256(supervisor_data).hexdigest(), "qualification": qualify(archive)}


if __name__ == "__main__":
    quarantine = ROOT / "quarantine"
    output = quarantine / "metadata-qualification.json"
    try:
        result = qualify_staged(quarantine, ROOT / "supervisor-receipt.json")
    except (OSError, ValueError, KeyError, TypeError) as error:
        result = {"status": "metadata qualification rejected", "error_type": type(error).__name__,
                  "reason": str(error), "science_samples_interpreted": 0}
    # Receipt is committed without overwriting an existing record.
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(result, indent=2))
    sys.exit(int(result.get("status") == "metadata qualification rejected"))
