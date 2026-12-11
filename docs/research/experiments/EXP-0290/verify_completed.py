"""Verify only an object approved by the EXP-0290 local promotion supervisor."""
import json
from pathlib import Path

from verify_bundle import HEAD, require, verify_archive

ROOT = Path(__file__).resolve().parent

def main():
    supervisor = json.loads((ROOT / 'supervisor-receipt.json').read_text())
    require(supervisor['accepted_as_local_archive'] and not supervisor['hard_deadline_reached']
            and supervisor['worker_exit'] == 0, 'supervisor never promoted a complete archive')
    quarantine = ROOT / 'quarantine'
    receipt = json.loads((quarantine / 'staging-receipt.json').read_text())
    require(receipt['disposition'] == 'complete_quarantine_only', 'staging receipt failed')
    result = verify_archive(quarantine / 'archive.zip', quarantine, HEAD['reported_total_bytes'])
    require(receipt['archive_sha256'] == result['archive_sha256']
            and receipt['bytes_staged'] == result['wire_bytes'], 'staged archive digest or count changed')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
