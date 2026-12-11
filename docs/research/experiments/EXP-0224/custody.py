"""Preserve verified SCI/ERR bytes in an already ignored worktree directory."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

source = Path(__file__).resolve().parent
worktree = Path(sys.argv[1]).resolve()
relative = Path("datasets/splat_realism_bench/iteration16_takeover/exp0224-orion-df2-sci-err")
acq = json.loads((source/"acquisition.json").read_text())
receipt_bytes = (source/"receipts.json").read_bytes()
receipts = json.loads(receipt_bytes)
assert len(receipts)==acq["received_verified_ranges"]==422
assert sum(row["content_length"] for row in receipts)==143904
subprocess.run(["git","-C",str(worktree),"check-ignore","-q",str(relative/"ranges/F212N-SCI-000.bin")],check=True)

target = worktree/relative
target.mkdir(parents=True,exist_ok=True)
raw_dest = target/"ranges"
raw_dest.mkdir(exist_ok=True)
for row in receipts:
    name = row["filename"]
    assert re.fullmatch(r"F(212N|210M|770W)-(SCI|ERR)-[0-9]{3}\.bin",name)
    data = (source/"local-raw"/name).read_bytes()
    assert len(data)==row["content_length"] and sha256(data).hexdigest()==row["sha256"]
    output = raw_dest/name
    if output.exists():
        assert not output.is_symlink() and output.read_bytes()==data
    else:
        with output.open("xb") as file:
            file.write(data)
    assert sha256(output.read_bytes()).hexdigest()==row["sha256"]
dest_manifest = target/"raw.sha256"
manifest = "".join(f"{row['sha256']}  ranges/{row['filename']}\n" for row in sorted(receipts,key=lambda r:r["filename"]))
dest_manifest.write_text(manifest)
print(json.dumps({"local_ignored_worktree_relative_directory":str(relative),"raw_range_subdirectory":"ranges",
                  "raw_sha256_manifest":dest_manifest.name,"raw_sha256_manifest_sha256":sha256(manifest.encode()).hexdigest(),
                  "receipts_sha256":sha256(receipt_bytes).hexdigest(),"verified_payload_count":len(receipts),"bytes":143904},indent=2))
