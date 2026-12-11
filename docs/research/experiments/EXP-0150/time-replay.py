"""Emplace deterministic stdout and record wall and combined user/system CPU time."""
from pathlib import Path
import json
import os
import resource
import subprocess
import sys
import time

out,runtime,*command=sys.argv[1:]
initial=resource.getrusage(resource.RUSAGE_CHILDREN)
start=time.monotonic()
with open(out,"wb") as f:
    subprocess.run(command,stdout=f,check=True,env={**os.environ,"OPENBLAS_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"})
total=time.monotonic()-start
usage=resource.getrusage(resource.RUSAGE_CHILDREN)
Path(runtime).write_text(json.dumps({"wall_seconds":total,"user_cpu_seconds":usage.ru_utime-initial.ru_utime,
  "system_cpu_seconds":usage.ru_stime-initial.ru_stime,"child_max_resident_bytes_macos":usage.ru_maxrss,
  "command":command},indent=2)+"\n")
