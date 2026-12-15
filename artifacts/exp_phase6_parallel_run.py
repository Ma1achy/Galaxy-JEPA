"""Phase 6 concurrent DAG runner (1 MPS slot + up to 2 CPU slots, 1 active job per encoder out_dir).

Reuses the exact manifest and state.json schema of ``artifacts/ladder_v2_run.py`` (leaving the
pinned sequential runner untouched). Runs independent encoders concurrently:
  * At most ``--max-mps`` (default 1) ``heavy == 'mps'`` entry at a time.
  * At most ``--max-cpu`` (default 2) ``heavy == 'cpu'`` entries at a time.
  * At most 1 active entry per ``out_dir`` (encoder), eliminating snapshot races.
  * Soft memory guard: before launching a 2nd/3rd concurrent job, checks macOS available
    RAM (free + inactive + speculative pages) >= ``--min-avail-gb`` (default 5.0 GB).

Usage:
    .venv/bin/python artifacts/exp_phase6_parallel_run.py --manifest docs/exp_v1/phase6_ladder_manifest.yaml --plan
    .venv/bin/python artifacts/_detach.py runs/exp_v1/phase6_ladder/logs/runner.log \
      --name phase6_parallel --stage '=== (\\S+)' -- \
      .venv/bin/python artifacts/exp_phase6_parallel_run.py --manifest docs/exp_v1/phase6_ladder_manifest.yaml
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ladder_v2_run as R  # noqa: E402


def _macos_avail_gb() -> float:
    """Return approximate available RAM in GB (free + inactive + speculative) on macOS."""
    if sys.platform != "darwin":
        return 16.0
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=3)
        m_ps = re.search(r"page size of (\d+) bytes", out)
        ps = int(m_ps.group(1)) if m_ps else 16384
        pages = 0
        for key in ("Pages free", "Pages inactive", "Pages speculative"):
            m = re.search(rf"{key}:\s+(\d+)\.", out)
            if m:
                pages += int(m.group(1))
        return (pages * ps) / (1024**3)
    except Exception:
        return 8.0


class ParallelRunner(R.Runner):
    def __init__(self, *args, max_mps: int = 1, max_cpu: int = 2, min_avail_gb: float = 5.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_mps = max_mps
        self.max_cpu = max_cpu
        self.min_avail_gb = min_avail_gb
        self.lock = threading.Lock()
        self.children: dict[str, int] = {}
        self.stop_event = threading.Event()

    def _signal_all_children(self, sig: int = signal.SIGTERM) -> None:
        with self.lock:
            pids = list(self.children.values())
        for pid in pids:
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                pass

    def _execute_one(self, idx: int, total: int, e: dict) -> tuple[str, str]:
        eid = e["id"]
        out_dir = R._abs(e["out_dir"])
        with self.lock:
            rec = self.state["entries"][eid]
            if rec["status"] == "running":
                self._cleanup_interrupted(e, rec)
            moved = self.check_pins(e)
            if moved:
                raise R.Stop(f"{eid}: pinned files moved since manifest generation: {moved}")
            out_dir.mkdir(parents=True, exist_ok=True)
            self.logs.mkdir(parents=True, exist_ok=True)
            before = R._snapshot(out_dir)
            rec.clear()
            rec.update({"status": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "pre": sorted(before)})
            self._save()
            print(f"=== [{idx}/{total}] START {eid} ({e['heavy']})", flush=True)

        t0, rc, rss = time.time(), 0, None
        log = self.logs / f"{eid}.log"
        if e["kind"] == "link":
            try:
                self._link(e, out_dir)
            except (FileNotFoundError, FileExistsError, StopIteration) as err:
                rc = 1
                log.write_text(f"link failed: {err}\n")
        else:
            env = self._env(e)
            with open(log, "w") as fh:
                fh.write(f"# {eid}\n# cmd: {' '.join(e['cmd'])}\n# env: {json.dumps(e.get('env', {}))}\n")
                fh.flush()
                proc = subprocess.Popen(
                    e["cmd"],
                    cwd=R.REPO,
                    env=env,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
                with self.lock:
                    self.children[eid] = proc.pid
                if self.stop_event.is_set():
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                _, status, usage = os.wait4(proc.pid, 0)
                with self.lock:
                    self.children.pop(eid, None)
                rc = os.waitstatus_to_exitcode(status)
                rss = usage.ru_maxrss / 2**20 if sys.platform == "darwin" else usage.ru_maxrss / 2**10

        wall_s = round(time.time() - t0, 1)
        with self.lock:
            rec = self.state["entries"][eid]
            if self.stop_event.is_set():
                self._cleanup_interrupted(e, rec)
                rec.clear()
                rec.update({"status": "pending", "interrupted": time.strftime("%Y-%m-%d %H:%M:%S"), "interrupted_wall_s": wall_s})
                self._save()
                print(f"=== [{idx}/{total}] PAUSED {eid} ({wall_s / 60:.1f} min)", flush=True)
                return eid, "paused"

            after = R._snapshot(out_dir)
            new_paths = sorted(p for p, st in after.items() if before.get(p) != st)
            missing = [x for x in e.get("expect", []) if not ((out_dir / x).exists() or (out_dir / x).is_symlink())]
            ok = (rc == 0) and (not missing)
            if ok:
                for p in new_paths:
                    self.state["files"][p] = [self._file_sha(Path(p)), eid]
            rec.clear()
            rec.update(
                {
                    "status": "done" if ok else "failed",
                    "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
                    "exit": rc,
                    "wall_s": wall_s,
                    "outputs": new_paths,
                    "log": str(log),
                    **({"peak_rss_mb": round(rss, 1)} if rss is not None else {}),
                    **({"missing": missing} if missing else {}),
                    "pins": dict(e["pins"]),
                }
            )
            self._save()
            self._log_row(eid, rec)
            rss_s = f"  rss {rss:,.0f} MB" if rss is not None else ""
            if ok:
                print(f"=== [{idx}/{total}] DONE {eid}  {wall_s / 60:.1f} min{rss_s}  outputs {len(new_paths)}", flush=True)
            else:
                print(f"=== [{idx}/{total}] FAILED {eid}  {wall_s / 60:.1f} min{rss_s}  exit {rc}  missing {missing}", flush=True)
            return eid, rec["status"]

    def run_parallel(self) -> int:
        def _sig(signum, _frame):
            print(f"parallel runner: signal {signum} — pausing active jobs cleanly", flush=True)
            self.stop_event.set()
            self._signal_all_children(signal.SIGTERM)

        signal.signal(signal.SIGTERM, _sig)
        signal.signal(signal.SIGINT, _sig)

        print(
            f"parallel runner: {len(self.entries)} entries, manifest {self.manifest_sha1[:12]}, "
            f"slots: mps={self.max_mps} cpu={self.max_cpu} (min_avail={self.min_avail_gb:.1f} GB)",
            flush=True,
        )
        print("verifying recorded outputs (full re-hash)…", flush=True)
        self.verify_files()

        idx_of = {e["id"]: k for k, e in enumerate(self.entries, start=1)}
        total = len(self.entries)
        active: dict[concurrent.futures.Future, dict] = {}
        active_dirs: set[str] = set()
        active_mps = 0
        active_cpu = 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_mps + self.max_cpu + 1) as pool:
            while not self.stop_event.is_set():
                # Collect completed futures
                done_futs = [f for f in active if f.done()]
                for f in done_futs:
                    e_done = active.pop(f)
                    active_dirs.discard(e_done["out_dir"])
                    if e_done["heavy"] == "mps":
                        active_mps -= 1
                    else:
                        active_cpu -= 1
                    f.result()

                # Cascade skipped(dep) for any pending entry whose dependency failed/skipped
                with self.lock:
                    changed_skip = False
                    for e in self.entries:
                        eid = e["id"]
                        if self.state["entries"][eid]["status"] != "pending":
                            continue
                        bad = [i for i in e["inputs"] if self.state["entries"][i]["status"] in ("failed", "skipped(dep)")]
                        if bad:
                            self.state["entries"][eid] = {"status": "skipped(dep)", "failed_dep": bad[0]}
                            changed_skip = True
                    if changed_skip:
                        self._save()

                # Find launchable entries
                launched = 0
                for e in self.entries:
                    if self.stop_event.is_set():
                        break
                    eid = e["id"]
                    with self.lock:
                        st = self.state["entries"][eid]["status"]
                        if st not in ("pending", "running"):
                            continue
                        if any(self.state["entries"][i]["status"] != "done" for i in e["inputs"]):
                            continue
                    if e["out_dir"] in active_dirs:
                        continue
                    is_mps = e["heavy"] == "mps"
                    if is_mps and active_mps >= self.max_mps:
                        continue
                    if (not is_mps) and active_cpu >= self.max_cpu:
                        continue
                    # RAM guard when launching 2nd+ concurrent job
                    if len(active) >= 1 and e["kind"] != "link":
                        avail = _macos_avail_gb()
                        if avail < self.min_avail_gb:
                            continue
                    fut = pool.submit(self._execute_one, idx_of[eid], total, e)
                    active[fut] = e
                    active_dirs.add(e["out_dir"])
                    if is_mps:
                        active_mps += 1
                    else:
                        active_cpu += 1
                    launched += 1

                if not active:
                    break
                time.sleep(1.0 if launched else 3.0)

            for f in list(active):
                f.result()

        with self.lock:
            counts: dict[str, int] = {}
            for rec in self.state["entries"].values():
                counts[rec["status"]] = counts.get(rec["status"], 0) + 1
        print(f"parallel runner finished: {counts}", flush=True)
        return 0 if counts.get("failed", 0) == 0 else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--max-mps", type=int, default=1)
    ap.add_argument("--max-cpu", type=int, default=2)
    ap.add_argument("--min-avail-gb", type=float, default=5.0)
    args = ap.parse_args()

    m_path = Path(args.manifest)
    state_path = m_path.with_name("state.json")
    runner = ParallelRunner(
        m_path,
        state_path,
        retry_failed=(),
        dry=False,
        max_mps=args.max_mps,
        max_cpu=args.max_cpu,
        min_avail_gb=args.min_avail_gb,
    )
    if args.plan:
        sys.exit(runner.plan())
    sys.exit(runner.run_parallel())


if __name__ == "__main__":
    main()
