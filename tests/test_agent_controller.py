"""Portable task continuation and local ownership checks."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools.realism_loop.agent_controller import graph, load_registry

ROOT = Path(__file__).resolve().parents[1]


def controller(state: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tools.realism_loop.agent_controller", "--state", str(state), *args],
        cwd=ROOT, capture_output=True, text=True,
    )


def test_live_registry_resolves_roles_and_workflows():
    roles, workflows, capabilities = load_registry(ROOT)
    assert {"implementation", "independent-code-review", "blind-judge"} <= roles.keys()
    assert "independent" in capabilities
    assert "record-and-continue" in workflows["optimisation"]


def test_unknown_dependencies_and_cycles_are_rejected():
    with pytest.raises(ValueError, match="Unknown dependencies"):
        graph([{"id": "one", "after": ["missing"]}])
    with pytest.raises(ValueError, match="cycle"):
        graph([{"id": "one", "after": ["two"]}, {"id": "two", "after": ["one"]}])


def test_independent_processes_continue_owned_tasks(tmp_path):
    state = tmp_path / "state.json"
    start = controller(state, "next")
    assert start.returncode == 0
    assert "review-merger-evidence" not in {task["id"] for task in json.loads(start.stdout)}
    assert controller(state, "claim", "render-merger-continuity", "--owner", "run-a").returncode == 0
    denied = controller(state, "finish", "render-merger-continuity", "--owner", "run-b", "--status", "done")
    assert denied.returncode != 0
    finished = controller(state, "finish", "render-merger-continuity", "--owner", "run-a", "--status", "done")
    assert finished.returncode == 0
    resumed = controller(state, "next", "--capability", "source-read")
    tasks = {task["id"]: task for task in json.loads(resumed.stdout)}
    assert "review-merger-evidence" in tasks
    assert "independent" in tasks["review-merger-evidence"]["missing_capabilities"]


def test_concurrent_claims_have_one_owner(tmp_path):
    state = tmp_path / "state.json"
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(
            lambda owner: controller(state, "claim", "render-merger-continuity", "--owner", owner),
            ("run-a", "run-b"),
        ))
    assert sorted(result.returncode for result in results) == [0, 2]
    tasks = json.loads(state.read_text())["tasks"]
    assert tasks[0]["owner"] in ("run-a", "run-b")
    assert tasks[0]["status"] == "running"
