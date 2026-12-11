"""Portable task continuation and local ownership checks."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools.realism_loop.agent_controller import graph, load_registry, main, ready_tasks, sync_state

ROOT = Path(__file__).resolve().parents[1]


def controller(state: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tools.realism_loop.agent_controller", "--state", str(state), *args],
        cwd=ROOT, capture_output=True, text=True,
    )



@pytest.fixture
def task_state(tmp_path):
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "version": 1, "iteration": 1, "workflow": "optimisation", "step": "run-ablation",
        "baseline_commit": "0" * 40, "experiment": "EXP-1111",
        "tasks": [
            {"id": "render-merger-continuity", "role": "implementation",
             "status": "pending", "action": "Replay the fixture"},
            {"id": "review-merger-evidence", "role": "adjudication",
             "status": "pending", "after": ["render-merger-continuity"], "action": "Inspect the fixture"},
        ],
    }))
    return state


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


def test_independent_processes_continue_owned_tasks(task_state):
    state = task_state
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


def test_concurrent_claims_have_one_owner(task_state):
    state = task_state
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(
            lambda owner: controller(state, "claim", "render-merger-continuity", "--owner", owner),
            ("run-a", "run-b"),
        ))
    assert sorted(result.returncode for result in results) == [0, 2]
    tasks = json.loads(state.read_text())["tasks"]
    assert tasks[0]["owner"] in ("run-a", "run-b")
    assert tasks[0]["status"] == "running"


def test_blocked_task_recovers_only_with_explicit_reopen_reason(task_state):
    state = task_state
    task = "render-merger-continuity"
    assert controller(state, "reopen", task, "--reason", "too early").returncode != 0
    assert controller(state, "claim", task, "--owner", "run-a").returncode == 0
    assert controller(state, "finish", task, "--owner", "run-a", "--status", "blocked").returncode == 0
    assert controller(state, "claim", task, "--owner", "run-b").returncode != 0
    assert controller(state, "reopen", task, "--reason", "GPU restored").returncode == 0
    assert controller(state, "claim", task, "--owner", "run-b").returncode == 0
    assert json.loads(state.read_text())["tasks"][0]["metadata"]["reopened_reason"] == "GPU restored"


def test_sync_recovers_new_portable_task_without_releasing_owner(task_state):
    portable = json.loads(task_state.read_text())
    local = deepcopy(portable)
    local["tasks"][0].update(status="running", owner="run-a", metadata={"trace": "local"})
    portable["experiment"] = "EXP-1112"
    portable["tasks"][0]["artifacts"] = ["research/evidence.json"]
    portable["tasks"][0]["metadata"] = {"source": "tracked"}
    portable["tasks"].append({
        "id": "run-observation-check", "role": "implementation",
        "status": "pending", "action": "Check the new observation",
    })
    refreshed = sync_state(portable, local)
    assert refreshed["experiment"] == "EXP-1112"
    assert refreshed["tasks"][0] == {
        **portable["tasks"][0],
        "status": "running", "owner": "run-a", "metadata": {"source": "tracked", "trace": "local"},
    }
    assert [task["id"] for task in ready_tasks(refreshed)] == ["run-observation-check"]


def test_sync_honours_portable_completion_and_refuses_conflicting_claim(task_state):
    portable = json.loads(task_state.read_text())
    local = deepcopy(portable)
    local["tasks"][0].update(status="blocked")
    portable["tasks"][0]["status"] = "done"
    assert [task["id"] for task in ready_tasks(sync_state(portable, local))] == [
        "review-merger-evidence",
    ]
    local["tasks"][0].update(status="running", owner="run-a")
    with pytest.raises(ValueError, match="Resolve the active local claim"):
        sync_state(portable, local)
    portable["tasks"][0]["status"] = "pending"
    portable["baseline_commit"] = "3" * 40
    with pytest.raises(ValueError, match="Resolve the active local claim"):
        sync_state(portable, local)


def test_sync_refuses_to_drop_local_only_work(task_state):
    portable = json.loads(task_state.read_text())
    local = deepcopy(portable)
    local["tasks"].append({
        "id": "local-observation-check", "role": "implementation",
        "status": "done", "action": "Keep the unpublished observation record",
    })
    with pytest.raises(ValueError, match="Record local-only tasks"):
        sync_state(portable, local)


def test_sync_does_not_reuse_completion_with_blocked_dependency(task_state):
    portable = json.loads(task_state.read_text())
    local = deepcopy(portable)
    local["tasks"][0]["status"] = "done"
    local["tasks"][1]["status"] = "done"
    portable["tasks"][0]["status"] = "blocked"
    portable["tasks"].append({
        "id": "publish-review", "role": "implementation", "status": "pending",
        "after": ["review-merger-evidence"], "action": "Publish when review is done",
    })
    refreshed = sync_state(portable, local)
    assert refreshed["tasks"][1]["status"] == "pending"
    assert ready_tasks(refreshed) == []


def test_sync_cli_refuses_active_claim_conflict_atomically(task_state, tmp_path, monkeypatch):
    portable = json.loads(task_state.read_text())
    local = deepcopy(portable)
    local["tasks"][0]["status"] = "done"
    local["tasks"][1].update(status="running", owner="run-a")
    portable["tasks"][0]["status"] = "blocked"
    state_dir = tmp_path / ".agent/state"
    state_dir.mkdir(parents=True)
    (state_dir / "current.json").write_text(json.dumps(portable))
    task_state.write_text(json.dumps(local))
    before = task_state.read_bytes()
    registry = load_registry(ROOT)
    monkeypatch.setattr("tools.realism_loop.agent_controller.load_registry", lambda root: registry)
    monkeypatch.setattr(sys, "argv", ["controller", "--root", str(tmp_path),
                                    "--state", str(task_state), "sync"])
    with pytest.raises(SystemExit, match="2"):
        main()
    assert task_state.read_bytes() == before


def test_sync_cli_rejects_tracked_owner(task_state, tmp_path, monkeypatch):
    portable = json.loads(task_state.read_text())
    portable["tasks"][0].update(status="running", owner="tracked-owner")
    state_dir = tmp_path / ".agent/state"
    state_dir.mkdir(parents=True)
    (state_dir / "current.json").write_text(json.dumps(portable))
    local = state_dir / "local.json"
    registry = load_registry(ROOT)
    monkeypatch.setattr("tools.realism_loop.agent_controller.load_registry", lambda root: registry)
    monkeypatch.setattr(sys, "argv", ["controller", "--root", str(tmp_path), "sync"])
    with pytest.raises(SystemExit, match="2"):
        main()
    assert not local.exists()
