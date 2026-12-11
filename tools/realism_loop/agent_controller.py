"""Inspect Rosse workflows and manage local task ownership without a provider API."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import tempfile
from datetime import UTC, datetime
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def graph(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_id = {entry["id"]: entry for entry in entries}
    if len(by_id) != len(entries):
        raise ValueError("Duplicate task or step identifier")
    edges = {key: entry.get("after", []) for key, entry in by_id.items()}
    missing = set().union(*edges.values()) - by_id.keys()
    if missing:
        raise ValueError(f"Unknown dependencies: {sorted(missing)}")
    tuple(TopologicalSorter(edges).static_order())
    return by_id


def load_registry(root: Path) -> tuple[dict, dict, set]:
    agent = root / ".agent"
    registry = load_yaml(agent / "registry.yaml")
    capability_registry = load_yaml(agent / "capabilities.yaml")
    if registry["version"] != 1 or capability_registry["version"] != 1:
        raise ValueError("Unsupported registry version")
    roles = registry["roles"]
    capabilities = set(capability_registry["capabilities"])
    skills = set()
    for path in sorted((agent / "skills").glob("*/SKILL.md")):
        separator, frontmatter, _ = path.read_text().split("---", 2)
        meta = yaml.safe_load(frontmatter)
        if separator or meta["name"] != path.parent.name or meta["metadata"]["version"] != 1:
            raise ValueError(f"Invalid skill identity or version: {path}")
        skills.add(meta["name"])
    for role, entry in roles.items():
        definition = (root / entry["definition"]).read_text()
        if entry.get("section") and f"## {entry['section']}" not in definition.splitlines():
            raise ValueError(f"Missing definition section for {role}")
        if set(entry["requires"]) - capabilities or set(entry["skills"]) - skills:
            raise ValueError(f"Unknown capability or skill for {role}")

    workflows = {}
    for path in sorted((agent / "workflows").glob("*.yaml")):
        value = load_yaml(path)
        if value["version"] != 1 or value["id"] != path.stem:
            raise ValueError(f"Invalid workflow identity or version: {path}")
        steps = graph(value["steps"])
        for step in steps.values():
            if set(step["skills"]) - skills or set(step.get("roles", [])) - roles.keys():
                raise ValueError(f"Unknown skill or role in {path}:{step['id']}")
        workflows[value["id"]] = steps
    return roles, workflows, capabilities


def load_state(path: Path, roles: dict, workflows: dict, *, tracked: bool = False) -> dict:
    state = json.loads(path.read_text())
    if state["version"] != 1 or type(state["iteration"]) is not int or state["iteration"] < 0:
        raise ValueError("Invalid checkpoint version or iteration")
    if state["step"] not in workflows[state["workflow"]]:
        raise ValueError("Unknown checkpoint workflow step")
    if not re.fullmatch("[a-f0-9]{40}", state["baseline_commit"]):
        raise ValueError("Expected a full baseline commit SHA")
    if not re.fullmatch(r"EXP-[0-9]{4,}", state["experiment"]):
        raise ValueError("Expected a stable experiment identifier")
    tasks = graph(state["tasks"])
    for task in tasks.values():
        if task["role"] not in roles or task["status"] not in {"pending", "running", "blocked", "done"}:
            raise ValueError(f"Invalid status or role for {task['id']}")
        owner = task.get("owner")
        if (task["status"] == "running") != bool(owner) or not task["action"].strip():
            raise ValueError(f"Invalid owner or action for {task['id']}")
        if tracked and task["status"] == "running":
            raise ValueError(f"Tracked task ownership is invalid: {task['id']}")
        if tracked and task["status"] == "done":
            unresolved = [key for key in task.get("after", []) if tasks[key]["status"] != "done"]
            if unresolved:
                raise ValueError(f"Tracked completion has unresolved dependencies: {task['id']}")
    return state


def validate_recovery(root: Path, state: dict) -> None:
    """Check whether the portable checkpoint can be recovered from this checkout."""
    baseline = state["baseline_commit"]
    object_type = subprocess.run(
        ["git", "cat-file", "-t", baseline], cwd=root, text=True, capture_output=True,
    )
    if object_type.returncode or object_type.stdout.strip() != "commit":
        raise ValueError(f"Accepted baseline is not a local commit: {baseline}")
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", baseline, "HEAD"],
        cwd=root, capture_output=True,
    )
    if ancestry.returncode:
        raise ValueError(f"Accepted baseline is outside the visible HEAD history: {baseline}")
    tracked = set(subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=root, text=True,
    ).split("\0"))

    research = root / "docs/research"
    experiment = state["experiment"]
    metadata = state.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Expected portable checkpoint metadata")
    experiment_status = metadata.get("experiment_status")
    if experiment_status not in {"planned", "active", "blocked", "concluded"}:
        raise ValueError(f"Missing or invalid portable experiment status: {experiment}")
    directory = research / "experiments"
    records = [directory / (experiment + ".md"), directory / experiment / "README.md"]
    present = [record for record in records if record.is_file()]
    if len(present) != 1:
        raise ValueError(f"Expected one canonical record for {experiment}")
    record = present[0]
    if record.relative_to(root).as_posix() not in tracked:
        raise ValueError(f"Canonical experiment record is untracked: {experiment}")
    link = record.relative_to(research).as_posix()
    matching_rows = [
        line for line in (research / "EXPERIMENT_INDEX.md").read_text().splitlines()
        if line.startswith(f"| {experiment} |")
    ]
    if len(matching_rows) != 1 or f"]({link})" not in matching_rows[0]:
        raise ValueError(f"Expected one matching experiment-index link for {experiment}")
    if experiment_status == "concluded":
        results = [
            row for line in (research / "results.jsonl").read_text().splitlines()
            if line.strip() and (row := json.loads(line)).get("id") == experiment
        ]
        if len(results) != 1 or not results[0].get("decision"):
            raise ValueError(f"Expected a recorded disposition for {experiment}")
    blocker = metadata.get("experiment_blocker")
    if experiment_status == "blocked" and (not isinstance(blocker, str) or not blocker.strip()):
        raise ValueError(f"Expected a portable blocker for {experiment}")

    for task in state["tasks"]:
        artifacts = task.get("artifacts", [])
        if task["status"] in {"done", "blocked"} and not artifacts:
            raise ValueError(f"Missing recovery evidence for task {task['id']}")
        if task["status"] == "blocked" and not task.get("metadata", {}).get("blocker", "").strip():
            raise ValueError(f"Missing portable blocker for task {task['id']}")
        for artifact in artifacts:
            path = Path(artifact)
            resolved = root / path
            if (
                path.is_absolute() or ".." in path.parts
                or path.as_posix() not in tracked
                or not resolved.resolve().is_relative_to(root)
                or not resolved.is_file() or not resolved.stat().st_size
            ):
                raise ValueError(f"Invalid recovery artifact for task {task['id']}: {artifact}")


def ready_tasks(state: dict) -> list[dict]:
    done = {task["id"] for task in state["tasks"] if task["status"] == "done"}
    return [
        task for task in state["tasks"]
        if task["status"] == "pending" and set(task.get("after", [])) <= done
    ]


def transition(state: dict, task_id: str, owner: str, status: str) -> None:
    tasks = {task["id"]: task for task in state["tasks"]}
    task = tasks[task_id]
    if not owner.strip():
        raise ValueError("An explicit owner is required")
    if status == "running":
        if task not in ready_tasks(state):
            raise ValueError(f"Task is not ready: {task_id}")
        task["owner"] = owner
    else:
        if task["status"] != "running" or task.get("owner") != owner:
            raise ValueError(f"Only the current owner can finish or release {task_id}")
        del task["owner"]
    task["status"] = status


def reopen_task(state: dict, task_id: str, reason: str) -> None:
    task = {item["id"]: item for item in state["tasks"]}[task_id]
    if task["status"] != "blocked" or not reason.strip():
        raise ValueError("Reopening requires a blocked task and a reason")
    task["status"] = "pending"
    task.setdefault("metadata", {})["reopened_reason"] = reason


def sync_state(portable: dict, local: dict) -> dict:
    """Refresh task definitions while retaining compatible local progress."""
    local_tasks = graph(local["tasks"])
    portable_tasks = graph(portable["tasks"])
    local_only = local_tasks.keys() - portable_tasks.keys()
    if local_only:
        raise ValueError(f"Record local-only tasks before syncing: {sorted(local_only)}")

    same_baseline = all(
        local[key] == portable[key] for key in ("iteration", "workflow", "baseline_commit")
    )
    edges = {key: task.get("after", []) for key, task in portable_tasks.items()}
    merged = {}
    for task_id in TopologicalSorter(edges).static_order():
        task = portable_tasks[task_id]
        previous = local_tasks.get(task_id)
        if previous is None:
            merged[task_id] = task
            continue
        dependencies_done = all(merged[key]["status"] == "done" for key in edges[task_id])
        same_work = same_baseline and all(
            task.get(key, []) == previous.get(key, []) for key in ("role", "action", "after")
        )
        retain_local = same_work and dependencies_done and task["status"] == "pending"
        if previous["status"] == "running" and not retain_local:
            raise ValueError(f"Resolve the active local claim before syncing: {task_id}")
        if retain_local:
            task = {**task, "status": previous["status"]}
            if "owner" in previous:
                task["owner"] = previous["owner"]
            if "metadata" in previous:
                task["metadata"] = {**task.get("metadata", {}), **previous["metadata"]}
        merged[task_id] = task
    return {**portable, "tasks": [merged[key] for key in portable_tasks]}


def write_state(path: Path, state: dict) -> None:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", prefix=".checkpoint-", dir=path.parent, delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(state, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def record_screen(root: Path, source: Path) -> bool:
    """Append a non-promoting DEV result to the existing experiment ledger."""
    fields = {
        "id", "track", "title", "hypothesis", "change", "config", "measurements",
        "artifact_paths", "decision", "limitation",
    }
    trial = json.loads(source.read_text())
    if not isinstance(trial, dict) or not fields <= trial.keys() <= fields | {"agent_runs"}:
        required = ", ".join(sorted(fields))
        raise ValueError(f"Screen record requires {required}; optional: agent_runs")
    for key in fields - {"measurements", "artifact_paths"}:
        if not isinstance(trial[key], str) or not trial[key].strip():
            raise ValueError(f"Expected nonempty screen field: {key}")
    if not re.fullmatch(r"EXP-[0-9]{4,}", trial["id"]):
        raise ValueError("Expected an EXP identifier")
    if trial["decision"] not in {"candidate", "diagnostic", "rejected", "revised", "blocked"}:
        raise ValueError("A screen cannot accept or promote a renderer")
    if not isinstance(trial["measurements"], dict):
        raise ValueError("Expected measured values in a JSON object")
    agent_runs = trial.get("agent_runs", [])
    if not isinstance(agent_runs, list) or not all(isinstance(run, dict) for run in agent_runs):
        raise ValueError("Expected agent_runs to be a list of invocation records")
    artifacts = trial["artifact_paths"]
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("Link at least one replay artifact or provenance record")
    for artifact in artifacts:
        path = Path(artifact)
        if (
            path.is_absolute() or ".." in path.parts
            or not (root / path).resolve().is_relative_to(root)
        ):
            raise ValueError("Expected repository-relative artifact references")
        if not (root / path).is_file():
            raise ValueError(f"Missing screen artifact: {artifact}")

    state = json.loads((root / ".agent/state/current.json").read_text())
    date = datetime.now(UTC).date().isoformat()
    row = {
        "schema_version": 1,
        **trial,
        "date_utc": date,
        "iteration": state["iteration"],
        "accepted_baseline_commit": state["baseline_commit"],
        "partition": "DEV",
        "evaluation_stage": "screen",
        "promotes_render_baseline": False,
    }
    encoded = json.dumps(row, separators=(",", ":"), allow_nan=False)
    with (root / "docs/research/results.jsonl").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        previous = [entry for line in stream if line.strip()
                    and (entry := json.loads(line)).get("id") == trial["id"]]
        if previous:
            same_date = {**row, "date_utc": previous[0].get("date_utc")}
            if len(previous) == 1 and previous[0] == same_date:
                return False
            raise ValueError(f"Conflicting result already recorded: {trial['id']}")
        stream.write(encoded + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--state", type=Path, help="Override the per-worktree local state file")
    command = parser.add_subparsers(dest="command", required=True)
    command.add_parser("check")
    screen = command.add_parser("record-screen", help="Append a DEV trial to the results ledger")
    screen.add_argument("record", type=Path)
    command.add_parser("sync", help="Refresh portable task definitions and keep compatible local progress")
    command.add_parser("next").add_argument("--capability", action="append")
    for name in ("claim", "finish"):
        sub = command.add_parser(name)
        sub.add_argument("task")
        sub.add_argument("--owner", required=True)
        if name == "finish":
            sub.add_argument("--status", choices=["pending", "blocked", "done"], required=True)
    reopen = command.add_parser("reopen", help="Lead agent explicitly reopens a resolved blocker")
    reopen.add_argument("task")
    reopen.add_argument("--reason", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    portable = root / ".agent/state/current.json"
    path = args.state or portable.with_name("local.json")
    try:
        if args.command == "record-screen":
            added = record_screen(root, args.record)
            print("Recorded DEV screen" if added else "DEV screen already recorded")
            return
        roles, workflows, capabilities = load_registry(root)
        writable = args.command in {"claim", "finish", "reopen", "sync"}
        if path.resolve() == portable.resolve() and writable:
            raise ValueError("Task ownership belongs in a local state file")
        if writable:
            with path.with_suffix(path.suffix + ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                portable_state = load_state(portable, roles, workflows, tracked=True)
                state = load_state(path, roles, workflows) if path.exists() else portable_state
                if args.command == "sync":
                    state = sync_state(portable_state, state)
                elif args.command == "reopen":
                    reopen_task(state, args.task, args.reason)
                else:
                    transition(state, args.task, args.owner, args.status if args.command == "finish" else "running")
                write_state(path, state)
        else:
            portable_state = load_state(portable, roles, workflows, tracked=True)
            state = load_state(path, roles, workflows) if path.exists() else portable_state
            if args.command == "next":
                available = set(args.capability or [])
                if available - capabilities:
                    raise ValueError(f"Unknown capabilities: {sorted(available - capabilities)}")
                eligible = [
                    {**task, "missing_capabilities": sorted(set(roles[task["role"]]["requires"]) - available)}
                    for task in ready_tasks(state)
                ]
                print(json.dumps(eligible, indent=2))
            else:
                validate_recovery(root, portable_state)
                print(
                    f"Validated {len(roles)} roles, {len(workflows)} workflows, "
                    f"and portable checkpoint {portable_state['experiment']}"
                )
    except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
