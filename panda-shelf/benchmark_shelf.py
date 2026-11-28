#!/usr/bin/env python3
"""Run this repository's original BiRRT on a dual-Panda analytic IK chart.

Workflow
--------
1. Read a standalone shelf scene/task bundle; construct Drake FK and collision checking.
2. Select a fixed analytic EAIK chart containing both endpoint configurations.
3. Call the unchanged iiwa-bimanual/src/rrt.py and shortcut.py implementations.
4. Save setup exclusions, real search timings, native trajectories, and edge checks.

Usage (from the constraint-manifold-charts-ift repository root)::

    PYTHONPATH='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        .venv/bin/python panda-shelf/benchmark_shelf.py --timeout 10 --repeat 3
    .venv/bin/python panda-shelf/benchmark_shelf.py --tasks 1 --timeout 1

Default input: panda-shelf/data/tasks_shelf.json. Output: scratch/panda_shelf/results.json.
The input bundle contains geometry and endpoints only; no BiTrajOpt code is imported.
BiTrajOpt's separate SQP run is compared at its discrete waypoints, without interpolation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import signal
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from task_shelf import ROOT, PandaChart, ShelfScene, choose_chart

REPOSITORY = ROOT.parent
logger = logging.getLogger(__name__)


def load_original(name: str, path: Path) -> Any:
    """Import the existing algorithm directly from its original source file."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(report: dict[str, Any], path: Path) -> None:
    """Atomically preserve progress and serialize missing diagnostics as null."""
    def finite(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: finite(item) for key, item in value.items()}
        if isinstance(value, list):
            return [finite(item) for item in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(finite(report), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def timeout_handler(signum: int, frame: Any) -> None:
    """Bound inner connect loops without editing the original planner's core."""
    raise TimeoutError("BiRRT search reached its wall-clock budget")


def validate_path(chart: PandaChart, path: list[np.ndarray], step: float) -> dict[str, Any]:
    """Check returned chart edges and their analytic relative-pose constraint."""
    count, min_valid, max_pose_error = 0, True, 0.0
    for source, target in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(target - source) / step)))
        for alpha in np.linspace(0, 1, n + 1):
            x = (1 - alpha) * source + alpha * target
            q = chart.decode(x)
            count += 1
            if q is None or not chart.scene.collision_free(q):
                min_valid = False
                continue
            first = chart.scene.fk(
                chart.controlled, q[chart.controlled * 7:(chart.controlled + 1) * 7],
            )
            second = chart.scene.fk(
                chart.subordinate, q[chart.subordinate * 7:(chart.subordinate + 1) * 7],
            )
            error = np.max(np.abs(np.linalg.inv(first) @ second - chart.relative_pose))
            max_pose_error = max(max_pose_error, float(error))
    return {"edge_samples": count, "collision_and_limits_valid": min_valid,
            "max_relative_transform_component_error": max_pose_error,
            "valid": min_valid and max_pose_error < 1e-6}


def make_run(
    chart: PandaChart, method: str, path: list[np.ndarray], elapsed: float,
    repeat: int, seed: int, status: str,
) -> dict[str, Any]:
    """Decode saved waypoints; verification runs outside the planning timer."""
    result = {"method": method, "repeat": repeat, "planner_seed": seed,
              "status": status, "plan_seconds": elapsed, "planner_returned_success": bool(path),
              "planner_success": False, "q_traj": None}
    if path:
        q_path = [chart.decode(x) for x in path]
        if all(q is not None for q in q_path):
            result["q_traj"] = np.asarray(q_path).T.tolist()
            result["chart_trajectory"] = np.asarray(path).T.tolist()
            result["edge_validation"] = validate_path(chart, path, 0.01)
            result["planner_success"] = result["edge_validation"]["valid"]
            if not result["planner_success"]:
                result["status"] = "RETURNED_PATH_FAILED_EDGE_CHECK"
    return result


def main() -> None:
    """Run repeated original BiRRT calls using only independent Drake/EAIK dependencies."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=ROOT / "data/tasks_shelf.json")
    parser.add_argument("--output", type=Path,
                        default=REPOSITORY / "scratch/panda_shelf/results.json")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--tasks", type=int, default=None, help="Optional accepted-task limit")
    parser.add_argument("--timeout", type=float, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shortcut-attempts", type=int, default=100)
    args = parser.parse_args()
    if args.repeat < 1 or args.timeout <= 0 or (args.tasks is not None and args.tasks < 1):
        parser.error("Repeat count, timeout and task limit must be positive")
    sources = {name: REPOSITORY / f"iiwa-bimanual/src/{name}.py" for name in ("rrt", "shortcut")}
    rrt = load_original("native_iiwa_rrt", sources["rrt"])
    shortcut = load_original("native_iiwa_shortcut", sources["shortcut"])
    data = json.loads(args.input.read_text())
    began = perf_counter()
    scene = ShelfScene(data)
    setup_seconds = perf_counter() - began
    report = {
        "method": "Original BiRRT + Panda EAIK analytic chart + Drake SceneGraph",
        "input_path": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "setup_seconds": setup_seconds,
        "original_core_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for name, path in sources.items()},
        "environment": {
            "python": sys.version,
            "packages": {name: importlib.metadata.version(name)
                         for name in ("drake", "eaik", "numpy", "scipy", "networkx")},
        },
        "settings": vars(args) | {"input": str(args.input), "output": str(args.output),
                                  "step_size": 0.2, "check_size": 0.01,
                                  "env_padding_m": 0.01, "self_padding_m": 0.01},
        "timing_policy": "Search timer excludes scene/chart setup and post-search edge checks. "
                         "Incompatible endpoints are setup exclusions, not search failures.",
        "collision_model": "Drake convex OBJ meshes, shelf boxes, full intra/inter-arm checks; "
                           "not the sphere/SDF model used by the separate SQP implementation.",
        "chart_policy": "Fixed EAIK root and free joint per task; no switching or projection. "
                        "Endpoint reconstruction offsets from approximate input IK are recorded.",
        "tasks": [],
    }
    signal.signal(signal.SIGALRM, timeout_handler)
    accepted = [task for task in data["tasks"] if task["sampling_status"] == "ACCEPTED"]
    for task in accepted[:args.tasks]:
        if task["start"]["layer"] == task["goal"]["layer"]:
            raise ValueError("Same-layer tasks are forbidden")
        began = perf_counter()
        chart, diagnostics = choose_chart(scene, task)
        record = {"task_id": task["task_id"], "start": task["start"], "goal": task["goal"],
                  "relative_pose": task["relative_pose"], "chart": diagnostics,
                  "chart_setup_seconds": perf_counter() - began, "runs": []}
        report["tasks"].append(record)
        if chart is None:
            record["setup_status"] = "NO_SHARED_IN_LIMIT_ANALYTIC_CHART"
            logger.info("Task %d: %s", task["task_id"], record["setup_status"])
            save(report, args.output)
            continue
        start, goal = [chart.encode(np.asarray(task[key]["q"])) for key in ("start", "goal")]
        if not chart.valid(start) or not chart.valid(goal):
            record["setup_status"] = "ENDPOINT_IN_NATIVE_COLLISION"
            save(report, args.output)
            continue
        record["setup_status"] = "READY"
        offset = chart.subordinate * 7 + chart.free_joint
        lower = np.r_[scene.lower[chart.controlled * 7:(chart.controlled + 1) * 7],
                      scene.lower[offset]]
        upper = np.r_[scene.upper[chart.controlled * 7:(chart.controlled + 1) * 7],
                      scene.upper[offset]]
        for repeat in range(args.repeat):
            seed = int(np.random.SeedSequence([args.seed, task["task_id"], repeat, 17])
                       .generate_state(1)[0])
            np.random.seed(seed)
            planner = rrt.BiRRT(lambda: np.random.uniform(lower, upper), chart.valid)
            options = rrt.RRTOptions(step_size=0.2, check_size=0.01, max_vertices=10000,
                                     max_iters=1000000, timeout=args.timeout)
            began = perf_counter()
            status, path = "SEARCH_EXHAUSTED", []
            try:
                signal.setitimer(signal.ITIMER_REAL, args.timeout)
                path = planner.plan(start, goal, options)
                if path:
                    status = "SUCCESS"
            except TimeoutError:
                status = "TIMEOUT"
            finally:
                # The original planner can return at the very instant the alarm
                # becomes pending. Catch that one-shot alarm during cancellation.
                try:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                except TimeoutError:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    status, path = "TIMEOUT", []
            elapsed = perf_counter() - began
            run = make_run(chart, "Original BiRRT", path, elapsed, repeat, seed, status)
            record["runs"].append(run)
            save(report, args.output)
            logger.info("Task %d repeat %d: %s %.4fs", task["task_id"], repeat,
                        run["status"], elapsed)
            if path and args.shortcut_attempts > 0:
                np.random.seed(seed)
                began = perf_counter()
                shortened = (path if len(path) < 3 else shortcut.shortcut(
                    path.copy(), chart.valid, num_tries=args.shortcut_attempts, check_size=0.01))
                shortcut_seconds = perf_counter() - began
                shortcut_run = make_run(
                    chart, "Original BiRRT+shortcut", shortened,
                    elapsed + shortcut_seconds, repeat, seed, "SUCCESS",
                )
                shortcut_run["shortcut_seconds"] = shortcut_seconds
                record["runs"].append(shortcut_run)
                save(report, args.output)
    report["no_bitrajopt_imports"] = not any(
        name == "bitrajopt" or name.startswith("bitrajopt.") for name in sys.modules
    )
    report["core_sources_unchanged"] = all(
        hashlib.sha256(path.read_bytes()).hexdigest() == report["original_core_sha256"][name]
        for name, path in sources.items())
    save(report, args.output)
    logger.info("Saved %s", args.output.resolve())


if __name__ == "__main__":
    main()
