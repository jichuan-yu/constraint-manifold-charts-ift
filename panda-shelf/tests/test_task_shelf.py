"""Check independent Drake/EAIK agreement and fixed-chart task eligibility."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from task_shelf import ShelfScene, choose_chart  # noqa: E402


@pytest.fixture(scope="module")
def scene_data() -> tuple[ShelfScene, dict]:
    """Build the standalone bundled task scene once."""
    data = json.loads((ROOT / "data/tasks_shelf.json").read_text())
    return ShelfScene(data), data


def test_eaik_matches_drake_fk(scene_data: tuple[ShelfScene, dict]) -> None:
    """Verify the tool offset and independent FK implementations across random states."""
    scene, _ = scene_data
    rng = np.random.default_rng(42)
    for _ in range(20):
        q = rng.uniform(scene.lower[:7], scene.upper[:7])
        actual = scene.analytic.fwdKin(q) @ scene.tool_offset
        expected = np.linalg.inv(scene.bases[0]) @ scene.fk(0, q)
        np.testing.assert_allclose(actual, expected, atol=1e-9)


def test_task_bundle_is_cross_layer_only(scene_data: tuple[ShelfScene, dict]) -> None:
    """The original twenty requests preserve rejections and contain ten cross-layer pairs."""
    scene, data = scene_data
    tasks = [task for task in data["tasks"] if task["sampling_status"] == "ACCEPTED"]
    assert len(data["tasks"]) == 20 and len(tasks) == 10
    assert all(task["start"]["layer"] != task["goal"]["layer"] for task in tasks)
    assert scene.plant.num_positions() == 14
    assert "bitrajopt" not in sys.modules


def test_analytic_chart_preserves_relative_pose(scene_data: tuple[ShelfScene, dict]) -> None:
    """A shared chart returns an exact grasp transform at both source endpoints."""
    scene, data = scene_data
    task = next(task for task in data["tasks"] if task["task_id"] == 9)
    chart, diagnostics = choose_chart(scene, task)
    assert chart is not None and diagnostics["selected"]["free_joint"] == 5
    for endpoint in ("start", "goal"):
        x = chart.encode(np.asarray(task[endpoint]["q"]))
        q = chart.decode(x)
        assert q is not None
        actual = np.linalg.inv(scene.fk(0, q[:7])) @ scene.fk(1, q[7:])
        np.testing.assert_allclose(actual, task["relative_pose"], atol=1e-9)
        assert scene.collision_free(q)
    assert chart.branch == diagnostics["selected"]["start_branch"]


def test_incompatible_endpoint_branch_is_not_silently_switched(
    scene_data: tuple[ShelfScene, dict],
) -> None:
    """An unsupported fixed-chart pair remains an explicit setup exclusion."""
    scene, data = scene_data
    task = next(task for task in data["tasks"] if task["task_id"] == 1)
    chart, diagnostics = choose_chart(scene, task)
    assert chart is None and len(diagnostics["attempts"]) == 8


def test_original_birrt_is_imported_from_existing_core() -> None:
    """The actual repository BiRRT finds an unobstructed path without modifying its source."""
    path = ROOT.parent / "iiwa-bimanual/src/rrt.py"
    spec = importlib.util.spec_from_file_location("original_rrt_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    np.random.seed(42)
    start, goal = np.zeros(2), np.ones(2)
    planner = module.BiRRT(lambda: np.random.uniform(0, 1, 2), lambda state: True)
    path = planner.plan(start, goal, module.RRTOptions(timeout=1, max_iters=100))
    assert path
    np.testing.assert_array_equal(path[0], start)
    np.testing.assert_array_equal(path[-1], goal)
