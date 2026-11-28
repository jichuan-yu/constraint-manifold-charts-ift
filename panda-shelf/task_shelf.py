"""Drake scene and EAIK analytic chart for a dual-Panda shelf planning task."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from eaik.IK_URDF import UrdfRobot
from eaik.pybindings import EAIK
from pydrake.all import (
    Box, CoulombFriction, Quaternion, RigidTransform, SpatialInertia, UnitInertia,
)
from pydrake.planning import (
    CollisionCheckerParams, RobotDiagramBuilder, SceneGraphCollisionChecker,
)

ROOT = Path(__file__).resolve().parent
URDF = ROOT / "models/panda/robot_panda.urdf"


class ShelfScene:
    """Use native Drake FK and convex-mesh collision queries, with no BiTrajOpt imports."""

    def __init__(self, data: dict[str, Any], padding: float = 0.01) -> None:
        builder = RobotDiagramBuilder(time_step=0.001)
        plant = builder.plant()
        self.arms = []
        self.bases = []
        for index, saved_base in enumerate(data["robot_bases"]):
            base = saved_base if isinstance(saved_base, dict) else {"position": saved_base}
            instance = builder.parser().AddModels(str(URDF))[0]
            plant.RenameModelInstance(instance, f"arm{index}")
            transform = RigidTransform()
            transform.set_translation(base["position"])
            if "rotation" in base:
                from pydrake.math import RotationMatrix
                transform.set_rotation(RotationMatrix(np.asarray(base["rotation"])))
            plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("panda_link0", instance),
                             transform)
            self.arms.append(instance)
            self.bases.append(transform.GetAsMatrix4())
        environment = plant.AddModelInstance("shelf")
        for name, box in data["scene_data"]["cuboid"].items():
            body = plant.AddRigidBody(name, environment,
                                      SpatialInertia(1.0, np.zeros(3), UnitInertia(1, 1, 1)))
            pose = box.get("pose", [0, 0, 0, 1, 0, 0, 0])
            plant.WeldFrames(plant.world_frame(), body.body_frame(),
                             RigidTransform(Quaternion(np.asarray(pose[3:])), pose[:3]))
            plant.RegisterCollisionGeometry(body, RigidTransform(), Box(*box["dims"]),
                                            name, CoulombFriction(0.9, 0.8))
        plant.Finalize()
        diagram = builder.Build()
        params = CollisionCheckerParams()
        params.model = diagram
        params.robot_model_instances = self.arms
        params.edge_step_size = 0.01
        params.env_collision_padding = padding
        params.self_collision_padding = padding
        self.checker = SceneGraphCollisionChecker(params)
        self.diagram = diagram
        self.plant = plant
        self.context = plant.CreateDefaultContext()
        self.hands = [plant.GetFrameByName("panda_hand", arm) for arm in self.arms]
        self.lower = plant.GetPositionLowerLimits()
        self.upper = plant.GetPositionUpperLimits()
        self.analytic = UrdfRobot(str(URDF), fixed_axes=[(6, 0.0)])
        # EAIK's URDF parser ends at the last actuated joint with an identity tool
        # rotation. Derive the fixed flange->panda_hand convention using Drake.
        zero = np.zeros(7)
        hand_local = np.linalg.inv(self.bases[0]) @ self.fk(0, zero)
        self.tool_offset = np.linalg.inv(self.analytic.fwdKin(zero)) @ hand_local

    def fk(self, arm: int, q: np.ndarray) -> np.ndarray:
        """Return the world hand transform using Drake, for joints shaped ``(7,)``."""
        self.plant.SetPositions(self.context, self.arms[arm], q)
        return self.plant.CalcRelativeTransform(
            self.context, self.plant.world_frame(), self.hands[arm],
        ).GetAsMatrix4()

    def collision_free(self, q: np.ndarray) -> bool:
        """Check both robot meshes, intra-arm/inter-arm collisions, and shelf boxes."""
        return bool(self.checker.CheckConfigCollisionFree(q))


class PandaChart:
    """Map ``[q_controlled(7), q_subordinate_free_joint]`` to a 14-D joint state.

    This is the adjacent repository's analytic-IK chart approach adapted to Panda:
    EAIK's joint-locking parameter replaces the IIWA-specific elbow swivel. The
    selected EAIK root index is fixed for the entire task, with no numeric IK or
    projection and no history-dependent nearest-solution selection during planning.
    """

    def __init__(self, scene: ShelfScene, relative_pose: np.ndarray, controlled: int,
                 free_joint: int = 6) -> None:
        self.scene = scene
        self.controlled = controlled
        self.subordinate = 1 - controlled
        self.free_joint = free_joint
        self.relative_pose = (relative_pose if controlled == 0 else np.linalg.inv(relative_pose))
        self.branch = 0
        self.calls = 0
        self.H = scene.analytic.getOriginal_H()
        self.P = scene.analytic.getOriginal_P()
        self.target_prefix = np.linalg.inv(scene.bases[self.subordinate])
        self.target_suffix = np.linalg.inv(scene.tool_offset)

    def encode(self, q: np.ndarray) -> np.ndarray:
        """Encode a full joint state as an eight-dimensional chart coordinate."""
        return np.r_[q[self.controlled * 7:(self.controlled + 1) * 7],
                     q[self.subordinate * 7 + self.free_joint]]

    def solutions(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate all analytic roots, retaining their stable enumeration indices."""
        target = (self.target_prefix @ self.scene.fk(self.controlled, x[:7])
                  @ self.relative_pose @ self.target_suffix)
        robot = EAIK.Robot(self.H, self.P, np.eye(3), [(self.free_joint, float(x[7]))], True)
        result = robot.calculate_IK(target)
        roots = np.array(result.Q, dtype=float, copy=True)
        if roots.size == 0:
            return np.empty((0, 7)), np.zeros(0, dtype=bool)
        lower = self.scene.lower[self.subordinate * 7:(self.subordinate + 1) * 7]
        upper = self.scene.upper[self.subordinate * 7:(self.subordinate + 1) * 7]
        # Equivalent 2pi angles are folded toward the middle of the physical box.
        midpoint = (lower + upper) / 2
        roots += 2 * np.pi * np.round((midpoint - roots) / (2 * np.pi))
        return roots, ~np.asarray(result.is_LS, dtype=bool)

    def select_branch(self, q: np.ndarray) -> tuple[int, float]:
        """Find the analytic root closest to a supplied endpoint, without changing it."""
        roots, exact = self.solutions(self.encode(q))
        if not len(roots) or not np.any(exact):
            return -1, float("inf")
        subordinate = q[self.subordinate * 7:(self.subordinate + 1) * 7]
        errors = np.linalg.norm(roots - subordinate, axis=1)
        errors[~exact] = np.inf
        index = int(np.argmin(errors))
        return index, float(errors[index])

    def decode(self, x: np.ndarray) -> np.ndarray | None:
        """Return one exact analytic branch, or reject unreachable coordinates."""
        self.calls += 1
        roots, exact = self.solutions(x)
        if self.branch >= len(roots) or not exact[self.branch]:
            return None
        result = np.empty(14)
        result[self.controlled * 7:(self.controlled + 1) * 7] = x[:7]
        result[self.subordinate * 7:(self.subordinate + 1) * 7] = roots[self.branch]
        if (not np.isfinite(result).all() or np.any(result < self.scene.lower)
                or np.any(result > self.scene.upper)):
            return None
        return result

    def valid(self, x: np.ndarray) -> bool:
        """The original BiRRT validity callback: chart reachability, limits, Drake collision."""
        q = self.decode(x)
        return q is not None and self.scene.collision_free(q)


def choose_chart(scene: ShelfScene, task: dict[str, Any]) -> tuple[PandaChart | None, dict]:
    """Choose an arm/root chart containing both supplied endpoint IK branches."""
    diagnostics = []
    for free_joint in (6, 3, 4, 5):
        for controlled in (0, 1):
            chart = PandaChart(scene, np.asarray(task["relative_pose"]), controlled, free_joint)
            start, goal = np.asarray(task["start"]["q"]), np.asarray(task["goal"]["q"])
            first, error_start = chart.select_branch(start)
            last, error_goal = chart.select_branch(goal)
            info = {"controlled_arm": controlled, "free_joint": free_joint,
                    "start_branch": first, "goal_branch": last,
                    "start_reconstruction_error_rad_l2": error_start,
                    "goal_reconstruction_error_rad_l2": error_goal}
            diagnostics.append(info)
            if first >= 0 and first == last and max(error_start, error_goal) < 0.1:
                chart.branch = first
                if (chart.decode(chart.encode(start)) is not None
                        and chart.decode(chart.encode(goal)) is not None):
                    return chart, {"selected": info, "attempts": diagnostics}
    return None, {"attempts": diagnostics}
