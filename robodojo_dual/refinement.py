"""Observation-only motion refinement for the simulated ARX executor.

Each replacement is a single checked move. The policy sees a fresh image and
chooses the next step. No state from the benchmark evaluator is used here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .adapter import matrix_to_rotvec_deg, rotvec_deg_to_matrix
from .config import DualSystemConfig


def bounded(vec: np.ndarray, limit: float) -> np.ndarray:
    return vec * min(1.0, limit / max(1e-9, float(np.linalg.norm(vec))))


def _step(a, delta, rotation):
    return {
        "stage": "move_to",
        "role": a["role"],
        "observation_id": a["observation_id"],
        "delta_mm": bounded(delta, 98.0).round(3).tolist(),
        "rotation_vector_deg": bounded(rotation, 29.5).round(3).tolist(),
        "gripper": "hold",
    }


def refine_motion(
    action: dict[str, Any], poses: dict, config: DualSystemConfig, *, top_down: bool, holding: bool
) -> tuple[dict, str | None]:
    """Split slanted descents and overlong waypoints, preserving gripper state."""
    stage = action["stage"]
    role = action.get("role")
    if stage not in ("move_to", "motion_traj") or role not in poses:
        return action, None
    tcp = np.asarray(poses[role], dtype=float)
    if tcp.shape != (4, 4) or not np.isfinite(tcp).all():
        raise ValueError("Missing finite measured TCP pose")
    xyz = tcp[:3, 3] * 1000
    rot = tcp[:3, :3]
    if stage == "move_to":
        delta = np.asarray(action["delta_mm"], dtype=float)
        descend = delta[2] < -15 or action.get("gripper") == "close"
    else:
        knots = action["waypoints"]
        delta = np.asarray(knots[0]["xyz_mm"]) - xyz
        descend = any(k["xyz_mm"][2] < xyz[2] - 15 or k["gripper"] == "close" for k in knots)
    # Follow a top-down approach in world coordinates. Never rotate the
    # grasped load automatically, nor translate across a low work surface.
    axis = rot[:, 2]
    pitch = np.degrees(np.arccos(np.clip(-axis[2], -1.0, 1.0)))
    if top_down and not holding and descend and pitch >= config.top_down_max_pitch_deg:
        if xyz[2] < config.return_home_safe_z_mm - 20:
            return _step(action, np.array([0, 0, 35.0]), np.zeros(3)), "clear_before_pitch"
        cross = np.cross(axis, [0, 0, -1])
        norm = np.linalg.norm(cross)
        if norm < 1e-6:
            raise ValueError("Indeterminate tool pitch axis, reorient at clearance first")
        travel = bounded(np.array([*delta[:2], 0.0]), 45.0)
        return _step(action, travel, cross * (pitch / norm)), "pitch_before_descent"
    if stage != "motion_traj":
        return action, None

    # Absolute TCP waypoints are the JSON wire contract. Re-observe after
    # a partial move; never queue a later waypoint or premature release.
    prev_xyz, prev_rot = xyz, rot
    for i, knot in enumerate(knots):
        target = np.asarray(knot["xyz_mm"], dtype=float)
        target_rot = rotvec_deg_to_matrix(knot["rotation_vector_deg"])
        d = target - prev_xyz
        rv = matrix_to_rotvec_deg(target_rot @ prev_rot.T)
        if (np.linalg.norm(d) > 100 or np.linalg.norm(rv) > 30.05
                or d[2] < -abs(config.max_downward_step_mm)):
            if i:
                return {**action, "waypoints": [{**k, "gripper": "hold"} for k in knots[:i]]}, "prefix"
            if d[2] < -abs(config.max_downward_step_mm):
                d = d * (min(35.0, abs(config.max_downward_step_mm)) / abs(d[2]))
            return _step(action, d, rv), "bounded_waypoint"
        prev_xyz, prev_rot = target, target_rot
    grips = [k["gripper"] for k in knots]
    if any(g != "hold" for g in grips):
        if any(g != "hold" for g in grips[:-1]) and len(set(grips)) > 1:
            raise ValueError("Split mixed gripper commands into separate checked moves")
        # A multi-knot release must occur at the requested endpoint, never
        # before a lift. Request the gripper change on the next observation.
        return {**action, "waypoints": [{**k, "gripper": "hold"} for k in knots]}, "defer_gripper"
    return action, None


@dataclass
class NoProgress:
    consecutive: int = 0
    interventions: int = 0

    def record(self, feedback: dict) -> bool:
        steps = feedback.get("steps") or []
        receipts = [s.get("receipt") or {} for s in steps]
        blocked = bool(receipts) and all(
            r.get("substeps_executed") == 0 and (r.get("stop") or {}).get("reason") in {
                "physical_contact_penetration_limit", "ik_search_no_valid_solution",
                "ik_candidates_in_collision", "ik_discontinuous_solution",
            }
            for r in receipts
        )
        self.consecutive = self.consecutive + 1 if blocked else 0
        if self.consecutive < 2 or self.interventions >= 3:
            return False
        self.consecutive = 0
        self.interventions += 1
        return True


def matches_milestone(subgoal, trigger) -> bool:
    if subgoal.assigned_arm not in ("either", trigger.role):
        return False
    if subgoal.action_phase == "transport_and_place":
        return trigger.kind == "placement_check"
    if subgoal.action_phase == "approach_and_grasp":
        return trigger.kind == "grasp_check"
    return subgoal.action_phase != "return_to_origin"


def protect_release(action, state, pending_z):
    """After releasing a cube, clear it vertically before any horizontal retreat.

    Keep the hand and the observation selected by the policy. Return a single
    metered, guarded motion and discard the unsafe remainder of this request.
    """
    role = action.get("role")
    if pending_z is None or action.get("stage") not in (
        "move_to", "motion_traj", "move_toward_pixel"
    ) or not state["gripper_open"].get(role):
        return action
    z = float(state["tcp_poses"][role][2][3]) * 1000
    dz = float(pending_z) + 50. - z
    if not np.isfinite(dz):
        raise ValueError("Missing finite post-release TCP measurement.")
    if dz <= 0:
        return action
    if action["stage"] == "move_to":
        delta = np.asarray(action["delta_mm"])
        if (np.linalg.norm(delta[:2]) < 2. and delta[2] >= dz
                and np.linalg.norm(action["rotation_vector_deg"]) < 2.
                and action["gripper"] == "hold"):
            return action
    return _step(action, np.array([0., 0., min(64., dz)]), np.zeros(3))
