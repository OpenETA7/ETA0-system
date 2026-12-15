"""Typed data contracts for System 0 kinematic, collision, and safe-retract gating.

All coordinates use metres and radians in ``robot0_base`` unless explicitly
suffixed with ``_mm`` or ``_deg`` (e.g. Fast-Brain feedback payloads).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class RejectionCode(str, Enum):
    """Canonical zero-tick rejection codes returned by System 0."""

    OK = "ok"
    WORKSPACE_OUT_OF_BOUNDS = "workspace_out_of_bounds"
    IK_UNREACHABLE = "ik_unreachable"
    JOINT_LIMIT_VIOLATION = "joint_limit_violation"
    SELF_COLLISION = "self_collision"
    ENV_COLLISION = "env_collision"
    TABLE_PENETRATION = "table_penetration"
    UNSAFE_RETRACT = "unsafe_retract"
    INVALID_PROPOSAL = "invalid_proposal"
    BACKEND_ERROR = "backend_error"


# Official Franka Emika Panda joint limits (radians) and nominal ready pose.
PANDA_Q_MIN = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
PANDA_Q_MAX = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)
PANDA_Q_HOME = (0.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854)


@dataclass(frozen=True)
class RobotKinematicsSpec:
    """Kinematic and link-capsule specification for a 7-DoF manipulator."""

    name: str = "franka_panda"
    dof: int = 7
    q_min: tuple[float, ...] = PANDA_Q_MIN
    q_max: tuple[float, ...] = PANDA_Q_MAX
    q_home: tuple[float, ...] = PANDA_Q_HOME
    joint_margin_rad: float = 0.02
    tcp_offset_z_m: float = 0.0965
    hand_yaw_rad: float = -2.356194490192345  # -3*pi/4 matches robosuite/LIBERO gripper0_grip_site
    max_reach_m: float = 0.855
    base_shoulder_z_m: float = 0.333
    # Capsule radii (m) for: [base_column, upper_arm, forearm, hand_tcp]
    link_radii_m: tuple[float, ...] = (0.060, 0.052, 0.046, 0.036)
    table_z_m: float = -0.02
    min_clearance_m: float = 0.008

    def q_min_array(self) -> np.ndarray:
        return np.asarray(self.q_min, dtype=np.float64)

    def q_max_array(self) -> np.ndarray:
        return np.asarray(self.q_max, dtype=np.float64)

    def q_home_array(self) -> np.ndarray:
        return np.asarray(self.q_home, dtype=np.float64)


@dataclass(frozen=True)
class ObstacleSphere:
    """Spherical obstacle in ``robot0_base`` coordinates."""

    name: str
    center_base_m: tuple[float, float, float]
    radius_m: float


@dataclass(frozen=True)
class ObstacleBox:
    """Axis-aligned bounding box obstacle in ``robot0_base`` coordinates."""

    name: str
    min_corner_base_m: tuple[float, float, float]
    max_corner_base_m: tuple[float, float, float]


@dataclass(frozen=True)
class ContactAllowlist:
    """Region where intentional end-effector contact is permitted (grasp/drawer).

    Only points/obstacles intersecting this local region are masked out for
    the hand/TCP capsule (arm links above the wrist are still protected).
    """

    center_base_m: tuple[float, float, float]
    radius_m: float = 0.09
    allow_table_contact: bool = False
    label: str = "target_interaction"


@dataclass
class DepthObstacleMap:
    """Voxel-downsampled 3D obstacle points backprojected from calibrated depth.

    Strictly derived from camera depth + extrinsics (zero privileged simulator
    mesh or ground-truth segmentation leakage).
    """

    points_base_m: np.ndarray  # shape (N, 3), float64
    voxel_size_m: float = 0.02
    point_radius_m: float = 0.012
    source_camera: str = "external"

    def __post_init__(self) -> None:
        arr = np.asarray(self.points_base_m, dtype=np.float64)
        if arr.size == 0:
            self.points_base_m = np.zeros((0, 3), dtype=np.float64)
        else:
            if arr.ndim != 2 or arr.shape[1] != 3:
                raise ValueError(f"points_base_m must have shape (N, 3), got {arr.shape}")
            self.points_base_m = arr


@dataclass
class SafetySceneContext:
    """Per-observation geometric context consumed by System 0 backends."""

    table_z_m: float | None = None
    workspace_center_base_m: tuple[float, float, float] | None = None
    workspace_radius_m: float | None = None
    spheres: tuple[ObstacleSphere, ...] = ()
    boxes: tuple[ObstacleBox, ...] = ()
    depth_map: DepthObstacleMap | None = None
    contact_allowlists: tuple[ContactAllowlist, ...] = ()
    current_q: tuple[float, ...] | None = None
    current_eef_pose_base: dict[str, Any] | None = None


@dataclass(frozen=True)
class WaypointPose:
    """One Cartesian pose waypoint in ``robot0_base``."""

    tick: int
    position_base_m: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]


@dataclass
class MotionProposal:
    """Normalized motion proposal submitted by System 1 (ETA0-27B) to System 0."""

    observation_id: str
    stage: str
    waypoints: tuple[WaypointPose, ...]
    gripper_command: str = "hold"
    control_hz: int = 20
    horizon_ticks: int = 1
    interpolation_samples: int = 5
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SafetyVerdict:
    """Structured result of a zero-tick System 0 safety validation."""

    allowed: bool
    code: RejectionCode
    reason: str
    backend_name: str
    latency_ms: float = 0.0
    failed_waypoint_index: int | None = None
    failed_tick: int | None = None
    joint_solutions: tuple[tuple[float, ...], ...] = ()
    suggested_pose_base_m: tuple[float, float, float] | None = None
    min_clearance_m: float | None = None
    collision_normal: tuple[float, float, float] | None = None
    offending_link: str | None = None
    repaired: bool = False
    repaired_waypoints: tuple[WaypointPose, ...] = ()
    repaired_action: dict[str, Any] | None = None
    repair_shift_mm: float = 0.0
    advisory_passthrough: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def to_fast_brain_feedback(self) -> dict[str, Any]:
        """Serialize a concise, millimetre-denominated zero-tick receipt for ETA0-27B."""
        payload: dict[str, Any] = {
            "stage": "system0_safety_feedback",
            "allowed": self.allowed,
            "error_code": self.code.value,
            "executed_ticks": 0,
            "hard_rejection": not self.allowed,
            "coordinate_frame": "robot0_base",
            "backend": self.backend_name,
            "reason": self.reason,
        }
        if self.failed_waypoint_index is not None:
            payload["failed_waypoint_index"] = self.failed_waypoint_index
        if self.failed_tick is not None:
            payload["failed_tick"] = self.failed_tick
        if self.offending_link is not None:
            payload["offending_link"] = self.offending_link
        if self.min_clearance_m is not None:
            payload["min_clearance_mm"] = round(self.min_clearance_m * 1000.0, 2)
        if self.suggested_pose_base_m is not None:
            payload["suggested_position_base_mm"] = [
                round(float(v) * 1000.0, 2) for v in self.suggested_pose_base_m
            ]
        if self.collision_normal is not None:
            payload["collision_normal"] = [round(float(v), 4) for v in self.collision_normal]
        if not self.allowed:
            payload["instruction"] = (
                "System 0 blocked this motion before execution (0 physics ticks used). "
                "Replan from the current measured eef_pose_base respecting kinematic reach, "
                "joint limits, and obstacle clearance."
            )
        return payload


@dataclass
class SafeRetractPlan:
    """Collision-free post-release retraction trajectory (vertical or axis-aligned)."""

    feasible: bool
    waypoints: tuple[WaypointPose, ...]
    direction_unit: tuple[float, float, float]
    retract_distance_m: float
    backend_name: str
    reason: str
    joint_solutions: tuple[tuple[float, ...], ...] = ()
    min_clearance_m: float | None = None

    def to_controller_action(
        self,
        *,
        observation_id: str,
        horizon_ticks: int = 12,
        gripper_command: str = "open",
    ) -> dict[str, Any]:
        """Convert feasible retract waypoints into an ``eta0_sim.control`` motion_traj dict."""
        if not self.feasible or not self.waypoints:
            raise ValueError("cannot convert infeasible SafeRetractPlan into controller action")
        from eta0_sim.control import VERSION

        n_pts = len(self.waypoints)
        ticks = (
            [0]
            if n_pts == 1
            else [round(i * (horizon_ticks - 1) / (n_pts - 1)) for i in range(n_pts)]
        )
        knots = [
            {
                "tick": int(tick),
                "position_base_m": [float(v) for v in wp.position_base_m],
                "quaternion_wxyz": [float(v) for v in wp.quaternion_wxyz],
            }
            for tick, wp in zip(ticks, self.waypoints, strict=True)
        ]
        return {
            "stage": "motion_traj",
            "schema_version": VERSION,
            "observation_id": observation_id,
            "coordinate_frame": "robot0_base",
            "control_hz": 20,
            "horizon_ticks": int(horizon_ticks),
            "gripper_command": gripper_command,
            "knots": knots,
        }


class System0Rejection(ValueError):
    """Zero-tick validation rejection raised by System 0 (subclasses ValueError)."""

    def __init__(self, verdict: SafetyVerdict):
        self.verdict = verdict
        self.feedback = verdict.to_fast_brain_feedback()
        super().__init__(f"system0_{verdict.code.value}: {verdict.reason}")
