"""Configuration for System 0 kinematic and collision safety gating."""

from __future__ import annotations

from dataclasses import dataclass

from eta0.system0.types import RobotKinematicsSpec

SYSTEM0_MODES = ("off", "cpu", "curobo", "auto")


@dataclass(frozen=True)
class System0Config:
    """Declarative configuration for the System 0 safety layer.

    Modes:
    - ``off``: Disabled (legacy behavior, 100% pass-through).
    - ``cpu``: Pure-NumPy 7-DoF Panda FK/IK + capsule self/env collision backend.
    - ``curobo``: GPU cuRobo MotionGen backend (raises if cuRobo/CUDA unavailable).
    - ``auto``: Prefer GPU cuRobo when available, transparently fall back to CPU.
    """

    mode: str = "off"
    min_clearance_m: float = 0.008
    table_z_m: float = -0.02
    joint_margin_rad: float = 0.02
    position_tol_m: float = 0.008
    rotation_tol_rad: float = 0.08
    interpolation_samples: int = 5
    use_depth_obstacles: bool = True
    depth_stride: int = 12
    depth_voxel_size_m: float = 0.025
    target_contact_allowlist_radius_m: float = 0.09
    auto_allow_target_contact_on_grasp: bool = True
    # v3.2 local repair & soft-depth retry-loop guard:
    # - Hard safety violations (workspace, IK, joint limits, self-collision, table penetration)
    #   are NEVER bypassed.
    # - Soft ENV_COLLISION waypoints are first locally projected clear (<= max_local_repair_shift_m)
    #   and re-verified through full 7-DoF IK + collision checks at 0 extra VLM calls.
    # - Unsegmented depth-only collisions are capped per observation_id to avoid retry deadlocks
    #   on intentional articulated contact (e.g. cabinet/drawer handles).
    enable_local_repair: bool = True
    max_local_repair_shift_m: float = 0.045
    max_depth_rejections_per_obs: int = 2
    safe_retract_distance_m: float = 0.04
    curobo_robot_yml: str = "franka.yml"
    curobo_device: str = "cuda:0"
    robot_spec: RobotKinematicsSpec = RobotKinematicsSpec()

    def __post_init__(self) -> None:
        if self.mode not in SYSTEM0_MODES:
            raise ValueError(f"unsupported System 0 mode {self.mode!r}; expected {SYSTEM0_MODES}")
        if self.min_clearance_m < 0:
            raise ValueError("min_clearance_m must be non-negative")
        if self.interpolation_samples < 1:
            raise ValueError("interpolation_samples must be >= 1")
        if self.target_contact_allowlist_radius_m < 0:
            raise ValueError("target_contact_allowlist_radius_m must be non-negative")
        if self.max_local_repair_shift_m < 0:
            raise ValueError("max_local_repair_shift_m must be non-negative")
        if self.max_depth_rejections_per_obs < 0:
            raise ValueError("max_depth_rejections_per_obs must be non-negative")

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def effective_robot_spec(self) -> RobotKinematicsSpec:
        s = self.robot_spec
        return RobotKinematicsSpec(
            name=s.name,
            dof=s.dof,
            q_min=s.q_min,
            q_max=s.q_max,
            q_home=s.q_home,
            joint_margin_rad=self.joint_margin_rad,
            tcp_offset_z_m=s.tcp_offset_z_m,
            hand_yaw_rad=s.hand_yaw_rad,
            max_reach_m=s.max_reach_m,
            base_shoulder_z_m=s.base_shoulder_z_m,
            link_radii_m=s.link_radii_m,
            table_z_m=self.table_z_m,
            min_clearance_m=self.min_clearance_m,
        )
