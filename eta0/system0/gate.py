"""System 0 motion safety gate orchestrator and action/observation adapters."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from eta0.system0.backends.base import MotionSafetyBackend
from eta0.system0.backends.curobo_backend import (
    CuRoboMotionBackend,
    is_curobo_available,
)
from eta0.system0.backends.kinematic_cpu import KinematicCPUBackend
from eta0.system0.config import System0Config
from eta0.system0.kinematics import PandaKinematics, depth_to_obstacle_map
from eta0.system0.types import (
    ContactAllowlist,
    MotionProposal,
    RejectionCode,
    SafeRetractPlan,
    SafetySceneContext,
    SafetyVerdict,
    System0Rejection,
    WaypointPose,
)


def rotvec_deg_to_quat_wxyz(rotvec_deg: list[float] | np.ndarray) -> np.ndarray:
    """Convert a rotation vector in degrees into a unit scalar-first quaternion (w, x, y, z)."""
    v = np.asarray(rotvec_deg, dtype=np.float64).reshape(3)
    angle_rad = math.radians(float(np.linalg.norm(v)))
    if angle_rad < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = v / float(np.linalg.norm(v))
    half = 0.5 * angle_rad
    s = math.sin(half)
    return np.array([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def quat_multiply_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two scalar-first quaternions (w, x, y, z)."""
    aw, ax, ay, az = (float(v) for v in a)
    bw, bx, by, bz = (float(v) for v in b)
    out = np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(out))
    return out / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _extract_eef_pose_m(state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    """Read current measured EEF pose in metres from either mm or m observation dicts."""
    pose = state.get("eef_pose_base")
    if not isinstance(pose, dict):
        return None
    if "position_m" in pose:
        pos = np.asarray(pose["position_m"], dtype=np.float64).reshape(3)
    elif "position_mm" in pose:
        pos = np.asarray(pose["position_mm"], dtype=np.float64).reshape(3) / 1000.0
    else:
        return None
    quat = np.asarray(pose["quaternion_wxyz"], dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(quat))
    if norm > 1e-9:
        quat = quat / norm
    return pos, quat


def proposal_from_controller_action(
    action: dict[str, Any], *, interpolation_samples: int = 5
) -> MotionProposal:
    """Build a ``MotionProposal`` from an ``eta0_sim.control`` ``motion_traj`` dict."""
    knots = action.get("knots") or []
    wps = tuple(
        WaypointPose(
            tick=int(k["tick"]),
            position_base_m=tuple(float(v) for v in k["position_base_m"]),
            quaternion_wxyz=tuple(float(v) for v in k["quaternion_wxyz"]),
        )
        for k in knots
    )
    return MotionProposal(
        observation_id=str(action.get("observation_id", "")),
        stage=str(action.get("stage", "motion_traj")),
        waypoints=wps,
        gripper_command=str(action.get("gripper_command", "hold")),
        control_hz=int(action.get("control_hz", 20)),
        horizon_ticks=int(action.get("horizon_ticks", max(1, len(wps)))),
        interpolation_samples=interpolation_samples,
    )


def proposal_from_harness_action(
    action: dict[str, Any],
    observation: Any,
    *,
    interpolation_samples: int = 5,
) -> MotionProposal | None:
    """Normalize a harness-level action (``move_to`` or ``motion_traj``) into a ``MotionProposal``.

    Returns ``None`` for non-motion actions (e.g. visual queries, finish).
    """
    stage = action.get("stage")
    if stage not in ("move_to", "motion_traj"):
        return None

    state = getattr(observation, "state", {}) if observation is not None else {}
    obs_id = str(action.get("observation_id", ""))
    horizon = int(action.get("horizon_ticks", 1))
    gripper = str(action.get("gripper_command", "hold"))

    if stage == "move_to":
        current = _extract_eef_pose_m(state)
        if current is None:
            return None
        cur_pos, cur_quat = current
        delta_pos = np.asarray(action["delta_position_mm"], dtype=np.float64).reshape(3) / 1000.0
        delta_quat = rotvec_deg_to_quat_wxyz(action["delta_rotation_vector_deg"])
        target_pos = cur_pos + delta_pos
        target_quat = quat_multiply_wxyz(delta_quat, cur_quat)
        wps: list[WaypointPose] = []
        if horizon > 1:
            wps.append(
                WaypointPose(
                    tick=0,
                    position_base_m=tuple(float(v) for v in cur_pos),
                    quaternion_wxyz=tuple(float(v) for v in cur_quat),
                )
            )
        wps.append(
            WaypointPose(
                tick=max(0, horizon - 1),
                position_base_m=tuple(float(v) for v in target_pos),
                quaternion_wxyz=tuple(float(v) for v in target_quat),
            )
        )
        return MotionProposal(
            observation_id=obs_id,
            stage=stage,
            waypoints=tuple(wps),
            gripper_command=gripper,
            horizon_ticks=horizon,
            interpolation_samples=interpolation_samples,
        )

    # motion_traj: supports either mm+rotvec (harness) or metres+quaternion (controller).
    knots = action.get("knots") or []
    wps = []
    for k in knots:
        if "position_base_m" in k and "quaternion_wxyz" in k:
            pos = tuple(float(v) for v in k["position_base_m"])
            quat = tuple(float(v) for v in k["quaternion_wxyz"])
        elif "position_base_mm" in k and "rotation_vector_deg" in k:
            pos = tuple(float(v) / 1000.0 for v in k["position_base_mm"])
            quat = tuple(float(v) for v in rotvec_deg_to_quat_wxyz(k["rotation_vector_deg"]))
        else:
            return None
        wps.append(WaypointPose(tick=int(k["tick"]), position_base_m=pos, quaternion_wxyz=quat))
    return MotionProposal(
        observation_id=obs_id,
        stage=stage,
        waypoints=tuple(wps),
        gripper_command=gripper,
        horizon_ticks=horizon,
        interpolation_samples=interpolation_samples,
    )


def apply_repaired_waypoints_to_action(
    original_action: dict[str, Any],
    repaired_waypoints: tuple[WaypointPose, ...],
    observation: Any = None,
) -> dict[str, Any] | None:
    """Project repaired ``WaypointPose`` positions back into the exact caller action schema."""
    if not repaired_waypoints:
        return None
    stage = original_action.get("stage")
    repaired = copy.deepcopy(original_action)

    if stage == "move_to":
        state = getattr(observation, "state", {}) if observation is not None else {}
        current = _extract_eef_pose_m(state)
        if current is None:
            return None
        cur_pos, _ = current
        new_target = np.asarray(repaired_waypoints[-1].position_base_m, dtype=np.float64)
        new_delta_mm = np.round((new_target - cur_pos) * 1000.0, 2)
        repaired["delta_position_mm"] = [float(v) for v in new_delta_mm]
        return repaired

    if stage == "motion_traj":
        knots = repaired.get("knots")
        if not isinstance(knots, list) or len(knots) != len(repaired_waypoints):
            return None
        for knot, wp in zip(knots, repaired_waypoints, strict=True):
            if "position_base_mm" in knot:
                knot["position_base_mm"] = [
                    round(float(v) * 1000.0, 2) for v in wp.position_base_m
                ]
            elif "position_base_m" in knot:
                knot["position_base_m"] = [round(float(v), 6) for v in wp.position_base_m]
            else:
                return None
        return repaired

    return None


class System0MotionGate:
    """Zero-tick kinematic, collision, local-repair, and safe-retract gateway beneath System 1."""

    def __init__(
        self,
        backend: MotionSafetyBackend,
        config: System0Config,
        *,
        fallback_from: str | None = None,
    ):
        self.backend = backend
        self.config = config
        self.fallback_from = fallback_from
        self._kin_helper = PandaKinematics(config.effective_robot_spec())
        self.total_checks = 0
        self.allowed_count = 0
        self.rejected_count = 0
        self.repaired_count = 0
        self.depth_advisory_passthrough_count = 0
        self.retract_plans_generated = 0
        self.rejection_counts: dict[str, int] = {}
        self._latencies_ms: list[float] = []
        self._repair_shifts_mm: list[float] = []
        self._depth_rejections_by_obs: dict[str, int] = {}

    def _record(self, verdict: SafetyVerdict) -> SafetyVerdict:
        self.total_checks += 1
        self._latencies_ms.append(float(verdict.latency_ms))
        if verdict.allowed:
            self.allowed_count += 1
            if verdict.repaired:
                self.repaired_count += 1
                self._repair_shifts_mm.append(float(verdict.repair_shift_mm))
            if verdict.advisory_passthrough:
                self.depth_advisory_passthrough_count += 1
        else:
            self.rejected_count += 1
            key = verdict.code.value
            self.rejection_counts[key] = self.rejection_counts.get(key, 0) + 1
        return verdict

    def _apply_soft_depth_retry_cap(
        self, verdict: SafetyVerdict, observation_id: str
    ) -> SafetyVerdict:
        """Cap repeated unsegmented depth-only rejections per observation to avoid loops.

        NEVER relaxes hard safety invariants (workspace, IK, joint limits,
        self-collision, table penetration, or explicit geometric obstacles).
        """
        if verdict.allowed or verdict.code != RejectionCode.ENV_COLLISION:
            return verdict
        if not (verdict.offending_link or "").endswith(":depth_obstacle"):
            return verdict
        cap = int(self.config.max_depth_rejections_per_obs)
        obs_key = observation_id or "__unknown_obs__"
        prev = self._depth_rejections_by_obs.get(obs_key, 0)
        if prev >= cap:
            return SafetyVerdict(
                allowed=True,
                code=RejectionCode.OK,
                reason=(
                    f"Soft depth_obstacle retry cap ({cap}) reached on {obs_key}; "
                    "allowing articulated-contact passthrough after hard kinematic/table/"
                    "self-collision verification passed."
                ),
                backend_name=verdict.backend_name,
                latency_ms=verdict.latency_ms,
                min_clearance_m=verdict.min_clearance_m,
                offending_link=verdict.offending_link,
                advisory_passthrough=True,
                details={
                    "depth_retries_on_obs": prev,
                    "original_reason": verdict.reason,
                },
            )
        self._depth_rejections_by_obs[obs_key] = prev + 1
        return verdict

    def build_scene_from_observation(
        self,
        observation: Any,
        *,
        proposal: MotionProposal | None = None,
        extra_allowlists: tuple[ContactAllowlist, ...] = (),
        base_scene: SafetySceneContext | None = None,
    ) -> SafetySceneContext:
        """Assemble non-privileged ``SafetySceneContext`` from live observation + depth."""
        scene = (
            SafetySceneContext(
                table_z_m=base_scene.table_z_m,
                workspace_center_base_m=base_scene.workspace_center_base_m,
                workspace_radius_m=base_scene.workspace_radius_m,
                spheres=base_scene.spheres,
                boxes=base_scene.boxes,
                depth_map=base_scene.depth_map,
                contact_allowlists=base_scene.contact_allowlists,
                current_q=base_scene.current_q,
                current_eef_pose_base=base_scene.current_eef_pose_base,
            )
            if base_scene is not None
            else SafetySceneContext(table_z_m=self.config.table_z_m)
        )

        state = getattr(observation, "state", {}) if observation is not None else {}
        if scene.current_q is None and isinstance(state.get("joint_positions_rad"), (list, tuple)):
            q_raw = state["joint_positions_rad"]
            if len(q_raw) == self.config.robot_spec.dof:
                scene.current_q = tuple(float(v) for v in q_raw)

        current_pose = _extract_eef_pose_m(state)
        if scene.current_eef_pose_base is None and current_pose is not None:
            scene.current_eef_pose_base = {
                "position_m": current_pose[0].tolist(),
                "quaternion_wxyz": current_pose[1].tolist(),
            }

        # Backproject external calibrated depth into 3D obstacles (excluding robot's own arm).
        if (
            scene.depth_map is None
            and self.config.use_depth_obstacles
            and observation is not None
            and getattr(observation, "query_views", None)
        ):
            ext_view = observation.query_views.get("external")
            depth_arr = (
                getattr(ext_view, "depth_optical_m", None)
                if ext_view is not None
                else None
            )
            if depth_arr is None and ext_view is not None:
                depth_arr = getattr(ext_view, "depth_m", None)
            cal = (
                getattr(ext_view, "camera", None) or getattr(ext_view, "calibration", None)
                if ext_view is not None
                else None
            )
            if depth_arr is not None and cal is not None:
                exclude_caps = ()
                if scene.current_q is not None:
                    exclude_caps = self._kin_helper.forward_kinematics(scene.current_q).capsules
                elif current_pose is not None:
                    ik_cur = self._kin_helper.solve_ik(current_pose[0], current_pose[1])
                    if ik_cur.converged:
                        exclude_caps = self._kin_helper.forward_kinematics(ik_cur.q).capsules
                t_base_cam = getattr(
                    cal,
                    "T_reference_from_camera_optical",
                    getattr(cal, "T_robot_base_from_camera_optical", None),
                )
                if t_base_cam is not None:
                    eff_table_z = (
                        self.config.table_z_m
                        if scene.table_z_m is None
                        else float(scene.table_z_m)
                    )
                    scene.depth_map = depth_to_obstacle_map(
                        depth_arr,
                        cal.K_image_px,
                        t_base_cam,
                        stride=self.config.depth_stride,
                        voxel_size_m=self.config.depth_voxel_size_m,
                        z_min_m=eff_table_z + 0.035,
                        exclude_robot_capsules=exclude_caps,
                        robot_exclusion_margin_m=0.075,
                        source_camera="external",
                    )

        allowlists = list(scene.contact_allowlists) + list(extra_allowlists)
        # Mask out depth points around the current starting gripper pose (any object
        # currently held between the fingers must not be treated as an external obstacle).
        if current_pose is not None and self.config.target_contact_allowlist_radius_m > 0:
            allowlists.append(
                ContactAllowlist(
                    center_base_m=tuple(float(v) for v in current_pose[0]),
                    radius_m=max(0.10, self.config.target_contact_allowlist_radius_m),
                    allow_table_contact=False,
                    label="held_object_start_pose",
                )
            )
        # Permit hand_tcp interaction in a tight neighborhood around the terminal waypoint
        # during grasp, release, or final approach while still protecting upper_arm/forearm.
        if (
            self.config.auto_allow_target_contact_on_grasp
            and proposal is not None
            and proposal.waypoints
            and self.config.target_contact_allowlist_radius_m > 0
        ):
            allowlists.append(
                ContactAllowlist(
                    center_base_m=proposal.waypoints[-1].position_base_m,
                    radius_m=self.config.target_contact_allowlist_radius_m,
                    allow_table_contact=False,
                    label=f"gripper_{proposal.gripper_command}_target",
                )
            )
        scene.contact_allowlists = tuple(allowlists)
        return scene

    def check_proposal(
        self, proposal: MotionProposal, scene: SafetySceneContext | None = None
    ) -> SafetyVerdict:
        """Validate a normalized ``MotionProposal`` and update telemetry."""
        eff_scene = (
            scene
            if scene is not None
            else SafetySceneContext(table_z_m=self.config.table_z_m)
        )
        verdict = self.backend.validate_proposal(proposal, eff_scene)
        verdict = self._apply_soft_depth_retry_cap(verdict, proposal.observation_id)
        return self._record(verdict)

    def validate_controller_action(
        self,
        action: dict[str, Any],
        context: dict[str, Any] | None = None,
        *,
        scene: SafetySceneContext | None = None,
        raise_on_reject: bool = True,
    ) -> SafetyVerdict:
        """Validate an ``eta0_sim.control`` ``motion_traj`` action at 0 physical ticks."""
        proposal = proposal_from_controller_action(
            action, interpolation_samples=self.config.interpolation_samples
        )
        eff_scene = scene or SafetySceneContext(table_z_m=self.config.table_z_m)
        if context:
            ws = context.get("robot_workspace")
            if isinstance(ws, dict) and isinstance(ws.get("chain_outer_sphere"), dict):
                sph = ws["chain_outer_sphere"]
                if eff_scene.workspace_center_base_m is None and "center_base_m" in sph:
                    eff_scene.workspace_center_base_m = tuple(
                        float(v) for v in sph["center_base_m"]
                    )
                if eff_scene.workspace_radius_m is None and "radius_m" in sph:
                    eff_scene.workspace_radius_m = float(sph["radius_m"])
            if eff_scene.current_q is None and isinstance(
                context.get("joint_positions_rad"), (list, tuple)
            ):
                eff_scene.current_q = tuple(float(v) for v in context["joint_positions_rad"])
        verdict = self.check_proposal(proposal, eff_scene)
        if verdict.repaired and verdict.repaired_waypoints:
            verdict.repaired_action = apply_repaired_waypoints_to_action(
                action, verdict.repaired_waypoints
            )
        if raise_on_reject and not verdict.allowed:
            raise System0Rejection(verdict)
        return verdict

    def validate_harness_action(
        self,
        action: dict[str, Any],
        observation: Any,
        *,
        scene: SafetySceneContext | None = None,
        raise_on_reject: bool = False,
    ) -> SafetyVerdict:
        """Validate a harness-level action (``move_to`` / ``motion_traj``) at 0 ticks."""
        proposal = proposal_from_harness_action(
            action, observation, interpolation_samples=self.config.interpolation_samples
        )
        if proposal is None:
            return SafetyVerdict(
                allowed=True,
                code=RejectionCode.OK,
                reason="Non-motion or pose-free action bypassed kinematic check.",
                backend_name=self.backend.name,
            )
        eff_scene = self.build_scene_from_observation(
            observation, proposal=proposal, base_scene=scene
        )
        verdict = self.check_proposal(proposal, eff_scene)
        if verdict.repaired and verdict.repaired_waypoints:
            verdict.repaired_action = apply_repaired_waypoints_to_action(
                action, verdict.repaired_waypoints, observation=observation
            )
        if raise_on_reject and not verdict.allowed:
            raise System0Rejection(verdict)
        return verdict

    def plan_post_release_retract(
        self,
        current_position_base_m: tuple[float, float, float],
        current_quaternion_wxyz: tuple[float, float, float, float],
        *,
        scene: SafetySceneContext | None = None,
        preferred_direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
        distance_m: float | None = None,
        steps: int = 4,
    ) -> SafeRetractPlan:
        """Plan a collision-free post-release retraction along vertical or pull axis."""
        eff_dist = (
            self.config.safe_retract_distance_m if distance_m is None else float(distance_m)
        )
        plan = self.backend.plan_safe_retract(
            current_position_base_m,
            current_quaternion_wxyz,
            scene if scene is not None else SafetySceneContext(table_z_m=self.config.table_z_m),
            preferred_direction=preferred_direction,
            distance_m=eff_dist,
            steps=steps,
        )
        if plan.feasible:
            self.retract_plans_generated += 1
        return plan

    def telemetry(self) -> dict[str, Any]:
        """Return compact episode-level System 0 telemetry for ``RESULT.json``."""
        return {
            "mode": self.config.mode,
            "backend": self.backend.name,
            "fallback_from": self.fallback_from,
            "total_checks": self.total_checks,
            "allowed_count": self.allowed_count,
            "rejected_count": self.rejected_count,
            "repaired_count": self.repaired_count,
            "mean_repair_shift_mm": (
                round(sum(self._repair_shifts_mm) / len(self._repair_shifts_mm), 2)
                if self._repair_shifts_mm
                else 0.0
            ),
            "depth_advisory_passthrough_count": self.depth_advisory_passthrough_count,
            "rejection_counts": dict(self.rejection_counts),
            "retract_plans_generated": self.retract_plans_generated,
            "mean_latency_ms": (
                round(sum(self._latencies_ms) / len(self._latencies_ms), 3)
                if self._latencies_ms
                else 0.0
            ),
            "max_latency_ms": round(max(self._latencies_ms), 3) if self._latencies_ms else 0.0,
        }


def build_system0_gate(
    config: System0Config, *, curobo_engine: Any | None = None
) -> System0MotionGate | None:
    """Instantiate ``System0MotionGate`` from ``System0Config`` (or ``None`` when ``off``)."""
    if not config.enabled:
        return None
    if config.mode == "cpu":
        return System0MotionGate(KinematicCPUBackend(config), config)
    if config.mode == "curobo":
        return System0MotionGate(CuRoboMotionBackend(config, engine=curobo_engine), config)
    if config.mode == "auto":
        if curobo_engine is not None or is_curobo_available():
            return System0MotionGate(CuRoboMotionBackend(config, engine=curobo_engine), config)
        return System0MotionGate(
            KinematicCPUBackend(config), config, fallback_from="curobo"
        )
    raise ValueError(f"unsupported System 0 mode: {config.mode!r}")
