"""Lightweight pure-NumPy 7-DoF Panda IK, joint-limit, and capsule collision backend.

Runs everywhere (macOS, Linux CPU, CI) with zero GPU or simulator dependencies.
Serves both as an immediate safety gate for LIBERO / CPU deployments and as the
deterministic fallback when GPU cuRobo is unavailable.
"""

from __future__ import annotations

import time

import numpy as np

from eta0.system0.config import System0Config
from eta0.system0.kinematics import (
    PandaKinematics,
    check_capsule_scene_collision,
    check_capsule_self_collision,
)
from eta0.system0.types import (
    MotionProposal,
    RejectionCode,
    SafeRetractPlan,
    SafetySceneContext,
    SafetyVerdict,
    WaypointPose,
)
from eta0_sim.control import slerp


def _sample_proposal_poses(
    proposal: MotionProposal,
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Expand knot waypoints into interpolated (knot_idx, tick, pos_m, quat_wxyz) samples."""
    wps = proposal.waypoints
    if not wps:
        return []
    if len(wps) == 1:
        wp = wps[0]
        return [
            (
                0,
                wp.tick,
                np.asarray(wp.position_base_m, dtype=np.float64),
                np.asarray(wp.quaternion_wxyz, dtype=np.float64),
            )
        ]

    n_sub = max(1, int(proposal.interpolation_samples))
    samples: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for seg_idx in range(len(wps) - 1):
        a = wps[seg_idx]
        b = wps[seg_idx + 1]
        pa = np.asarray(a.position_base_m, dtype=np.float64)
        pb = np.asarray(b.position_base_m, dtype=np.float64)
        qa = np.asarray(a.quaternion_wxyz, dtype=np.float64)
        qb = np.asarray(b.quaternion_wxyz, dtype=np.float64)
        start_k = 0 if seg_idx == 0 else 1
        for k in range(start_k, n_sub + 1):
            frac = k / n_sub
            pos = (1.0 - frac) * pa + frac * pb
            quat = slerp(qa, qb, frac)
            tick = round((1.0 - frac) * a.tick + frac * b.tick)
            knot_idx = seg_idx if frac < 0.5 else seg_idx + 1
            samples.append((knot_idx, int(tick), pos, quat))
    return samples


class KinematicCPUBackend:
    """Pure-NumPy 7-DoF Panda IK + joint-limit + capsule collision safety backend."""

    def __init__(self, config: System0Config | None = None):
        self.config = config or System0Config(mode="cpu")
        self.spec = self.config.effective_robot_spec()
        self.kin = PandaKinematics(self.spec)

    @property
    def name(self) -> str:
        return "kinematic_cpu"

    def is_available(self) -> bool:
        return True

    def validate_proposal(
        self,
        proposal: MotionProposal,
        scene: SafetySceneContext,
        *,
        _allow_repair: bool = True,
    ) -> SafetyVerdict:
        t0 = time.perf_counter()
        if not proposal.waypoints:
            return SafetyVerdict(
                allowed=False,
                code=RejectionCode.INVALID_PROPOSAL,
                reason="MotionProposal contains zero waypoints.",
                backend_name=self.name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        samples = _sample_proposal_poses(proposal)
        shoulder = np.array([0.0, 0.0, self.spec.base_shoulder_z_m], dtype=np.float64)
        ws_center = (
            np.asarray(scene.workspace_center_base_m, dtype=np.float64)
            if scene.workspace_center_base_m is not None
            else shoulder
        )
        ws_radius = (
            float(scene.workspace_radius_m)
            if scene.workspace_radius_m is not None
            else self.spec.max_reach_m + self.spec.tcp_offset_z_m
        )

        q_prev: np.ndarray | None = (
            np.asarray(scene.current_q, dtype=np.float64).reshape(7)
            if scene.current_q is not None and len(scene.current_q) == 7
            else None
        )
        solutions: list[tuple[float, ...]] = []
        global_min_clear = float("inf")
        multi_sample = len(samples) > 1
        start_env_clear = float("inf")

        for sample_idx, (knot_idx, tick, pos, quat) in enumerate(samples):
            if not np.isfinite(pos).all() or not np.isfinite(quat).all():
                return SafetyVerdict(
                    allowed=False,
                    code=RejectionCode.INVALID_PROPOSAL,
                    reason=f"Non-finite pose value at knot {knot_idx} (tick {tick}).",
                    backend_name=self.name,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    failed_waypoint_index=knot_idx,
                    failed_tick=tick,
                )

            # 1. Outer kinematic / workspace reach sphere.
            dist_ws = float(np.linalg.norm(pos - ws_center))
            if dist_ws > ws_radius + 1e-6:
                direction = (pos - ws_center) / max(dist_ws, 1e-9)
                suggested = ws_center + direction * max(0.05, ws_radius - 0.02)
                return SafetyVerdict(
                    allowed=False,
                    code=RejectionCode.WORKSPACE_OUT_OF_BOUNDS,
                    reason=(
                        f"Waypoint {knot_idx} (tick {tick}) is {dist_ws:.3f} m from workspace "
                        f"origin, exceeding limit {ws_radius:.3f} m."
                    ),
                    backend_name=self.name,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    failed_waypoint_index=knot_idx,
                    failed_tick=tick,
                    suggested_pose_base_m=tuple(float(v) for v in suggested),
                    min_clearance_m=ws_radius - dist_ws,
                )

            # 2. 7-DoF Panda IK + strict joint limits.
            ik = self.kin.solve_ik(
                pos,
                quat,
                q_init=q_prev,
                position_tol_m=self.config.position_tol_m,
                rotation_tol_rad=self.config.rotation_tol_rad,
            )
            if not ik.converged:
                fk_best = self.kin.forward_kinematics(ik.q)
                return SafetyVerdict(
                    allowed=False,
                    code=RejectionCode.IK_UNREACHABLE,
                    reason=(
                        f"7-DoF Panda IK failed at knot {knot_idx} (tick {tick}): "
                        f"pos_err={ik.position_error_m * 1000:.1f} mm, "
                        f"rot_err={np.degrees(ik.rotation_error_rad):.1f} deg."
                    ),
                    backend_name=self.name,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    failed_waypoint_index=knot_idx,
                    failed_tick=tick,
                    suggested_pose_base_m=tuple(float(v) for v in fk_best.position_m),
                    details={
                        "ik_position_error_m": round(ik.position_error_m, 6),
                        "ik_rotation_error_rad": round(ik.rotation_error_rad, 6),
                    },
                )

            in_limits, bad_joints = self.kin.check_joint_limits(ik.q, margin_rad=0.0)
            if not in_limits:
                return SafetyVerdict(
                    allowed=False,
                    code=RejectionCode.JOINT_LIMIT_VIOLATION,
                    reason=f"Joint limit exceeded on joints {bad_joints} at knot {knot_idx}.",
                    backend_name=self.name,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    failed_waypoint_index=knot_idx,
                    failed_tick=tick,
                    details={"violating_joints": bad_joints},
                )

            fk = self.kin.forward_kinematics(ik.q)

            # 3. Capsule self-collision.
            self_hit, self_clear, self_pair, self_norm = check_capsule_self_collision(
                fk.capsules, min_clearance_m=min(0.004, self.spec.min_clearance_m)
            )
            global_min_clear = min(global_min_clear, self_clear)
            if self_hit:
                suggested = (
                    pos + self_norm * 0.03
                    if self_norm is not None
                    else pos + np.array([0.0, 0.0, 0.03])
                )
                return SafetyVerdict(
                    allowed=False,
                    code=RejectionCode.SELF_COLLISION,
                    reason=(
                        f"Arm self-collision ({self_pair}) at knot {knot_idx} "
                        f"(clearance={self_clear * 1000:.1f} mm)."
                    ),
                    backend_name=self.name,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    failed_waypoint_index=knot_idx,
                    failed_tick=tick,
                    suggested_pose_base_m=tuple(float(v) for v in suggested),
                    min_clearance_m=self_clear,
                    collision_normal=(
                        tuple(float(v) for v in self_norm) if self_norm is not None else None
                    ),
                    offending_link=self_pair,
                )

            # 4. Scene collision (table plane, explicit obstacles, depth obstacle cloud).
            hit_kind, scene_clear, link_label, normal = check_capsule_scene_collision(
                fk.capsules,
                scene,
                default_table_z_m=self.spec.table_z_m,
                min_clearance_m=self.spec.min_clearance_m,
            )
            if multi_sample and sample_idx == 0:
                # Never trap the robot at its current starting pose (knot 0); record baseline
                # clearance so escape motions moving away from a grazing contact are permitted.
                start_env_clear = scene_clear
                q_prev = ik.q
                solutions.append(tuple(float(v) for v in ik.q))
                continue
            global_min_clear = min(global_min_clear, scene_clear)
            if hit_kind is not None:
                # If already grazing at knot 0, permit retreat trajectories that strictly increase
                # clearance rather than penetrating deeper (table penetration is never excused).
                if (
                    hit_kind == "env"
                    and start_env_clear < self.spec.min_clearance_m
                    and scene_clear > start_env_clear + 0.002
                ):
                    q_prev = ik.q
                    solutions.append(tuple(float(v) for v in ik.q))
                    continue
                code = (
                    RejectionCode.TABLE_PENETRATION
                    if hit_kind == "table"
                    else RejectionCode.ENV_COLLISION
                )
                push = max(0.015, self.spec.min_clearance_m - scene_clear + 0.015)
                nvec = normal if normal is not None else np.array([0.0, 0.0, 1.0], dtype=np.float64)
                suggested = pos + nvec * push
                if (
                    hit_kind == "env"
                    and _allow_repair
                    and self.config.enable_local_repair
                    and self.config.max_local_repair_shift_m > 0.0
                ):
                    repaired_verdict = self._try_local_repair(
                        proposal,
                        scene,
                        failed_knot_idx=knot_idx,
                        normal=nvec,
                        needed_shift_m=push,
                        offending_link=link_label,
                        t0=t0,
                    )
                    if repaired_verdict is not None:
                        return repaired_verdict
                return SafetyVerdict(
                    allowed=False,
                    code=code,
                    reason=(
                        f"{'Table penetration' if hit_kind == 'table' else 'Obstacle collision'} "
                        f"on {link_label} at knot {knot_idx} "
                        f"(clearance={scene_clear * 1000:.1f} mm)."
                    ),
                    backend_name=self.name,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    failed_waypoint_index=knot_idx,
                    failed_tick=tick,
                    suggested_pose_base_m=tuple(float(v) for v in suggested),
                    min_clearance_m=scene_clear,
                    collision_normal=tuple(float(v) for v in nvec),
                    offending_link=link_label,
                )

            q_prev = ik.q
            solutions.append(tuple(float(v) for v in ik.q))

        return SafetyVerdict(
            allowed=True,
            code=RejectionCode.OK,
            reason=(
                f"Verified {len(samples)} interpolated poses "
                "(IK, limits, self & env collision)."
            ),
            backend_name=self.name,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            joint_solutions=tuple(solutions),
            min_clearance_m=None if not np.isfinite(global_min_clear) else global_min_clear,
        )

    def _try_local_repair(
        self,
        proposal: MotionProposal,
        scene: SafetySceneContext,
        *,
        failed_knot_idx: int,
        normal: np.ndarray,
        needed_shift_m: float,
        offending_link: str | None,
        t0: float,
    ) -> SafetyVerdict | None:
        """Locally project offending future waypoint(s) clear of soft ENV_COLLISION.

        Bounded strictly by ``max_local_repair_shift_m`` and re-verified through full
        7-DoF IK, joint limits, self-collision, table plane, and env-collision checks.
        Never mutates knot 0 on multi-waypoint motions (preserves start state).
        """
        max_shift = float(self.config.max_local_repair_shift_m)
        if needed_shift_m > max_shift + 0.01:
            return None
        n_norm = float(np.linalg.norm(normal))
        n_unit = normal / n_norm if n_norm > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        blended = n_unit + 0.5 * up
        blended = blended / max(float(np.linalg.norm(blended)), 1e-9)

        directions: list[np.ndarray] = [n_unit, blended, up]
        mags = sorted(
            {
                round(min(needed_shift_m, max_shift), 4),
                round(min(needed_shift_m + 0.012, max_shift), 4),
                round(max_shift, 4),
            }
        )
        mags = [m for m in mags if 0.0 < m <= max_shift + 1e-6]

        wps = list(proposal.waypoints)
        target_idx = 0 if len(wps) == 1 else max(1, min(failed_knot_idx, len(wps) - 1))

        for mag in mags:
            for direction in directions:
                new_wps = list(wps)
                orig = wps[target_idx]
                shifted = np.asarray(orig.position_base_m, dtype=np.float64) + direction * mag
                new_wps[target_idx] = WaypointPose(
                    tick=orig.tick,
                    position_base_m=tuple(float(v) for v in shifted),
                    quaternion_wxyz=orig.quaternion_wxyz,
                )
                candidate = MotionProposal(
                    observation_id=proposal.observation_id,
                    stage=proposal.stage,
                    waypoints=tuple(new_wps),
                    gripper_command=proposal.gripper_command,
                    control_hz=proposal.control_hz,
                    horizon_ticks=proposal.horizon_ticks,
                    interpolation_samples=proposal.interpolation_samples,
                    metadata=dict(proposal.metadata, locally_repaired=True),
                )
                verdict = self.validate_proposal(candidate, scene, _allow_repair=False)
                if verdict.allowed:
                    verdict.repaired = True
                    verdict.repaired_waypoints = candidate.waypoints
                    verdict.repair_shift_mm = round(mag * 1000.0, 2)
                    verdict.offending_link = offending_link
                    verdict.latency_ms = (time.perf_counter() - t0) * 1000.0
                    verdict.reason = (
                        f"Locally repaired ENV_COLLISION on {offending_link} at knot {target_idx} "
                        f"by shifting {verdict.repair_shift_mm:.1f} mm."
                    )
                    return verdict
        return None

    def plan_safe_retract(
        self,
        current_position_base_m: tuple[float, float, float],
        current_quaternion_wxyz: tuple[float, float, float, float],
        scene: SafetySceneContext,
        *,
        preferred_direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
        distance_m: float = 0.04,
        steps: int = 4,
    ) -> SafeRetractPlan:
        """Plan a collision-free post-release retraction (vertical or axis-aligned pull)."""
        start = np.asarray(current_position_base_m, dtype=np.float64).reshape(3)
        quat = tuple(float(v) for v in current_quaternion_wxyz)
        pref = np.asarray(preferred_direction, dtype=np.float64).reshape(3)
        pref_norm = float(np.linalg.norm(pref))
        if pref_norm <= 1e-9:
            pref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            pref = pref / pref_norm

        candidates: list[np.ndarray] = [
            pref,
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            np.array([-1.0, 0.0, 0.0], dtype=np.float64),
            np.array([-0.7071, 0.0, 0.7071], dtype=np.float64),
            np.array([0.0, 0.7071, 0.7071], dtype=np.float64),
            np.array([0.0, -0.7071, 0.7071], dtype=np.float64),
        ]
        # Deduplicate near-identical unit directions while preserving preference order.
        unique_dirs: list[np.ndarray] = []
        for cand in candidates:
            c = cand / float(np.linalg.norm(cand))
            if not any(float(c @ existing) > 0.995 for existing in unique_dirs):
                unique_dirs.append(c)

        n_steps = max(1, int(steps))
        last_reason = "no feasible retract direction found"
        for direction in unique_dirs:
            wps = tuple(
                WaypointPose(
                    tick=i,
                    position_base_m=tuple(
                        float(v) for v in (start + direction * (distance_m * i / n_steps))
                    ),
                    quaternion_wxyz=quat,
                )
                for i in range(n_steps + 1)
            )
            proposal = MotionProposal(
                observation_id="system0_retract",
                stage="safe_retract",
                waypoints=wps,
                gripper_command="open",
                horizon_ticks=n_steps + 1,
                interpolation_samples=2,
            )
            verdict = self.validate_proposal(proposal, scene)
            if verdict.allowed:
                return SafeRetractPlan(
                    feasible=True,
                    waypoints=wps,
                    direction_unit=tuple(float(v) for v in direction),
                    retract_distance_m=float(distance_m),
                    backend_name=self.name,
                    reason=(
                        f"Planned collision-free {distance_m * 1000:.1f} mm retract along "
                        f"{[round(float(v), 2) for v in direction]}."
                    ),
                    joint_solutions=verdict.joint_solutions,
                    min_clearance_m=verdict.min_clearance_m,
                )
            last_reason = verdict.reason

        return SafeRetractPlan(
            feasible=False,
            waypoints=(),
            direction_unit=tuple(float(v) for v in pref),
            retract_distance_m=float(distance_m),
            backend_name=self.name,
            reason=f"All retract candidates blocked; last failure: {last_reason}",
        )
