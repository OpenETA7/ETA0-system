"""Official RoboDojo Isaac Sim EvalEnv adapter for ``robodojo_dual``.

Provides both:
- :class:`RoboDojoEvalEnvAdapter` — synchronous single-room adapter suitable for
  direct use inside ``XPolicyLab``'s ``eval_one_episode(TASK_ENV, model_client)``
  or standalone ``DualSystemRunner(benchmark=..., ...)``.
- :class:`MultiRoomRoboDojoCoordinator` + :class:`RoomBenchmarkSlice` — lockstep
  multi-room coordinator running ``N`` concurrent episodes inside one GPU
  ``EvalEnv(num_envs=N)`` via batched ``take_action_batch`` / ``get_obs_batch``.

Physics & step-budget design notes (verified against RoboDojo ``EvalEnv``):
- RoboDojo's ``EvalEnv.process_control_info()`` already expands **every single**
  ``take_action()`` call into ``collect_interval`` (default 10) physics frames
  (first 80% joint-space linear interpolation + last 20% target hold), while
  incrementing ``take_action_cnt`` by 1 against ``step_lim``.
- Over-interpolating in the adapter (e.g., 2–5 mm per ``take_action``) double-
  interpolates the trajectory and exhausts ``step_lim`` after ~10–15 macro turns.
- Conversely, naively actuating the gripper on sub-step #1 of a combined move
  (e.g., ``move_to(dz=-25, gripper="open")``) drops objects mid-air or closes on
  empty air before arrival.
- This adapter uses adaptive Cartesian stepping (20 mm / 12° in free space,
  10 mm / 8° for fine/low-altitude moves, capped at ``max_substeps_per_move=8``),
  defers gripper transitions strictly until after the arm arrives at the final
  target knot (plus bounded in-place settle sub-steps), and solves IK with
  chained/live joint seeding at every sub-step.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from robodojo_dual.primitives import QueryViewLike, RoboDojoObservation
from tcp_overlay import CameraCalibration, RobotGeometry

# Fixed X5 parallel-jaw geometry verified against deployed RoboDojo robot assets.
# Native reported pose is ``link6`` (+X points toward fingertips; fingers slide
# along +/-Y; native 0.145 m grip bias lies within the pads). In calibrated TCP
# frame, +Z is the approach axis and +X is the jaw-opening axis.
X5_TCP_FROM_LINK = np.array(
    [
        [0.0, 0.0, 1.0, 0.145],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)
_X5_LINK_FROM_TCP = np.linalg.inv(X5_TCP_FROM_LINK)


def link_to_tcp(transform: Any) -> np.ndarray:
    """Convert a 4x4 world-to-link6 transform into calibrated TCP frame."""
    return np.asarray(transform, dtype=float) @ X5_TCP_FROM_LINK


def tcp_to_link(transform: Any) -> np.ndarray:
    """Convert a 4x4 calibrated TCP transform back into native link6 frame."""
    return np.asarray(transform, dtype=float) @ _X5_LINK_FROM_TCP


def _to_numpy(value: Any, *, dtype: Any = float) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def rotvec_deg_to_matrix(rotvec_deg: Any) -> np.ndarray:
    """Convert a 3-vector axis-angle rotation in degrees to a 3x3 rotation matrix."""
    vec = np.asarray(rotvec_deg, dtype=float) * (math.pi / 180.0)
    angle = float(np.linalg.norm(vec))
    if angle < 1e-12:
        return np.eye(3, dtype=float)
    x, y, z = vec / angle
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)
    return (
        np.eye(3, dtype=float)
        + math.sin(angle) * cross
        + (1.0 - math.cos(angle)) * (cross @ cross)
    )


def matrix_to_rotvec_deg(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a 3-vector axis-angle rotation in degrees."""
    r = np.asarray(rot, dtype=float)
    cos_t = max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) / 2.0))
    theta = math.acos(cos_t)
    if theta < 1e-8:
        return np.zeros(3, dtype=float)
    if abs(math.pi - theta) < 1e-5:
        diag = np.maximum(0.0, (np.diag(r) + 1.0) / 2.0)
        axis = np.sqrt(diag)
        if r[0, 1] < 0:
            axis[1] = -axis[1]
        if r[0, 2] < 0:
            axis[2] = -axis[2]
        n = float(np.linalg.norm(axis))
        axis = axis / n if n > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        axis = np.array(
            [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]],
            dtype=float,
        ) / (2.0 * math.sin(theta))
    return axis * math.degrees(theta)


def quat_wxyz_to_matrix(q: Any) -> np.ndarray:
    """Convert a scalar-first quaternion ``[w, x, y, z]`` into a 3x3 rotation matrix."""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=float)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def matrix_to_quat_wxyz(rot: np.ndarray) -> list[float]:
    """Convert a 3x3 rotation matrix into a unit scalar-first quaternion ``[w, x, y, z]``."""
    m = np.asarray(rot, dtype=float)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return [w / n, x / n, y / n, z / n]


def pose_wxyz_to_T(pose7: Any, origin: np.ndarray) -> np.ndarray:
    """Convert RoboDojo ``[x, y, z, qw, qx, qy, qz]`` pose into env-local 4x4 matrix."""
    arr = _to_numpy(pose7, dtype=float).reshape(-1)
    pos = arr[:3].copy()
    # Subtract env origin only if native pose is reported in global world coords.
    if np.linalg.norm(origin[:2]) > 2.0 and np.linalg.norm(pos[:2] - origin[:2]) < 1.8:
        pos = pos - origin
    T = np.eye(4, dtype=float)
    T[:3, :3] = quat_wxyz_to_matrix(arr[3:7])
    T[:3, 3] = pos
    return T


def T_to_pose_wxyz(T: np.ndarray) -> list[float]:
    """Convert a 4x4 transform into ``[x, y, z, qw, qx, qy, qz]``."""
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3])] + matrix_to_quat_wxyz(T[:3, :3])


def exact_rigid_sensor_record(
    camera: Any,
    *,
    rgb_shape: tuple[int, ...],
    depth_shape: tuple[int, ...],
    environment_origin: Any,
) -> dict[str, Any]:
    """Analytical SE(3) rigid inverse of Isaac ``view_matrix_ros``.

    Avoids float32 4x4 inversion drift at large multi-env ``env_spacing`` offsets
    (e.g., ``x = 7..14 m``) by orthogonalizing the rotation via SVD and subtracting
    ``environment_origin`` analytically.
    """
    width, height = camera.get_resolution()
    if tuple(rgb_shape[:2]) != (height, width) or tuple(depth_shape) != (height, width):
        raise ValueError(
            f"RGB/depth/sensor resolution mismatch: {rgb_shape}, {depth_shape}, {(height, width)}"
        )
    k = _to_numpy(camera.get_intrinsics_matrix(), dtype=float)
    view = _to_numpy(camera.get_view_matrix_ros(), dtype=float)
    origin = _to_numpy(environment_origin, dtype=float).reshape(3)
    if not np.allclose(view[3], [0, 0, 0, 1], atol=1e-3) and np.allclose(
        view[:, 3], [0, 0, 0, 1], atol=1e-3
    ):
        view = view.T
    R_v = view[:3, :3]
    t_v = view[:3, 3]
    u, _, vt = np.linalg.svd(R_v)
    R_v_orth = u @ vt
    if np.linalg.det(R_v_orth) < 0:
        u[:, -1] *= -1
        R_v_orth = u @ vt
    orth_err = float(np.max(np.abs(R_v.T @ R_v - np.eye(3))))
    if orth_err > 1e-2:
        raise ValueError(
            f"Camera view rotation non-orthogonal (err={orth_err:.3e}, view={view.tolist()})"
        )
    R_cw = R_v_orth.T
    t_cw = -(R_cw @ t_v) - origin
    T_cw = np.eye(4, dtype=float)
    T_cw[:3, :3] = R_cw
    T_cw[:3, 3] = t_cw
    return {
        "intrinsics": {
            "fx": float(k[0, 0]),
            "fy": float(k[1, 1]),
            "cx": float(k[0, 2]) - 0.5,
            "cy": float(k[1, 2]) - 0.5,
            "width": int(width),
            "height": int(height),
        },
        "extrinsics": {
            "camera_to_world": T_cw.tolist(),
        },
    }


@dataclass(frozen=True)
class SubstepConfig:
    """Controls how macro actions compile into native RoboDojo ``take_action`` sub-steps.

    Defaults keep a 55-macro episode around ~220–300 native ``take_action`` calls
    (comfortably below RoboDojo's ``step_lim``) while using finer Cartesian steps
    for short/low-altitude placement moves and deferring gripper actuation until
    after the arm arrives at the target pose.
    """

    max_trans_mm_per_substep: float = 20.0
    gentle_transport: bool = False
    fine_trans_mm_per_substep: float = 10.0
    max_rot_deg_per_substep: float = 12.0
    fine_rot_deg_per_substep: float = 8.0
    fine_move_threshold_mm: float = 30.0
    fine_low_z_threshold_m: float = 0.86
    max_substeps_per_move: int = 8
    max_substeps_per_waypoint: int = 6
    inplace_close_substeps: int = 5
    inplace_open_substeps: int = 3
    post_move_close_settle_substeps: int = 3
    post_move_open_settle_substeps: int = 2
    defer_gripper_to_final_knot: bool = True
    chain_ik_seed: bool = True
    min_tcp_z_m: float = 0.742
    max_move_norm_mm: float = 100.0
    max_rot_norm_deg: float = 30.0
    guard_ik_continuity: bool = False


def continuous_ik_step(previous, proposed, limit_rad=1.5):
    """Check the actual vector sent to the linearly interpolating simulator.

    Do not reduce angles modulo 2π. Equivalent end rotations can imply a full
    turn of a joint during interpolation. Reject branch changes before dispatch.
    """
    a, b = np.asarray(previous, dtype=float), np.asarray(proposed, dtype=float)
    if a.shape != (6,) or b.shape != (6,) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return False
    return bool(np.max(np.abs(b-a)) <= limit_rad)


def resolve_target_gripper(grip_cmd: Any, current_g: float) -> float:
    """Resolve symbolic or continuous gripper command to ``[0.0, 1.0]`` openness."""
    if grip_cmd == "open":
        return 1.0
    if grip_cmd == "close":
        return 0.0
    if isinstance(grip_cmd, (int, float)) and not isinstance(grip_cmd, bool):
        return float(max(0.0, min(1.0, float(grip_cmd))))
    return float(current_g)


def plan_cartesian_knots(
    T_cur: np.ndarray,
    action: dict[str, Any],
    *,
    current_g: float,
    cfg: SubstepConfig,
) -> tuple[list[tuple[np.ndarray, float]], str | None]:
    """Expand ``move_to`` / ``motion_traj`` into ``[(T_tcp, gripper_openness), ...]``.

    When ``cfg.defer_gripper_to_final_knot`` is True, all intermediate motion knots
    preserve ``current_g`` so objects are never dropped mid-air during a descent or
    pinched prematurely before reaching the target pose; the gripper transition is
    appended as bounded in-place settle sub-steps at the final target pose.
    """
    stage = action.get("stage")
    target_g = resolve_target_gripper(action.get("gripper", "hold"), current_g)
    grip_changed = abs(target_g - current_g) > 1e-3

    motion_knots: list[np.ndarray] = []
    if stage == "move_to":
        delta_m = np.asarray(action["delta_mm"], dtype=float) / 1000.0
        rot_deg = np.asarray(action["rotation_vector_deg"], dtype=float)
        dist_mm = float(np.linalg.norm(delta_m) * 1000.0)
        ang_deg = float(np.linalg.norm(rot_deg))
        if dist_mm < 1e-3 and ang_deg < 1e-3:
            if target_g < current_g - 1e-3:
                n_sub = cfg.inplace_close_substeps
            elif grip_changed:
                n_sub = cfg.inplace_open_substeps
            else:
                n_sub = 1
            return [(T_cur.copy(), target_g) for _ in range(n_sub)], None

        target_z = float(T_cur[2, 3] + delta_m[2])
        is_fine = (
            dist_mm <= cfg.fine_move_threshold_mm
            or (delta_m[2] < -1e-4 and target_z < cfg.fine_low_z_threshold_m)
        )
        if cfg.gentle_transport and current_g < 0.5:
            is_fine = True
        t_step = cfg.fine_trans_mm_per_substep if is_fine else cfg.max_trans_mm_per_substep
        r_step = cfg.fine_rot_deg_per_substep if is_fine else cfg.max_rot_deg_per_substep
        n_sub = max(1, int(math.ceil(dist_mm / t_step)), int(math.ceil(ang_deg / r_step)))
        n_sub = min(n_sub, cfg.max_substeps_per_move)
        for k in range(1, n_sub + 1):
            alpha = k / n_sub
            T_k = np.eye(4, dtype=float)
            T_k[:3, :3] = rotvec_deg_to_matrix(rot_deg * alpha) @ T_cur[:3, :3]
            T_k[:3, 3] = T_cur[:3, 3] + delta_m * alpha
            motion_knots.append(T_k)

    elif stage == "motion_traj":
        wps = action.get("waypoints") or []
        prev_T = T_cur.copy()
        for wp in wps:
            tgt_xyz = np.asarray(wp["xyz_mm"], dtype=float) / 1000.0
            R_rv = rotvec_deg_to_matrix(wp["rotation_vector_deg"])
            # Support both cumulative-delta rotvec (R_rv @ T_cur) and absolute rotvec (R_rv).
            R_cand_delta = R_rv @ T_cur[:3, :3]
            R_cand_abs = R_rv
            ang_delta = float(
                np.linalg.norm(matrix_to_rotvec_deg(R_cand_delta @ prev_T[:3, :3].T))
            )
            ang_abs = float(
                np.linalg.norm(matrix_to_rotvec_deg(R_cand_abs @ prev_T[:3, :3].T))
            )
            tgt_R = R_cand_delta if ang_delta <= ang_abs else R_cand_abs
            d_mm = float(np.linalg.norm(tgt_xyz - prev_T[:3, 3]) * 1000.0)
            rel_rv = matrix_to_rotvec_deg(tgt_R @ prev_T[:3, :3].T)
            a_deg = float(np.linalg.norm(rel_rv))
            is_fine = d_mm <= cfg.fine_move_threshold_mm or (
                tgt_xyz[2] < prev_T[2, 3] - 1e-4
                and float(tgt_xyz[2]) < cfg.fine_low_z_threshold_m
            )
            t_step = cfg.fine_trans_mm_per_substep if is_fine else cfg.max_trans_mm_per_substep
            r_step = cfg.fine_rot_deg_per_substep if is_fine else cfg.max_rot_deg_per_substep
            n_sub = max(1, int(math.ceil(d_mm / t_step)), int(math.ceil(a_deg / r_step)))
            n_sub = min(n_sub, cfg.max_substeps_per_waypoint)
            for k in range(1, n_sub + 1):
                alpha = k / n_sub
                T_k = np.eye(4, dtype=float)
                T_k[:3, :3] = rotvec_deg_to_matrix(rel_rv * alpha) @ prev_T[:3, :3]
                T_k[:3, 3] = prev_T[:3, 3] + (tgt_xyz - prev_T[:3, 3]) * alpha
                motion_knots.append(T_k)
            prev_T = motion_knots[-1].copy()
    else:
        return [], "unsupported_stage"

    # Tabletop penetration safety check before sending any sub-step to PhysX.
    for T_k in motion_knots:
        if float(T_k[2, 3]) < cfg.min_tcp_z_m:
            return [], "physical_contact_penetration_limit"

    if not cfg.defer_gripper_to_final_knot or not grip_changed:
        return [(T_k, target_g) for T_k in motion_knots], None

    final_T = motion_knots[-1]
    dz_total_m = float(final_T[2, 3] - T_cur[2, 3])
    # If OPENING while retreating upward (dz > +10 mm, e.g. reopen_and_retreat or
    # release-and-lift), release in-place at T_cur FIRST so the object is not
    # carried up and dropped from mid-air, then lift with gripper open.
    if target_g > current_g + 1e-3 and dz_total_m > 0.010:
        pre_n = max(1, cfg.post_move_open_settle_substeps)
        planned: list[tuple[np.ndarray, float]] = [(T_cur.copy(), target_g) for _ in range(pre_n)]
        planned.extend((T_k, target_g) for T_k in motion_knots)
        return planned, None

    # Otherwise (closing, or opening after a lateral/downward placement move),
    # keep current gripper state during motion; actuate & settle only at final pose.
    planned = [(T_k, current_g) for T_k in motion_knots]
    settle_n = (
        cfg.post_move_close_settle_substeps
        if target_g < current_g - 1e-3
        else cfg.post_move_open_settle_substeps
    )
    for _ in range(max(1, settle_n)):
        planned.append((final_T.copy(), target_g))
    return planned, None


def _solve_ik_with_seed(
    env: Any,
    *,
    robot: Any,
    env_idx: int,
    target_pose_wxyz: list[float],
    seed_qpos: list[float] | None,
) -> dict[str, Any]:
    """Solve IK using chained ``seed_qpos`` when the planner API exposes it, else ``solve_ik``."""
    rm = env.robot_manager
    if (
        seed_qpos is not None
        and hasattr(rm, "ik_solver")
        and isinstance(rm.ik_solver, dict)
        and getattr(robot, "robot_name", None) in rm.ik_solver
    ):
        planner = rm.ik_solver[robot.robot_name]
        if hasattr(planner, "solve_ik_to_joint") and hasattr(robot, "entity_origin_pose"):
            return planner.solve_ik_to_joint(
                seed_qpos,
                deepcopy(target_pose_wxyz),
                real_robot_pose=deepcopy(robot.entity_origin_pose),
            )
    return rm.solve_ik(
        target_pose=target_pose_wxyz,
        env_idx=env_idx,
        robot=robot,
        trans="world",
    )


def validate_physical_action(
    action: dict[str, Any],
    *,
    expected_obs_id: str | None,
    cfg: SubstepConfig,
) -> None:
    """Validate ``move_to`` / ``motion_traj`` action contract before execution."""
    if expected_obs_id is not None and action.get("observation_id") != expected_obs_id:
        raise ValueError("stale observation_id")
    role = action.get("role")
    if role not in ("left", "right"):
        raise ValueError("role must be left or right")
    stage = action.get("stage")
    if stage == "move_to":
        delta = np.asarray(action["delta_mm"], dtype=float)
        rot = np.asarray(action["rotation_vector_deg"], dtype=float)
        if (
            np.linalg.norm(delta) > cfg.max_move_norm_mm + 1e-6
            or np.linalg.norm(rot) > cfg.max_rot_norm_deg + 1e-6
        ):
            raise ValueError(
                f"delta exceeds {cfg.max_move_norm_mm:g}mm or {cfg.max_rot_norm_deg:g}deg"
            )
    elif stage == "motion_traj":
        wps = action.get("waypoints") or []
        if not (1 <= len(wps) <= 4):
            raise ValueError("motion_traj requires 1..4 waypoints")
    else:
        raise ValueError(f"Unsupported physical stage: {stage}")


class MultiRoomRoboDojoCoordinator:
    """Owns one Isaac Sim ``EvalEnv(num_envs=N)`` on the main thread for ``N`` rooms.

    Supports both lockstep multi-room execution (via :meth:`run_event_loop` +
    :class:`RoomBenchmarkSlice`) and direct synchronous single-room execution
    (via :class:`RoboDojoEvalEnvAdapter`).
    """

    def __init__(
        self,
        env: Any,
        num_envs: int = 1,
        *,
        substep_config: SubstepConfig | None = None,
        sensor_record_fn: Callable[..., dict[str, Any]] = exact_rigid_sensor_record,
        link_to_tcp_fn: Callable[[Any], np.ndarray] = link_to_tcp,
        tcp_to_link_fn: Callable[[Any], np.ndarray] = tcp_to_link,
        external_camera_name: str = "cam_head",
        left_wrist_camera_name: str = "cam_left_wrist",
        right_wrist_camera_name: str = "cam_right_wrist",
        coalesce_window_s: float = 1.5,
    ) -> None:
        self.env = env
        self.num_envs = int(num_envs)
        self.cfg = substep_config or SubstepConfig()
        self.sensor_record = sensor_record_fn
        self.link_to_tcp = link_to_tcp_fn
        self.tcp_to_link = tcp_to_link_fn
        self.external_camera_name = external_camera_name
        self.left_wrist_camera_name = left_wrist_camera_name
        self.right_wrist_camera_name = right_wrist_camera_name
        self.coalesce_window_s = float(coalesce_window_s)

        origins = env.robot_manager.scene.env_origins
        self.origins = _to_numpy(origins, dtype=float)
        if self.origins.ndim == 1:
            self.origins = self.origins.reshape(1, 3)

        self.target_robots: dict[str, Any] = {}
        self.arm_keys: dict[str, str] = {}
        self.grip_keys: dict[str, str] = {}
        for r in env.robot_manager.robot_list:
            if getattr(r, "type", "target") != "target":
                continue
            role = "left" if "left" in str(r.arm_name).lower() else "right"
            self.target_robots[role] = r
            self.arm_keys[role] = env.robot_manager.process_name(r.arm_name)
            self.grip_keys[role] = env.robot_manager.process_name(r.gripper_name)

        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)

        self.obs_cache: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self.cam_cal_cache: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        self.obs_serial: list[int] = [0] * self.num_envs
        self.active_role: list[str] = ["right"] * self.num_envs
        self.gripper_val: list[dict[str, float]] = [
            {"left": 1.0, "right": 1.0} for _ in range(self.num_envs)
        ]
        self.action_index: list[int] = [0] * self.num_envs
        self.last_feedback: list[dict[str, Any] | None] = [None] * self.num_envs
        self.room_done: list[bool] = [False] * self.num_envs
        self.native_success: list[bool] = [False] * self.num_envs
        self.native_terminal: list[bool] = [False] * self.num_envs
        self.native_score: list[float] = [0.0] * self.num_envs
        self.frames_executed: list[int] = [0] * self.num_envs

        self.pending: dict[int, tuple[dict[str, Any], threading.Event, dict[str, Any]]] = {}

    def refresh_observations(self, env_idx_list: list[int]) -> None:
        """Main-thread only: capture RGB-D & calibrated camera records for ``env_idx_list``."""
        obs_batch = self.env.get_obs_batch(env_idx_list=env_idx_list)
        cm = self.env.camera_manager
        proc_scores = None
        if hasattr(self.env, "reward_manager") and hasattr(self.env.reward_manager, "get_score"):
            try:
                proc_scores = self.env.reward_manager.get_score()
            except Exception:
                proc_scores = None

        for pos, obs_raw in enumerate(obs_batch):
            i = int(obs_raw.get("env_idx", env_idx_list[pos]))
            self.obs_cache[i] = obs_raw
            self.obs_serial[i] += 1
            origin = self.origins[i]
            cals: dict[str, Any] = {}
            names = cm.camera_names[i]
            vision = obs_raw.get("vision", {})
            for cam_k, cam_name in enumerate(names):
                frame = vision.get(cam_name, {})
                rgb = frame.get("color")
                depth = frame.get("depth")
                if rgb is not None and depth is not None:
                    rgb_arr = _to_numpy(rgb, dtype=np.uint8)
                    dep_arr = _to_numpy(depth, dtype=np.float32)
                    cals[cam_name] = self.sensor_record(
                        cm.cameras[i][cam_k],
                        rgb_shape=rgb_arr.shape,
                        depth_shape=dep_arr.shape,
                        environment_origin=origin,
                    )
            self.cam_cal_cache[i] = cals

            end_f = bool(self.env.end_flag[i])
            succ_f = bool(self.env.success[i]) and end_f
            self.native_terminal[i] = end_f
            self.native_success[i] = succ_f
            if succ_f:
                self.native_score[i] = 100.0
            elif proc_scores is not None and i < len(proc_scores):
                self.native_score[i] = float(proc_scores[i])

    def get_current_tcp_poses(self, env_idx: int) -> dict[str, np.ndarray]:
        state = self.obs_cache[env_idx].get("state", {})
        origin = self.origins[env_idx]
        poses: dict[str, np.ndarray] = {}
        for role in ("left", "right"):
            raw = state.get(f"{role}_ee_pose")
            if raw is not None:
                T_link = pose_wxyz_to_T(raw, origin)
                poses[role] = self.link_to_tcp(T_link)
        return poses

    def get_current_joints(self, env_idx: int) -> dict[str, list[float]]:
        state = self.obs_cache[env_idx].get("state", {})
        out: dict[str, list[float]] = {}
        for role, arm_key in self.arm_keys.items():
            cur = state.get(arm_key)
            if cur is None:
                jp = self.env.robot_manager.get_joint(
                    self.target_robots[role], env_idx_list=[env_idx]
                )[env_idx]
                arr = _to_numpy(jp, dtype=float)
            else:
                arr = _to_numpy(cur, dtype=float)
            out[role] = arr.reshape(-1)[:6].tolist()
        return out

    def build_observation(self, env_idx: int) -> RoboDojoObservation:
        with self.lock:
            raw = self.obs_cache[env_idx]
            cals = self.cam_cal_cache[env_idx]
            serial = self.obs_serial[env_idx]
            role = self.active_role[env_idx]
            grip_open = {r: (v >= 0.5) for r, v in self.gripper_val[env_idx].items()}
            act_idx = self.action_index[env_idx]
            prev_fb = deepcopy(self.last_feedback[env_idx])
            tcp_poses = self.get_current_tcp_poses(env_idx)

        obs_id = f"env{env_idx}-obs-{serial:04d}"
        vision = raw.get("vision", {})

        def make_view(cam_name: str) -> tuple[Image.Image, CameraCalibration, np.ndarray]:
            frame = vision[cam_name]
            rgb_arr = _to_numpy(frame["color"], dtype=np.uint8)[..., :3]
            dep_arr = _to_numpy(frame["depth"], dtype=np.float32)
            dep_arr = np.where(np.isfinite(dep_arr) & (dep_arr > 0.0), dep_arr, np.nan).astype(
                np.float32
            )
            rec = cals[cam_name]
            intr = rec["intrinsics"]
            K = [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]]
            T_cw = np.asarray(rec["extrinsics"]["camera_to_world"], dtype=float)
            cal = CameraCalibration(
                K, T_cw, (int(intr["width"]), int(intr["height"])), "world", obs_id, cam_name
            )
            return Image.fromarray(rgb_arr), cal, dep_arr

        ext_img, ext_cal, ext_dep = make_view(self.external_camera_name)
        wrist_cam_name = (
            self.right_wrist_camera_name if role == "right" else self.left_wrist_camera_name
        )
        wrist_img, wrist_cal, wrist_dep = make_view(wrist_cam_name)

        tcp = tcp_poses[role]
        robot = RobotGeometry(tcp[:3, 3].tolist(), "world", obs_id, f"x5_{role}_tcp")
        state = {
            "active_wrist_role": role,
            "action_index": act_idx,
            "tcp_poses": {r: mat.tolist() for r, mat in tcp_poses.items()},
            "gripper_open": grip_open,
            "gripper_openness": dict(self.gripper_val[env_idx]),
            "previous_execution": prev_fb,
        }
        qviews = {
            "external": QueryViewLike(ext_img, ext_cal, ext_dep),
            "wrist": QueryViewLike(wrist_img, wrist_cal, wrist_dep),
        }
        return RoboDojoObservation(ext_img, wrist_img, wrist_cal, robot, state, qviews)

    def _compile_room_substeps(
        self, env_idx: int, action: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Compile ``move_to`` / ``motion_traj`` into joint sub-steps with chained IK seeding."""
        role = action["role"]
        self.active_role[env_idx] = role
        tcp_poses = self.get_current_tcp_poses(env_idx)
        T_cur = tcp_poses[role].copy()
        cur_g = self.gripper_val[env_idx][role]

        planned_knots, err = plan_cartesian_knots(
            T_cur, action, current_g=cur_g, cfg=self.cfg
        )
        if err is not None:
            return [], err

        base_joints = self.get_current_joints(env_idx)
        robot = self.target_robots[role]
        other_role = "left" if role == "right" else "right"
        sub_actions: list[dict[str, Any]] = []
        stop_reason: str | None = None
        seed_qpos: list[float] | None = (
            list(base_joints[role]) if self.cfg.chain_ik_seed else None
        )
        last_T: np.ndarray | None = None
        last_jv: list[float] | None = None

        for T_k, g_k in planned_knots:
            # Reuse solved joints directly for identical in-place settle knots.
            if last_T is not None and last_jv is not None and np.allclose(T_k, last_T, atol=1e-9):
                jv_list = list(last_jv)
            else:
                T_link = self.tcp_to_link(T_k)
                pose_wxyz = T_to_pose_wxyz(T_link)
                ik = _solve_ik_with_seed(
                    self.env,
                    robot=robot,
                    env_idx=env_idx,
                    target_pose_wxyz=pose_wxyz,
                    seed_qpos=seed_qpos,
                )
                if ik.get("status") != "Success":
                    stop_reason = "ik_search_no_valid_solution"
                    break
                jv_list = _to_numpy(ik["joint_value"], dtype=float).reshape(-1)[:6].tolist()
                if self.cfg.guard_ik_continuity:
                    previous = base_joints[role] if last_jv is None else last_jv
                    if not continuous_ik_step(previous, jv_list):
                        # Discard the whole unissued macro, including any gripper change.
                        return [], "ik_discontinuous_solution"
                last_T = T_k
                last_jv = jv_list
                if self.cfg.chain_ik_seed:
                    seed_qpos = jv_list

            act_dict = {
                self.arm_keys[role]: jv_list,
                self.grip_keys[role]: [float(g_k)],
                self.arm_keys[other_role]: base_joints[other_role],
                self.grip_keys[other_role]: [float(self.gripper_val[env_idx][other_role])],
            }
            sub_actions.append(act_dict)

        if sub_actions:
            self.gripper_val[env_idx][role] = float(sub_actions[-1][self.grip_keys[role]][0])
        return sub_actions, stop_reason

    def execute_batch_sync(
        self, actions_by_env: dict[int, dict[str, Any]]
    ) -> dict[int, dict[str, Any]]:
        """Main-thread synchronous execution of a batch of room actions."""
        ready_envs = sorted(actions_by_env.keys())
        compiled: dict[int, list[dict[str, Any]]] = {}
        stops: dict[int, str | None] = {}
        executed_counts: dict[int, int] = {i: 0 for i in ready_envs}

        for i in ready_envs:
            action = actions_by_env[i]
            self.action_index[i] += 1
            if self.native_terminal[i]:
                compiled[i] = []
                stops[i] = "episode_already_terminal"
                continue
            try:
                sub_acts, st = self._compile_room_substeps(i, action)
                compiled[i] = sub_acts
                stops[i] = st
            except Exception as exc:
                compiled[i] = []
                stops[i] = f"ik_compile_error:{type(exc).__name__}"

        max_sub = max((len(v) for v in compiled.values()), default=0)
        collect_iv = int(
            getattr(getattr(self.env, "obs_manager", None), "collect_interval", 10)
        )
        for k in range(max_sub):
            step_envs = [
                i
                for i in ready_envs
                if k < len(compiled[i]) and not bool(self.env.end_flag[i])
            ]
            if not step_envs:
                break
            step_acts = [compiled[i][k] for i in step_envs]
            self.env.take_action_batch(step_acts, env_idx_list=step_envs)
            for i in step_envs:
                executed_counts[i] += 1
                self.frames_executed[i] += collect_iv

        self.refresh_observations(ready_envs)

        feedbacks: dict[int, dict[str, Any]] = {}
        for i in ready_envs:
            action = actions_by_env[i]
            st = stops[i]
            n_exec = executed_counts[i]
            reached = (st is None) and (n_exec == len(compiled[i])) and (n_exec > 0)
            receipt: dict[str, Any] = {
                "reached_target": reached,
                "substeps_executed": n_exec,
                "native_terminal": self.native_terminal[i],
                "native_success": self.native_success[i],
                "native_score": self.native_score[i],
            }
            if st is not None:
                receipt["stop"] = {"reason": st}
            fb = {
                "steps": [
                    {
                        "tool": action.get("stage", "move_to"),
                        "action_index": self.action_index[i],
                        "receipt": receipt,
                    }
                ],
                "execution_protocol": "checked_world_mm_v1",
            }
            self.last_feedback[i] = fb
            feedbacks[i] = fb
        return feedbacks

    def submit_and_wait(self, env_idx: int, action: dict[str, Any]) -> dict[str, Any]:
        evt = threading.Event()
        holder: dict[str, Any] = {}
        with self.cond:
            self.pending[env_idx] = (action, evt, holder)
            self.cond.notify_all()
        evt.wait()
        if "error" in holder:
            raise holder["error"]
        return holder["feedback"]

    def mark_room_done(self, env_idx: int) -> None:
        with self.cond:
            self.room_done[env_idx] = True
            self.cond.notify_all()

    def run_event_loop(self) -> None:
        """Main-thread lockstep loop coalescing concurrent room threads into batched steps."""
        while True:
            with self.cond:
                active_rooms = [i for i in range(self.num_envs) if not self.room_done[i]]
                if not active_rooms:
                    break
                if not self.pending:
                    self.cond.wait(timeout=0.5)
                    continue
                deadline = time.monotonic() + self.coalesce_window_s
                while len(self.pending) < len(active_rooms) and time.monotonic() < deadline:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self.cond.wait(timeout=min(0.2, rem))
                    active_rooms = [i for i in range(self.num_envs) if not self.room_done[i]]
                batch_items = dict(self.pending)
                self.pending.clear()

            if not batch_items:
                continue

            actions_by_env = {i: item[0] for i, item in batch_items.items()}
            try:
                feedbacks = self.execute_batch_sync(actions_by_env)
            except Exception as exc:
                for _, (_, evt, holder) in batch_items.items():
                    holder["error"] = exc
                    evt.set()
                raise

            for i, (_, evt, holder) in batch_items.items():
                holder["feedback"] = feedbacks[i]
                evt.set()


class RoomBenchmarkSlice:
    """Per-room ``RoboDojoBenchmark`` adapter backed by :class:`MultiRoomRoboDojoCoordinator`."""

    def __init__(self, coord: MultiRoomRoboDojoCoordinator, env_idx: int) -> None:
        self.coord = coord
        self.env_idx = int(env_idx)
        self._last_obs_id: str | None = None
        self._validated_sig: str | None = None

    def observe(self) -> RoboDojoObservation:
        obs = self.coord.build_observation(self.env_idx)
        self._last_obs_id = obs.robot.observation_id
        return obs

    def validate_action(self, action: dict[str, Any], observation: Any) -> None:
        del observation
        validate_physical_action(
            action, expected_obs_id=self._last_obs_id, cfg=self.coord.cfg
        )
        self._validated_sig = json.dumps(action, sort_keys=True)

    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        if json.dumps(action, sort_keys=True) != self._validated_sig:
            raise ValueError("validate_action must be called first")
        return self.coord.submit_and_wait(self.env_idx, action)

    def success(self) -> bool:
        return bool(self.coord.native_success[self.env_idx])


class RoomReceiptObserver:
    """Terminal observer hook passed to ``DualSystemRunner(receipt_observer=...)``."""

    def __init__(self, coord: MultiRoomRoboDojoCoordinator, env_idx: int) -> None:
        self.coord = coord
        self.env_idx = int(env_idx)

    def observe_terminal(self) -> str | None:
        if self.coord.native_terminal[self.env_idx]:
            return f"native_terminal_env{self.env_idx}"
        return None


class RoboDojoEvalEnvAdapter:
    """Synchronous single-room ``RoboDojoBenchmark`` adapter for RoboDojo ``EvalEnv``.

    Drop-in adapter for ``DualSystemRunner`` inside ``XPolicyLab``'s
    ``eval_one_episode(TASK_ENV, model_client)`` or standalone evaluation scripts::

        adapter = RoboDojoEvalEnvAdapter(TASK_ENV, env_idx=0)
        result = DualSystemRunner(
            benchmark=adapter,
            receipt_observer=adapter.receipt_observer,
            lower_policy=lower,
            upper_policy=upper,
            config=cfg,
            episode_id=episode_id,
            instruction=instruction,
        ).run()
    """

    def __init__(
        self,
        env: Any,
        *,
        env_idx: int = 0,
        substep_config: SubstepConfig | None = None,
        sensor_record_fn: Callable[..., dict[str, Any]] = exact_rigid_sensor_record,
        link_to_tcp_fn: Callable[[Any], np.ndarray] = link_to_tcp,
        tcp_to_link_fn: Callable[[Any], np.ndarray] = tcp_to_link,
        external_camera_name: str = "cam_head",
        left_wrist_camera_name: str = "cam_left_wrist",
        right_wrist_camera_name: str = "cam_right_wrist",
    ) -> None:
        num_envs = int(getattr(env, "num_envs", env_idx + 1))
        self.env_idx = int(env_idx)
        self.coord = MultiRoomRoboDojoCoordinator(
            env,
            num_envs=num_envs,
            substep_config=substep_config,
            sensor_record_fn=sensor_record_fn,
            link_to_tcp_fn=link_to_tcp_fn,
            tcp_to_link_fn=tcp_to_link_fn,
            external_camera_name=external_camera_name,
            left_wrist_camera_name=left_wrist_camera_name,
            right_wrist_camera_name=right_wrist_camera_name,
        )
        self.receipt_observer = RoomReceiptObserver(self.coord, self.env_idx)
        self._initialized = False
        self._last_obs_id: str | None = None
        self._validated_sig: str | None = None

    @property
    def native_score(self) -> float:
        return float(self.coord.native_score[self.env_idx])

    @property
    def native_terminal(self) -> bool:
        return bool(self.coord.native_terminal[self.env_idx])

    def reachable_prefix(self, role, poses):
        """Count successive finite IK solutions without issuing any commands."""
        coord, idx = self.coord, self.env_idx
        seed = list(coord.get_current_joints(idx)[role])
        for i, pose in enumerate(poses):
            result = _solve_ik_with_seed(
                coord.env, robot=coord.target_robots[role], env_idx=idx,
                target_pose_wxyz=T_to_pose_wxyz(coord.tcp_to_link(pose)), seed_qpos=seed,
            )
            if result.get("status") != "Success":
                return i
            proposed = _to_numpy(result["joint_value"], dtype=float).reshape(-1)[:6].tolist()
            if len(proposed) != 6 or not np.isfinite(proposed).all():
                return i
            # Coarse route samples can span multiple fine motion knots.
            if coord.cfg.guard_ik_continuity and not continuous_ik_step(seed, proposed, math.pi):
                return i
            seed = proposed
        return len(poses)

    def observe(self) -> RoboDojoObservation:
        if not self._initialized:
            self.coord.refresh_observations([self.env_idx])
            self._initialized = True
        obs = self.coord.build_observation(self.env_idx)
        self._last_obs_id = obs.robot.observation_id
        return obs

    def validate_action(self, action: dict[str, Any], observation: Any) -> None:
        del observation
        validate_physical_action(
            action, expected_obs_id=self._last_obs_id, cfg=self.coord.cfg
        )
        self._validated_sig = json.dumps(action, sort_keys=True)

    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        if json.dumps(action, sort_keys=True) != self._validated_sig:
            raise ValueError("validate_action must be called first")
        return self.coord.execute_batch_sync({self.env_idx: action})[self.env_idx]

    def success(self) -> bool:
        return bool(self.coord.native_success[self.env_idx])
