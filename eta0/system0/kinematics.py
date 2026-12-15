"""Pure-NumPy 7-DoF Franka Panda kinematics, DLS IK, and capsule collision geometry.

Provides deterministic, sub-millisecond forward kinematics, geometric Jacobian,
damped-least-squares IK with nullspace joint-centering, exact capsule-capsule
and capsule-environment distance queries, and depth-image to 3D obstacle point
cloud backprojection (strictly from camera intrinsics/extrinsics, zero
privileged simulator mesh access).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from eta0.system0.types import (
    ContactAllowlist,
    DepthObstacleMap,
    ObstacleBox,
    ObstacleSphere,
    RobotKinematicsSpec,
    SafetySceneContext,
)
from eta0_sim.geometry import matrix_to_quaternion_wxyz, quaternion_to_matrix

# Modified DH parameters (Craig convention) for Franka Emika Panda:
# (a_m, d_m, alpha_rad) for revolute joints 1..7.
_PANDA_MDH: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -math.pi / 2.0),
    (0.0, 0.316, math.pi / 2.0),
    (0.0825, 0.0, math.pi / 2.0),
    (-0.0825, 0.384, -math.pi / 2.0),
    (0.0, 0.0, math.pi / 2.0),
    (0.088, 0.0, math.pi / 2.0),
)
_PANDA_FLANGE_D_M = 0.107
_PANDA_HAND_YAW_RAD = -math.pi / 4.0


def _mdh_transform(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def so3_log(rot_err: np.ndarray) -> np.ndarray:
    """Exact SO(3) logarithm: 3x3 rotation matrix -> 3-vector rotation axis * angle (rad)."""
    r = np.asarray(rot_err, dtype=np.float64).reshape(3, 3)
    cos_theta = float(np.clip(0.5 * (np.trace(r) - 1.0), -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta < 1e-7:
        return 0.5 * np.array(
            [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=np.float64
        )
    if math.pi - theta < 1e-4:
        # Near 180 deg: extract unit axis from diagonal of (R + I) / 2.
        diag = np.clip(0.5 * (np.diag(r) + 1.0), 0.0, 1.0)
        axis = np.sqrt(diag)
        idx = int(np.argmax(axis))
        for j in range(3):
            if j != idx and r[idx, j] + r[j, idx] < 0.0:
                axis[j] = -axis[j]
        norm = float(np.linalg.norm(axis))
        if norm > 1e-9:
            axis = axis / norm
        return axis * theta
    scale = theta / (2.0 * math.sin(theta))
    return scale * np.array(
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=np.float64
    )


@dataclass(frozen=True)
class LinkCapsule:
    """Line-segment capsule representing one arm link in ``robot0_base``."""

    name: str
    start_m: np.ndarray
    end_m: np.ndarray
    radius_m: float
    is_hand: bool = False
    is_base: bool = False


@dataclass(frozen=True)
class FKResult:
    """Forward kinematics result with all joint frames and link capsules."""

    position_m: np.ndarray
    rotation: np.ndarray
    quaternion_wxyz: tuple[float, float, float, float]
    joint_origins: tuple[np.ndarray, ...]  # length 7
    joint_z_axes: tuple[np.ndarray, ...]  # length 7
    flange_position_m: np.ndarray
    capsules: tuple[LinkCapsule, ...]


@dataclass(frozen=True)
class IKResult:
    """Outcome of a damped-least-squares inverse kinematics solve."""

    converged: bool
    q: np.ndarray
    position_error_m: float
    rotation_error_rad: float
    iterations: int
    near_joint_limit: bool


class PandaKinematics:
    """Analytical FK, geometric Jacobian, DLS IK, and capsule model for Franka Panda."""

    def __init__(self, spec: RobotKinematicsSpec | None = None):
        self.spec = spec or RobotKinematicsSpec()
        self._q_min = self.spec.q_min_array()
        self._q_max = self.spec.q_max_array()
        self._q_home = self.spec.q_home_array()
        self._flange_to_tcp = _mdh_transform(
            0.0, _PANDA_FLANGE_D_M + self.spec.tcp_offset_z_m, 0.0, self.spec.hand_yaw_rad
        )
        self._flange_only = _mdh_transform(0.0, _PANDA_FLANGE_D_M, 0.0, 0.0)

    def forward_kinematics(self, q: np.ndarray | tuple[float, ...] | list[float]) -> FKResult:
        """Compute TCP pose, joint frames, and link capsules for joint vector ``q``."""
        qv = np.asarray(q, dtype=np.float64).reshape(7)
        t = np.eye(4, dtype=np.float64)
        origins: list[np.ndarray] = []
        z_axes: list[np.ndarray] = []
        for idx, (a, d, alpha) in enumerate(_PANDA_MDH):
            t = t @ _mdh_transform(a, d, alpha, float(qv[idx]))
            origins.append(t[:3, 3].copy())
            z_axes.append(t[:3, 2].copy())
        t_flange = t @ self._flange_only
        t_tcp = t @ self._flange_to_tcp
        flange_pos = t_flange[:3, 3].copy()
        tcp_pos = t_tcp[:3, 3].copy()
        rot = t_tcp[:3, :3].copy()
        quat = tuple(float(v) for v in matrix_to_quaternion_wxyz(rot))

        radii = self.spec.link_radii_m
        base_origin = np.zeros(3, dtype=np.float64)
        # Four structurally distinct link capsules matching Franka Panda SRDF:
        # 0: base_column (base pedestal -> shoulder)
        # 1: upper_arm   (shoulder -> elbow j4)
        # 2: forearm     (elbow j4 -> wrist j6)
        # 3: hand_tcp    (flange -> TCP)
        capsules = (
            LinkCapsule("base_column", base_origin, origins[0], float(radii[0]), is_base=True),
            LinkCapsule("upper_arm", origins[1], origins[3], float(radii[1]), is_hand=False),
            LinkCapsule("forearm", origins[3], origins[5], float(radii[2]), is_hand=False),
            LinkCapsule("hand_tcp", flange_pos, tcp_pos, float(radii[3]), is_hand=True),
        )
        return FKResult(
            position_m=tcp_pos,
            rotation=rot,
            quaternion_wxyz=quat,
            joint_origins=tuple(origins),
            joint_z_axes=tuple(z_axes),
            flange_position_m=flange_pos,
            capsules=capsules,
        )

    def jacobian(
        self, q: np.ndarray | tuple[float, ...] | list[float]
    ) -> tuple[np.ndarray, FKResult]:
        """Compute exact 6x7 geometric Jacobian in ``robot0_base``."""
        fk = self.forward_kinematics(q)
        jac = np.zeros((6, 7), dtype=np.float64)
        p_e = fk.position_m
        for i in range(7):
            z_i = fk.joint_z_axes[i]
            o_i = fk.joint_origins[i]
            jac[:3, i] = np.cross(z_i, p_e - o_i)
            jac[3:, i] = z_i
        return jac, fk

    def check_joint_limits(
        self, q: np.ndarray | tuple[float, ...], *, margin_rad: float | None = None
    ) -> tuple[bool, list[int]]:
        """Return ``(within_limits, violating_joint_indices)``."""
        qv = np.asarray(q, dtype=np.float64).reshape(7)
        margin = 0.0 if margin_rad is None else float(margin_rad)
        violating = [
            i
            for i in range(7)
            if qv[i] < self._q_min[i] + margin or qv[i] > self._q_max[i] - margin
        ]
        return len(violating) == 0, violating

    def solve_ik(
        self,
        target_position_m: np.ndarray | tuple[float, float, float],
        target_quaternion_wxyz: np.ndarray | tuple[float, float, float, float] | None = None,
        *,
        q_init: np.ndarray | tuple[float, ...] | None = None,
        position_tol_m: float = 0.005,
        rotation_tol_rad: float = 0.05,
        max_iters: int = 80,
        damping: float = 0.05,
        nullspace_gain: float = 0.08,
    ) -> IKResult:
        """Solve 6-DoF (or 3-DoF position-only) IK via damped least squares with multi-start."""
        p_des = np.asarray(target_position_m, dtype=np.float64).reshape(3)
        r_des = (
            np.asarray(quaternion_to_matrix(target_quaternion_wxyz), dtype=np.float64)
            if target_quaternion_wxyz is not None
            else None
        )

        # Build deterministic seeds: warm start first, then yaw-aligned home & elbow variations.
        seeds: list[np.ndarray] = []
        if q_init is not None:
            q_clamped = np.clip(
                np.asarray(q_init, dtype=np.float64).reshape(7), self._q_min, self._q_max
            )
            seeds.append(q_clamped)
        x_safe = max(abs(p_des[0]), 1e-4) * (1.0 if p_des[0] >= 0 else -1.0)
        yaw = float(
            np.clip(math.atan2(p_des[1], x_safe), self._q_min[0] + 0.05, self._q_max[0] - 0.05)
        )
        yaw_home = self._q_home.copy()
        yaw_home[0] = yaw
        seeds.append(yaw_home)
        seeds.append(self._q_home.copy())
        alt_extended = np.array([yaw, 0.25, 0.0, -1.65, 0.0, 1.9, 0.7854], dtype=np.float64)
        seeds.append(np.clip(alt_extended, self._q_min, self._q_max))
        alt_high = np.array([yaw, -0.35, 0.0, -1.95, 0.0, 1.65, 0.7854], dtype=np.float64)
        seeds.append(np.clip(alt_high, self._q_min, self._q_max))

        best: IKResult | None = None
        for seed in seeds:
            res = self._solve_single_seed(
                p_des,
                r_des,
                seed,
                position_tol_m=position_tol_m,
                rotation_tol_rad=rotation_tol_rad,
                max_iters=max_iters,
                damping=damping,
                nullspace_gain=nullspace_gain,
            )
            if res.converged:
                return res
            if best is None or (res.position_error_m + 0.1 * res.rotation_error_rad) < (
                best.position_error_m + 0.1 * best.rotation_error_rad
            ):
                best = res
        assert best is not None
        return best

    def _solve_single_seed(
        self,
        p_des: np.ndarray,
        r_des: np.ndarray | None,
        q_seed: np.ndarray,
        *,
        position_tol_m: float,
        rotation_tol_rad: float,
        max_iters: int,
        damping: float,
        nullspace_gain: float,
    ) -> IKResult:
        q = q_seed.copy()
        q_pref = self._q_home
        eye6 = np.eye(6, dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        eye7 = np.eye(7, dtype=np.float64)
        pos_err_norm = float("inf")
        rot_err_norm = 0.0

        for it in range(1, max_iters + 1):
            jac, fk = self.jacobian(q)
            e_p = p_des - fk.position_m
            pos_err_norm = float(np.linalg.norm(e_p))
            if r_des is not None:
                e_w = so3_log(r_des @ fk.rotation.T)
                rot_err_norm = float(np.linalg.norm(e_w))
            else:
                e_w = np.zeros(3, dtype=np.float64)
                rot_err_norm = 0.0

            if pos_err_norm <= position_tol_m and rot_err_norm <= rotation_tol_rad:
                near_lim = not self.check_joint_limits(q, margin_rad=self.spec.joint_margin_rad)[0]
                return IKResult(
                    converged=True,
                    q=q,
                    position_error_m=pos_err_norm,
                    rotation_error_rad=rot_err_norm,
                    iterations=it,
                    near_joint_limit=near_lim,
                )

            if r_des is not None:
                err = np.concatenate([e_p, 0.5 * e_w])
                jjt = jac @ jac.T + (damping * damping) * eye6
                j_pinv = jac.T @ np.linalg.solve(jjt, eye6)
                dq = j_pinv @ err
                null_proj = eye7 - j_pinv @ jac
            else:
                jp = jac[:3, :]
                jjt = jp @ jp.T + (damping * damping) * eye3
                j_pinv = jp.T @ np.linalg.solve(jjt, eye3)
                dq = j_pinv @ e_p
                null_proj = eye7 - j_pinv @ jp

            dq = dq + nullspace_gain * (null_proj @ (q_pref - q))
            max_step = float(np.max(np.abs(dq)))
            if max_step > 0.35:
                dq = dq * (0.35 / max_step)
            q_next = np.clip(q + dq, self._q_min, self._q_max)
            if float(np.linalg.norm(q_next - q)) < 1e-7:
                q = q_next
                break
            q = q_next

        _, fk = self.jacobian(q)
        pos_err_norm = float(np.linalg.norm(p_des - fk.position_m))
        rot_err_norm = (
            float(np.linalg.norm(so3_log(r_des @ fk.rotation.T))) if r_des is not None else 0.0
        )
        converged = pos_err_norm <= position_tol_m and rot_err_norm <= rotation_tol_rad
        near_lim = not self.check_joint_limits(q, margin_rad=self.spec.joint_margin_rad)[0]
        return IKResult(
            converged=converged,
            q=q,
            position_error_m=pos_err_norm,
            rotation_error_rad=rot_err_norm,
            iterations=max_iters,
            near_joint_limit=near_lim,
        )


# -- Exact capsule & scene collision geometry ---------------------------------


def segment_to_segment_distance(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact minimum Euclidean distance and closest points between two 3D segments."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(d1 @ d1)
    e = float(d2 @ d2)
    f = float(d2 @ r)
    eps = 1e-12
    if a <= eps and e <= eps:
        c1, c2 = p1, p2
    elif a <= eps:
        t = float(np.clip(f / e, 0.0, 1.0))
        c1, c2 = p1, p2 + t * d2
    else:
        c = float(d1 @ r)
        if e <= eps:
            s = float(np.clip(-c / a, 0.0, 1.0))
            c1, c2 = p1 + s * d1, p2
        else:
            b = float(d1 @ d2)
            denom = a * e - b * b
            s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0
                s = float(np.clip((b - c) / a, 0.0, 1.0))
            c1 = p1 + s * d1
            c2 = p2 + t * d2
    return float(np.linalg.norm(c1 - c2)), c1, c2


def segment_to_points_min_distance(
    p0: np.ndarray, p1: np.ndarray, points: np.ndarray
) -> tuple[float, int, np.ndarray]:
    """Vectorized minimum distance from a 3D segment to an ``(N, 3)`` array of points.

    Returns ``(min_distance_m, closest_point_index, unit_normal_from_point_to_segment)``.
    """
    if points.shape[0] == 0:
        return float("inf"), -1, np.array([0.0, 0.0, 1.0], dtype=np.float64)
    seg = p1 - p0
    seg_len_sq = float(seg @ seg)
    if seg_len_sq <= 1e-12:
        closest_on_seg = np.broadcast_to(p0, points.shape)
    else:
        t = np.clip(((points - p0) @ seg) / seg_len_sq, 0.0, 1.0)
        closest_on_seg = p0 + t[:, None] * seg[None, :]
    diff = closest_on_seg - points
    dists = np.linalg.norm(diff, axis=1)
    idx = int(np.argmin(dists))
    min_d = float(dists[idx])
    if min_d > 1e-9:
        normal = diff[idx] / min_d
    else:
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return min_d, idx, normal


def segment_to_aabb_distance(
    p0: np.ndarray, p1: np.ndarray, box_min: np.ndarray, box_max: np.ndarray, *, samples: int = 9
) -> tuple[float, np.ndarray]:
    """Minimum distance from a 3D segment to an axis-aligned box (dense sampling + projection)."""
    ts = np.linspace(0.0, 1.0, samples)
    pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
    clamped = np.clip(pts, box_min[None, :], box_max[None, :])
    diff = pts - clamped
    dists = np.linalg.norm(diff, axis=1)
    idx = int(np.argmin(dists))
    min_d = float(dists[idx])
    if min_d > 1e-9:
        normal = diff[idx] / min_d
    else:
        # Inside box: push along shallowest exit face.
        pt = pts[idx]
        to_min = pt - box_min
        to_max = box_max - pt
        margins = np.concatenate([to_min, to_max])
        face = int(np.argmin(margins))
        normal = np.zeros(3, dtype=np.float64)
        normal[face % 3] = -1.0 if face < 3 else 1.0
    return min_d, normal


def filter_points_with_allowlist(
    points: np.ndarray, allowlists: tuple[ContactAllowlist, ...]
) -> np.ndarray:
    """Remove obstacle points falling inside any active target contact allowlist."""
    if points.shape[0] == 0 or not allowlists:
        return points
    keep = np.ones(points.shape[0], dtype=bool)
    for region in allowlists:
        center = np.asarray(region.center_base_m, dtype=np.float64)
        dist_sq = np.sum((points - center[None, :]) ** 2, axis=1)
        keep &= dist_sq > (region.radius_m * region.radius_m)
    return points[keep]


def depth_to_obstacle_map(
    depth_m: np.ndarray,
    k_image_px: np.ndarray | list[list[float]],
    t_base_from_optical: np.ndarray | list[list[float]],
    *,
    stride: int = 8,
    voxel_size_m: float = 0.025,
    min_depth_m: float = 0.15,
    max_depth_m: float = 2.0,
    z_min_m: float = -0.05,
    z_max_m: float = 1.2,
    exclude_robot_capsules: tuple[LinkCapsule, ...] = (),
    robot_exclusion_margin_m: float = 0.035,
    source_camera: str = "external",
) -> DepthObstacleMap:
    """Backproject a calibrated depth image into a voxelized ``robot0_base`` obstacle cloud.

    Uses the exact camera contract ``p_base = T @ [depth * K^-1 @ [u, v, 1], 1]``
    from ``eta0_sim.geometry.camera_contract`` — zero privileged simulator meshes.
    Points belonging to the robot's own current body capsules are filtered out so
    the robot does not treat its own arm in the camera image as an external obstacle.
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    h, w = depth.shape
    k = np.asarray(k_image_px, dtype=np.float64).reshape(3, 3)
    k_inv = np.linalg.inv(k)
    t = np.asarray(t_base_from_optical, dtype=np.float64).reshape(4, 4)

    vs = np.arange(0, h, max(1, int(stride)), dtype=np.float64)
    us = np.arange(0, w, max(1, int(stride)), dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    dd = depth[vs.astype(int)[:, None], us.astype(int)[None, :]]
    valid = np.isfinite(dd) & (dd >= min_depth_m) & (dd <= max_depth_m)
    if not np.any(valid):
        return DepthObstacleMap(
            points_base_m=np.zeros((0, 3), dtype=np.float64),
            voxel_size_m=voxel_size_m,
            source_camera=source_camera,
        )

    pix = np.stack([uu[valid], vv[valid], np.ones(int(np.sum(valid)), dtype=np.float64)], axis=1)
    rays = pix @ k_inv.T
    cam_pts = rays * dd[valid][:, None]
    base_pts = cam_pts @ t[:3, :3].T + t[:3, 3][None, :]

    # Keep points inside workspace vertical band.
    in_band = (base_pts[:, 2] >= z_min_m) & (base_pts[:, 2] <= z_max_m)
    base_pts = base_pts[in_band]
    if base_pts.shape[0] == 0:
        return DepthObstacleMap(
            points_base_m=np.zeros((0, 3), dtype=np.float64),
            voxel_size_m=voxel_size_m,
            source_camera=source_camera,
        )

    # Voxel downsample using integer grid hashing.
    if voxel_size_m > 0:
        voxels = np.floor(base_pts / voxel_size_m).astype(np.int64)
        _, unique_idx = np.unique(voxels, axis=0, return_index=True)
        base_pts = base_pts[unique_idx]

    # Exclude points on the robot's current arm body so self-points aren't obstacles.
    if exclude_robot_capsules and base_pts.shape[0] > 0:
        keep = np.ones(base_pts.shape[0], dtype=bool)
        for cap in exclude_robot_capsules:
            seg = cap.end_m - cap.start_m
            seg_len_sq = float(seg @ seg)
            if seg_len_sq <= 1e-12:
                closest = np.broadcast_to(cap.start_m, base_pts.shape)
            else:
                proj = np.clip(((base_pts - cap.start_m) @ seg) / seg_len_sq, 0.0, 1.0)
                closest = cap.start_m + proj[:, None] * seg[None, :]
            dists = np.linalg.norm(base_pts - closest, axis=1)
            keep &= dists > (cap.radius_m + robot_exclusion_margin_m)
        base_pts = base_pts[keep]

    return DepthObstacleMap(
        points_base_m=base_pts,
        voxel_size_m=voxel_size_m,
        source_camera=source_camera,
    )


def check_capsule_self_collision(
    capsules: tuple[LinkCapsule, ...], *, min_clearance_m: float = 0.005
) -> tuple[bool, float, str | None, np.ndarray | None]:
    """Check non-adjacent link capsules for self-collision.

    Returns ``(collided, min_clearance_m, offending_pair_label, separation_normal)``.
    """
    min_clear = float("inf")
    worst_pair: str | None = None
    worst_normal: np.ndarray | None = None
    n = len(capsules)
    for i in range(n):
        for j in range(i + 2, n):
            ci, cj = capsules[i], capsules[j]
            dist, p_i, p_j = segment_to_segment_distance(ci.start_m, ci.end_m, cj.start_m, cj.end_m)
            clearance = dist - (ci.radius_m + cj.radius_m)
            if clearance < min_clear:
                min_clear = clearance
                worst_pair = f"{ci.name}<->{cj.name}"
                delta = p_j - p_i
                norm = float(np.linalg.norm(delta))
                worst_normal = delta / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])
    return min_clear < min_clearance_m, min_clear, worst_pair, worst_normal


def check_capsule_scene_collision(
    capsules: tuple[LinkCapsule, ...],
    scene: SafetySceneContext,
    *,
    default_table_z_m: float,
    min_clearance_m: float,
) -> tuple[str | None, float, str | None, np.ndarray | None]:
    """Check arm capsules against table plane, spheres, boxes, and depth obstacle cloud.

    Returns ``(violation_kind, min_clearance_m, offending_link, collision_normal)``
    where ``violation_kind`` is ``None``, ``"table"``, or ``"env"``.
    """
    table_z = default_table_z_m if scene.table_z_m is None else float(scene.table_z_m)
    allow_hand_table = any(a.allow_table_contact for a in scene.contact_allowlists)
    hand_points = (
        filter_points_with_allowlist(scene.depth_map.points_base_m, scene.contact_allowlists)
        if scene.depth_map is not None
        else np.zeros((0, 3), dtype=np.float64)
    )
    arm_points = (
        scene.depth_map.points_base_m
        if scene.depth_map is not None
        else np.zeros((0, 3), dtype=np.float64)
    )
    point_radius = scene.depth_map.point_radius_m if scene.depth_map is not None else 0.0

    min_clear = float("inf")
    violation_kind: str | None = None
    offending_link: str | None = None
    normal_out: np.ndarray | None = None

    for cap in capsules:
        if cap.is_base:
            continue
        # 1. Table plane check (z >= table_z).
        min_z = min(float(cap.start_m[2]), float(cap.end_m[2]))
        if cap.is_hand:
            # TCP tip itself is allowed down to table_z (slightly above); hand body protected.
            clearance_table = min_z - table_z
            req = -0.005 if allow_hand_table else 0.0
        else:
            clearance_table = (min_z - cap.radius_m) - table_z
            req = min_clearance_m
        if clearance_table < min_clear:
            min_clear = clearance_table
            if clearance_table < req:
                violation_kind = "table"
                offending_link = cap.name
                normal_out = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        # 2. Explicit obstacle spheres.
        for sphere in scene.spheres:
            if cap.is_hand and _sphere_allowed(sphere, scene.contact_allowlists):
                continue
            c = np.asarray(sphere.center_base_m, dtype=np.float64).reshape(1, 3)
            dist, _, nrm = segment_to_points_min_distance(cap.start_m, cap.end_m, c)
            clearance = dist - (cap.radius_m + sphere.radius_m)
            if clearance < min_clear:
                min_clear = clearance
            if clearance < min_clearance_m and (
                violation_kind is None or clearance < min_clear + 1e-12
            ):
                violation_kind = "env"
                offending_link = f"{cap.name}:{sphere.name}"
                normal_out = nrm

        # 3. Explicit obstacle boxes.
        for box in scene.boxes:
            if cap.is_hand and _box_allowed(box, scene.contact_allowlists):
                continue
            bmin = np.asarray(box.min_corner_base_m, dtype=np.float64)
            bmax = np.asarray(box.max_corner_base_m, dtype=np.float64)
            dist, nrm = segment_to_aabb_distance(cap.start_m, cap.end_m, bmin, bmax)
            clearance = dist - cap.radius_m
            if clearance < min_clear:
                min_clear = clearance
            if clearance < min_clearance_m and (
                violation_kind is None or clearance < min_clear + 1e-12
            ):
                violation_kind = "env"
                offending_link = f"{cap.name}:{box.name}"
                normal_out = nrm

        # 4. Depth-camera obstacle points (allowlist-masked for hand_tcp).
        pts = hand_points if cap.is_hand else arm_points
        if pts.shape[0] > 0:
            dist, _, nrm = segment_to_points_min_distance(cap.start_m, cap.end_m, pts)
            clearance = dist - (cap.radius_m + point_radius)
            if clearance < min_clear:
                min_clear = clearance
            if clearance < min_clearance_m and (
                violation_kind is None or clearance < min_clear + 1e-12
            ):
                violation_kind = "env"
                offending_link = f"{cap.name}:depth_obstacle"
                normal_out = nrm

    return violation_kind, min_clear, offending_link, normal_out


def _sphere_allowed(sphere: ObstacleSphere, allowlists: tuple[ContactAllowlist, ...]) -> bool:
    c = np.asarray(sphere.center_base_m, dtype=np.float64)
    for region in allowlists:
        rc = np.asarray(region.center_base_m, dtype=np.float64)
        if float(np.linalg.norm(c - rc)) <= region.radius_m:
            return True
    return False


def _box_allowed(box: ObstacleBox, allowlists: tuple[ContactAllowlist, ...]) -> bool:
    center = 0.5 * (
        np.asarray(box.min_corner_base_m, dtype=np.float64)
        + np.asarray(box.max_corner_base_m, dtype=np.float64)
    )
    for region in allowlists:
        rc = np.asarray(region.center_base_m, dtype=np.float64)
        if float(np.linalg.norm(center - rc)) <= region.radius_m:
            return True
    return False
