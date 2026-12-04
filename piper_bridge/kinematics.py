"""Seeded numerical IK using the Piper SDK V2 modified DH model.

The result concerns the SDK link6/flange, not the gripper contact point.
No CAN SDK is imported. A failed local solve does not prove infeasibility.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def flange_transform(joints_rad: Sequence[float], *, dh_is_offset: int = 1) -> np.ndarray:
    """Match C_PiperForwardKinematics; translations here are metres."""
    if dh_is_offset not in (0, 1):
        raise ValueError("dh_is_offset must be 0 or 1")
    q = np.asarray(joints_rad, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("expected six finite joint angles in radians")
    # SDK piper_fk.py: offset=1 uses 172.22/102.78 degrees;
    # offset=0 uses 174.22/100.78 degrees.
    offsets = np.deg2rad([0, -172.22 if dh_is_offset else -174.22,
                         -102.78 if dh_is_offset else -100.78, 0, 0, 0])
    a = (0, 0, .28503, -.02198, 0, 0)
    alpha = (0, -math.pi / 2, 0, math.pi / 2, -math.pi / 2, math.pi / 2)
    d = (.123, 0, 0, .25075, 0, .091)
    transform = np.eye(4)
    for i in range(6):
        c, s = math.cos(q[i] + offsets[i]), math.sin(q[i] + offsets[i])
        ca, sa = math.cos(alpha[i]), math.sin(alpha[i])
        transform = transform @ np.array([
            [c, -s, 0, a[i]], [s * ca, c * ca, -sa, -sa * d[i]],
            [s * sa, c * sa, ca, ca * d[i]], [0, 0, 0, 1],
        ])
    return transform


def check_pose(xyz_m, rpy_deg, current_joints_rad, *, limits_deg,
               dh_is_offset: int = 1) -> dict:
    """Solve a bounded pose IK from the measured joint seed.

    SciPy's trust-region reflective least-squares method starts from the supplied
    seed; this alone does not prove branch or path continuity. Callers must feed
    each result into the next call. Only independently verified solutions are
    returned as commandable; the solver does not check collisions.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    xyz, rpy = np.asarray(xyz_m, float), np.asarray(rpy_deg, float)
    limits = np.asarray(limits_deg, float)
    if (xyz.shape != (3,) or rpy.shape != (3,)
            or not np.isfinite(xyz).all() or not np.isfinite(rpy).all()):
        raise ValueError("expected three finite metres and three finite RPY degrees")
    if (limits.shape != (6, 2) or not np.isfinite(limits).all()
            or not (limits[:, 0] < limits[:, 1]).all()):
        raise ValueError("expected six finite increasing joint limit pairs")
    current = np.asarray(current_joints_rad, float)
    if current.shape != (6,) or not np.isfinite(current).all():
        raise ValueError("expected six finite current joint angles")
    goal_rotation = Rotation.from_euler('xyz', rpy, degrees=True).as_matrix()
    lower, upper = np.deg2rad(limits.T)

    def residual(q):
        t = flange_transform(q, dh_is_offset=dh_is_offset)
        return np.r_[(t[:3, 3] - xyz),
                     Rotation.from_matrix(goal_rotation.T @ t[:3, :3]).as_rotvec()]
    seed = np.clip(current, lower, upper)

    def scaled_residual(q):
        pose = residual(q)
        pose[:3] /= .001
        pose[3:] /= math.radians(1)
        # A weak seed-distance term selects a nearby solution without trading
        # away meaningful Cartesian accuracy.
        return np.r_[pose, (q - seed) * .01]

    fit = least_squares(scaled_residual, seed, bounds=(lower, upper),
                        method="trf", x_scale="jac", max_nfev=400,
                        ftol=1e-10, xtol=1e-10, gtol=1e-10)
    t = flange_transform(fit.x, dh_is_offset=dh_is_offset)
    pe = float(np.linalg.norm(t[:3, 3] - xyz))
    oe = float(np.linalg.norm(Rotation.from_matrix(
        goal_rotation.T @ t[:3, :3]).as_rotvec()) * 180 / np.pi)
    candidate = {"joint_positions_rad": fit.x.tolist(),
                 "joint_positions_deg": np.rad2deg(fit.x).tolist(),
                 "position_error_m": pe, "orientation_error_deg": oe}
    solution = candidate if pe <= .0001 and oe <= .1 else None
    return {
        "status": "solution_found" if solution else "no_solution_found",
        "solution": solution,
        "approximate_candidate": None if solution else candidate,
        "target": {"xyz_m": xyz.tolist(), "rpy_deg": rpy.tolist(), "frame": "base_flange"},
        "joint_limits_deg": limits.tolist(), "dh_is_offset": dh_is_offset,
        "attempts": 1,
        "tolerance": {"position_m": .0001, "orientation_deg": .1},
        "collision_checked": False, "path_checked": False,
        "note": ("Seeded local numerical solve; no_solution_found is not proof of "
                 "unreachability. Approximate candidates are not valid solutions. "
                 "Device firmware may use different configured joint limits."),
    }
