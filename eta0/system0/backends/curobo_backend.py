"""GPU cuRobo MotionGen adapter for System 0 kinematic & collision safety gating.

Designed with strict lazy imports so the core ``eta0`` package runs cleanly on
CPU-only macOS/Linux hosts while unlocking CUDA-parallel IK, collision-free
trajectory planning, depth-voxel world modeling, and contact-allowlist masking
when deployed on GPU cluster nodes or real-robot workstations with ``curobo``.
"""

from __future__ import annotations

import importlib.util
import time
from typing import Any

import numpy as np

from eta0.system0.config import System0Config
from eta0.system0.kinematics import filter_points_with_allowlist
from eta0.system0.types import (
    MotionProposal,
    RejectionCode,
    SafeRetractPlan,
    SafetySceneContext,
    SafetyVerdict,
    WaypointPose,
)


class CuRoboUnavailableError(RuntimeError):
    """Raised when ``mode='curobo'`` is requested without cuRobo + CUDA."""


def is_curobo_available() -> bool:
    """Return True iff both ``curobo`` and a CUDA-enabled ``torch`` are available."""
    if importlib.util.find_spec("curobo") is None or importlib.util.find_spec("torch") is None:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def build_curobo_world_dict(
    scene: SafetySceneContext,
    *,
    default_table_z_m: float = -0.02,
    max_depth_cuboids: int = 256,
) -> dict[str, Any]:
    """Translate ``SafetySceneContext`` into a cuRobo-compatible ``WorldConfig`` dict.

    All obstacles come strictly from static table geometry, explicit declared
    obstacles, or camera-depth backprojection (after masking active
    ``ContactAllowlist`` target regions) — zero privileged simulator meshes.
    """
    cuboids: dict[str, Any] = {}
    spheres: dict[str, Any] = {}

    table_z = default_table_z_m if scene.table_z_m is None else float(scene.table_z_m)
    if not any(a.allow_table_contact for a in scene.contact_allowlists):
        # 2m x 2m x 0.10m table slab whose top surface sits at table_z.
        cuboids["table_plane"] = {
            "dims": [2.0, 2.0, 0.10],
            "pose": [0.35, 0.0, table_z - 0.05, 1.0, 0.0, 0.0, 0.0],
        }

    for box in scene.boxes:
        bmin = np.asarray(box.min_corner_base_m, dtype=np.float64)
        bmax = np.asarray(box.max_corner_base_m, dtype=np.float64)
        center = 0.5 * (bmin + bmax)
        if _center_in_allowlist(center, scene):
            continue
        dims = np.maximum(bmax - bmin, 1e-3)
        cuboids[f"box_{box.name}"] = {
            "dims": [float(v) for v in dims],
            "pose": [float(center[0]), float(center[1]), float(center[2]), 1.0, 0.0, 0.0, 0.0],
        }

    for sph in scene.spheres:
        center = np.asarray(sph.center_base_m, dtype=np.float64)
        if _center_in_allowlist(center, scene):
            continue
        spheres[f"sphere_{sph.name}"] = {
            "radius": float(sph.radius_m),
            "pose": [float(center[0]), float(center[1]), float(center[2]), 1.0, 0.0, 0.0, 0.0],
        }

    if scene.depth_map is not None and scene.depth_map.points_base_m.shape[0] > 0:
        pts = filter_points_with_allowlist(scene.depth_map.points_base_m, scene.contact_allowlists)
        if pts.shape[0] > max_depth_cuboids:
            # Deterministic stride subsampling to keep cuRobo cuboid count bounded.
            step = max(1, pts.shape[0] // max_depth_cuboids)
            pts = pts[::step][:max_depth_cuboids]
        vox = max(float(scene.depth_map.voxel_size_m), 0.01)
        for i, pt in enumerate(pts):
            cuboids[f"depth_vox_{i:04d}"] = {
                "dims": [vox, vox, vox],
                "pose": [float(pt[0]), float(pt[1]), float(pt[2]), 1.0, 0.0, 0.0, 0.0],
            }

    return {"cuboid": cuboids, "sphere": spheres}


def _center_in_allowlist(center: np.ndarray, scene: SafetySceneContext) -> bool:
    for region in scene.contact_allowlists:
        rc = np.asarray(region.center_base_m, dtype=np.float64)
        if float(np.linalg.norm(center - rc)) <= region.radius_m:
            return True
    return False


def _map_curobo_status(status_text: str) -> RejectionCode:
    s = (status_text or "").upper()
    if "SELF_COLLISION" in s:
        return RejectionCode.SELF_COLLISION
    if "TABLE" in s:
        return RejectionCode.TABLE_PENETRATION
    if "COLLISION" in s or "WORLD" in s:
        return RejectionCode.ENV_COLLISION
    if "JOINT" in s or "LIMIT" in s:
        return RejectionCode.JOINT_LIMIT_VIOLATION
    if "IK" in s or "REACH" in s or "NO_SOLUTION" in s:
        return RejectionCode.IK_UNREACHABLE
    return RejectionCode.BACKEND_ERROR


class CuRoboMotionBackend:
    """GPU cuRobo backend implementing ``MotionSafetyBackend``.

    Pass an injected ``engine`` (duck-typed with ``update_world(world_dict)`` and
    ``plan_single(start_q, goal_position_m, goal_quaternion_wxyz)``) for fast,
    deterministic CPU unit tests without requiring CUDA hardware.
    """

    def __init__(
        self,
        config: System0Config | None = None,
        *,
        engine: Any | None = None,
    ):
        self.config = config or System0Config(mode="curobo")
        self.spec = self.config.effective_robot_spec()
        self._engine = engine
        self._motion_gen: Any | None = None
        if engine is None and not is_curobo_available():
            raise CuRoboUnavailableError(
                "cuRobo backend requested, but 'curobo' with CUDA is not available in this "
                "environment. Install NVIDIA cuRobo on a CUDA host or use mode='cpu'/'auto'."
            )

    @property
    def name(self) -> str:
        return "curobo"

    def is_available(self) -> bool:
        return self._engine is not None or is_curobo_available()

    def _ensure_motion_gen(self, world_dict: dict[str, Any]) -> Any:
        if self._engine is not None:
            if hasattr(self._engine, "update_world"):
                self._engine.update_world(world_dict)
            return self._engine

        from curobo.geom.types import WorldConfig
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

        world_cfg = WorldConfig.from_dict(world_dict)
        if self._motion_gen is None:
            mg_cfg = MotionGenConfig.load_from_robot_config(
                self.config.curobo_robot_yml,
                world_cfg,
                interpolation_dt=1.0 / 20.0,
            )
            self._motion_gen = MotionGen(mg_cfg)
            self._motion_gen.warmup()
        else:
            self._motion_gen.update_world(world_cfg)
        return self._motion_gen

    def _plan_to_waypoint(
        self,
        engine: Any,
        start_q: tuple[float, ...],
        wp: WaypointPose,
    ) -> dict[str, Any]:
        """Run one cuRobo single-goal query, normalizing native and injected engines."""
        if self._engine is not None:
            res = engine.plan_single(start_q, wp.position_base_m, wp.quaternion_wxyz)
            if isinstance(res, dict):
                return res
            return {
                "success": bool(getattr(res, "success", False)),
                "status": str(getattr(res, "status", "")),
                "joint_solution": getattr(res, "joint_solution", None),
                "suggested_pose_base_m": getattr(res, "suggested_pose_base_m", None),
                "min_clearance_m": getattr(res, "min_clearance_m", None),
                "collision_normal": getattr(res, "collision_normal", None),
            }

        import torch
        from curobo.types.math import Pose
        from curobo.types.state import JointState

        device = self.config.curobo_device
        q_tensor = torch.tensor([list(start_q)], dtype=torch.float32, device=device)
        start_state = JointState.from_position(q_tensor)
        goal_pose = Pose(
            position=torch.tensor([list(wp.position_base_m)], dtype=torch.float32, device=device),
            quaternion=torch.tensor([list(wp.quaternion_wxyz)], dtype=torch.float32, device=device),
        )
        result = engine.plan_single(start_state, goal_pose)
        ok = (
            bool(result.success.item())
            if hasattr(result.success, "item")
            else bool(result.success)
        )
        q_sol = None
        if ok and getattr(result, "optimized_plan", None) is not None:
            traj = result.optimized_plan.position
            q_sol = tuple(float(v) for v in traj[-1].detach().cpu().tolist())
        return {
            "success": ok,
            "status": str(getattr(result, "status", "OK" if ok else "IK_FAIL")),
            "joint_solution": q_sol,
            "suggested_pose_base_m": None,
            "min_clearance_m": None,
            "collision_normal": None,
        }

    def validate_proposal(
        self, proposal: MotionProposal, scene: SafetySceneContext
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

        world_dict = build_curobo_world_dict(scene, default_table_z_m=self.spec.table_z_m)
        try:
            engine = self._ensure_motion_gen(world_dict)
        except Exception as exc:
            return SafetyVerdict(
                allowed=False,
                code=RejectionCode.BACKEND_ERROR,
                reason=f"cuRobo world initialization failed: {exc}",
                backend_name=self.name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        current_q = (
            tuple(float(v) for v in scene.current_q)
            if scene.current_q is not None and len(scene.current_q) == self.spec.dof
            else self.spec.q_home
        )
        solutions: list[tuple[float, ...]] = []
        min_clear: float | None = None

        for idx, wp in enumerate(proposal.waypoints):
            res = self._plan_to_waypoint(engine, current_q, wp)
            clear = res.get("min_clearance_m")
            if clear is not None:
                min_clear = float(clear) if min_clear is None else min(min_clear, float(clear))
            if not res.get("success"):
                status_text = str(res.get("status", "CUROBO_REJECTED"))
                code = _map_curobo_status(status_text)
                return SafetyVerdict(
                    allowed=False,
                    code=code,
                    reason=f"cuRobo rejected waypoint {idx} (tick {wp.tick}): {status_text}.",
                    backend_name=self.name,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    failed_waypoint_index=idx,
                    failed_tick=wp.tick,
                    suggested_pose_base_m=res.get("suggested_pose_base_m"),
                    min_clearance_m=min_clear,
                    collision_normal=res.get("collision_normal"),
                    details={
                        "curobo_status": status_text,
                        "world_cuboids": len(world_dict["cuboid"]),
                    },
                )
            q_sol = res.get("joint_solution")
            if q_sol is not None:
                current_q = tuple(float(v) for v in q_sol)
                solutions.append(current_q)

        return SafetyVerdict(
            allowed=True,
            code=RejectionCode.OK,
            reason=f"cuRobo verified {len(proposal.waypoints)} waypoint(s) collision-free.",
            backend_name=self.name,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            joint_solutions=tuple(solutions),
            min_clearance_m=min_clear,
            details={
                "world_cuboids": len(world_dict["cuboid"]),
                "world_spheres": len(world_dict["sphere"]),
            },
        )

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
        start = np.asarray(current_position_base_m, dtype=np.float64).reshape(3)
        quat = tuple(float(v) for v in current_quaternion_wxyz)
        pref = np.asarray(preferred_direction, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(pref))
        pref = pref / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

        candidates = [
            pref,
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        ]
        n_steps = max(1, int(steps))
        last_reason = "no feasible cuRobo retract path"
        for direction in candidates:
            d = direction / float(np.linalg.norm(direction))
            wps = tuple(
                WaypointPose(
                    tick=i,
                    position_base_m=tuple(
                        float(v) for v in (start + d * (distance_m * i / n_steps))
                    ),
                    quaternion_wxyz=quat,
                )
                for i in range(n_steps + 1)
            )
            verdict = self.validate_proposal(
                MotionProposal(
                    observation_id="system0_curobo_retract",
                    stage="safe_retract",
                    waypoints=wps,
                    gripper_command="open",
                    horizon_ticks=n_steps + 1,
                ),
                scene,
            )
            if verdict.allowed:
                return SafeRetractPlan(
                    feasible=True,
                    waypoints=wps,
                    direction_unit=tuple(float(v) for v in d),
                    retract_distance_m=float(distance_m),
                    backend_name=self.name,
                    reason=f"cuRobo planned collision-free {distance_m * 1000:.1f} mm retract.",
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
            reason=f"cuRobo retract blocked: {last_reason}",
        )
