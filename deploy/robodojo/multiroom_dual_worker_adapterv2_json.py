#!/usr/bin/env python3
"""Single-card N=8 lockstep multi-room RoboDojo runner for ETA0-system dual-system ablation.

Runs all 4 ablation arms (arm0_h81_single, arm1_plan_and_ground, arm2_event_dual_hint,
arm3_event_dual_reset) x 2 paired seeds = 8 simultaneous rooms inside ONE Isaac Sim EvalEnv
on ONE RTX 4090 GPU, using official native RoboDojo physics, rewards, and calibrated RGB-D.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback
import types
import urllib.error
import urllib.request
from typing import Any

import numpy as np
from PIL import Image


def _exact_rigid_sensor_record(camera, *, rgb_shape, depth_shape, environment_origin):
    """Exact SE(3) rigid inverse of Isaac float32 view_matrix_ros safe at large env_spacing offsets."""
    width, height = camera.get_resolution()
    if tuple(rgb_shape[:2]) != (height, width) or tuple(depth_shape) != (height, width):
        raise ValueError(f"RGB/depth/sensor resolution mismatch: {rgb_shape}, {depth_shape}, {(height, width)}")
    k = camera.get_intrinsics_matrix()
    k = np.asarray(k.detach().cpu().numpy() if hasattr(k, "detach") else k, dtype=float)
    view = camera.get_view_matrix_ros()
    view = np.asarray(view.detach().cpu().numpy() if hasattr(view, "detach") else view, dtype=float)
    origin = np.asarray(environment_origin.detach().cpu().numpy() if hasattr(environment_origin, "detach") else environment_origin, dtype=float)
    # Handle both row-major [R|t; 0 1] and transposed layouts safely
    if not np.allclose(view[3], [0, 0, 0, 1], atol=1e-3) and np.allclose(view[:, 3], [0, 0, 0, 1], atol=1e-3):
        view = view.T
    # Analytical SE(3) inverse avoids 4x4 float32 inversion error amplification at x=7..14m
    R_v = view[:3, :3]
    t_v = view[:3, 3]
    u, _, vt = np.linalg.svd(R_v)
    R_v_orth = u @ vt
    if np.linalg.det(R_v_orth) < 0:
        u[:, -1] *= -1
        R_v_orth = u @ vt
    orth_err = float(np.max(np.abs(R_v.T @ R_v - np.eye(3))))
    if orth_err > 1e-2:
        raise ValueError(f"Camera view rotation non-orthogonal (err={orth_err:.3e}, view={view.tolist()})")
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


class _NoOpWsModelClient:
    def __init__(self, *args, **kwargs):
        pass

    def call(self, *args, **kwargs):
        return None

    def close(self):
        pass


def _rotvec_deg_to_matrix(rotvec_deg: Any) -> np.ndarray:
    vec = np.asarray(rotvec_deg, dtype=float) * math.pi / 180.0
    angle = float(np.linalg.norm(vec))
    if angle < 1e-12:
        return np.eye(3, dtype=float)
    x, y, z = vec / angle
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)
    return np.eye(3, dtype=float) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


def _matrix_to_rotvec_deg(rot: np.ndarray) -> np.ndarray:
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
        axis = axis / n if n > 1e-12 else np.array([1.0, 0.0, 0.0])
    else:
        axis = np.array(
            [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=float
        ) / (2.0 * math.sin(theta))
    return axis * math.degrees(theta)


def _quat_wxyz_to_matrix(q: Any) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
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


def _matrix_to_quat_wxyz(rot: np.ndarray) -> list[float]:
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


def _pose_wxyz_to_T(pose7: Any, origin: np.ndarray) -> np.ndarray:
    arr = pose7.detach().cpu().numpy() if hasattr(pose7, "detach") else np.asarray(pose7, dtype=float)
    arr = arr.reshape(-1)
    pos = arr[:3].copy()
    # Subtract env origin only if native pose is in global world coords rather than env-local
    if np.linalg.norm(origin[:2]) > 2.0 and np.linalg.norm(pos[:2] - origin[:2]) < 1.8:
        pos = pos - origin
    T = np.eye(4, dtype=float)
    T[:3, :3] = _quat_wxyz_to_matrix(arr[3:7])
    T[:3, 3] = pos
    return T


def _T_to_pose_wxyz(T: np.ndarray) -> list[float]:
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3])] + _matrix_to_quat_wxyz(T[:3, :3])


class RetryingChatClient:
    """No-proxy OpenAI-compatible client with exponential backoff for transient relay/upstream errors."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        temperature: float,
        max_tokens: int,
        timeout_s: float,
        reasoning_effort: str | None = None,
        max_retries: int = 8,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def __call__(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        clean = [
            {k: v for k, v in m.items() if k != "reasoning_content"}
            if m.get("role") == "assistant"
            else m
            for m in messages
        ]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": clean,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort is not None:
            payload["chat_template_kwargs"] = {"reasoning_effort": self.reasoning_effort}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
            try:
                with self.opener.open(req, timeout=self.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                last_err = RuntimeError(f"HTTP {exc.code} from {self.url}: {detail}")
                if exc.code in (400, 401, 403, 404) or attempt == self.max_retries:
                    raise last_err from exc
            except Exception as exc:
                last_err = exc
                if attempt == self.max_retries:
                    raise
            time.sleep(min(15.0, 1.5 * (1.6 ** attempt)))
        raise RuntimeError(f"Unreachable retry exit: {last_err}")


class MultiRoomCoordinator:
    """Owns the single Isaac Sim EvalEnv(num_envs=N) on the main thread; serves N concurrent room threads."""

    def __init__(self, env: Any, num_envs: int, sensor_record_fn: Any, link_to_tcp_fn: Any, tcp_to_link_fn: Any):
        self.env = env
        self.num_envs = num_envs
        self.sensor_record = sensor_record_fn
        self.link_to_tcp = link_to_tcp_fn
        self.tcp_to_link = tcp_to_link_fn

        origins = env.robot_manager.scene.env_origins
        self.origins = origins.detach().cpu().numpy() if hasattr(origins, "detach") else np.asarray(origins, dtype=float)

        # Map target robots by role ('left', 'right')
        self.target_robots: dict[str, Any] = {}
        self.arm_keys: dict[str, str] = {}
        self.grip_keys: dict[str, str] = {}
        for r in env.robot_manager.robot_list:
            if getattr(r, "type", "target") != "target":
                continue
            role = "left" if "left" in r.arm_name.lower() else "right"
            self.target_robots[role] = r
            self.arm_keys[role] = env.robot_manager.process_name(r.arm_name)
            self.grip_keys[role] = env.robot_manager.process_name(r.gripper_name)

        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)

        self.obs_cache: list[dict[str, Any]] = [{} for _ in range(num_envs)]
        self.cam_cal_cache: list[dict[str, Any]] = [{} for _ in range(num_envs)]
        self.obs_serial: list[int] = [0] * num_envs
        self.active_role: list[str] = ["right"] * num_envs
        self.gripper_val: list[dict[str, float]] = [{"left": 1.0, "right": 1.0} for _ in range(num_envs)]
        self.action_index: list[int] = [0] * num_envs
        self.last_feedback: list[dict[str, Any] | None] = [None] * num_envs
        self.room_done: list[bool] = [False] * num_envs
        self.native_success: list[bool] = [False] * num_envs
        self.native_terminal: list[bool] = [False] * num_envs
        self.native_score: list[float] = [0.0] * num_envs
        self.frames_executed: list[int] = [0] * num_envs

        # Pending action submissions from room threads: env_idx -> (action_dict, Event, result_holder)
        self.pending: dict[int, tuple[dict[str, Any], threading.Event, dict[str, Any]]] = {}

    def refresh_observations(self, env_idx_list: list[int]) -> None:
        """Main-thread only: capture tiled RGB-D & calibrated camera transforms for env_idx_list."""
        obs_batch = self.env.get_obs_batch(env_idx_list=env_idx_list)
        cm = self.env.camera_manager
        proc_scores = None
        if hasattr(self.env, "get_score"):
            try:
                proc_scores = self.env.reward_manager.get_score()
            except Exception:
                proc_scores = None

        for obs_raw in obs_batch:
            i = int(obs_raw["env_idx"])
            self.obs_cache[i] = obs_raw
            self.obs_serial[i] += 1
            origin = self.origins[i]
            # Build calibrated sensor records for cam_head, cam_left_wrist, cam_right_wrist
            cals = {}
            names = cm.camera_names[i]
            vision = obs_raw.get("vision", {})
            for cam_k, cam_name in enumerate(names):
                frame = vision.get(cam_name, {})
                rgb = frame.get("color")
                depth = frame.get("depth")
                if rgb is not None and depth is not None:
                    rgb_arr = rgb.detach().cpu().numpy() if hasattr(rgb, "detach") else np.asarray(rgb)
                    dep_arr = depth.detach().cpu().numpy() if hasattr(depth, "detach") else np.asarray(depth)
                    rec = self.sensor_record(
                        cm.cameras[i][cam_k],
                        rgb_shape=rgb_arr.shape,
                        depth_shape=dep_arr.shape,
                        environment_origin=origin,
                    )
                    cals[cam_name] = rec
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
        poses = {}
        for role in ("left", "right"):
            raw = state.get(f"{role}_ee_pose")
            if raw is not None:
                T_link = _pose_wxyz_to_T(raw, origin)
                poses[role] = self.link_to_tcp(T_link)
        return poses

    def get_current_joints(self, env_idx: int) -> dict[str, list[float]]:
        state = self.obs_cache[env_idx].get("state", {})
        out = {}
        for role, arm_key in self.arm_keys.items():
            cur = state.get(arm_key)
            if cur is None:
                jp = self.env.robot_manager.get_joint(self.target_robots[role], env_idx_list=[env_idx])[env_idx]
                arr = jp.detach().cpu().numpy() if hasattr(jp, "detach") else np.asarray(jp, dtype=float)
            else:
                arr = cur.detach().cpu().numpy() if hasattr(cur, "detach") else np.asarray(cur, dtype=float)
            out[role] = arr.reshape(-1)[:6].tolist()
        return out

    def build_observation(self, env_idx: int) -> Any:
        from robodojo_dual.primitives import QueryViewLike, RoboDojoObservation
        from tcp_overlay import CameraCalibration, RobotGeometry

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
            rgb = frame["color"]
            dep = frame["depth"]
            rgb_arr = (rgb.detach().cpu().numpy() if hasattr(rgb, "detach") else np.asarray(rgb))[..., :3].astype(np.uint8)
            dep_arr = (dep.detach().cpu().numpy() if hasattr(dep, "detach") else np.asarray(dep)).astype(np.float32)
            dep_arr = np.where(np.isfinite(dep_arr) & (dep_arr > 0.0), dep_arr, np.nan).astype(np.float32)
            rec = cals[cam_name]
            intr = rec["intrinsics"]
            K = [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]]
            T_cw = np.asarray(rec["extrinsics"]["camera_to_world"], dtype=float)
            cal = CameraCalibration(K, T_cw, (int(intr["width"]), int(intr["height"])), "world", obs_id, cam_name)
            return Image.fromarray(rgb_arr), cal, dep_arr

        ext_img, ext_cal, ext_dep = make_view("cam_head")
        wrist_cam_name = "cam_right_wrist" if role == "right" else "cam_left_wrist"
        wrist_img, wrist_cal, wrist_dep = make_view(wrist_cam_name)

        tcp = tcp_poses[role]
        robot = RobotGeometry(tcp[:3, 3].tolist(), "world", obs_id, f"x5_{role}_tcp")
        state = {
            "active_wrist_role": role,
            "action_index": act_idx,
            "tcp_poses": {r: mat.tolist() for r, mat in tcp_poses.items()},
            "gripper_open": grip_open,
            "previous_execution": prev_fb,
        }
        qviews = {
            "external": QueryViewLike(ext_img, ext_cal, ext_dep),
            "wrist": QueryViewLike(wrist_img, wrist_cal, wrist_dep),
        }
        return RoboDojoObservation(ext_img, wrist_img, wrist_cal, robot, state, qviews)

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

    def _compile_room_substeps(self, env_idx: int, action: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
        """Compile move_to / motion_traj into native joint sub-steps using RoboDojo's native solve_ik."""
        stage = action.get("stage")
        role = action["role"]
        self.active_role[env_idx] = role
        tcp_poses = self.get_current_tcp_poses(env_idx)
        T_cur = tcp_poses[role].copy()

        # Target gripper openness
        grip_cmd = action.get("gripper", "hold")
        cur_g = self.gripper_val[env_idx][role]
        if grip_cmd == "open":
            target_g = 1.0
        elif grip_cmd == "close":
            target_g = 0.0
        elif isinstance(grip_cmd, (int, float)):
            target_g = float(max(0.0, min(1.0, grip_cmd)))
        else:
            target_g = cur_g

        # Build sequence of target TCP transforms
        knots: list[np.ndarray] = []
        if stage == "move_to":
            delta_m = np.asarray(action["delta_mm"], dtype=float) / 1000.0
            rot_deg = np.asarray(action["rotation_vector_deg"], dtype=float)
            dist_mm = float(np.linalg.norm(delta_m) * 1000.0)
            ang_deg = float(np.linalg.norm(rot_deg))
            if dist_mm < 1e-3 and ang_deg < 1e-3:
                # In-place gripper open/close or hold: run 3 settle sub-steps
                n_sub = 5 if (target_g < cur_g - 1e-3) else (3 if abs(target_g - cur_g) > 1e-3 else 1)
                knots = [T_cur.copy() for _ in range(n_sub)]
            else:
                n_sub = max(1, int(math.ceil(dist_mm / 20.0)), int(math.ceil(ang_deg / 12.0)))
                n_sub = min(n_sub, 8)
                for k in range(1, n_sub + 1):
                    alpha = k / n_sub
                    T_k = np.eye(4, dtype=float)
                    T_k[:3, :3] = _rotvec_deg_to_matrix(rot_deg * alpha) @ T_cur[:3, :3]
                    T_k[:3, 3] = T_cur[:3, 3] + delta_m * alpha
                    knots.append(T_k)
        elif stage == "motion_traj":
            wps = action.get("waypoints") or []
            prev_T = T_cur.copy()
            for wp in wps:
                tgt_xyz = np.asarray(wp["xyz_mm"], dtype=float) / 1000.0
                R_rv = _rotvec_deg_to_matrix(wp["rotation_vector_deg"])
                # Support both cumulative-delta rotvec (R_rv @ T_cur) and absolute rotvec (R_rv):
                R_cand_delta = R_rv @ T_cur[:3, :3]
                R_cand_abs = R_rv
                ang_delta = float(np.linalg.norm(_matrix_to_rotvec_deg(R_cand_delta @ prev_T[:3, :3].T)))
                ang_abs = float(np.linalg.norm(_matrix_to_rotvec_deg(R_cand_abs @ prev_T[:3, :3].T)))
                tgt_R = R_cand_delta if ang_delta <= ang_abs else R_cand_abs
                d_mm = float(np.linalg.norm(tgt_xyz - prev_T[:3, 3]) * 1000.0)
                rel_R = tgt_R @ prev_T[:3, :3].T
                rel_rv = _matrix_to_rotvec_deg(rel_R)
                a_deg = float(np.linalg.norm(rel_rv))
                n_sub = max(1, int(math.ceil(d_mm / 20.0)), int(math.ceil(a_deg / 12.0)))
                n_sub = min(n_sub, 6)
                for k in range(1, n_sub + 1):
                    alpha = k / n_sub
                    T_k = np.eye(4, dtype=float)
                    T_k[:3, :3] = _rotvec_deg_to_matrix(rel_rv * alpha) @ prev_T[:3, :3]
                    T_k[:3, 3] = prev_T[:3, 3] + (tgt_xyz - prev_T[:3, 3]) * alpha
                    knots.append(T_k)
                prev_T = knots[-1].copy()
        else:
            return [], "unsupported_stage"

        # Tabletop clearance safety check (prevent plunging into tabletop plane z ~ 0.765 m)
        for T_k in knots:
            if float(T_k[2, 3]) < 0.742:
                return [], "physical_contact_penetration_limit"

        # Solve native IK for each sub-step
        base_joints = self.get_current_joints(env_idx)
        robot = self.target_robots[role]
        other_role = "left" if role == "right" else "right"
        sub_actions: list[dict[str, Any]] = []
        stop_reason: str | None = None

        for T_k in knots:
            T_link = self.tcp_to_link(T_k)
            pose_wxyz = _T_to_pose_wxyz(T_link)
            ik = self.env.robot_manager.solve_ik(
                target_pose=pose_wxyz,
                env_idx=env_idx,
                robot=robot,
                trans="world",
            )
            if ik.get("status") != "Success":
                stop_reason = "ik_search_no_valid_solution"
                break
            jv = ik["joint_value"]
            jv_list = (jv.detach().cpu().numpy() if hasattr(jv, "detach") else np.asarray(jv, dtype=float)).reshape(-1)[:6].tolist()
            act_dict = {
                self.arm_keys[role]: jv_list,
                self.grip_keys[role]: [target_g],
                self.arm_keys[other_role]: base_joints[other_role],
                self.grip_keys[other_role]: [self.gripper_val[env_idx][other_role]],
            }
            sub_actions.append(act_dict)

        if sub_actions:
            self.gripper_val[env_idx][role] = target_g
        return sub_actions, stop_reason

    def run_event_loop(self) -> None:
        """Main-thread lockstep loop batching ready rooms into take_action_batch + get_obs_batch."""
        while True:
            with self.cond:
                active_rooms = [i for i in range(self.num_envs) if not self.room_done[i]]
                if not active_rooms:
                    break
                if not self.pending:
                    self.cond.wait(timeout=0.5)
                    continue
                # Coalesce simultaneous submissions briefly (up to 1.5s) unless all active rooms are ready
                deadline = time.monotonic() + 1.5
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

            ready_envs = sorted(batch_items.keys())
            compiled: dict[int, list[dict[str, Any]]] = {}
            stops: dict[int, str | None] = {}
            for i in ready_envs:
                action = batch_items[i][0]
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
            collect_iv = int(getattr(self.env.obs_manager, "collect_interval", 10))
            for k in range(max_sub):
                step_envs = [i for i in ready_envs if k < len(compiled[i]) and not self.env.end_flag[i]]
                if not step_envs:
                    break
                step_acts = [compiled[i][k] for i in step_envs]
                self.env.take_action_batch(step_acts, env_idx_list=step_envs)
                for i in step_envs:
                    self.frames_executed[i] += collect_iv

            # Refresh observations for all ready rooms in ONE batched GPU render
            self.refresh_observations(ready_envs)

            for i in ready_envs:
                action, evt, holder = batch_items[i]
                st = stops[i]
                reached = (st is None) and (len(compiled[i]) > 0)
                receipt: dict[str, Any] = {
                    "reached_target": reached,
                    "substeps_executed": len(compiled[i]),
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
                holder["feedback"] = fb
                evt.set()


class RoomBenchmarkSlice:
    """Per-room RoboDojoBenchmark adapter passed into ETA0-system DualSystemRunner."""

    def __init__(self, coord: MultiRoomCoordinator, env_idx: int):
        self.coord = coord
        self.env_idx = env_idx
        self._last_obs_id: str | None = None
        self._validated_sig: str | None = None

    def observe(self) -> Any:
        obs = self.coord.build_observation(self.env_idx)
        self._last_obs_id = obs.robot.observation_id
        return obs

    def validate_action(self, action: dict[str, Any], observation: Any) -> None:
        if action.get("observation_id") != self._last_obs_id:
            raise ValueError("stale observation_id")
        role = action.get("role")
        if role not in ("left", "right"):
            raise ValueError("role must be left or right")
        stage = action.get("stage")
        if stage == "move_to":
            delta = np.asarray(action["delta_mm"], dtype=float)
            rot = np.asarray(action["rotation_vector_deg"], dtype=float)
            if np.linalg.norm(delta) > 100.0 + 1e-6 or np.linalg.norm(rot) > 30.0 + 1e-6:
                raise ValueError("delta exceeds 100mm or 30deg")
        elif stage == "motion_traj":
            wps = action.get("waypoints") or []
            if not (1 <= len(wps) <= 4):
                raise ValueError("motion_traj requires 1..4 waypoints")
        else:
            raise ValueError(f"Unsupported physical stage: {stage}")
        self._validated_sig = json.dumps(action, sort_keys=True)

    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        if json.dumps(action, sort_keys=True) != self._validated_sig:
            raise ValueError("validate_action must be called first")
        return self.coord.submit_and_wait(self.env_idx, action)

    def success(self) -> bool:
        return bool(self.coord.native_success[self.env_idx])


class RoomReceiptObserver:
    def __init__(self, coord: MultiRoomCoordinator, env_idx: int):
        self.coord = coord
        self.env_idx = env_idx

    def observe_terminal(self) -> str | None:
        if self.coord.native_terminal[self.env_idx]:
            return f"native_terminal_env{self.env_idx}"
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_name", required=True)
    parser.add_argument("--physx_mode", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--eta0_dir", required=True)
    parser.add_argument("--kit_file", required=True)
    parser.add_argument("--lower_url", default="http://127.0.0.1:18727/v1")
    parser.add_argument("--lower_model", default="eta0-27b")
    parser.add_argument("--upper_url", default="http://127.0.0.1:18728/v1")
    parser.add_argument("--upper_model", default="qwen4-max")
    parser.add_argument("--token_file", default="/home/huaizezheng/robodojo-cluster-20261102/cpu-evidence/eta0-ssh-relay/relay_token")
    parser.add_argument("--max_actions", type=int, default=0)
    parser.add_argument("--max_lower_calls", type=int, default=0)
    parser.add_argument("--max_upper_calls", type=int, default=0)
    parser.add_argument("--max_wall_seconds", type=float, default=1200.0)
    parser.add_argument("--arms", default="arm0_h81_single,arm1_plan_and_ground,arm2_event_dual_hint,arm3_event_dual_reset")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--lower_protocol", choices=["xml", "json"], default="xml")
    parser.add_argument("--include_log_depth", action="store_true")
    parser.add_argument("--lower_temperature", type=float, default=0.6)
    parser.add_argument("--lower_reasoning_effort", default="low")
    args = parser.parse_args()

    # Strip dead cluster proxy vars cleanly
    for pk in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ.pop(pk, None)
    os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"

    sys.path.insert(0, args.eta0_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    token = Path(args.token_file).read_text().strip()

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    ROOM_SPECS = []
    idx = 0
    for arm_name in arm_list:
        for rep_idx in range(args.reps):
            ROOM_SPECS.append((idx, arm_name, rep_idx))
            idx += 1
    num_envs = len(ROOM_SPECS)

    simulation_app = None
    env = None
    summary: dict[str, Any] = {
        "task_name": args.task_name,
        "physx_mode": args.physx_mode,
        "num_envs": num_envs,
        "lower_model": args.lower_model,
        "upper_model": args.upper_model,
        "status": "starting",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rooms": {},
    }
    t0_all = time.perf_counter()

    try:
        os.chdir("/home/huaizezheng/robodojo-cluster-20261102/src/RoboDojo")
        os.environ["ROBODOJO_RUN_ID"] = f"dual39_{args.task_name}_{args.physx_mode}_N{num_envs}"

        from isaaclab.app import AppLauncher
        app_device = "cpu" if args.physx_mode == "cpu" else "cuda:0"
        app_launcher = AppLauncher(
            headless=True,
            enable_cameras=True,
            device=app_device,
            experience=args.kit_file,
        )
        simulation_app = app_launcher.app

        for mod_name in ("client_server", "client_server.ws", "client_server.ws.model_client"):
            if mod_name not in sys.modules:
                sys.modules[mod_name] = types.ModuleType(mod_name)
        sys.modules["client_server.ws.model_client"].WsModelClient = _NoOpWsModelClient

        import importlib
        from omegaconf import OmegaConf
        from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
        from env.environment.base_env import BaseEnv
        from env.scene_manager.layout_manager import LayoutManager
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization
        import src.eval_client.eval_env as eval_env_mod
        from sim.envs.robodojo.calibration import configure_sensors, install_camera_contract, sensor_record
        from sim.envs.robodojo.x5_calibration import link_to_tcp, tcp_to_link
        from sim.envs.robodojo.asset_repairs import install as install_asset_repairs
        from sim.envs.robodojo.retired_geometry import install as install_retired_geometry
        from sim.envs.robodojo.gpu_lifecycle import install_preallocated_layout_identity

        eval_env_mod.WsModelClient = _NoOpWsModelClient
        install_camera_contract()
        install_asset_repairs()
        install_retired_geometry()
        install_preallocated_layout_identity(LayoutManager)

        if args.physx_mode == "cpu":
            def _cpu_setup_physics(self, sim):
                from omni.physx import acquire_physx_interface
                self.physics_interface = acquire_physx_interface()
                self.physics_interface.overwrite_gpu_setting(0)
                self.physics_context = sim.sim.get_physics_context()
            BaseEnv.setup_physics = _cpu_setup_physics
        else:
            from isaacsim.core.prims import SingleArticulation
            from env.reward_manager.func_parser import Func_Parser
            from env.scene_manager.scene_manager import SceneManager
            from sim.envs.robodojo import gpu_runtime, gpu_lifecycle
            gpu_runtime.install_dof_properties(SingleArticulation)
            gpu_runtime.install_reward_pose_reader(Func_Parser)
            gpu_lifecycle.install_scene_retirement_order(SceneManager)

        task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
        BENCHMARK_PATH = os.path.join(ROOT_DIR, "task", BENCHMARK)

        eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "arx_x5.yml"))
        eval_cfg.update({
            "task_name": args.task_name,
            "num_envs": num_envs,
            "device_id": 0,
            "eval_batch": True,
            "policy_name": "dual_ablation",
            "additional_info": f"dual_{args.physx_mode}_N8",
            "seed": 0,
            "physx_monitor_enabled": False,
        })
        deploy_cfg = {
            "policy_name": "dual_ablation",
            "port": 19999,
            "host": "127.0.0.1",
            "protocol": "ws",
            "policy_server_url": "ws://127.0.0.1:19999",
            "evaluation_id": os.environ["ROBODOJO_RUN_ID"],
            "trial_id": f"{args.task_name}-dual",
            "action_case_id": f"{args.task_name}_case",
            "repeat_index": None,
        }
        raw_cfg = {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
            "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", eval_cfg["config"]["scene"] + ".yml")),
            "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", eval_cfg["config"]["camera"] + ".yml")),
            "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", eval_cfg["config"]["robot"] + ".yml")),
            "task_env": load_yaml(task_registry.task_config_path(os.path.join(BENCHMARK_PATH, "config"), args.task_name)),
            "eval_cfg": eval_cfg,
            "deploy_cfg": deploy_cfg,
        }
        env_cfg = OmegaConf.create(raw_cfg)
        OmegaConf.update(env_cfg, "sim.scene.num_envs", num_envs, force_add=True)
        OmegaConf.update(env_cfg, "eval_cfg.num_envs", num_envs, force_add=True)
        env_cfg = process_randomization(env_cfg)
        env_cfg, _ = process_config(env_cfg, task_name=args.task_name)

        cfg_dict = OmegaConf.to_container(env_cfg, resolve=True)
        cfg_dict = configure_sensors(cfg_dict)
        if args.physx_mode == "cpu":
            cfg_dict["sim"]["device"] = "cpu"
            cfg_dict["sim"]["use_fabric"] = False
        else:
            cfg_dict["sim"]["device"] = "cuda:0"
            cfg_dict["sim"]["use_fabric"] = True
        env_cfg = OmegaConf.create(cfg_dict)
        OmegaConf.update(env_cfg, "camera.default_frequency", eval_cfg["observation"].get("collect_freq", 0), force_add=True)
        env_cfg.sim.seed = [0 for _ in range(num_envs)]

        run_cwd = out_dir / "sim_cwd"
        run_cwd.mkdir(parents=True, exist_ok=True)
        os.chdir(str(run_cwd))

        env = eval_env_mod.create_eval_env(env_cfg, simulation_app, resume_state=None)
        env._stream_vision = lambda *a, **kw: None

        # Pick 2 official seeds from seed_manager and replicate across the 4 arms!
        base_seeds = env.seed_manager.get_seeds(max_count=2)
        if not base_seeds or len(base_seeds) < 2:
            base_seeds = [0, 1]
        paired_seeds = [int(base_seeds[rep_idx]) for (_, _, rep_idx) in ROOM_SPECS]
        summary["paired_seeds"] = paired_seeds

        env.reset(seed=paired_seeds)
        if hasattr(env, "run_reward"):
            env.run_reward()
        if hasattr(env, "get_score"):
            env.get_score()

        # Resolve per-room official language instructions + verbatim official task details
        from official_task_details import ALL_DETAILED_INSTRUCTIONS, ALL_RETURN_TO_START_TASKS
        import robodojo_dual.config as _rd_cfg
        _rd_cfg.DETAILED_INSTRUCTIONS.update(ALL_DETAILED_INSTRUCTIONS)
        _rd_cfg.RETURN_TO_ORIGIN_TASKS = frozenset(set(_rd_cfg.RETURN_TO_ORIGIN_TASKS) | set(ALL_RETURN_TO_START_TASKS))
        per_room_raw_inst: list[str] = []
        if hasattr(env, "desc_manager") and env.desc_manager is not None:
            try:
                env.desc_manager.generate_instruction()
            except Exception:
                pass
            try:
                desc_list = env.desc_manager.get_instruction()
                if isinstance(desc_list, list) and len(desc_list) == num_envs:
                    per_room_raw_inst = [str(x) for x in desc_list]
            except Exception:
                pass

        from robodojo_dual.adapter import (
            MultiRoomRoboDojoCoordinator as _OfficialCoordinator,
            RoomBenchmarkSlice as _OfficialSlice,
            RoomReceiptObserver as _OfficialReceipt,
            SubstepConfig as _OfficialSubstepCfg,
        )
        globals()['RoomBenchmarkSlice'] = _OfficialSlice
        globals()['RoomReceiptObserver'] = _OfficialReceipt
        coord = _OfficialCoordinator(env, num_envs, substep_config=_OfficialSubstepCfg())
        coord.refresh_observations(list(range(num_envs)))
        summary["boot_s"] = round(time.perf_counter() - t0_all, 2)
        print(f"[DUAL-N8] {args.task_name} booted in {summary['boot_s']}s (seeds={paired_seeds})", flush=True)

        if len(per_room_raw_inst) != num_envs:
            per_room_raw_inst = []
            for i in range(num_envs):
                obs_i = coord.obs_cache[i]
                inst_i = obs_i.get("instruction") or f"Complete the RoboDojo task: {args.task_name}."
                per_room_raw_inst.append(str(inst_i))

        detail_text = ALL_DETAILED_INSTRUCTIONS.get(args.task_name, "")
        per_room_instructions = [
            f"{raw_i}\n\n{detail_text}".strip() if detail_text else raw_i
            for raw_i in per_room_raw_inst
        ]
        summary["room_raw_instructions"] = per_room_raw_inst

        from robodojo_dual.config import load_config
        from robodojo_dual.controller import run_dual_episode

        lower_client = RetryingChatClient(
            base_url=args.lower_url,
            model=args.lower_model,
            api_key=token,
            temperature=args.lower_temperature,
            max_tokens=10240,
            timeout_s=240.0,
            reasoning_effort=(None if args.lower_reasoning_effort in ("", "none", "None") else args.lower_reasoning_effort),
        )
        upper_client = RetryingChatClient(
            base_url=args.upper_url,
            model=args.upper_model,
            api_key=token,
            temperature=0.2,
            max_tokens=2048,
            timeout_s=180.0,
            reasoning_effort=None,
        )

        room_results: dict[str, Any] = {}
        room_lock = threading.Lock()

        from dataclasses import replace as dc_replace

        def _worker_thread(env_idx: int, arm_name: str, rep_idx: int) -> None:
            ep_id = f"{args.task_name}--{arm_name}--run{rep_idx + 1}"
            rec: dict[str, Any] = {"episode_id": ep_id, "arm_name": arm_name, "env_idx": env_idx, "status": "init_error"}
            try:
                cfg_path = Path(args.eta0_dir) / "robodojo_dual" / "configs" / f"{arm_name}.json"
                cfg = load_config(cfg_path)
                overrides: dict[str, Any] = {"max_wall_seconds": float(args.max_wall_seconds), "lower_protocol": args.lower_protocol, "include_log_depth": bool(args.include_log_depth)}
                if args.max_actions > 0:
                    overrides["max_actions"] = args.max_actions
                if args.max_lower_calls > 0:
                    overrides["max_lower_calls"] = args.max_lower_calls
                if args.max_upper_calls > 0:
                    overrides["max_upper_calls"] = args.max_upper_calls
                cfg = dc_replace(cfg, **overrides)

                bench = RoomBenchmarkSlice(coord, env_idx)
                obs_rcpt = RoomReceiptObserver(coord, env_idx)
                ep_out = out_dir / ep_id
                res = run_dual_episode(
                    benchmark=bench,
                    lower_policy=lower_client,
                    upper_policy=upper_client if cfg.mode != "single" else None,
                    config=cfg,
                    episode_id=ep_id,
                    instruction=per_room_instructions[env_idx],
                    output_dir=ep_out,
                    receipt_observer=obs_rcpt,
                )
                rec = res.to_dict()
                rec["env_idx"] = env_idx
                rec["seed"] = paired_seeds[env_idx]
                rec["native_success"] = bool(coord.native_success[env_idx])
                rec["native_terminal"] = bool(coord.native_terminal[env_idx])
                rec["native_score"] = float(coord.native_score[env_idx])
                rec["frames_executed"] = int(coord.frames_executed[env_idx])
                rec["status"] = "ok"
            except Exception as exc:
                rec = {
                    "episode_id": ep_id,
                    "arm_name": arm_name,
                    "env_idx": env_idx,
                    "seed": paired_seeds[env_idx],
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error_msg": str(exc),
                    "traceback": traceback.format_exc()[-2000:],
                    "native_success": bool(coord.native_success[env_idx]),
                    "native_score": float(coord.native_score[env_idx]),
                    "frames_executed": int(coord.frames_executed[env_idx]),
                }
            finally:
                with room_lock:
                    room_results[ep_id] = rec
                    print(
                        f"[DUAL-N8 DONE] {ep_id} | status={rec.get('status')} "
                        f"succ={rec.get('native_success')} score={rec.get('native_score')} "
                        f"reason={rec.get('reason')} macros={rec.get('budget', {}).get('physical_macros')} "
                        f"upper={rec.get('budget', {}).get('upper_calls')} lower={rec.get('budget', {}).get('lower_calls')}",
                        flush=True,
                    )
                coord.mark_room_done(env_idx)

        threads = []
        for env_idx, arm_name, rep_idx in ROOM_SPECS:
            t = threading.Thread(target=_worker_thread, args=(env_idx, arm_name, rep_idx), daemon=True)
            t.start()
            threads.append(t)
            time.sleep(1.5)

        # Drive Isaac Sim lockstep batching on main thread until all 8 rooms complete
        coord.run_event_loop()
        for t in threads:
            t.join(timeout=15.0)

        summary["rooms"] = room_results
        summary["wall_total_s"] = round(time.perf_counter() - t0_all, 2)
        summary["status"] = "completed"
    except Exception as exc:
        summary["status"] = "fatal_error"
        summary["error_type"] = type(exc).__name__
        summary["error_msg"] = str(exc)
        summary["traceback"] = traceback.format_exc()[-3000:]
    finally:
        summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        (out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        # Clean sim_cwd scratch
        sim_cwd = out_dir / "sim_cwd"
        if sim_cwd.exists():
            shutil.rmtree(sim_cwd, ignore_errors=True)
        print("DUAL_N8_SUMMARY:" + json.dumps({
            "task": args.task_name,
            "status": summary["status"],
            "wall_s": summary.get("wall_total_s"),
            "n_rooms": len(summary.get("rooms", {})),
            "error": summary.get("error_msg"),
        }), flush=True)
        try:
            if env is not None:
                env.close()
        except Exception:
            pass
        try:
            if simulation_app is not None:
                simulation_app.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
