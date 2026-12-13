"""CLI entry point and self-contained calibrated MockRoboDojoEnv for instant local verification."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from robodojo_dual.config import DualSystemConfig, load_config
from robodojo_dual.controller import run_dual_episode
from robodojo_dual.primitives import QueryViewLike, RoboDojoObservation
from tcp_overlay import CameraCalibration, RobotGeometry


def _rotvec_deg_to_matrix(rotvec_deg: list[float]) -> np.ndarray:
    vec = np.asarray(rotvec_deg, dtype=float) * math.pi / 180.0
    angle = float(np.linalg.norm(vec))
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = vec / angle
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


class MockRoboDojoEnv:
    """Calibrated dual-arm mock RoboDojo env with RGB-D queries, collision stops, and pickup."""

    def __init__(
        self,
        *,
        task: str = "general_pickup",
        target_xyz_m: tuple[float, float, float] = (0.12, -0.04, 0.78),
        table_z_m: float = 0.77,
        inject_initial_collision: bool = False,
    ) -> None:
        self.task = task
        self.table_z_m = table_z_m
        self.target_xyz_m = np.array(target_xyz_m, dtype=float)
        self.initial_target_z_m = float(target_xyz_m[2])
        self.inject_initial_collision = inject_initial_collision
        self._collision_injected = False
        self.width = 640
        self.height = 480
        self.action_index = 0
        self.obs_counter = 0
        self.observation_id = ""
        self.active_role = "right"
        self.attached_role: str | None = None
        self.gripper_open = {"left": True, "right": True}

        # Horizontal start poses (pitch_from_top_down_deg == 90 deg, pointing +Y).
        r_horiz = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=float)
        self.poses = {
            "left": self._make_pose([-0.22, -0.10, 0.96], r_horiz),
            "right": self._make_pose([0.22, -0.10, 0.96], r_horiz),
        }
        self.start_poses = {k: v.copy() for k, v in self.poses.items()}
        self.last_feedback: dict[str, Any] | None = None
        self._validated_sig: str | None = None

    @staticmethod
    def _make_pose(xyz: list[float], rot: np.ndarray) -> np.ndarray:
        t = np.eye(4, dtype=float)
        t[:3, :3] = rot
        t[:3, 3] = np.asarray(xyz, dtype=float)
        return t

    def _camera_calibrations(self, obs_id: str) -> tuple[CameraCalibration, CameraCalibration]:
        k = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
        # Overhead external camera at z=1.60m looking straight down (-Z world = +Z optical).
        t_ext = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 1.60],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        ext_cal = CameraCalibration(
            k, t_ext, (self.width, self.height), "world", obs_id, "cam_head"
        )
        # Wrist camera mounted slightly behind the active TCP looking along TCP +Z.
        tcp = self.poses[self.active_role]
        t_wrist = tcp.copy()
        t_wrist[:3, 3] = tcp[:3, 3] - 0.12 * tcp[:3, 2]
        wrist_cal = CameraCalibration(
            k, t_wrist, (self.width, self.height), "world", obs_id, f"cam_{self.active_role}_wrist"
        )
        return ext_cal, wrist_cal

    def target_external_pixel(self) -> tuple[int, int]:
        u = int(round(320.0 + 500.0 * self.target_xyz_m[0] / (1.60 - self.target_xyz_m[2])))
        v = int(round(240.0 - 500.0 * self.target_xyz_m[1] / (1.60 - self.target_xyz_m[2])))
        return (max(0, min(self.width - 1, u)), max(0, min(self.height - 1, v)))

    def observe(self) -> RoboDojoObservation:
        self.obs_counter += 1
        self.observation_id = f"mock-obs-{self.obs_counter:04d}"
        ext_cal, wrist_cal = self._camera_calibrations(self.observation_id)

        ext_img = Image.new("RGB", (self.width, self.height), color=(215, 210, 200))
        draw = ImageDraw.Draw(ext_img)
        tu, tv = self.target_external_pixel()
        draw.rectangle(
            (tu - 18, tv - 14, tu + 18, tv + 14), fill=(60, 180, 90), outline=(20, 90, 40)
        )

        wrist_img = Image.new("RGB", (self.width, self.height), color=(190, 195, 200))
        ext_depth = np.full((self.height, self.width), 1.60 - self.table_z_m, dtype=float)
        y0, y1 = max(0, tv - 14), min(self.height, tv + 14)
        x0, x1 = max(0, tu - 18), min(self.width, tu + 18)
        ext_depth[y0:y1, x0:x1] = 1.60 - float(self.target_xyz_m[2])
        wrist_depth = np.full((self.height, self.width), 0.35, dtype=float)

        tcp = self.poses[self.active_role]
        robot = RobotGeometry(
            tcp[:3, 3].tolist(), "world", self.observation_id, "mock_robodojo_tcp"
        )
        state = {
            "active_wrist_role": self.active_role,
            "action_index": self.action_index,
            "tcp_poses": {role: mat.tolist() for role, mat in self.poses.items()},
            "gripper_open": dict(self.gripper_open),
            "previous_execution": self.last_feedback,
        }
        qviews = {
            "external": QueryViewLike(ext_img, ext_cal, ext_depth),
            "wrist": QueryViewLike(wrist_img, wrist_cal, wrist_depth),
        }
        return RoboDojoObservation(ext_img, wrist_img, wrist_cal, robot, state, qviews)

    def validate_action(self, action: dict[str, Any], observation: Any) -> None:
        if action.get("observation_id") != self.observation_id:
            raise ValueError("stale observation_id")
        role = action.get("role")
        if role not in ("left", "right"):
            raise ValueError("role must be left or right")
        if action.get("stage") == "move_to":
            delta = np.asarray(action["delta_mm"], dtype=float)
            rot = np.asarray(action["rotation_vector_deg"], dtype=float)
            if np.linalg.norm(delta) > 100.0 + 1e-6 or np.linalg.norm(rot) > 30.0 + 1e-6:
                raise ValueError("delta exceeds 100mm or 30deg")
        elif action.get("stage") == "motion_traj":
            wps = action.get("waypoints") or []
            if not (1 <= len(wps) <= 4):
                raise ValueError("motion_traj requires 1..4 waypoints")
            prev = self.poses[role][:3, 3] * 1000.0
            for wp in wps:
                cur = np.asarray(wp["xyz_mm"], dtype=float)
                if np.linalg.norm(cur - prev) > 100.0 + 1e-6:
                    raise ValueError("waypoint exceeds 100mm from predecessor")
                prev = cur
        else:
            raise ValueError("MockRoboDojoEnv accepts move_to or motion_traj")
        self._validated_sig = json.dumps(action, sort_keys=True)

    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        if json.dumps(action, sort_keys=True) != self._validated_sig:
            raise ValueError("validate_action must be called first")
        self.action_index += 1
        role = action["role"]
        self.active_role = role
        delta_m = np.asarray(action["delta_mm"], dtype=float) / 1000.0
        rot = _rotvec_deg_to_matrix(action["rotation_vector_deg"])
        grip = action["gripper"]

        steps: list[dict[str, Any]] = []
        if self.inject_initial_collision and not self._collision_injected and delta_m[2] < -0.01:
            self._collision_injected = True
            steps.append(
                {
                    "tool": "move_to",
                    "action_index": self.action_index,
                    "receipt": {
                        "reached_target": False,
                        "stop": {"reason": "ik_candidates_in_collision"},
                    },
                }
            )
            self.last_feedback = {"steps": steps, "execution_protocol": "checked_world_mm_v1"}
            return self.last_feedback

        new_xyz = self.poses[role][:3, 3] + delta_m
        if new_xyz[2] < self.table_z_m + 0.002:
            steps.append(
                {
                    "tool": "move_to",
                    "action_index": self.action_index,
                    "receipt": {
                        "reached_target": False,
                        "stop": {"reason": "physical_contact_penetration_limit"},
                    },
                }
            )
            self.last_feedback = {"steps": steps, "execution_protocol": "checked_world_mm_v1"}
            return self.last_feedback

        if np.linalg.norm(delta_m) > 1e-7 or not np.allclose(rot, np.eye(3), atol=1e-7):
            self.poses[role][:3, 3] = new_xyz
            self.poses[role][:3, :3] = rot @ self.poses[role][:3, :3]
            if self.attached_role == role:
                self.target_xyz_m = new_xyz.copy()
            steps.append(
                {
                    "tool": "move_to",
                    "action_index": self.action_index,
                    "receipt": {"reached_target": True},
                }
            )

        if grip == "close":
            self.gripper_open[role] = False
            dist_xy = float(np.linalg.norm(self.poses[role][:2, 3] - self.target_xyz_m[:2]))
            dz = abs(float(self.poses[role][2, 3] - self.target_xyz_m[2]))
            if dist_xy <= 0.025 and dz <= 0.020:
                self.attached_role = role
            steps.append(
                {
                    "tool": "gripper_control",
                    "action_index": self.action_index,
                    "receipt": {"reached_target": True, "requested_openness": 0},
                }
            )
        elif grip == "open":
            self.gripper_open[role] = True
            if self.attached_role == role:
                self.attached_role = None
            steps.append(
                {
                    "tool": "gripper_control",
                    "action_index": self.action_index,
                    "receipt": {"reached_target": True, "requested_openness": 1},
                }
            )
        self.last_feedback = {"steps": steps, "execution_protocol": "checked_world_mm_v1"}
        return self.last_feedback

    def success(self) -> bool:
        if self.task == "general_pickup":
            return (
                self.attached_role is not None
                and (float(self.target_xyz_m[2]) - self.initial_target_z_m) >= 0.10
            )
        return False


def _run_dry_demo(config: DualSystemConfig, output_dir: Path) -> None:
    env = MockRoboDojoEnv(task="general_pickup")
    tu, tv = env.target_external_pixel()

    def mock_upper(messages: list[dict[str, Any]]) -> dict[str, Any]:
        sys_txt = messages[0]["content"]
        if "submit_plan" in sys_txt:
            reply = f"""<tool_call>
<function=submit_plan>
<parameter=single_arm_lock>right</parameter>
<parameter=requires_return_to_origin>false</parameter>
<parameter=task_notes>Pick up the green target with right arm and lift >100 mm.</parameter>
<parameter=subgoals>
<subgoal>
  <id>sg_1</id>
  <summary>Pitch top-down, approach green object, grasp, and lift >100 mm</summary>
  <target_cue>green rectangular object on tabletop</target_cue>
  <assigned_arm>right</assigned_arm>
  <action_phase>approach_and_grasp</action_phase>
  <must_be_top_down>true</must_be_top_down>
  <anchor_bbox_xyxy>{tu - 16} {tv - 12} {tu + 16} {tv + 12}</anchor_bbox_xyxy>
</subgoal>
</parameter>
</function>
</tool_call>"""
        elif "diagnose_recovery" in sys_txt:
            reply = """<tool_call>
<function=diagnose_recovery>
<parameter=diagnosis>Arm is descending toward the grounded object cleanly.</parameter>
<parameter=recovery_strategy>Continue descending carefully and close in place.</parameter>
<parameter=override_action>none</parameter>
<parameter=assigned_arm>keep</parameter>
<parameter=reset_lower_context>false</parameter>
<parameter=uncertainty>none</parameter>
</function>
</tool_call>"""
        else:
            reply = """<tool_call>
<function=verify_subgoal>
<parameter=verdict>passed</parameter>
<parameter=target_verified>true</parameter>
<parameter=observed_state>Green target is grasped and lifted above the table.</parameter>
<parameter=correction>Keep holding and lift higher if needed.</parameter>
<parameter=override_action>none</parameter>
<parameter=uncertainty>none</parameter>
</function>
</tool_call>"""
        return {"choices": [{"finish_reason": "stop", "message": {"content": reply}}]}

    # Deterministic mock lower policy reading tcp_summary_mm & grounded_anchor from user turn.
    def mock_lower(messages: list[dict[str, Any]]) -> dict[str, Any]:
        last_user = messages[-1]["content"]
        ctx = next(
            json.loads(p["text"])
            for p in last_user
            if p["type"] == "text" and p["text"].startswith("{")
        )
        obs_id = ctx["observation_id"]
        right = ctx["tcp_summary_mm"]["right"]
        pitch = right["pitch_from_top_down_deg"]
        xyz = right["xyz_mm"]
        tx, ty, tz = [round(v * 1000.0, 1) for v in env.target_xyz_m]

        def _emit(
            delta: list[float],
            rot: list[float],
            grip: str,
        ) -> str:
            if config.lower_protocol == "json":
                return json.dumps(
                    {
                        "stage": "move_to",
                        "observation_id": obs_id,
                        "role": "right",
                        "delta_position_mm": delta,
                        "delta_rotation_vector_deg": rot,
                        "gripper_command": grip,
                    },
                    separators=(",", ":"),
                )
            d_str = f"{delta[0]:.1f} {delta[1]:.1f} {delta[2]:.1f}"
            r_str = f"{rot[0]:.1f} {rot[1]:.1f} {rot[2]:.1f}"
            return (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                "<role>right</role>"
                f"<delta_position_mm>{d_str}</delta_position_mm>"
                f"<delta_rotation_vector_deg>{r_str}</delta_rotation_vector_deg>"
                f"<gripper_command>{grip}</gripper_command></action>"
            )

        if pitch > 5.0:
            reply_txt = _emit([0.0, 0.0, 0.0], [-30.0, 0.0, 0.0], "hold")
        elif not env.gripper_open["right"]:
            reply_txt = _emit([0.0, 0.0, 80.0], [0.0, 0.0, 0.0], "hold")
        elif abs(xyz[0] - tx) > 8.0 or abs(xyz[1] - ty) > 8.0:
            dx = max(-80.0, min(80.0, tx - xyz[0]))
            dy = max(-80.0, min(80.0, ty - xyz[1]))
            reply_txt = _emit([dx, dy, 0.0], [0.0, 0.0, 0.0], "hold")
        elif xyz[2] > tz + 14.0:
            dz = max(-30.0, (tz + 10.0) - xyz[2])
            reply_txt = _emit([0.0, 0.0, dz], [0.0, 0.0, 0.0], "hold")
        else:
            reply_txt = _emit([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], "close")
        return {"choices": [{"finish_reason": "stop", "message": {"content": reply_txt}}]}

    res = run_dual_episode(
        benchmark=env,
        lower_policy=mock_lower,
        upper_policy=mock_upper if config.mode != "single" else None,
        config=config,
        episode_id="general_pickup--run1",
        instruction="Pick up the green object from the table.",
        output_dir=output_dir,
    )
    print(json.dumps(res.to_dict(), indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RoboDojo Event-Driven Dual-System Prototype CLI")
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).resolve().parent / "configs/arm2_event_dual_hint.json"),
        help="Path to DualSystemConfig JSON file.",
    )
    parser.add_argument(
        "--output-dir", type=str, default="", help="Output directory for logs and RESULT.json."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run calibrated MockRoboDojoEnv end-to-end smoke test.",
    )
    parser.add_argument(
        "--context-layout",
        choices=["stage_compact", "prefix_stable", "legacy_batch_evict"],
        default=None,
        help="Override lower-executor context layout (default from config: stage_compact).",
    )
    parser.add_argument(
        "--stage-stride",
        type=int,
        default=None,
        help="Override physical observation stride K for stage_compact rollovers (default: 6).",
    )
    parser.add_argument(
        "--include-init-image",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pin initial external RGB frame into Episode-Static Block 1.",
    )
    parser.add_argument(
        "--lower-protocol",
        choices=["xml", "json"],
        default=None,
        help="Override lower-executor wire protocol (xml for 1204, json for Step-2279).",
    )
    parser.add_argument(
        "--include-log-depth",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include external/wrist log-depth + wrist raw RGB (5-image Step-2279 layout).",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    overrides: dict[str, Any] = {}
    if args.context_layout is not None:
        overrides["context_layout"] = args.context_layout
    if args.stage_stride is not None:
        overrides["stage_stride"] = args.stage_stride
    if args.include_init_image is not None:
        overrides["include_init_image"] = args.include_init_image
    if args.lower_protocol is not None:
        overrides["lower_protocol"] = args.lower_protocol
    if args.include_log_depth is not None:
        overrides["include_log_depth"] = args.include_log_depth
    if overrides:
        cfg = replace(cfg, **overrides)
        cfg.validate()
    out = (
        Path(args.output_dir)
        if args.output_dir
        else Path(tempfile.mkdtemp(prefix="robodojo-dual-dryrun-"))
    )
    if args.dry_run:
        _run_dry_demo(cfg, out)
        return 0
    raise SystemExit(
        "Pass --dry-run for local simulation, or import `run_dual_episode` in your RoboDojo runner."
    )


if __name__ == "__main__":
    raise SystemExit(main())
