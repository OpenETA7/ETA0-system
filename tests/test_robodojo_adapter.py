"""Unit tests for robodojo_dual.adapter (RoboDojoEvalEnvAdapter & MultiRoomRoboDojoCoordinator)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from robodojo_dual import (
    DualSystemConfig,
    DualSystemRunner,
    MultiRoomRoboDojoCoordinator,
    RoboDojoEvalEnvAdapter,
    RoomBenchmarkSlice,
    RoomReceiptObserver,
    SubstepConfig,
    exact_rigid_sensor_record,
    link_to_tcp,
    tcp_to_link,
)
from robodojo_dual.adapter import (
    T_to_pose_wxyz,
    plan_cartesian_knots,
    pose_wxyz_to_T,
)


class _FakeCamera:
    def __init__(self, width: int, height: int, T_cw_local: np.ndarray, origin: np.ndarray) -> None:
        self._res = (width, height)
        self._k = np.array(
            [[500.0, 0.0, width / 2.0], [0.0, 500.0, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        T_cw_world = T_cw_local.copy()
        T_cw_world[:3, 3] = T_cw_world[:3, 3] + origin
        # view_matrix_ros is world-to-camera = inv(T_cw_world)
        R_v = T_cw_world[:3, :3].T
        t_v = -(R_v @ T_cw_world[:3, 3])
        view = np.eye(4, dtype=np.float32)
        view[:3, :3] = R_v
        view[:3, 3] = t_v
        self._view = view

    def get_resolution(self) -> tuple[int, int]:
        return self._res

    def get_intrinsics_matrix(self) -> np.ndarray:
        return self._k

    def get_view_matrix_ros(self) -> np.ndarray:
        return self._view


class _FakePlanner:
    def __init__(self, fail_on_x_gt: float = 999.0) -> None:
        self.fail_on_x_gt = fail_on_x_gt
        self.seen_seeds: list[list[float]] = []

    def solve_ik_to_joint(
        self,
        now_qpos: list[float],
        target_pose: list[float],
        *,
        real_robot_pose: Any = None,
    ) -> dict[str, Any]:
        del real_robot_pose
        self.seen_seeds.append(list(now_qpos))
        if target_pose[0] > self.fail_on_x_gt:
            return {"status": "Failed"}
        # Deterministic joint encoding storing target xyz in first 3 joints
        return {
            "status": "Success",
            "joint_value": np.array(
                [target_pose[0], target_pose[1], target_pose[2], 0.1, 0.2, 0.3], dtype=float
            ),
        }


class _FakeEvalEnv:
    def __init__(self, num_envs: int = 1, *, fail_on_x_gt: float = 999.0) -> None:
        self.num_envs = num_envs
        self.end_flag = [False] * num_envs
        self.success = [False] * num_envs
        self.take_action_calls: list[tuple[list[int], list[dict[str, Any]]]] = []
        self.obs_manager = SimpleNamespace(collect_interval=10)
        self.reward_manager = SimpleNamespace(get_score=lambda: [0.0] * num_envs)

        origins = np.array([[i * 7.0, 0.0, 0.0] for i in range(num_envs)], dtype=float)
        self.planner_left = _FakePlanner(fail_on_x_gt=fail_on_x_gt)
        self.planner_right = _FakePlanner(fail_on_x_gt=fail_on_x_gt)

        left_robot = SimpleNamespace(
            type="target",
            robot_name="x5_left",
            arm_name="left_arm",
            gripper_name="left_ee",
            entity_origin_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        )
        right_robot = SimpleNamespace(
            type="target",
            robot_name="x5_right",
            arm_name="right_arm",
            gripper_name="right_ee",
            entity_origin_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        )

        # Initial TCP poses: left=[-0.3, -0.2, 0.92], right=[0.3, -0.2, 0.92]
        self._tcp_poses: list[dict[str, np.ndarray]] = []
        self._joints: list[dict[str, list[float]]] = []
        for _ in range(num_envs):
            Tl = np.eye(4, dtype=float)
            Tl[:3, 3] = [-0.30, -0.20, 0.92]
            Tr = np.eye(4, dtype=float)
            Tr[:3, 3] = [0.30, -0.20, 0.92]
            self._tcp_poses.append({"left": Tl, "right": Tr})
            self._joints.append({"left": [0.0] * 6, "right": [0.0] * 6})

        self.robot_manager = SimpleNamespace(
            scene=SimpleNamespace(env_origins=origins),
            robot_list=[left_robot, right_robot],
            ik_solver={"x5_left": self.planner_left, "x5_right": self.planner_right},
            process_name=lambda n: n if n.endswith("_state") else f"{n}_joint_state",
            get_joint=lambda r, env_idx_list: {
                idx: np.asarray(
                    self._joints[idx]["left" if "left" in r.arm_name else "right"], dtype=float
                )
                for idx in env_idx_list
            },
            solve_ik=lambda target_pose, env_idx, robot, trans="world": (
                self.planner_left if "left" in robot.arm_name else self.planner_right
            ).solve_ik_to_joint(
                self._joints[env_idx]["left" if "left" in robot.arm_name else "right"],
                target_pose,
            ),
        )

        T_cw = np.eye(4, dtype=float)
        T_cw[:3, 3] = [0.0, -0.6, 1.2]
        cam_names = ["cam_head", "cam_left_wrist", "cam_right_wrist"]
        self.camera_manager = SimpleNamespace(
            camera_names=[list(cam_names) for _ in range(num_envs)],
            cameras=[
                [_FakeCamera(64, 48, T_cw, origins[i]) for _ in cam_names]
                for i in range(num_envs)
            ],
        )

    def get_obs_batch(self, env_idx_list: list[int]) -> list[dict[str, Any]]:
        out = []
        for idx in env_idx_list:
            rgb = np.full((48, 64, 3), 120, dtype=np.uint8)
            dep = np.full((48, 64), 0.8, dtype=np.float32)
            state = {
                "left_ee_pose": T_to_pose_wxyz(tcp_to_link(self._tcp_poses[idx]["left"])),
                "right_ee_pose": T_to_pose_wxyz(tcp_to_link(self._tcp_poses[idx]["right"])),
                "left_arm_joint_state": np.asarray(self._joints[idx]["left"], dtype=float),
                "right_arm_joint_state": np.asarray(self._joints[idx]["right"], dtype=float),
            }
            out.append(
                {
                    "env_idx": idx,
                    "vision": {
                        "cam_head": {"color": rgb, "depth": dep},
                        "cam_left_wrist": {"color": rgb, "depth": dep},
                        "cam_right_wrist": {"color": rgb, "depth": dep},
                    },
                    "state": state,
                }
            )
        return out

    def take_action_batch(
        self, actions_list: list[dict[str, Any]], env_idx_list: list[int] | None = None
    ) -> None:
        ids = list(range(self.num_envs)) if env_idx_list is None else list(env_idx_list)
        self.take_action_calls.append((ids, [dict(a) for a in actions_list]))
        for idx, act in zip(ids, actions_list, strict=True):
            for role, key in (("left", "left_arm_joint_state"), ("right", "right_arm_joint_state")):
                if key in act:
                    jv = list(act[key])
                    self._joints[idx][role] = jv
                    # Update link position from our fake planner's xyz encoding
                    T_link = tcp_to_link(self._tcp_poses[idx][role])
                    if any(abs(v) > 1e-9 for v in jv[:3]):
                        T_link[:3, 3] = jv[:3]
                        self._tcp_poses[idx][role] = link_to_tcp(T_link)


def test_x5_link_tcp_and_exact_rigid_sensor_record_roundtrip() -> None:
    T_link = np.eye(4, dtype=float)
    T_link[:3, 3] = [0.25, -0.18, 0.88]
    assert np.allclose(tcp_to_link(link_to_tcp(T_link)), T_link, atol=1e-12)

    origin = np.array([14.0, -7.0, 0.0], dtype=float)
    T_cw_local = np.eye(4, dtype=float)
    T_cw_local[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T_cw_local[:3, 3] = [0.12, -0.55, 1.18]
    cam = _FakeCamera(640, 480, T_cw_local, origin)
    rec = exact_rigid_sensor_record(
        cam, rgb_shape=(480, 640, 3), depth_shape=(480, 640), environment_origin=origin
    )
    recovered = np.asarray(rec["extrinsics"]["camera_to_world"], dtype=float)
    assert np.allclose(recovered, T_cw_local, atol=1e-5)

    # Global pose minus origin roundtrip
    global_pose = [14.25, -7.18, 0.88, 1.0, 0.0, 0.0, 0.0]
    T_local = pose_wxyz_to_T(global_pose, origin)
    assert np.allclose(T_local[:3, 3], [0.25, -0.18, 0.88], atol=1e-6)


def test_plan_cartesian_knots_adaptive_steps_and_deferred_gripper() -> None:
    cfg = SubstepConfig()
    T_cur = np.eye(4, dtype=float)
    T_cur[:3, 3] = [0.10, -0.10, 0.84]

    # 1. Combined descent + open while holding object (current_g=0.0):
    #    - low-z descent triggers fine 10 mm stepping (25 mm -> 3 motion knots)
    #    - gripper MUST stay closed (0.0) on all 3 motion knots, then open (1.0) on settle knots!
    knots, err = plan_cartesian_knots(
        T_cur,
        {
            "stage": "move_to",
            "delta_mm": [0.0, 0.0, -25.0],
            "rotation_vector_deg": [0.0, 0.0, 0.0],
            "gripper": "open",
        },
        current_g=0.0,
        cfg=cfg,
    )
    assert err is None
    assert len(knots) == 3 + cfg.post_move_open_settle_substeps
    assert all(g == 0.0 for _, g in knots[:3])
    assert all(g == 1.0 for _, g in knots[3:])
    assert np.allclose(knots[-1][0][:3, 3], [0.10, -0.10, 0.815], atol=1e-9)

    # 1b. Combined upward retreat + open while holding (reopen_and_retreat):
    #     MUST open in-place at T_cur FIRST, then lift upward with gripper already open!
    knots_retreat, err_retreat = plan_cartesian_knots(
        T_cur,
        {
            "stage": "move_to",
            "delta_mm": [0.0, 0.0, 60.0],
            "rotation_vector_deg": [0.0, 0.0, 0.0],
            "gripper": "open",
        },
        current_g=0.0,
        cfg=cfg,
    )
    assert err_retreat is None
    assert len(knots_retreat) == cfg.post_move_open_settle_substeps + 3
    assert all(g == 1.0 for _, g in knots_retreat)
    # First 2 knots stay at T_cur (z=0.84) to release before lifting
    assert np.allclose(knots_retreat[0][0][:3, 3], [0.10, -0.10, 0.84], atol=1e-9)
    assert np.allclose(knots_retreat[1][0][:3, 3], [0.10, -0.10, 0.84], atol=1e-9)
    assert np.allclose(knots_retreat[-1][0][:3, 3], [0.10, -0.10, 0.90], atol=1e-9)

    # 2. Free-space 90 mm move stays bounded at 20 mm/step (5 knots <= 8 max)
    T_high = np.eye(4, dtype=float)
    T_high[:3, 3] = [0.0, 0.0, 0.95]
    knots_fast, err_fast = plan_cartesian_knots(
        T_high,
        {
            "stage": "move_to",
            "delta_mm": [90.0, 0.0, 0.0],
            "rotation_vector_deg": [0.0, 0.0, 0.0],
            "gripper": "hold",
        },
        current_g=1.0,
        cfg=cfg,
    )
    assert err_fast is None
    assert len(knots_fast) == 5

    # 3. Tabletop penetration guard rejects z < 0.742 m before any step runs
    knots_bad, err_bad = plan_cartesian_knots(
        T_cur,
        {
            "stage": "move_to",
            "delta_mm": [0.0, 0.0, -120.0],
            "rotation_vector_deg": [0.0, 0.0, 0.0],
            "gripper": "hold",
        },
        current_g=1.0,
        cfg=cfg,
    )
    assert knots_bad == []
    assert err_bad == "physical_contact_penetration_limit"

    # 4. Continuous gripper float passthrough
    knots_cont, err_cont = plan_cartesian_knots(
        T_cur,
        {
            "stage": "move_to",
            "delta_mm": [0.0, 0.0, 0.0],
            "rotation_vector_deg": [0.0, 0.0, 0.0],
            "gripper": 0.35,
        },
        current_g=1.0,
        cfg=cfg,
    )
    assert err_cont is None
    assert all(pytest.approx(0.35) == g for _, g in knots_cont)


def test_single_room_adapter_chained_ik_and_runner_integration(tmp_path: Any) -> None:
    env = _FakeEvalEnv(num_envs=1)
    adapter = RoboDojoEvalEnvAdapter(env, env_idx=0)

    obs = adapter.observe()
    action = {
        "stage": "move_to",
        "observation_id": obs.robot.observation_id,
        "role": "right",
        "delta_mm": [60.0, 0.0, 0.0],
        "rotation_vector_deg": [0.0, 0.0, 0.0],
        "gripper": "close",
    }
    adapter.validate_action(action, obs)
    fb = adapter.execute(action)
    receipt = fb["steps"][0]["receipt"]
    assert receipt["reached_target"] is True
    # 60 mm / 20 mm = 3 motion knots + 3 post-move close settle knots = 6 substeps
    assert receipt["substeps_executed"] == 6
    # Verify IK seed chained from knot #1 -> knot #2 -> knot #3 (not all [0,0,0,0,0,0])
    assert len(env.planner_right.seen_seeds) == 3
    assert env.planner_right.seen_seeds[0] == [0.0] * 6
    assert env.planner_right.seen_seeds[1][0] != 0.0
    assert env.planner_right.seen_seeds[2][0] > env.planner_right.seen_seeds[1][0]
    # Verify gripper stayed open (1.0) during motion and closed (0.0) only after arrival
    g_seq = [calls[1][0]["right_ee_joint_state"][0] for calls in env.take_action_calls]
    assert g_seq == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]

    # Full DualSystemRunner integration
    calls = {"n": 0}

    def fake_lower(messages: list[dict[str, Any]]) -> dict[str, Any]:
        del messages
        calls["n"] += 1
        obs_id = adapter._last_obs_id or "env0-obs-0001"
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                            "<role>right</role><delta_position_mm>0 0 20</delta_position_mm>"
                            "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                            "<gripper_command>hold</gripper_command></action>"
                        )
                    }
                }
            ]
        }

    cfg = DualSystemConfig(mode="single", max_actions=2, max_lower_calls=4, max_upper_calls=0)
    res = DualSystemRunner(
        benchmark=adapter,
        receipt_observer=adapter.receipt_observer,
        lower_policy=fake_lower,
        upper_policy=None,
        config=cfg,
        episode_id="general_pickup--test",
        instruction="Lift block",
        output_dir=str(tmp_path / "run_single"),
    ).run()
    assert res.budget["physical_macros"] == 2
    assert res.reason == "action_budget"


def test_single_room_adapter_ik_failure_stop() -> None:
    env = _FakeEvalEnv(num_envs=1, fail_on_x_gt=0.18)
    adapter = RoboDojoEvalEnvAdapter(env, env_idx=0)
    obs = adapter.observe()
    action = {
        "stage": "move_to",
        "observation_id": obs.robot.observation_id,
        "role": "right",
        "delta_mm": [80.0, 0.0, 0.0],
        "rotation_vector_deg": [0.0, 0.0, 0.0],
        "gripper": "hold",
    }
    adapter.validate_action(action, obs)
    fb = adapter.execute(action)
    receipt = fb["steps"][0]["receipt"]
    assert receipt["reached_target"] is False
    assert receipt["stop"] == {"reason": "ik_search_no_valid_solution"}


def test_multiroom_coordinator_lockstep_two_rooms() -> None:
    env = _FakeEvalEnv(num_envs=2)
    coord = MultiRoomRoboDojoCoordinator(env, num_envs=2, coalesce_window_s=0.05)
    coord.refresh_observations([0, 1])

    def run_room(env_idx: int) -> dict[str, Any]:
        bench = RoomBenchmarkSlice(coord, env_idx)
        obs_hook = RoomReceiptObserver(coord, env_idx)
        try:
            obs = bench.observe()
            assert obs_hook.observe_terminal() is None
            act = {
                "stage": "move_to",
                "observation_id": obs.robot.observation_id,
                "role": "left" if env_idx == 0 else "right",
                "delta_mm": [0.0, 0.0, 20.0],
                "rotation_vector_deg": [0.0, 0.0, 0.0],
                "gripper": "hold",
            }
            bench.validate_action(act, obs)
            return bench.execute(act)
        finally:
            coord.mark_room_done(env_idx)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(run_room, 0)
        f1 = pool.submit(run_room, 1)
        coord.run_event_loop()
        fb0, fb1 = f0.result(), f1.result()

    assert fb0["steps"][0]["receipt"]["reached_target"] is True
    assert fb1["steps"][0]["receipt"]["reached_target"] is True
    assert len(env.take_action_calls) >= 1
