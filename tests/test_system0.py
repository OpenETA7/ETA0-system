"""Unit and integration tests for System 0 (kinematics, collision, cuRobo adapter, harness)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from eta0.harness import Observation, run
from eta0.system0 import (
    PANDA_Q_HOME,
    ContactAllowlist,
    CuRoboMotionBackend,
    CuRoboUnavailableError,
    DepthObstacleMap,
    KinematicCPUBackend,
    MotionProposal,
    ObstacleBox,
    ObstacleSphere,
    PandaKinematics,
    RejectionCode,
    SafetySceneContext,
    System0Config,
    System0Rejection,
    WaypointPose,
    build_system0_gate,
    depth_to_obstacle_map,
    is_curobo_available,
)
from eta0.system0.backends.curobo_backend import build_curobo_world_dict
from eta0.system0.kinematics import check_capsule_self_collision
from eta0.tcp_overlay import CameraCalibration, RobotGeometry
from eta0.visual_query import QueryView
from eta0_sim.control import VERSION, TrajectoryExecutor, validate_action
from eta0_sim.geometry import PixelCenterCamera, camera_contract


def _home_pose() -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    fk = PandaKinematics().forward_kinematics(PANDA_Q_HOME)
    return tuple(float(v) for v in fk.position_m), fk.quaternion_wxyz


# -- 1. 7-DoF Franka Panda FK, Jacobian, and DLS IK ---------------------------


def test_panda_home_fk_and_no_self_collision():
    kin = PandaKinematics()
    fk = kin.forward_kinematics(PANDA_Q_HOME)
    # Standard Panda ready pose reaches forward (+X ~0.307m), centered (Y ~0), Z ~0.487m.
    assert 0.28 < fk.position_m[0] < 0.34
    assert abs(fk.position_m[1]) < 1e-4
    assert 0.44 < fk.position_m[2] < 0.54
    # Gripper z-axis points downward (-Z).
    assert fk.rotation[2, 2] < -0.95
    collided, min_clear, _, _ = check_capsule_self_collision(fk.capsules)
    assert not collided, f"unexpected self-collision at PANDA_Q_HOME (clearance={min_clear})"


def test_panda_jacobian_matches_finite_differences():
    kin = PandaKinematics()
    q = np.array([0.2, -0.5, 0.15, -2.1, -0.1, 1.7, 0.4], dtype=np.float64)
    jac, fk0 = kin.jacobian(q)
    eps = 1e-6
    for i in range(7):
        dq = np.zeros(7, dtype=np.float64)
        dq[i] = eps
        fk_plus = kin.forward_kinematics(q + dq)
        fk_minus = kin.forward_kinematics(q - dq)
        dp = (fk_plus.position_m - fk_minus.position_m) / (2 * eps)
        np.testing.assert_allclose(jac[:3, i], dp, atol=1e-5)


def test_panda_ik_roundtrip_across_workspace():
    kin = PandaKinematics()
    test_qs = [
        np.array(PANDA_Q_HOME, dtype=np.float64),
        np.array([0.35, -0.45, -0.1, -2.1, 0.1, 1.85, 0.9], dtype=np.float64),
        np.array([-0.4, -0.25, 0.1, -1.9, -0.15, 1.95, 0.5], dtype=np.float64),
        np.array([0.05, 0.15, 0.0, -1.75, 0.0, 2.05, 0.78], dtype=np.float64),
    ]
    for q_true in test_qs:
        fk_true = kin.forward_kinematics(q_true)
        ik = kin.solve_ik(fk_true.position_m, fk_true.quaternion_wxyz)
        assert ik.converged, f"IK failed to converge for reachable pose {fk_true.position_m}"
        assert ik.position_error_m < 0.005
        assert ik.rotation_error_rad < 0.05
        in_limits, bad = kin.check_joint_limits(ik.q)
        assert in_limits, f"joint limit violated: {bad}"


def test_cpu_backend_rejects_unreachable_and_suggests_boundary_pose():
    backend = KinematicCPUBackend(System0Config(mode="cpu"))
    _, home_quat = _home_pose()
    proposal = MotionProposal(
        observation_id="obs-1",
        stage="motion_traj",
        waypoints=(
            WaypointPose(tick=0, position_base_m=(1.45, 0.0, 0.45), quaternion_wxyz=home_quat),
        ),
    )
    verdict = backend.validate_proposal(proposal, SafetySceneContext())
    assert not verdict.allowed
    assert verdict.code == RejectionCode.WORKSPACE_OUT_OF_BOUNDS
    assert verdict.suggested_pose_base_m is not None
    assert verdict.suggested_pose_base_m[0] < 1.0
    fb = verdict.to_fast_brain_feedback()
    assert fb["executed_ticks"] == 0
    assert fb["error_code"] == "workspace_out_of_bounds"
    assert "suggested_position_base_mm" in fb


def test_cpu_backend_detects_real_arm_self_collision():
    backend = KinematicCPUBackend(System0Config(mode="cpu"))
    # Drive hand directly into the robot's own base pedestal at (0.02, 0.0, 0.18).
    _, home_quat = _home_pose()
    proposal = MotionProposal(
        observation_id="obs-self",
        stage="motion_traj",
        waypoints=(
            WaypointPose(tick=0, position_base_m=(0.02, 0.0, 0.18), quaternion_wxyz=home_quat),
        ),
    )
    verdict = backend.validate_proposal(proposal, SafetySceneContext())
    assert not verdict.allowed
    assert verdict.code in (RejectionCode.SELF_COLLISION, RejectionCode.IK_UNREACHABLE)
    if verdict.code == RejectionCode.SELF_COLLISION:
        assert verdict.offending_link is not None
        assert "base_column" in verdict.offending_link or "upper_arm" in verdict.offending_link


# -- 2. Table, Sphere, Box, Depth-Cloud Collision & Contact Allowlist ---------


def test_cpu_backend_rejects_table_penetration():
    backend = KinematicCPUBackend(System0Config(mode="cpu", table_z_m=0.05))
    home_pos, home_quat = _home_pose()
    proposal = MotionProposal(
        observation_id="obs-table",
        stage="motion_traj",
        waypoints=(
            WaypointPose(tick=0, position_base_m=home_pos, quaternion_wxyz=home_quat),
            WaypointPose(tick=5, position_base_m=(0.45, 0.0, 0.01), quaternion_wxyz=home_quat),
        ),
    )
    verdict = backend.validate_proposal(proposal, SafetySceneContext(table_z_m=0.05))
    assert not verdict.allowed
    assert verdict.code == RejectionCode.TABLE_PENETRATION
    assert verdict.collision_normal == (0.0, 0.0, 1.0)
    assert verdict.suggested_pose_base_m is not None
    assert verdict.suggested_pose_base_m[2] > 0.01


def test_cpu_backend_blocks_obstacle_and_respects_contact_allowlist():
    backend = KinematicCPUBackend(System0Config(mode="cpu", min_clearance_m=0.01))
    home_pos, home_quat = _home_pose()
    target = (0.42, 0.0, 0.30)
    obstacle_sphere = ObstacleSphere(name="ketchup_bottle", center_base_m=target, radius_m=0.04)

    proposal = MotionProposal(
        observation_id="obs-obs",
        stage="motion_traj",
        waypoints=(
            WaypointPose(tick=0, position_base_m=home_pos, quaternion_wxyz=home_quat),
            WaypointPose(tick=6, position_base_m=target, quaternion_wxyz=home_quat),
        ),
    )
    # Without allowlist, approaching the obstacle center is blocked.
    v_blocked = backend.validate_proposal(
        proposal, SafetySceneContext(spheres=(obstacle_sphere,))
    )
    assert not v_blocked.allowed
    assert v_blocked.code == RejectionCode.ENV_COLLISION
    assert v_blocked.offending_link is not None

    # With target ContactAllowlist, intentional grasp approach is allowed!
    v_allowed = backend.validate_proposal(
        proposal,
        SafetySceneContext(
            spheres=(obstacle_sphere,),
            contact_allowlists=(ContactAllowlist(center_base_m=target, radius_m=0.09),),
        ),
    )
    assert v_allowed.allowed, f"expected allowlist to permit grasp, got {v_allowed}"

    # Yet an unrelated obstacle blocking the forearm/path outside allowlist is STILL rejected!
    arm_blocker = ObstacleBox(
        name="wall_divider",
        min_corner_base_m=(0.30, -0.06, 0.38),
        max_corner_base_m=(0.38, 0.06, 0.50),
    )
    v_still_blocked = backend.validate_proposal(
        proposal,
        SafetySceneContext(
            spheres=(obstacle_sphere,),
            boxes=(arm_blocker,),
            contact_allowlists=(ContactAllowlist(center_base_m=target, radius_m=0.09),),
        ),
    )
    assert not v_still_blocked.allowed
    assert v_still_blocked.code == RejectionCode.ENV_COLLISION


def test_cpu_backend_allows_escape_from_grazing_start_pose():
    backend = KinematicCPUBackend(System0Config(mode="cpu", min_clearance_m=0.015))
    _, home_quat = _home_pose()
    start = (0.45, 0.0, 0.30)
    # Obstacle grazing right beside start (+X side).
    grazing_obs = ObstacleSphere(
        name="drawer_wall", center_base_m=(0.51, 0.0, 0.30), radius_m=0.025
    )
    scene = SafetySceneContext(spheres=(grazing_obs,))

    # Pulling AWAY (-X) increases clearance -> permitted!
    retreat = MotionProposal(
        observation_id="obs-esc",
        stage="motion_traj",
        waypoints=(
            WaypointPose(tick=0, position_base_m=start, quaternion_wxyz=home_quat),
            WaypointPose(tick=4, position_base_m=(0.38, 0.0, 0.30), quaternion_wxyz=home_quat),
        ),
    )
    v_esc = backend.validate_proposal(retreat, scene)
    assert v_esc.allowed, f"expected escape retreat to be permitted, got {v_esc}"

    # Pushing DEEPER (+X) into the obstacle -> still rejected!
    deeper = MotionProposal(
        observation_id="obs-deep",
        stage="motion_traj",
        waypoints=(
            WaypointPose(tick=0, position_base_m=start, quaternion_wxyz=home_quat),
            WaypointPose(tick=4, position_base_m=(0.49, 0.0, 0.30), quaternion_wxyz=home_quat),
        ),
    )
    v_deep = backend.validate_proposal(deeper, scene)
    assert not v_deep.allowed
    assert v_deep.code == RejectionCode.ENV_COLLISION


def test_depth_to_obstacle_map_backprojects_and_excludes_self():
    # Camera placed in front of robot looking back toward robot workspace (-X).
    cam_pos = np.array([1.2, 0.0, 0.6], dtype=np.float64)
    # OpenGL camera: -z looks along (-1, 0, 0) => +z_cam=(1,0,0), +x_cam=(0,1,0), +y_cam=(0,0,1)
    cam_rot = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    cam = PixelCenterCamera(cam_pos, cam_rot, fovy_deg=45.0, resolution=64)
    contract = camera_contract(cam)

    # Uniform depth plane at optical depth 0.75 m -> x_base = 1.2 - 0.75 = 0.45 m.
    depth_m = np.full((64, 64), 0.75, dtype=np.float32)
    dmap = depth_to_obstacle_map(
        depth_m,
        contract["K_image_px"],
        contract["T_robot_base_from_camera_optical"],
        stride=4,
        voxel_size_m=0.02,
    )
    assert dmap.points_base_m.shape[0] > 10
    np.testing.assert_allclose(dmap.points_base_m[:, 0], 0.45, atol=0.02)

    # Excluding robot capsules removes points coinciding with the robot arm itself.
    fk = PandaKinematics().forward_kinematics(PANDA_Q_HOME)
    dmap_self_filtered = depth_to_obstacle_map(
        np.full((64, 64), 1.2 - fk.position_m[0], dtype=np.float32),
        contract["K_image_px"],
        contract["T_robot_base_from_camera_optical"],
        stride=4,
        voxel_size_m=0.02,
        exclude_robot_capsules=fk.capsules,
    )
    if dmap_self_filtered.points_base_m.shape[0] > 0:
        dists = np.linalg.norm(dmap_self_filtered.points_base_m - fk.position_m[None, :], axis=1)
        assert float(np.min(dists)) > 0.05


# -- 3. Collision-Free Safe Retract (Vertical + Overhead-Blocked Axis Pull) ---


def test_safe_retract_vertical_and_overhead_drawer_fallback():
    backend = KinematicCPUBackend(System0Config(mode="cpu"))
    start_pos = (0.45, 0.0, 0.30)
    _, home_quat = _home_pose()

    # Open space -> vertical +Z retract succeeds and exports valid motion_traj action.
    plan_up = backend.plan_safe_retract(start_pos, home_quat, SafetySceneContext(), distance_m=0.05)
    assert plan_up.feasible
    assert plan_up.direction_unit[2] > 0.99
    action = plan_up.to_controller_action(observation_id="obs-retract", horizon_ticks=12)
    validated = validate_action(action, {"observation_id": "obs-retract"})
    assert validated["gripper_command"] == "open"
    assert validated["knots"][-1]["position_base_m"][2] == pytest.approx(0.35, abs=1e-4)

    # Place a low ceiling directly above the hand flange at x >= 0.43 so knot 0 is clear,
    # vertical +Z (50 mm) rises straight into the ceiling, and -X horizontal pull clears it!
    ik0 = backend.kin.solve_ik(start_pos, home_quat)
    assert ik0.converged
    fk0 = backend.kin.forward_kinematics(ik0.q)
    flange_top_z = float(fk0.flange_position_m[2]) + backend.spec.link_radii_m[3]
    shelf = ObstacleBox(
        name="upper_drawer_lip",
        min_corner_base_m=(0.43, -0.25, flange_top_z + 0.02),
        max_corner_base_m=(0.70, 0.25, flange_top_z + 0.08),
    )
    plan_pull = backend.plan_safe_retract(
        start_pos,
        home_quat,
        SafetySceneContext(boxes=(shelf,)),
        preferred_direction=(0.0, 0.0, 1.0),
        distance_m=0.05,
    )
    assert plan_pull.feasible
    assert plan_pull.direction_unit[0] < -0.9
    assert plan_pull.waypoints[-1].position_base_m[0] < start_pos[0]


# -- 4. GPU cuRobo Adapter & Auto Fallback ------------------------------------


@dataclass
class _FakeCuRoboEngine:
    status: str = "OK"
    succeed: bool = True
    worlds_seen: list[dict] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.worlds_seen = []

    def update_world(self, world_dict: dict) -> None:
        self.worlds_seen.append(world_dict)

    def plan_single(self, start_q, goal_pos, goal_quat) -> dict:
        if self.succeed:
            return {
                "success": True,
                "status": "OK",
                "joint_solution": tuple(start_q),
                "min_clearance_m": 0.045,
            }
        return {
            "success": False,
            "status": self.status,
            "suggested_pose_base_m": (0.35, 0.0, 0.45),
            "min_clearance_m": -0.012,
            "collision_normal": (0.0, 0.0, 1.0),
        }


def test_curobo_world_dict_masks_allowlist_and_maps_rejections():
    target = (0.45, 0.0, 0.25)
    pts = np.array([[0.45, 0.0, 0.25], [0.55, 0.20, 0.30]], dtype=np.float64)
    scene = SafetySceneContext(
        table_z_m=0.0,
        depth_map=DepthObstacleMap(points_base_m=pts, voxel_size_m=0.02),
        contact_allowlists=(ContactAllowlist(center_base_m=target, radius_m=0.08),),
    )
    world = build_curobo_world_dict(scene)
    # Target point was masked out; only table_plane + the distant obstacle cuboid remain.
    assert "table_plane" in world["cuboid"]
    depth_cuboids = [k for k in world["cuboid"] if k.startswith("depth_vox_")]
    assert len(depth_cuboids) == 1

    home_pos, home_quat = _home_pose()
    proposal = MotionProposal(
        observation_id="obs-cr",
        stage="motion_traj",
        waypoints=(WaypointPose(tick=0, position_base_m=home_pos, quaternion_wxyz=home_quat),),
    )

    # Injected mock cuRobo success.
    engine_ok = _FakeCuRoboEngine(succeed=True)
    backend_ok = CuRoboMotionBackend(System0Config(mode="curobo"), engine=engine_ok)
    v_ok = backend_ok.validate_proposal(proposal, scene)
    assert v_ok.allowed
    assert v_ok.backend_name == "curobo"
    assert len(engine_ok.worlds_seen) == 1

    # Injected mock cuRobo collision rejection maps to ENV_COLLISION.
    engine_hit = _FakeCuRoboEngine(succeed=False, status="WORLD_COLLISION")
    backend_hit = CuRoboMotionBackend(System0Config(mode="curobo"), engine=engine_hit)
    v_hit = backend_hit.validate_proposal(proposal, scene)
    assert not v_hit.allowed
    assert v_hit.code == RejectionCode.ENV_COLLISION
    assert v_hit.suggested_pose_base_m == (0.35, 0.0, 0.45)


def test_build_system0_gate_modes_and_auto_fallback():
    assert build_system0_gate(System0Config(mode="off")) is None
    cpu_gate = build_system0_gate(System0Config(mode="cpu"))
    assert cpu_gate is not None
    assert cpu_gate.backend.name == "kinematic_cpu"

    if not is_curobo_available():
        with pytest.raises(CuRoboUnavailableError):
            build_system0_gate(System0Config(mode="curobo"))
        auto_gate = build_system0_gate(System0Config(mode="auto"))
        assert auto_gate is not None
        assert auto_gate.backend.name == "kinematic_cpu"
        assert auto_gate.telemetry()["fallback_from"] == "curobo"

    injected_gate = build_system0_gate(
        System0Config(mode="auto"), curobo_engine=_FakeCuRoboEngine(succeed=True)
    )
    assert injected_gate is not None
    assert injected_gate.backend.name == "curobo"


# -- 5. Integration with eta0_sim.control & eta0.harness (0-tick rejection) ---


def test_controller_executor_blocks_unsafe_action_at_zero_ticks():
    gate = build_system0_gate(System0Config(mode="cpu", table_z_m=0.05))
    assert gate is not None
    home_pos, home_quat = _home_pose()

    class _CountingServo:
        def __init__(self) -> None:
            self.steps = 0

        def step(self, pose):
            self.steps += 1
            return {}, pose

    class _FakeProvider:
        def eef_pose_base(self):
            return {"position_m": list(home_pos), "quaternion_wxyz": list(home_quat)}

    servo = _CountingServo()
    executor = TrajectoryExecutor(servo, _FakeProvider(), system0_gate=gate)

    unsafe_action = {
        "stage": "motion_traj",
        "schema_version": VERSION,
        "observation_id": "obs-0",
        "coordinate_frame": "robot0_base",
        "control_hz": 20,
        "horizon_ticks": 4,
        "gripper_command": "hold",
        "knots": [
            {"tick": 0, "position_base_m": list(home_pos), "quaternion_wxyz": list(home_quat)},
            {"tick": 3, "position_base_m": [0.40, 0.0, -0.05], "quaternion_wxyz": list(home_quat)},
        ],
    }
    with pytest.raises(System0Rejection) as exc_info:
        executor.execute(unsafe_action, {"observation_id": "obs-0"})
    assert exc_info.value.verdict.code == RejectionCode.TABLE_PENETRATION
    assert servo.steps == 0  # Strictly zero physics ticks executed!


def test_harness_zero_tick_system0_rejection_and_self_correction(tmp_path: Path):
    home_pos, home_quat = _home_pose()
    gate = build_system0_gate(System0Config(mode="cpu", table_z_m=0.05))
    assert gate is not None

    class _MiniBenchmark:
        def __init__(self) -> None:
            self.executed_actions: list[dict] = []
            self.done = False

        def observe(self) -> Observation:
            img = Image.new("RGB", (64, 64), (120, 120, 120))
            cam = CameraCalibration(
                K_image_px=[[50.0, 0.0, 32.0], [0.0, 50.0, 32.0], [0.0, 0.0, 1.0]],
                T_reference_from_camera_optical=[
                    [1.0, 0.0, 0.0, 0.5],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.8],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                image_size_wh=(64, 64),
                reference_frame="robot0_base",
                observation_id="obs-0",
                camera_name="wrist",
            )
            robot = RobotGeometry(
                tcp_reference_m=list(home_pos),
                reference_frame="robot0_base",
                observation_id="obs-0",
                pose_origin="gripper0_grip_site",
            )
            state = {
                "eef_pose_base": {
                    "position_mm": [round(v * 1000.0, 3) for v in home_pos],
                    "quaternion_wxyz": list(home_quat),
                },
                "joint_positions_rad": list(PANDA_Q_HOME),
            }
            return Observation(
                external_rgb=img,
                wrist_rgb=img,
                wrist_camera=cam,
                robot=robot,
                state=state,
                query_views={
                    "external": QueryView(
                        rgb=img,
                        camera=cam,
                        depth_optical_m=np.zeros((64, 64), dtype=np.float32),
                    )
                },
            )

        def validate_action(self, action: dict, observation: Observation) -> None:
            if action.get("stage") != "move_to":
                raise ValueError("expected move_to")

        def execute(self, action: dict) -> dict:
            self.executed_actions.append(action)
            self.done = True
            return {"termination": "path_complete", "executed_ticks": action["horizon_ticks"]}

        def success(self) -> bool:
            return self.done

    seen_messages: list[list[dict]] = []

    def _policy(messages: list[dict]) -> dict:
        seen_messages.append(messages)
        if len(seen_messages) == 1:
            # First proposal dives straight through the table (-500 mm Z) -> System 0 blocks!
            payload = {
                "stage": "move_to",
                "observation_id": "obs-0",
                "delta_position_mm": [100.0, 0.0, -500.0],
                "delta_rotation_vector_deg": [0.0, 0.0, 0.0],
                "gripper_command": "hold",
                "horizon_ticks": 6,
            }
        else:
            # Verify System 0 structured zero-tick feedback arrived in the prompt!
            last_user = messages[-1]["content"][0]["text"]
            fb = json.loads(last_user)
            assert fb["stage"] == "system0_safety_feedback"
            assert fb["executed_ticks"] == 0
            assert fb["error_code"] == "table_penetration"
            # Self-correct with a safe +50 mm forward move.
            payload = {
                "stage": "move_to",
                "observation_id": "obs-0",
                "delta_position_mm": [50.0, 0.0, -30.0],
                "delta_rotation_vector_deg": [0.0, 0.0, 0.0],
                "gripper_command": "hold",
                "horizon_ticks": 6,
            }
        return {
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(payload)}}
            ]
        }

    bench = _MiniBenchmark()
    out_dir = tmp_path / "ep"
    result = run(
        bench,
        _policy,
        instruction="move safely",
        action_prompt="emit json",
        output_dir=out_dir,
        max_calls=5,
        max_actions=3,
        system0_gate=gate,
    )
    assert result["success"] is True
    assert result["calls"] == 2
    assert result["actions"] == 1
    assert result["rejections"] == 1
    assert len(bench.executed_actions) == 1
    assert result["system0"]["backend"] == "kinematic_cpu"
    assert result["system0"]["total_checks"] == 2
    assert result["system0"]["rejected_count"] == 1
    assert result["system0"]["allowed_count"] == 1
    assert result["system0"]["rejection_counts"] == {"table_penetration": 1}

    events = [json.loads(line) for line in (out_dir / "events.jsonl").read_text().splitlines()]
    s0_events = [e for e in events if e["event"] == "system0_rejection"]
    assert len(s0_events) == 1
    assert s0_events[0]["executed"] is False
    assert math.isfinite(s0_events[0]["feedback"]["suggested_position_base_mm"][2])


# -- 6. System 0 v3.2: Local Trajectory Repair & Soft-Depth Retry Cap --------


def test_v32_local_repair_shifts_grazing_waypoint_with_zero_rejections():
    gate = build_system0_gate(
        System0Config(
            mode="cpu",
            min_clearance_m=0.01,
            enable_local_repair=True,
            max_local_repair_shift_m=0.045,
        )
    )
    assert gate is not None
    home_pos, home_quat = _home_pose()
    # Place a small grazing obstacle 55 mm to the +Y side of target (0.45, 0.0, 0.30):
    # hand_r (36mm) + sphere_r (25mm) + clearance (10mm) = 71mm -> 16mm deficit (< 45mm cap!).
    grazing = ObstacleSphere(name="ramekin_rim", center_base_m=(0.45, 0.055, 0.30), radius_m=0.025)
    proposal = MotionProposal(
        observation_id="obs-rep-1",
        stage="motion_traj",
        waypoints=(
            WaypointPose(tick=0, position_base_m=home_pos, quaternion_wxyz=home_quat),
            WaypointPose(tick=5, position_base_m=(0.45, 0.0, 0.30), quaternion_wxyz=home_quat),
        ),
    )
    verdict = gate.check_proposal(proposal, SafetySceneContext(spheres=(grazing,)))
    assert verdict.allowed
    assert verdict.repaired
    assert 0.0 < verdict.repair_shift_mm <= 45.0
    assert len(verdict.repaired_waypoints) == 2
    # Start pose knot 0 is NEVER altered; target knot 1 shifted clear (-Y or +Z).
    assert verdict.repaired_waypoints[0].position_base_m == home_pos
    assert verdict.repaired_waypoints[1].position_base_m != (0.45, 0.0, 0.30)
    tel = gate.telemetry()
    assert tel["repaired_count"] == 1
    assert tel["rejected_count"] == 0


def test_v32_soft_depth_retry_cap_unlocks_drawer_while_preserving_hard_safety():
    gate = build_system0_gate(
        System0Config(
            mode="cpu",
            table_z_m=0.05,
            min_clearance_m=0.01,
            enable_local_repair=False,  # Force depth rejection path to test retry cap directly.
            max_depth_rejections_per_obs=2,
        )
    )
    assert gate is not None
    home_pos, home_quat = _home_pose()
    # Dense unsegmented depth wall blocking target (simulating drawer facade in front of handle).
    wall_pts = np.array(
        [[0.45, y, z] for y in np.linspace(-0.08, 0.08, 5) for z in np.linspace(0.24, 0.36, 5)],
        dtype=np.float64,
    )
    depth_scene = SafetySceneContext(
        table_z_m=0.05,
        depth_map=DepthObstacleMap(points_base_m=wall_pts, voxel_size_m=0.02, point_radius_m=0.012),
    )
    drawer_pull = MotionProposal(
        observation_id="obs-drawer-1",
        stage="motion_traj",
        waypoints=(
            WaypointPose(tick=0, position_base_m=home_pos, quaternion_wxyz=home_quat),
            WaypointPose(tick=5, position_base_m=(0.45, 0.0, 0.30), quaternion_wxyz=home_quat),
        ),
    )
    # Attempts 1 and 2 are cleanly rejected at 0 ticks (giving fast brain 2 detour chances).
    v1 = gate.check_proposal(drawer_pull, depth_scene)
    v2 = gate.check_proposal(drawer_pull, depth_scene)
    assert not v1.allowed and v1.code == RejectionCode.ENV_COLLISION
    assert not v2.allowed and v2.code == RejectionCode.ENV_COLLISION

    # Attempt 3 on the SAME observation hits the soft depth cap -> articulated passthrough!
    v3 = gate.check_proposal(drawer_pull, depth_scene)
    assert v3.allowed
    assert v3.advisory_passthrough is True
    assert gate.telemetry()["depth_advisory_passthrough_count"] == 1

    # Hard safety invariant: TABLE_PENETRATION is NEVER bypassed even on the same observation!
    table_dive = MotionProposal(
        observation_id="obs-drawer-1",
        stage="motion_traj",
        waypoints=(
            WaypointPose(tick=0, position_base_m=home_pos, quaternion_wxyz=home_quat),
            WaypointPose(tick=5, position_base_m=(0.45, 0.0, -0.05), quaternion_wxyz=home_quat),
        ),
    )
    for _ in range(4):
        vt = gate.check_proposal(table_dive, depth_scene)
        assert not vt.allowed
        assert vt.code == RejectionCode.TABLE_PENETRATION


def test_v32_harness_revalidates_and_executes_locally_repaired_action(tmp_path: Path):
    home_pos, home_quat = _home_pose()
    # Camera placed looking at workspace so a single depth cluster grazes the target (+Y side).
    cam_pos = np.array([1.2, 0.0, 0.55], dtype=np.float64)
    cam_rot = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    cam_geo = PixelCenterCamera(cam_pos, cam_rot, fovy_deg=45.0, resolution=64)
    contract = camera_contract(cam_geo)

    class _StrictRepairBench:
        """Mimics LiberoAdapter's strict contract: execute() demands exact validated action!"""

        def __init__(self) -> None:
            self.last_validated: dict | None = None
            self.executed: list[dict] = []

        def observe(self) -> Observation:
            img = Image.new("RGB", (64, 64), (110, 110, 110))
            cal = CameraCalibration(
                K_image_px=contract["K_image_px"],
                T_reference_from_camera_optical=contract["T_robot_base_from_camera_optical"],
                image_size_wh=(64, 64),
                reference_frame="robot0_base",
                observation_id="obs-rep",
                camera_name="external",
            )
            robot = RobotGeometry(
                tcp_reference_m=list(home_pos),
                reference_frame="robot0_base",
                observation_id="obs-rep",
                pose_origin="gripper0_grip_site",
            )
            state = {
                "eef_pose_base": {
                    "position_mm": [round(v * 1000.0, 3) for v in home_pos],
                    "quaternion_wxyz": list(home_quat),
                },
                "joint_positions_rad": list(PANDA_Q_HOME),
            }
            return Observation(
                external_rgb=img,
                wrist_rgb=img,
                wrist_camera=cal,
                robot=robot,
                state=state,
                query_views={},
            )

        def validate_action(self, action: dict, observation: Observation) -> None:
            if action.get("stage") != "move_to":
                raise ValueError("expected move_to")
            self.last_validated = json.loads(json.dumps(action))

        def execute(self, action: dict) -> dict:
            assert self.last_validated == action, "repaired action must be re-validated!"
            self.executed.append(action)
            return {"termination": "path_complete", "executed_ticks": action["horizon_ticks"]}

        def success(self) -> bool:
            return len(self.executed) >= 1

    # Gate with a grazing obstacle right next to the proposed move_to target.
    gate = build_system0_gate(
        System0Config(
            mode="cpu",
            min_clearance_m=0.01,
            enable_local_repair=True,
            max_local_repair_shift_m=0.045,
            target_contact_allowlist_radius_m=0.0,  # Keep obstacle active for hand_tcp.
        )
    )
    assert gate is not None
    target_pos = (home_pos[0] + 0.10, home_pos[1], home_pos[2] - 0.12)
    grazing_sphere = ObstacleSphere(
        name="side_pillar",
        center_base_m=(target_pos[0], target_pos[1] + 0.052, target_pos[2]),
        radius_m=0.025,
    )
    orig_build = gate.build_scene_from_observation

    def _build_with_pillar(obs, **kwargs):
        sc = orig_build(obs, **kwargs)
        sc.spheres = (grazing_sphere,)
        return sc

    gate.build_scene_from_observation = _build_with_pillar  # type: ignore[method-assign]

    def _policy(_messages: list[dict]) -> dict:
        payload = {
            "stage": "move_to",
            "observation_id": "obs-rep",
            "delta_position_mm": [100.0, 0.0, -120.0],
            "delta_rotation_vector_deg": [0.0, 0.0, 0.0],
            "gripper_command": "hold",
            "horizon_ticks": 6,
        }
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}]}

    bench = _StrictRepairBench()
    out_dir = tmp_path / "ep_repair"
    result = run(
        bench,
        _policy,
        instruction="move near pillar",
        action_prompt="emit json",
        output_dir=out_dir,
        max_calls=3,
        max_actions=2,
        system0_gate=gate,
    )
    assert result["success"] is True
    assert result["calls"] == 1  # Zero extra VLM retries!
    assert result["rejections"] == 0
    assert result["system0"]["repaired_count"] == 1
    assert bench.executed[0]["delta_position_mm"] != [100.0, 0.0, -120.0]
    events = [json.loads(line) for line in (out_dir / "events.jsonl").read_text().splitlines()]
    rep_events = [e for e in events if e["event"] == "system0_repaired"]
    assert len(rep_events) == 1
    assert 0.0 < rep_events[0]["shift_mm"] <= 45.0
