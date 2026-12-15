"""Tests for ETA0-System v3 Phase 2: User Simulator, Anti-Contamination Handoff, 3-Tier Runtime."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from eta0.architecture import (
    AntiContaminationHandoffBuilder,
    FastBrainConflictMonitor,
    GroundedTaskSpec,
    HandoffContaminationError,
    HandoffMode,
    HandoffPolicyConfig,
    PrivilegedLeakError,
    RewardGroundedUserSimulator,
    SlowBrainProposal,
    ThreeTierConfig,
    ThreeTierRuntime,
    VisualAnchor,
    assert_no_privileged_leak,
    build_privileged_spec_upper_bound,
    humanize_sim_symbol,
)
from eta0.harness import Observation
from eta0.system0 import PANDA_Q_HOME, PandaKinematics, System0Config
from eta0.tcp_overlay import CameraCalibration, RobotGeometry
from eta0.visual_query import QueryView

SAMPLE_BDDL = """
(define (problem LIBERO_Kitchen_Tabletop_Manipulation)
  (:language put the butter in the bottom drawer of the wooden cabinet and close it)
  (:goal
    (And
      (In butter_1 wooden_cabinet_1_bottom_region)
      (Close wooden_cabinet_1_bottom_region)
    )
  )
)
"""


# -- 1. BDDL/Reward Grounding & Zero-Leakage Guard ----------------------------


def test_bddl_parsing_and_symbol_humanization_zero_leak():
    spec = GroundedTaskSpec.from_bddl(
        SAMPLE_BDDL,
        task_name="kitchen_drawer_butter",
        ambiguous_prompt="Put that item in the drawer.",
    )
    assert len(spec.predicates) == 2
    assert spec.predicates[0].relation == "in"
    assert spec.predicates[1].relation == "close"
    assert humanize_sim_symbol("akita_black_bowl_2") == "black bowl"
    assert (
        humanize_sim_symbol("wooden_cabinet_1_bottom_region")
        == "bottom drawer of the wooden cabinet"
    )

    slots = spec.resolved_slots()
    assert "butter" in slots["target_object"].lower()
    assert "bottom drawer" in slots["destination"].lower()
    assert "close" in slots["container_state"].lower()
    for val in slots.values():
        assert_no_privileged_leak(val)


def test_leak_guard_blocks_internal_tokens_and_instance_ids():
    with pytest.raises(PrivilegedLeakError):
        assert_no_privileged_leak("Pick up akita_black_bowl_1 please.")
    with pytest.raises(PrivilegedLeakError):
        assert_no_privileged_leak("Check native_success in bddl.")
    with pytest.raises(PrivilegedLeakError):
        assert_no_privileged_leak("Move ketchup_1 into basket_1_contain_region.")


# -- 2. Reward-Grounded User Simulator & Privileged Upper Bound ---------------


def test_reward_grounded_user_simulator_slot_dialogue_trilingual():
    spec = GroundedTaskSpec.from_reward_conditions(
        [
            {"relation": "in", "args": ["ketchup_1", "basket_1_contain_region"]},
        ],
        task_name="living_room_ketchup",
        ambiguous_prompt="Put that one in the basket.",
    )
    sim = RewardGroundedUserSimulator(spec, max_turns=3)

    # Off-topic question gets neutral fallback without volunteering slots.
    r0 = sim.ask("What is the weather like today?")
    assert not r0.hit
    assert r0.resolved_slots == ()

    # Chinese target clarification resolves target_object cleanly with zero leakage.
    r1 = sim.ask("请问你要拿哪一个物品？")
    assert r1.hit
    assert r1.resolved_slots == ("target_object",)
    assert "ketchup" in r1.text.lower()
    assert r1.leak_audit_passed

    # Japanese destination clarification resolves destination.
    r2 = sim.ask("どこに置きますか？")
    assert r2.hit
    assert r2.resolved_slots == ("destination",)
    assert "basket" in r2.text.lower()

    # Budget exhaustion raises cleanly.
    with pytest.raises(RuntimeError, match="budget exhausted"):
        sim.ask("Which item again?")

    summary = sim.summary()
    assert summary["non_privileged_deployment_valid"] is True
    assert summary["privileged_spec_upper_bound"] is False
    assert summary["turns_used"] == 3


def test_privileged_spec_upper_bound_explicitly_flagged():
    spec = GroundedTaskSpec.from_bddl(
        SAMPLE_BDDL,
        task_name="kitchen_drawer_butter",
        ambiguous_prompt="Put it away.",
    )
    brief = build_privileged_spec_upper_bound(spec)
    assert brief.privileged_spec_upper_bound is True
    assert brief.non_privileged_deployment_valid is False
    assert brief.ablation_warning == "PRIVILEGED_REWARD_SPEC_CEILING_ONLY"
    assert "butter" in brief.instruction_text.lower()
    assert "close" in brief.instruction_text.lower()
    assert_no_privileged_leak(brief.instruction_text)


# -- 3. Anti-Contamination Handoff & Fast-Brain Conflict Monitor --------------


def test_handoff_blocks_slow_vision_text_and_upper_question_leak():
    builder = AntiContaminationHandoffBuilder(HandoffPolicyConfig())

    # Unverified slow-brain visual prose is blocked (Batch L invariant).
    with pytest.raises(HandoffContaminationError, match="vision_inline"):
        builder.build(
            original_prompt="Put the item in the basket.",
            resolved_instruction="Put the ketchup in the basket.",
            slow_vision_text="I think the red bottle on the left is tomato sauce.",
        )

    # Leaking System 2's raw clarification question into instruction is blocked (Batch N/O).
    raw_q = "Do you want the tall glass bottle or the cardboard box?"
    with pytest.raises(HandoffContaminationError, match="strip_upper_question"):
        builder.build(
            original_prompt="Put the item in the basket.",
            resolved_instruction=f"{raw_q} User said ketchup.",
            upper_questions=[raw_q],
            user_confirmations=["The ketchup."],
        )

    # Clean slot-fill with stripped question passes and records stripped count.
    packet = builder.build(
        original_prompt="Put the item in the basket.",
        resolved_instruction="Put the ketchup in the basket.",
        upper_questions=[raw_q],
        user_confirmations=["The ketchup."],
    )
    assert packet.stripped_upper_questions == 1
    assert raw_q not in packet.render_initial_prompt()
    assert "ketchup" in packet.render_initial_prompt().lower()
    assert not builder.should_refresh_full_prompt_after_fold()


def test_handoff_visual_anchor_fallback_and_late_echo_lifecycle():
    builder = AntiContaminationHandoffBuilder(
        HandoffPolicyConfig(
            mode=HandoffMode.VISUAL_ANCHOR_ADVISORY,
            late_confirmation_echo=True,
        )
    )
    # Invalid out-of-bounds anchor falls back cleanly to TEXT_SLOT_ONLY.
    bad_anchor = VisualAnchor(
        camera="external", point_xy_px=(999.0, -5.0), image_size_wh=(512, 512)
    )
    pkt_fb = builder.build(
        original_prompt="Pick up that bowl.",
        resolved_instruction="Pick up the left black bowl.",
        user_confirmations=["The left black bowl."],
        visual_anchor=bad_anchor,
        actions_executed_so_far=1,
    )
    assert pkt_fb.effective_mode == HandoffMode.TEXT_SLOT_ONLY
    assert pkt_fb.anchor_fallback_to_text is True
    assert pkt_fb.visual_anchor is None
    assert pkt_fb.late_confirmation is True
    assert pkt_fb.late_echo_active is True
    assert "left black bowl" in (pkt_fb.render_late_echo() or "").lower()
    pkt_fb.mark_next_physical_action_executed()
    assert pkt_fb.render_late_echo() is None

    # Valid advisory anchor is preserved alongside confirmed text.
    good_anchor = VisualAnchor(
        camera="external",
        point_xy_px=(180.0, 260.0),
        point_base_m=(0.42, -0.12, 0.14),
        image_size_wh=(512, 512),
        label="left black bowl",
    )
    pkt_ok = builder.build(
        original_prompt="Pick up that bowl.",
        resolved_instruction="Pick up the left black bowl.",
        user_confirmations=["The left black bowl."],
        visual_anchor=good_anchor,
    )
    assert pkt_ok.effective_mode == HandoffMode.VISUAL_ANCHOR_ADVISORY
    assert pkt_ok.anchor_fallback_to_text is False
    assert "fallible" in pkt_ok.render_initial_prompt().lower()


def test_fast_brain_conflict_monitor_detects_slow_mispointing():
    monitor = FastBrainConflictMonitor(pixel_threshold_px=45.0, metric_threshold_mm=80.0)
    anchor = VisualAnchor(
        camera="external",
        point_xy_px=(200.0, 240.0),
        point_base_m=(0.45, -0.10, 0.12),
    )

    aligned = monitor.assess(
        anchor,
        fast_camera="external",
        fast_point_xy_px=(208.0, 245.0),
        fast_point_base_m=(0.46, -0.11, 0.12),
    )
    assert aligned.comparable
    assert not aligned.conflict_detected
    assert aligned.recommended_action == "keep_anchor"

    divergent = monitor.assess(
        anchor,
        fast_camera="external",
        fast_point_xy_px=(340.0, 245.0),
        fast_point_base_m=(0.45, 0.14, 0.12),
    )
    assert divergent.comparable
    assert divergent.conflict_detected
    assert divergent.recommended_action == "fallback_to_text_only"
    assert divergent.pixel_distance_px is not None and divergent.pixel_distance_px > 100.0
    assert divergent.metric_distance_mm is not None and divergent.metric_distance_mm > 200.0
    assert monitor.summary()["conflicts_detected"] == 1


# -- 4. End-to-End 3-Tier Runtime (UserSim -> S2 -> Handoff -> S1 -> S0) ------


def test_three_tier_runtime_end_to_end_zero_leak_and_system0_self_correction(tmp_path: Path):
    spec = GroundedTaskSpec.from_bddl(
        SAMPLE_BDDL,
        task_name="kitchen_drawer_butter",
        ambiguous_prompt="Put that item in the drawer and close it.",
    )
    fk = PandaKinematics().forward_kinematics(PANDA_Q_HOME)
    home_pos = tuple(float(v) for v in fk.position_m)
    home_quat = fk.quaternion_wxyz

    class _SimpleClarifier:
        def clarify_and_prepare(self, user_prompt: str, ask_user):
            assert ask_user is not None
            reply = ask_user("Which item should I place in the drawer?")
            assert reply.hit
            return SlowBrainProposal(
                resolved_instruction="Put the butter in the bottom drawer and close it.",
                user_confirmations=(reply.text,),
            )

    class _MiniBench:
        def __init__(self) -> None:
            self.executed: list[dict] = []

        def observe(self) -> Observation:
            img = Image.new("RGB", (64, 64), (100, 100, 100))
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
            self.executed.append(action)
            return {"termination": "path_complete", "executed_ticks": action["horizon_ticks"]}

        def success(self) -> bool:
            return len(self.executed) >= 1

    calls_seen = 0

    def _fast_brain(messages: list[dict]) -> dict:
        nonlocal calls_seen
        calls_seen += 1
        # Verify S1 received clean disambiguated prompt (with zero stripped upper questions!).
        joined_text = json.dumps(messages)
        assert "butter" in joined_text.lower()
        assert "Which item should I place" not in joined_text
        if calls_seen == 1:
            # First move penetrates table -> blocked by System 0 at 0 physics ticks!
            payload = {
                "stage": "move_to",
                "observation_id": "obs-0",
                "delta_position_mm": [80.0, 0.0, -500.0],
                "delta_rotation_vector_deg": [0.0, 0.0, 0.0],
                "gripper_command": "hold",
                "horizon_ticks": 5,
            }
        else:
            payload = {
                "stage": "move_to",
                "observation_id": "obs-0",
                "delta_position_mm": [40.0, 0.0, -20.0],
                "delta_rotation_vector_deg": [0.0, 0.0, 0.0],
                "gripper_command": "hold",
                "horizon_ticks": 5,
            }
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}]}

    runtime = ThreeTierRuntime(
        ThreeTierConfig(
            system0=System0Config(mode="cpu", table_z_m=0.05),
            privileged_spec_upper_bound=False,
        )
    )
    ep = runtime.run_episode(
        _MiniBench(),
        _fast_brain,
        user_prompt=spec.ambiguous_prompt,
        action_prompt="emit json",
        output_dir=tmp_path / "ep_3tier",
        clarifier=_SimpleClarifier(),
        task_spec=spec,
    )
    assert ep.success is True
    assert ep.boundary_audit["leakage_boundary_intact"] is True
    assert ep.boundary_audit["privileged_spec_upper_bound"] is False
    assert ep.boundary_audit["system0_backend"] == "kinematic_cpu"
    assert ep.handoff_packet.stripped_upper_questions == 1
    assert ep.user_simulator_summary is not None
    assert ep.user_simulator_summary["resolved_slots"] == ["target_object"]
    assert ep.system0_telemetry is not None
    assert ep.system0_telemetry["rejected_count"] == 1
    assert ep.system0_telemetry["allowed_count"] == 1

    # Verify explicit privileged_spec_upper_bound=True ablation mode flags leakage boundary.
    priv_runtime = ThreeTierRuntime(
        ThreeTierConfig(
            system0=System0Config(mode="cpu", table_z_m=0.05),
            privileged_spec_upper_bound=True,
        )
    )
    priv_packet, priv_sim = priv_runtime.prepare_handoff(
        user_prompt=spec.ambiguous_prompt,
        task_spec=spec,
    )
    assert priv_sim is None
    assert priv_packet.privileged_spec_upper_bound is True
    assert "butter" in priv_packet.render_initial_prompt().lower()
