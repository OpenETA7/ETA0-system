"""Comprehensive tests for the RoboDojo Event-Driven Dual-System prototype."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robodojo_dual.cli import MockRoboDojoEnv
from robodojo_dual.cli import main as cli_main
from robodojo_dual.clients import LowerETA0Client
from robodojo_dual.config import DualSystemConfig, load_config
from robodojo_dual.controller import run_dual_episode
from robodojo_dual.detectors import EpisodeBudget, MilestoneDetector, StallDetector
from robodojo_dual.primitives import (
    bbox_query,
    compile_move_toward_pixel,
    compile_move_toward_start,
    distance_to_start_mm_deg,
    mark_point_query,
)
from robodojo_dual.protocol import (
    enforce_runtime_guardrails,
    format_lower_action_xml,
    format_supervisor_directive_xml,
    parse_lower_action_xml,
    parse_upper_xml_tool_call,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "robodojo_dual" / "configs"


def test_all_ablation_configs_load_and_validate():
    paths = sorted(CONFIG_DIR.glob("arm*.json"))
    assert len(paths) == 4
    names = []
    for p in paths:
        cfg = load_config(p)
        names.append(cfg.arm_name)
        assert cfg.lower_reasoning_effort == "low"
        assert cfg.max_downward_step_mm <= 40.0
    assert names == [
        "arm0_h81_single",
        "arm1_plan_and_ground",
        "arm2_event_dual_hint",
        "arm3_event_dual_reset",
    ]


def test_lower_xml_parser_supports_all_1204_stages_and_guardrails():
    move_xml = (
        "<think>pitch top down</think>"
        "<action><stage>move_to</stage><observation_id>obs-1</observation_id>"
        "<role>right</role><delta_position_mm>0 0 -25</delta_position_mm>"
        "<delta_rotation_vector_deg>-30 0 0</delta_rotation_vector_deg>"
        "<gripper_command>hold</gripper_command></action>"
    )
    parsed = parse_lower_action_xml(move_xml)
    assert parsed["stage"] == "move_to"
    assert parsed["delta_mm"] == [0.0, 0.0, -25.0]
    assert parsed["rotation_vector_deg"] == [-30.0, 0.0, 0.0]
    assert "<stage>move_to</stage>" in format_lower_action_xml(parsed)

    traj_xml = (
        "<action><stage>motion_traj</stage><observation_id>obs-1</observation_id><role>left</role>"
        "<gripper_command>hold</gripper_command><knots>"
        "<knot><tick>0</tick><position_base_mm>100 0 900</position_base_mm>"
        "<rotation_vector_deg>0 0 0</rotation_vector_deg></knot>"
        "<knot><tick>1</tick><position_base_mm>100 0 870</position_base_mm>"
        "<rotation_vector_deg>0 0 0</rotation_vector_deg></knot>"
        "</knots></action>"
    )
    traj = parse_lower_action_xml(traj_xml)
    assert traj["stage"] == "motion_traj"
    assert len(traj["waypoints"]) == 2

    # Forbid finish (0 SFT examples in 1204).
    with pytest.raises(ValueError, match="Do not call finish"):
        parse_lower_action_xml(
            "<action><stage>finish</stage><observation_id>obs-1</observation_id></action>"
        )

    # Reject unsafe plunge dz < -40 mm.
    with pytest.raises(ValueError, match="Unsafe downward move"):
        parse_lower_action_xml(
            "<action><stage>move_to</stage><observation_id>obs-1</observation_id><role>right</role>"
            "<delta_position_mm>0 0 -65</delta_position_mm>"
            "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
            "<gripper_command>hold</gripper_command></action>"
        )

    # Reject descending + close simultaneously.
    with pytest.raises(ValueError, match="Never combine downward"):
        parse_lower_action_xml(
            "<action><stage>move_to</stage><observation_id>obs-1</observation_id><role>right</role>"
            "<delta_position_mm>0 0 -15</delta_position_mm>"
            "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
            "<gripper_command>close</gripper_command></action>"
        )

    # Optional continuous openness: rejected by default, allowed when enabled.
    openness_xml = (
        "<action><stage>move_to</stage><observation_id>obs-1</observation_id><role>right</role>"
        "<delta_position_mm>0 0 0</delta_position_mm>"
        "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
        "<gripper_command>close</gripper_command>"
        "<gripper_openness>0.35</gripper_openness></action>"
    )
    with pytest.raises(ValueError, match="continuous gripper_openness is disabled"):
        parse_lower_action_xml(openness_xml, allow_continuous_gripper=False)
    parsed_cont = parse_lower_action_xml(openness_xml, allow_continuous_gripper=True)
    assert parsed_cont["openness"] == 0.35


def test_runtime_guardrails_pitch_arm_lock_return_gate_and_midair_open():
    cfg = DualSystemConfig()
    slanted_tcp = {
        "right": {
            "xyz_mm": [200.0, 0.0, 900.0],
            "pitch_from_top_down_deg": 45.0,
            "is_top_down": False,
        }
    }
    topdown_tcp = {
        "right": {
            "xyz_mm": [200.0, 0.0, 900.0],
            "pitch_from_top_down_deg": 1.2,
            "is_top_down": True,
        }
    }

    # Slanted downward descent blocked, while pitch rotation allowed.
    with pytest.raises(ValueError, match="slanted"):
        enforce_runtime_guardrails(
            {
                "stage": "move_to",
                "role": "right",
                "delta_mm": [0, 0, -25],
                "rotation_vector_deg": [0, 0, 0],
                "gripper": "hold",
            },
            tcp_summary=slanted_tcp,
            config=cfg,
            must_be_top_down=True,
        )
    enforce_runtime_guardrails(
        {
            "stage": "move_to",
            "role": "right",
            "delta_mm": [0, 0, 0],
            "rotation_vector_deg": [-30, 0, 0],
            "gripper": "hold",
        },
        tcp_summary=slanted_tcp,
        config=cfg,
        must_be_top_down=True,
    )

    # Single-arm lock rejects switching to left.
    with pytest.raises(ValueError, match="Single-arm lock"):
        enforce_runtime_guardrails(
            {
                "stage": "move_to",
                "role": "left",
                "delta_mm": [0, 0, 0],
                "rotation_vector_deg": [0, 0, 0],
                "gripper": "hold",
            },
            tcp_summary=topdown_tcp,
            config=cfg,
            single_arm_lock="right",
        )

    # Return-to-origin gate rejects premature move_toward_start.
    with pytest.raises(ValueError, match="Return-to-origin gate is still locked"):
        enforce_runtime_guardrails(
            {
                "stage": "move_toward_start",
                "role": "right",
                "max_step_mm": 100.0,
                "max_rotation_deg": 30.0,
            },
            tcp_summary=topdown_tcp,
            config=cfg,
            requires_return_to_origin=True,
            return_to_origin_unlocked=False,
        )

    # Mid-air open after IK collision while holding is blocked.
    with pytest.raises(ValueError, match="Do NOT open the gripper in mid-air"):
        enforce_runtime_guardrails(
            {"stage": "gripper_control", "role": "right", "gripper": "open"},
            tcp_summary=topdown_tcp,
            config=cfg,
            last_stop_reason_by_role={"right": "ik_candidates_in_collision"},
            holding_by_role={"right": True},
        )


def test_calibrated_rgbd_queries_and_primitive_compilers():
    env = MockRoboDojoEnv(target_xyz_m=(0.12, -0.04, 0.78), table_z_m=0.77)
    obs = env.observe()
    tu, tv = env.target_external_pixel()

    mres, mimg = mark_point_query(
        {
            "stage": "mark_point",
            "observation_id": obs.robot.observation_id,
            "camera": "external",
            "pixel": [tu, tv],
        },
        obs,
    )
    assert mres["geometry_available"] is True
    assert abs(mres["visible_surface_world_mm"][0] - 120.0) < 3.0
    assert abs(mres["visible_surface_world_mm"][1] - (-40.0)) < 3.0
    assert abs(mres["visible_surface_world_mm"][2] - 780.0) < 1.0
    assert mimg["type"] == "image_url"

    bres, _ = bbox_query(
        {
            "stage": "bbox",
            "observation_id": obs.robot.observation_id,
            "camera": "external",
            "bbox_xyxy_px": [tu - 12, tv - 10, tu + 12, tv + 10],
        },
        obs,
    )
    assert bres["geometry_available"] is True
    assert bres["recommended_grasp_z_mm"] == pytest.approx(790.0, abs=1.0)

    # move_toward_pixel enforces downward plunge cap.
    compiled = compile_move_toward_pixel(
        {
            "stage": "move_toward_pixel",
            "observation_id": obs.robot.observation_id,
            "role": "right",
            "camera": "external",
            "pixel": [tu, tv],
            "offset_world_mm": [0.0, 0.0, 10.0],
            "max_step_mm": 100.0,
        },
        obs,
        max_downward_step_mm=35.0,
    )
    assert compiled["delta_mm"][2] >= -35.01

    # move_toward_start steps smoothly toward recorded start pose.
    start_poses = {k: v.copy() for k, v in env.start_poses.items()}
    env.poses["right"][:3, 3] += np.array([0.05, 0.0, -0.04])
    obs2 = env.observe()
    home_act = compile_move_toward_start(
        {
            "stage": "move_toward_start",
            "observation_id": obs2.robot.observation_id,
            "role": "right",
            "max_step_mm": 100.0,
            "max_rotation_deg": 30.0,
        },
        obs2,
        start_poses,
    )
    assert home_act["delta_mm"][0] == pytest.approx(-50.0, abs=0.5)
    assert home_act["delta_mm"][2] == pytest.approx(40.0, abs=0.5)


def test_upper_xml_parser_and_directive_serialization():
    raw = (
        "<tool_call>\n<function=verify_subgoal>\n"
        "<parameter=verdict>retry_current</parameter>\n"
        "<parameter=target_verified>false</parameter>\n"
        "<parameter=observed_state>Fingers closed empty.</parameter>\n"
        "</function>\n</tool_call>"
    )
    fn, params = parse_upper_xml_tool_call(raw, allowed_functions={"verify_subgoal"})
    assert fn == "verify_subgoal"
    assert params["verdict"] == "retry_current"
    assert params["target_verified"] == "false"

    xml = format_supervisor_directive_xml(
        {
            "current_subgoal_id": "sg_1",
            "subgoal_summary": "Grasp green block",
            "grounded_anchor": {"recommended_grasp_z_mm": 790.0},
        }
    )
    assert (
        "<supervisor_directive>" in xml
        and "<recommended_grasp_z_mm>790.0</recommended_grasp_z_mm>" in xml
    )


def test_end_to_end_apc_prefix_immutability_and_grounding_win(tmp_path: Path):
    env = MockRoboDojoEnv(task="general_pickup")
    tu, tv = env.target_external_pixel()
    seen_system_prompts: list[str] = []
    seen_reasoning_keys: list[bool] = []
    saw_grounded_anchor = False

    def upper(messages: list[dict[str, Any]]) -> dict[str, Any]:
        if "submit_plan" in messages[0]["content"]:
            reply = f"""<tool_call>
<function=submit_plan>
<parameter=single_arm_lock>right</parameter>
<parameter=requires_return_to_origin>false</parameter>
<parameter=task_notes>Grasp the green object and lift >100 mm.</parameter>
<parameter=subgoals>
<subgoal>
  <id>sg_1</id>
  <summary>Pick up green target</summary>
  <target_cue>green object</target_cue>
  <assigned_arm>right</assigned_arm>
  <action_phase>approach_and_grasp</action_phase>
  <must_be_top_down>true</must_be_top_down>
  <anchor_bbox_xyxy>{tu - 14} {tv - 10} {tu + 14} {tv + 10}</anchor_bbox_xyxy>
</subgoal>
</parameter>
</function>
</tool_call>"""
        else:
            reply = """<tool_call>
<function=verify_subgoal>
<parameter=verdict>passed</parameter>
<parameter=target_verified>true</parameter>
<parameter=observed_state>Target lifted cleanly.</parameter>
<parameter=correction>none</parameter>
<parameter=override_action>none</parameter>
<parameter=uncertainty>none</parameter>
</function>
</tool_call>"""
        return {"choices": [{"finish_reason": "stop", "message": {"content": reply}}]}

    def lower(messages: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal saw_grounded_anchor
        seen_system_prompts.append(messages[0]["content"])
        seen_reasoning_keys.append(any("reasoning_content" in m for m in messages))
        last_user = messages[-1]["content"]
        ctx = next(
            json.loads(p["text"])
            for p in last_user
            if p["type"] == "text" and p["text"].startswith("{")
        )
        directive_txt = next(
            p["text"]
            for p in last_user
            if p["type"] == "text" and "<supervisor_directive>" in p["text"]
        )
        if "<grounded_anchor>" in directive_txt:
            saw_grounded_anchor = True
        obs_id = ctx["observation_id"]
        right = ctx["tcp_summary_mm"]["right"]
        pitch = right["pitch_from_top_down_deg"]
        xyz = right["xyz_mm"]
        tx, ty, tz = [round(v * 1000.0, 1) for v in env.target_xyz_m]

        if pitch > 5.0:
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                "<role>right</role><delta_position_mm>0 0 0</delta_position_mm>"
                "<delta_rotation_vector_deg>-30 0 0</delta_rotation_vector_deg>"
                "<gripper_command>hold</gripper_command></action>"
            )
        elif not env.gripper_open["right"]:
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                "<role>right</role><delta_position_mm>0 0 60</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>hold</gripper_command></action>"
            )
        elif abs(xyz[0] - tx) > 8.0 or abs(xyz[1] - ty) > 8.0:
            dx = max(-80.0, min(80.0, tx - xyz[0]))
            dy = max(-80.0, min(80.0, ty - xyz[1]))
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                f"<role>right</role><delta_position_mm>{dx:.1f} {dy:.1f} 0</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>hold</gripper_command></action>"
            )
        elif xyz[2] > tz + 14.0:
            dz = max(-30.0, (tz + 10.0) - xyz[2])
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                f"<role>right</role><delta_position_mm>0 0 {dz:.1f}</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>hold</gripper_command></action>"
            )
        else:
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                "<role>right</role><delta_position_mm>0 0 0</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>close</gripper_command></action>"
            )
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": xml, "reasoning_content": "hidden"},
                }
            ]
        }

    cfg = load_config(CONFIG_DIR / "arm2_event_dual_hint.json")
    res = run_dual_episode(
        benchmark=env,
        lower_policy=lower,
        upper_policy=upper,
        config=cfg,
        episode_id="general_pickup--run1",
        instruction="Pick up the green object.",
        output_dir=tmp_path / "run_win",
    )
    assert res.success is True
    assert saw_grounded_anchor is True
    assert res.overrides_executed["anchor_grounding"] == 1
    assert len(set(seen_system_prompts)) == 1  # 100% immutable static prefix for vLLM APC!
    assert all(not has_rc for has_rc in seen_reasoning_keys)  # reasoning_content stripped!
    assert (tmp_path / "run_win" / "RESULT.json").is_file()


def test_post_grasp_visual_qa_recovers_from_empty_grasp(tmp_path: Path):
    """Bottleneck #1: Empty grasp lift triggers Upper QA reopen_and_retreat + re-grounding."""
    env = MockRoboDojoEnv(task="general_pickup", target_xyz_m=(0.12, -0.04, 0.78))
    tu, tv = env.target_external_pixel()
    qa_calls = 0

    def upper(messages: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal qa_calls
        sys_txt = messages[0]["content"]
        if "submit_plan" in sys_txt:
            reply = """<tool_call>
<function=submit_plan>
<parameter=single_arm_lock>right</parameter>
<parameter=requires_return_to_origin>false</parameter>
<parameter=task_notes>Pick up green object.</parameter>
<parameter=subgoals>
<subgoal>
  <id>sg_1</id>
  <summary>Grasp green object and lift >100 mm</summary>
  <target_cue>green object</target_cue>
  <assigned_arm>right</assigned_arm>
  <action_phase>approach_and_grasp</action_phase>
  <must_be_top_down>true</must_be_top_down>
</subgoal>
</parameter>
</function>
</tool_call>"""
        elif "diagnose_recovery" in sys_txt:
            reply = """<tool_call>
<function=diagnose_recovery>
<parameter=diagnosis>Descending cleanly toward tabletop.</parameter>
<parameter=recovery_strategy>Continue descending carefully and close in place.</parameter>
<parameter=override_action>none</parameter>
<parameter=assigned_arm>keep</parameter>
<parameter=reset_lower_context>false</parameter>
<parameter=uncertainty>none</parameter>
</function>
</tool_call>"""
        else:
            qa_calls += 1
            if env.attached_role is None:
                reply = f"""<tool_call>
<function=verify_subgoal>
<parameter=verdict>retry_current</parameter>
<parameter=target_verified>false</parameter>
<parameter=observed_state>Wrist view shows empty fingers 60 mm off target.</parameter>
<parameter=correction>Move to the newly grounded surface coordinates before descending.</parameter>
<parameter=override_action>reopen_and_retreat</parameter>
<parameter=anchor_pixel_uv>{tu} {tv}</parameter>
<parameter=uncertainty>none</parameter>
</function>
</tool_call>"""
            else:
                reply = """<tool_call>
<function=verify_subgoal>
<parameter=verdict>passed</parameter>
<parameter=target_verified>true</parameter>
<parameter=observed_state>Object is held in fingers.</parameter>
<parameter=correction>none</parameter>
<parameter=override_action>none</parameter>
<parameter=uncertainty>none</parameter>
</function>
</tool_call>"""
        return {"choices": [{"finish_reason": "stop", "message": {"content": reply}}]}

    first_attempt_done = False

    def lower(messages: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal first_attempt_done
        last_user = messages[-1]["content"]
        ctx = next(
            json.loads(p["text"])
            for p in last_user
            if p["type"] == "text" and p["text"].startswith("{")
        )
        directive_txt = next(
            p["text"]
            for p in last_user
            if p["type"] == "text" and "<supervisor_directive>" in p["text"]
        )
        if "grasp_check:retry_current" in directive_txt:
            first_attempt_done = True
        obs_id = ctx["observation_id"]
        right = ctx["tcp_summary_mm"]["right"]
        pitch, xyz = right["pitch_from_top_down_deg"], right["xyz_mm"]

        # Deliberately aim 60 mm off-target on first attempt so fingers close empty!
        tx, ty, tz = (120.0, -40.0, 780.0) if first_attempt_done else (180.0, -40.0, 780.0)
        if pitch > 5.0:
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                "<role>right</role><delta_position_mm>0 0 0</delta_position_mm>"
                "<delta_rotation_vector_deg>-30 0 0</delta_rotation_vector_deg>"
                "<gripper_command>hold</gripper_command></action>"
            )
        elif not env.gripper_open["right"]:
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                "<role>right</role><delta_position_mm>0 0 60</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>hold</gripper_command></action>"
            )
        elif abs(xyz[0] - tx) > 8.0 or abs(xyz[1] - ty) > 8.0:
            dx = max(-80.0, min(80.0, tx - xyz[0]))
            dy = max(-80.0, min(80.0, ty - xyz[1]))
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                f"<role>right</role><delta_position_mm>{dx:.1f} {dy:.1f} 0</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>hold</gripper_command></action>"
            )
        elif xyz[2] > tz + 14.0:
            dz = max(-35.0, (tz + 10.0) - xyz[2])
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                f"<role>right</role><delta_position_mm>0 0 {dz:.1f}</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>hold</gripper_command></action>"
            )
        else:
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                "<role>right</role><delta_position_mm>0 0 0</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>close</gripper_command></action>"
            )
        return {"choices": [{"finish_reason": "stop", "message": {"content": xml}}]}

    cfg = load_config(CONFIG_DIR / "arm2_event_dual_hint.json")
    res = run_dual_episode(
        benchmark=env,
        lower_policy=lower,
        upper_policy=upper,
        config=cfg,
        episode_id="general_pickup--run2",
        instruction="Pick up the green object.",
        output_dir=tmp_path / "run_qa_recover",
    )
    assert res.success is True
    assert qa_calls >= 1
    assert res.overrides_executed["safe_retreat"] == 1
    assert res.overrides_executed["anchor_grounding"] == 1


def test_collision_stall_triggers_safe_retreat_and_apc_safe_session_reset(tmp_path: Path):
    """Bottleneck #4: Repeated stops trigger safe_retreat + APC-safe clean-session handoff."""
    env = MockRoboDojoEnv(task="general_pickup", table_z_m=0.77)
    # Place right arm top-down near tabletop so downward moves trigger penetration stops.
    env.poses["right"][:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    env.poses["right"][:3, 3] = np.array([0.20, -0.10, 0.78])

    recovery_called = False
    system_prompts: list[str] = []
    saw_handoff_packet = False

    def upper(messages: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal recovery_called
        sys_txt = messages[0]["content"]
        if "submit_plan" in sys_txt:
            reply = """<tool_call>
<function=submit_plan>
<parameter=single_arm_lock>right</parameter>
<parameter=requires_return_to_origin>false</parameter>
<parameter=task_notes>Pick up object safely.</parameter>
<parameter=subgoals>
<subgoal>
  <id>sg_1</id>
  <summary>Approach and grasp</summary>
  <target_cue>green object</target_cue>
  <assigned_arm>right</assigned_arm>
  <action_phase>approach_and_grasp</action_phase>
  <must_be_top_down>true</must_be_top_down>
</subgoal>
</parameter>
</function>
</tool_call>"""
        else:
            recovery_called = True
            reply = """<tool_call>
<function=diagnose_recovery>
<parameter=diagnosis>Repeated tabletop penetration stops at z=780 mm.</parameter>
<parameter=recovery_strategy>Retreated +50 mm safely; now align XY before descending.</parameter>
<parameter=override_action>safe_retreat</parameter>
<parameter=assigned_arm>keep</parameter>
<parameter=reset_lower_context>true</parameter>
<parameter=uncertainty>none</parameter>
</function>
</tool_call>"""
        return {"choices": [{"finish_reason": "stop", "message": {"content": reply}}]}

    def lower(messages: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal saw_handoff_packet
        system_prompts.append(messages[0]["content"])
        last_user = messages[-1]["content"]
        if any(
            "<handoff_packet>" in str(p.get("text", ""))
            for p in last_user
            if p.get("type") == "text"
        ):
            saw_handoff_packet = True
        ctx = next(
            json.loads(p["text"])
            for p in last_user
            if p["type"] == "text" and p["text"].startswith("{")
        )
        obs_id = ctx["observation_id"]
        # Keep pushing into tabletop until recovery triggers; then hold cleanly.
        dz = -20 if not recovery_called else 0
        xml = (
            f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
            f"<role>right</role><delta_position_mm>0 0 {dz}</delta_position_mm>"
            "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
            "<gripper_command>hold</gripper_command></action>"
        )
        return {"choices": [{"finish_reason": "stop", "message": {"content": xml}}]}

    cfg = DualSystemConfig(
        arm_name="test_reset",
        mode="event_dual",
        max_lower_calls=6,
        max_actions=6,
        stall_consecutive_stops=2,
        recovery_policy="hint_and_reset",
        heartbeat_interval_macros=0,
    )
    res = run_dual_episode(
        benchmark=env,
        lower_policy=lower,
        upper_policy=upper,
        config=cfg,
        episode_id="general_pickup--run3",
        instruction="Pick up the green object.",
        output_dir=tmp_path / "run_stall_reset",
    )
    assert recovery_called is True
    assert res.session_resets == 1
    assert res.overrides_executed["safe_retreat"] == 1
    assert saw_handoff_packet is True
    assert len(set(system_prompts)) == 1  # Static prefix identical even after session reset!
    assert env.poses["right"][2, 3] >= 0.825  # Physically retreated +50 mm!


def test_return_to_origin_gate_and_auto_return_override(tmp_path: Path):
    """Bottleneck #2: Premature move_toward_start rejected; unlock returns arms to start."""

    class ReturnHomeMockEnv(MockRoboDojoEnv):
        def __init__(self) -> None:
            super().__init__(task="stack_blocks")
            self.placed = False

        def execute(self, action: dict[str, Any]) -> dict[str, Any]:
            fb = super().execute(action)
            if action.get("gripper") == "open":
                self.placed = True
            return fb

        def success(self) -> bool:
            if not self.placed or not all(self.gripper_open.values()):
                return False
            for r in ("left", "right"):
                perr, rerr = distance_to_start_mm_deg(
                    type(
                        "O",
                        (),
                        {"state": {"tcp_poses": {k: v.tolist() for k, v in self.poses.items()}}},
                    )(),
                    r,
                    self.start_poses,
                )
                if perr > 10.0 or rerr > 5.0:
                    return False
            return True

    env = ReturnHomeMockEnv()
    premature_rejected = False

    def upper(messages: list[dict[str, Any]]) -> dict[str, Any]:
        sys_txt = messages[0]["content"]
        if "submit_plan" in sys_txt:
            reply = """<tool_call>
<function=submit_plan>
<parameter=single_arm_lock>none</parameter>
<parameter=requires_return_to_origin>true</parameter>
<parameter=task_notes>Place block then return both arms to origin.</parameter>
<parameter=subgoals>
<subgoal>
  <id>sg_1</id>
  <summary>Move to place block, release, and lift clear</summary>
  <target_cue>block</target_cue>
  <assigned_arm>right</assigned_arm>
  <action_phase>transport_and_place</action_phase>
  <must_be_top_down>false</must_be_top_down>
</subgoal>
</parameter>
</function>
</tool_call>"""
        else:
            reply = """<tool_call>
<function=verify_subgoal>
<parameter=verdict>advance_to_return_home</parameter>
<parameter=target_verified>true</parameter>
<parameter=observed_state>Tower is stable; safe to return both arms home.</parameter>
<parameter=correction>Return both arms to origin.</parameter>
<parameter=override_action>unlock_return_home</parameter>
<parameter=uncertainty>none</parameter>
</function>
</tool_call>"""
        return {"choices": [{"finish_reason": "stop", "message": {"content": reply}}]}

    step_idx = 0

    def lower(messages: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal step_idx, premature_rejected
        step_idx += 1
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), list):
                for p in m["content"]:
                    if "Return-to-origin gate is still locked" in str(p.get("text", "")):
                        premature_rejected = True
        obs_id = env.observation_id
        if step_idx == 1:
            # Attempt premature move_toward_start -> must be rejected!
            xml = (
                f"<action><stage>move_toward_start</stage><observation_id>{obs_id}</observation_id>"
                "<role>right</role><max_step_mm>100</max_step_mm>"
                "<max_rotation_deg>30</max_rotation_deg></action>"
            )
        elif step_idx == 2:
            # Move away from origin first so return-to-origin must physically travel back.
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                "<role>right</role><delta_position_mm>-60 40 -35</delta_position_mm>"
                "<delta_rotation_vector_deg>-20 0 0</delta_rotation_vector_deg>"
                "<gripper_command>hold</gripper_command></action>"
            )
        elif step_idx == 3:
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                "<role>right</role><delta_position_mm>0 0 0</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>close</gripper_command></action>"
            )
        elif step_idx == 4:
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                "<role>right</role><delta_position_mm>0 0 0</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>open</gripper_command></action>"
            )
        else:
            xml = (
                f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                "<role>right</role><delta_position_mm>0 0 40</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>hold</gripper_command></action>"
            )
        return {"choices": [{"finish_reason": "stop", "message": {"content": xml}}]}

    cfg = load_config(CONFIG_DIR / "arm3_event_dual_reset.json")
    res = run_dual_episode(
        benchmark=env,
        lower_policy=lower,
        upper_policy=upper,
        config=cfg,
        episode_id="stack_blocks--run1",
        instruction="Stack all blocks and return to origin.",
        output_dir=tmp_path / "run_return_home",
    )
    assert premature_rejected is True
    assert res.return_to_origin_unlocked is True
    assert res.overrides_executed["return_to_origin_steps"] >= 1
    assert res.success is True


def test_lower_client_enforces_reasoning_effort_low_and_strips_reasoning(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_post(*, base_url, api_key, payload, timeout_s):
        captured["base_url"] = base_url
        captured["api_key"] = api_key
        captured["payload"] = payload
        return {"choices": [{"finish_reason": "stop", "message": {"content": "<action/>"}}]}

    monkeypatch.setattr("robodojo_dual.clients._post_chat_completions", fake_post)
    monkeypatch.delenv("LOWER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("INF_API_KEY", "test-inspire-token")
    client = LowerETA0Client(base_url="http://127.0.0.1:8000/v1", model="eta0-27b")
    client(
        [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "<action/>", "reasoning_content": "secret chain"},
        ]
    )
    assert captured["api_key"] == "test-inspire-token"
    assert captured["payload"]["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert "reasoning_content" not in captured["payload"]["messages"][1]


def test_budget_upper_wall_ratio_prevents_starvation():
    cfg = DualSystemConfig(max_upper_wall_ratio=0.40)
    budget = EpisodeBudget(config=cfg)
    budget.start_monotonic -= 100.0
    budget.upper_wall_seconds = 45.0
    ok, reason = budget.can_call_upper(is_turn0=False)
    assert ok is False and reason == "upper_wall_ratio_cap"


def test_stall_detector_heartbeat_does_not_storm_after_emit():
    cfg = DualSystemConfig(heartbeat_interval_macros=4, heartbeat_min_gap_macros=2)
    det = StallDetector(cfg)
    signals = []
    for i in range(9):
        sig = det.record_execution(
            action={
                "stage": "move_to",
                "role": "right",
                "delta_mm": [20.0, 0.0, 0.0],
                "gripper": "hold",
            },
            feedback={"steps": [{"tool": "move_to", "receipt": {"reached_target": True}}]},
            tcp_after={"right": {"xyz_mm": [100.0 + i * 25.0, 0.0, 900.0]}},
        )
        if sig is not None:
            signals.append((i + 1, sig.kind))
    # Should fire at macro 4 and macro 8 only — NOT 4, 5, 6, 7, 8!
    assert signals == [(4, "heartbeat"), (8, "heartbeat")]


def test_codex_regression_motion_traj_guardrails_and_strict_knots():
    cfg = DualSystemConfig()
    topdown_tcp = {
        "right": {
            "xyz_mm": [200.0, 0.0, 900.0],
            "pitch_from_top_down_deg": 1.0,
            "is_top_down": True,
        }
    }
    slanted_tcp = {
        "right": {
            "xyz_mm": [200.0, 0.0, 900.0],
            "pitch_from_top_down_deg": 55.0,
            "is_top_down": False,
        }
    }

    # First knot drops 70 mm from current TCP (900 -> 830) -> must be rejected!
    with pytest.raises(ValueError, match="Unsafe downward motion_traj segment #0"):
        enforce_runtime_guardrails(
            {
                "stage": "motion_traj",
                "role": "right",
                "waypoints": [
                    {
                        "xyz_mm": [200.0, 0.0, 830.0],
                        "rotation_vector_deg": [0, 0, 0],
                        "gripper": "hold",
                    }
                ],
            },
            tcp_summary=topdown_tcp,
            config=cfg,
        )

    # First knot descends 20 mm while closing -> rejected!
    with pytest.raises(ValueError, match="combines downward drop"):
        enforce_runtime_guardrails(
            {
                "stage": "motion_traj",
                "role": "right",
                "waypoints": [
                    {
                        "xyz_mm": [200.0, 0.0, 880.0],
                        "rotation_vector_deg": [0, 0, 0],
                        "gripper": "close",
                    }
                ],
            },
            tcp_summary=topdown_tcp,
            config=cfg,
        )

    # Slanted arm descending via motion_traj -> rejected!
    with pytest.raises(ValueError, match="while arm right is slanted"):
        enforce_runtime_guardrails(
            {
                "stage": "motion_traj",
                "role": "right",
                "waypoints": [
                    {
                        "xyz_mm": [200.0, 0.0, 875.0],
                        "rotation_vector_deg": [0, 0, 0],
                        "gripper": "hold",
                    }
                ],
            },
            tcp_summary=slanted_tcp,
            config=cfg,
            must_be_top_down=True,
        )

    # Out-of-order ticks and >4 knots must be rejected explicitly (never silently altered).
    with pytest.raises(ValueError, match="strictly increasing"):
        parse_lower_action_xml(
            "<action><stage>motion_traj</stage><observation_id>o1</observation_id><role>right</role>"
            "<knots>"
            "<knot><tick>2</tick><position_base_mm>0 0 900</position_base_mm>"
            "<rotation_vector_deg>0 0 0</rotation_vector_deg></knot>"
            "<knot><tick>1</tick><position_base_mm>0 0 890</position_base_mm>"
            "<rotation_vector_deg>0 0 0</rotation_vector_deg></knot>"
            "</knots></action>"
        )
    five_knots = "".join(
        f"<knot><tick>{i}</tick><position_base_mm>0 0 {900 - i * 5}</position_base_mm>"
        "<rotation_vector_deg>0 0 0</rotation_vector_deg></knot>"
        for i in range(5)
    )
    with pytest.raises(ValueError, match="1 to 4 knots"):
        parse_lower_action_xml(
            "<action><stage>motion_traj</stage><observation_id>o1</observation_id>"
            f"<role>right</role><knots>{five_knots}</knots></action>"
        )


def test_codex_regression_stopped_move_does_not_mark_holding():
    det = MilestoneDetector(DualSystemConfig())
    det.record_execution(
        action={"stage": "move_to", "role": "right", "delta_mm": [0, 0, 0], "gripper": "close"},
        feedback={
            "steps": [
                {
                    "tool": "move_to",
                    "receipt": {
                        "reached_target": False,
                        "stop": {"reason": "ik_candidates_in_collision"},
                    },
                }
            ]
        },
        tcp_before={"right": {"xyz_mm": [0.0, 0.0, 900.0]}},
        tcp_after={"right": {"xyz_mm": [0.0, 0.0, 900.0]}},
    )
    assert det.holding_by_role["right"] is False


def test_codex_regression_malformed_upper_semantics_falls_back_safely(tmp_path: Path):
    env = MockRoboDojoEnv(task="general_pickup")
    calls = 0

    def bad_upper(_messages: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        # Valid XML shape, but semantically invalid boolean "maybe" -> must retry & fallback!
        reply = """<tool_call>
<function=submit_plan>
<parameter=single_arm_lock>right</parameter>
<parameter=requires_return_to_origin>maybe</parameter>
<parameter=task_notes>Bad bool test</parameter>
<parameter=subgoals>
<subgoal><id>sg_1</id><summary>Pick up object</summary></subgoal>
</parameter>
</function>
</tool_call>"""
        return {"choices": [{"finish_reason": "stop", "message": {"content": reply}}]}

    def noop_lower(_messages: list[dict[str, Any]]) -> dict[str, Any]:
        xml = (
            f"<action><stage>move_to</stage><observation_id>{env.observation_id}</observation_id>"
            "<role>right</role><delta_position_mm>0 0 0</delta_position_mm>"
            "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
            "<gripper_command>hold</gripper_command></action>"
        )
        return {"choices": [{"finish_reason": "stop", "message": {"content": xml}}]}

    cfg = DualSystemConfig(
        mode="plan_and_ground",
        max_lower_calls=1,
        max_actions=1,
        upper_parse_retries=1,
    )
    res = run_dual_episode(
        benchmark=env,
        lower_policy=noop_lower,
        upper_policy=bad_upper,
        config=cfg,
        episode_id="general_pickup--run9",
        instruction="Pick up the green object.",
        output_dir=tmp_path / "bad_upper",
    )
    assert calls == 2  # Initial attempt + 1 bounded retry
    assert res.plan_source == "fallback"  # Never crashed!


def test_codex_regression_unverified_qa_cannot_unlock_return_home(tmp_path: Path):
    env = MockRoboDojoEnv(task="stack_blocks")

    def upper(messages: list[dict[str, Any]]) -> dict[str, Any]:
        sys_txt = messages[0]["content"]
        if "submit_plan" in sys_txt:
            reply = """<tool_call>
<function=submit_plan>
<parameter=single_arm_lock>none</parameter>
<parameter=requires_return_to_origin>true</parameter>
<parameter=task_notes>Stack blocks.</parameter>
<parameter=subgoals>
<subgoal>
  <id>sg_1</id>
  <summary>Place block</summary>
  <assigned_arm>right</assigned_arm>
  <action_phase>transport_and_place</action_phase>
  <must_be_top_down>false</must_be_top_down>
</subgoal>
</parameter>
</function>
</tool_call>"""
        else:
            # Claims advance_to_return_home + unlock_return_home, but target_verified=uncertain!
            reply = """<tool_call>
<function=verify_subgoal>
<parameter=verdict>advance_to_return_home</parameter>
<parameter=target_verified>uncertain</parameter>
<parameter=observed_state>Occluded by arm.</parameter>
<parameter=correction>Reposition wrist to inspect.</parameter>
<parameter=override_action>unlock_return_home</parameter>
<parameter=uncertainty>Cannot see block stability.</parameter>
</function>
</tool_call>"""
        return {"choices": [{"finish_reason": "stop", "message": {"content": reply}}]}

    step = 0

    def lower(_messages: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal step
        step += 1
        oid = env.observation_id
        if step == 1:
            xml = (
                f"<action><stage>move_to</stage><observation_id>{oid}</observation_id>"
                "<role>right</role><delta_position_mm>0 0 0</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>close</gripper_command></action>"
            )
        elif step == 2:
            xml = (
                f"<action><stage>move_to</stage><observation_id>{oid}</observation_id>"
                "<role>right</role><delta_position_mm>0 0 0</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>open</gripper_command></action>"
            )
        else:
            xml = (
                f"<action><stage>move_to</stage><observation_id>{oid}</observation_id>"
                "<role>right</role><delta_position_mm>0 0 40</delta_position_mm>"
                "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                "<gripper_command>hold</gripper_command></action>"
            )
        return {"choices": [{"finish_reason": "stop", "message": {"content": xml}}]}

    cfg = DualSystemConfig(
        mode="event_dual",
        max_lower_calls=3,
        max_actions=3,
        enable_auto_return_to_origin_override=True,
        heartbeat_interval_macros=0,
    )
    res = run_dual_episode(
        benchmark=env,
        lower_policy=lower,
        upper_policy=upper,
        config=cfg,
        episode_id="stack_blocks--run9",
        instruction="Stack blocks.",
        output_dir=tmp_path / "unverified_home",
    )
    assert res.return_to_origin_unlocked is False
    assert res.overrides_executed["return_to_origin_steps"] == 0


def test_cli_dry_run_smoke(tmp_path: Path, capsys):
    rc = cli_main(["--dry-run", "--output-dir", str(tmp_path / "dry")])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["success"] is True
    assert out["arm_name"] == "arm2_event_dual_hint"
    assert out["context_layout"] == "stage_compact"
    assert out["stage_stride"] == 6


def test_cli_dry_run_context_layout_override(tmp_path: Path, capsys):
    rc = cli_main(
        [
            "--dry-run",
            "--context-layout",
            "prefix_stable",
            "--no-include-init-image",
            "--output-dir",
            str(tmp_path / "dry_ps"),
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["success"] is True
    assert out["context_layout"] == "prefix_stable"
    assert out["stage_stride"] is None
    assert out["stage_rollovers"] == 0


def test_robodojo_four_block_stage_compact_rollovers_and_reset():
    from robodojo_dual.context import (
        STAGE_SNAPSHOT_SCHEMA,
        RoboDojoFourBlockSerializer,
        canonical_messages_sha256,
    )

    def _obs_msg(step: int) -> dict[str, Any]:
        oid = f"mock-obs-{step:04d}"
        ctx = {
            "task": "cover blocks and uncover red green blue",
            "observation_id": oid,
            "reference_frame": "world",
            "tcp_summary_mm": {
                "left": {"xyz_mm": [-200.0, -50.0, 920.0], "pitch_from_top_down_deg": 5.0},
                "right": {
                    "xyz_mm": [100.0 + step * 5, -40.0, 900.0],
                    "pitch_from_top_down_deg": 4.2,
                },
            },
        }
        return {
            "role": "user",
            "content": [
                {"type": "text", "text": "External RGB"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,EXT_{step}"}},
                {"type": "text", "text": "Wrist RGB with measured TCP overlay"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,WRS_{step}"}},
                {"type": "text", "text": json.dumps(ctx)},
            ],
        }

    ser = RoboDojoFourBlockSerializer(
        episode_id="cover_blocks--run1",
        instruction="cover blocks and uncover red green blue",
        layout="stage_compact",
        stage_stride=6,
        include_init_image=True,
    )
    messages: list[dict[str, Any]] = [{"role": "system", "content": "STATIC ROBODOJO SYSTEM"}]
    stage_wires: dict[int, list[list[dict[str, Any]]]] = {}
    block1_hashes: set[str] = set()
    rollover_steps: list[int] = []
    ledger = [{"id": "sg1", "status": "completed"}, {"id": "sg2", "status": "active"}]
    anchor = {"point_world_mm": [120.0, -40.0, 780.0], "recommended_grasp_z_mm": 795.0}

    for step in range(14):
        oid = f"mock-obs-{step:04d}"
        messages.append(_obs_msg(step))
        wire, meta = ser.build_wire(messages, subgoal_ledger=ledger, grounded_anchor=anchor)
        block1_hashes.add(meta["block1_sha256"])
        if meta["rolled_over"]:
            rollover_steps.append(step)
        st = meta["stage_index"]
        assert st == step // 6
        stage_wires.setdefault(st, [])
        if stage_wires[st]:
            prev = stage_wires[st][-1]
            assert wire[: len(prev)] == prev
        stage_wires[st].append(wire)

        if step == 2:
            # Visual query preview stays append-only within stage and folds into Stage 1 snapshot.
            messages.append(
                {
                    "role": "assistant",
                    "content": (
                        f"<action><stage>mark_point</stage><observation_id>{oid}</observation_id>"
                        "<camera>external</camera><point_xy_px>320 240</point_xy_px></action>"
                    ),
                    "reasoning_content": "should be stripped on wire",
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "stage": "mark_point",
                                    "camera": "external",
                                    "geometry_valid": True,
                                    "surface_point_reference_mm": [121.4, -39.8, 781.2],
                                    "optical_depth_mm": 818.8,
                                    "point_xy_px": [320, 240],
                                }
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,Q2"}},
                    ],
                }
            )
            wire_q, meta_q = ser.build_wire(messages, subgoal_ledger=ledger, grounded_anchor=anchor)
            assert wire_q[: len(wire)] == wire
            assert not meta_q["rolled_over"]
            assert all("reasoning_content" not in m for m in wire_q)
            stage_wires[st].append(wire_q)

        if step == 4:
            messages.append({"role": "assistant", "content": "<action>bad</action>"})
            messages.append(
                {"role": "user", "content": [{"type": "text", "text": "Rejected: bad"}]}
            )

        messages.append(
            {
                "role": "assistant",
                "content": (
                    f"<action><stage>move_to</stage><observation_id>{oid}</observation_id>"
                    "<role>right</role><delta_position_mm>5 0 0</delta_position_mm>"
                    "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                    "<gripper_command>hold</gripper_command></action>"
                ),
            }
        )
        messages.append(
            {
                "role": "user",
                "content": [{"type": "text", "text": json.dumps({"executed_ticks": 10})}],
            }
        )

    assert rollover_steps == [6, 12]
    assert len(block1_hashes) == 1
    # Block 1 (system + pinned Turn-0 EXT_0 image) survives all rollovers bit-identically.
    assert stage_wires[0][0][:2] == stage_wires[1][0][:2] == stage_wires[2][0][:2]

    snap_raw = stage_wires[1][0][2]["content"][0]["text"]
    snap = json.loads(snap_raw.split("<stage_snapshot>", 1)[1].split("</stage_snapshot>", 1)[0])
    assert snap["schema_version"] == STAGE_SNAPSHOT_SCHEMA
    assert snap["compacted_observations"] == 6
    assert snap["observation_range"] == ["mock-obs-0000", "mock-obs-0005"]
    assert snap["subgoal_ledger"] == ledger
    assert snap["grounded_anchor"] == anchor
    assert snap["confirmed_landmarks"][0]["xyz_mm"] == [121.4, -39.8, 781.2]
    assert snap["totals"] == {"actions": 6, "queries": 1, "rejections": 1}

    # System-2 clean-session reset MUST still preserve the exact same Block 1 (including EXT_0)!
    ser.reset_session()
    reset_messages = [{"role": "system", "content": "STATIC ROBODOJO SYSTEM"}, _obs_msg(14)]
    reset_wire, reset_meta = ser.build_wire(reset_messages)
    assert reset_meta["block1_sha256"] in block1_hashes
    assert canonical_messages_sha256(reset_wire[:2]) == canonical_messages_sha256(
        stage_wires[0][0][:2]
    )


def test_robodojo_runner_stage_compact_end_to_end_prefix_stability(tmp_path: Path):
    """End-to-end DualSystemRunner test across 2 stage rollovers (K=4, 10 actions)."""
    env = MockRoboDojoEnv(task="general_pickup")
    seen_wires: list[list[dict[str, Any]]] = []

    def lower(messages: list[dict[str, Any]]) -> dict[str, Any]:
        seen_wires.append(messages)
        oid = env.observation_id
        # Small safe lateral nudges so episode runs full 10 actions across 3 stages.
        dx = 10.0 if len(seen_wires) % 2 else -10.0
        xml = (
            f"<action><stage>move_to</stage><observation_id>{oid}</observation_id>"
            f"<role>right</role><delta_position_mm>{dx:.1f} 0 0</delta_position_mm>"
            "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
            "<gripper_command>hold</gripper_command></action>"
        )
        return {"choices": [{"finish_reason": "stop", "message": {"content": xml}}]}

    cfg = DualSystemConfig(
        mode="single",
        max_lower_calls=12,
        max_actions=10,
        context_layout="stage_compact",
        stage_stride=4,
        include_init_image=True,
        heartbeat_interval_macros=0,
    )
    res = run_dual_episode(
        benchmark=env,
        lower_policy=lower,
        upper_policy=None,
        config=cfg,
        episode_id="general_pickup--run7",
        instruction="Pick up the green object.",
        output_dir=tmp_path / "e2e_stage_c",
    )
    assert res.context_layout == "stage_compact"
    assert res.stage_stride == 4
    assert res.stage_rollovers == 2  # obs 4 (Stage 1) and obs 8 (Stage 2)
    assert len(seen_wires) == 10

    # Block 1 bit-identical across all 10 calls; within-stage turns strictly prefix-identical.
    for w in seen_wires[1:]:
        assert w[:2] == seen_wires[0][:2]
    for s0, s1 in ((0, 4), (4, 8), (8, 10)):
        for t in range(s0 + 1, s1):
            assert seen_wires[t][: len(seen_wires[t - 1])] == seen_wires[t - 1]

    events = [
        json.loads(line)
        for line in (tmp_path / "e2e_stage_c/events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rollover_events = [e for e in events if e["event"] == "context_stage_rollover"]
    assert [e["stage_index"] for e in rollover_events] == [1, 2]
    assert [e["compacted_observations"] for e in rollover_events] == [4, 8]


def test_milestone_detector_triggers_on_move_to_steps_without_gripper_control():
    """Regression: move_to(..., gripper='close'|'open') with steps=[{tool:'move_to'}] must fire."""
    from robodojo_dual.detectors import extract_gripper_commands

    cfg = DualSystemConfig(grasp_lift_trigger_mm=45.0, release_lift_trigger_mm=25.0)
    md = MilestoneDetector(cfg)

    clean_move_fb = {"steps": [{"tool": "move_to", "receipt": {"reached_target": True}}]}
    stopped_move_fb = {
        "steps": [
            {
                "tool": "move_to",
                "receipt": {
                    "reached_target": False,
                    "stop": {"reason": "ik_candidates_in_collision"},
                },
            }
        ]
    }
    failed_grip_fb = {
        "steps": [{"tool": "gripper_control", "receipt": {"reached_target": False}}]
    }

    # 1. Stopped move_to or failed gripper_control MUST NOT mark arm as holding.
    close_act = {"stage": "move_to", "role": "right", "gripper": "close"}
    assert extract_gripper_commands(close_act, stopped_move_fb) == []
    assert extract_gripper_commands(close_act, failed_grip_fb) == []

    # 2. Clean move_to(..., gripper='close') with tool='move_to' receipt MUST arm grasp_check.
    assert extract_gripper_commands(close_act, clean_move_fb) == [("right", "close")]
    t0 = md.record_execution(
        action=close_act,
        feedback=clean_move_fb,
        tcp_before={"right": {"xyz_mm": [100.0, 0.0, 790.0]}},
        tcp_after={"right": {"xyz_mm": [100.0, 0.0, 790.0]}},
    )
    assert t0 is None
    assert md.holding_by_role["right"] is True

    # Lift +55 mm -> grasp_check MUST fire!
    hold_act = {"stage": "move_to", "role": "right", "gripper": "hold"}
    t1 = md.record_execution(
        action=hold_act,
        feedback=clean_move_fb,
        tcp_before={"right": {"xyz_mm": [100.0, 0.0, 790.0]}},
        tcp_after={"right": {"xyz_mm": [100.0, 0.0, 845.0]}},
    )
    assert t1 is not None and t1.kind == "grasp_check" and t1.role == "right"

    # 3. Clean move_to(..., gripper='open') with tool='move_to' receipt + lift -> placement_check!
    open_act = {"stage": "move_to", "role": "right", "gripper": "open"}
    t2 = md.record_execution(
        action=open_act,
        feedback=clean_move_fb,
        tcp_before={"right": {"xyz_mm": [120.0, 0.0, 800.0]}},
        tcp_after={"right": {"xyz_mm": [120.0, 0.0, 800.0]}},
    )
    assert t2 is None
    assert md.holding_by_role["right"] is False
    t3 = md.record_execution(
        action=hold_act,
        feedback=clean_move_fb,
        tcp_before={"right": {"xyz_mm": [120.0, 0.0, 800.0]}},
        tcp_after={"right": {"xyz_mm": [120.0, 0.0, 835.0]}},
    )
    assert t3 is not None and t3.kind == "placement_check" and t3.role == "right"

    # 4. motion_traj waypoint gripper + continuous gripper_openness also detected cleanly.
    traj_act = {
        "stage": "motion_traj",
        "role": "left",
        "waypoints": [{"xyz_mm": [0, 0, 800], "gripper": "close"}],
    }
    assert extract_gripper_commands(
        traj_act, {"steps": [{"tool": "motion_traj", "receipt": {"reached_target": True}}]}
    ) == [("left", "close")]
    cont_act = {"stage": "move_to", "role": "right", "gripper": "hold", "gripper_openness": 0.05}
    assert extract_gripper_commands(cont_act, clean_move_fb) == [("right", "close")]


def test_upper_xml_parser_accepts_named_and_mixed_closing_tags():
    raw = (
        "<tool_call>\n<function=diagnose_recovery>\n"
        "<parameter=diagnosis>Right TCP plateaued at z=794.7 mm.</diagnosis>\n"
        "<parameter=recovery_strategy>Execute +50 mm safe_retreat.</recovery_strategy>\n"
        "<parameter=override_action>safe_retreat</parameter>\n"
        "<parameter=assigned_arm>right</assigned_arm>\n"
        "<parameter=anchor_bbox_xyxy>[185, 243, 460, 320]</anchor_bbox_xyxy>\n"
        "<parameter=reset_lower_context>true</reset_lower_context>\n"
        "</function>\n</tool_call>"
    )
    fn, params = parse_upper_xml_tool_call(raw, allowed_functions={"diagnose_recovery"})
    assert fn == "diagnose_recovery"
    assert params["diagnosis"] == "Right TCP plateaued at z=794.7 mm."
    assert params["recovery_strategy"] == "Execute +50 mm safe_retreat."
    assert params["override_action"] == "safe_retreat"
    assert params["assigned_arm"] == "right"
    assert params["anchor_bbox_xyxy"] == "[185, 243, 460, 320]"
    assert params["reset_lower_context"] == "true"

    with pytest.raises(ValueError, match="no <parameter="):
        parse_upper_xml_tool_call(
            "<tool_call><function=diagnose_recovery></function></tool_call>",
            allowed_functions={"diagnose_recovery"},
        )


def test_bbox_query_filters_foreground_arm_occlusion_and_jpeg_encoder():
    from robodojo_dual.primitives import encode_pil_jpeg

    env = MockRoboDojoEnv(task="general_pickup")
    obs = env.observe()
    tu, tv = env.target_external_pixel()

    view = obs.query_views["external"]
    x0, y0, x1, y1 = tu - 12, tv - 10, tu + 12, tv + 10
    view.depth[y0 : y0 + 5, x0:x1] -= 0.16

    bres, _ = bbox_query(
        {
            "stage": "bbox",
            "observation_id": obs.robot.observation_id,
            "camera": "external",
            "bbox_xyxy_px": [x0, y0, x1, y1],
        },
        obs,
    )
    assert bres["geometry_available"] is True
    assert bres["recommended_grasp_z_mm"] <= 810.0
    assert bres["recommended_pregrasp_xyz_mm"][2] <= 915.0

    jpg = encode_pil_jpeg(obs.external_rgb)
    assert jpg["type"] == "image_url"
    assert jpg["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_harness_v2_auto_clamp_plain_upper_tags_and_relative_anchor_delta(tmp_path: Path):
    from robodojo_dual.controller import DualSystemRunner
    from robodojo_dual.supervisor import EpisodePlan, Subgoal

    # 1. Auto-clamp oversized move_to safely while still rejecting close-while-descending.
    oversized = (
        "<action><stage>move_to</stage><observation_id>obs-1</observation_id>"
        "<role>right</role><delta_position_mm>160 0 -80</delta_position_mm>"
        "<delta_rotation_vector_deg>-45 0 0</delta_rotation_vector_deg>"
        "<gripper_command>hold</gripper_command></action>"
    )
    act = parse_lower_action_xml(
        oversized, max_downward_step_mm=40.0, auto_clamp_move_to=True
    )
    assert act["delta_mm"][2] >= -40.0
    dx, dy, dz = act["delta_mm"]
    assert (dx * dx + dy * dy + dz * dz) ** 0.5 <= 98.5
    assert abs(act["rotation_vector_deg"][0]) <= 29.6
    assert "_clamped_from" in act

    unsafe_close = (
        "<action><stage>move_to</stage><observation_id>obs-1</observation_id>"
        "<role>right</role><delta_position_mm>0 0 -30</delta_position_mm>"
        "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
        "<gripper_command>close</gripper_command></action>"
    )
    with pytest.raises(ValueError, match="Never combine downward translation"):
        parse_lower_action_xml(unsafe_close, auto_clamp_move_to=True)

    # 2. Rescue plain <recovery_strategy>/<override_action> tags mixed after <parameter=...>.
    mixed_plain = (
        "<tool_call><function=diagnose_recovery>\n"
        "<parameter=diagnosis>Arm stalled on table.</diagnosis>\n"
        "<recovery_strategy>Lift +50 mm and re-center.</recovery_strategy>\n"
        "<override_action>safe_retreat</override_action>\n"
        "<anchor_pixel_uv>[300, 240]</anchor_pixel_uv>\n"
        "</function></tool_call>"
    )
    fn, params = parse_upper_xml_tool_call(
        mixed_plain, allowed_functions={"diagnose_recovery"}
    )
    assert fn == "diagnose_recovery"
    assert params["diagnosis"] == "Arm stalled on table."
    assert params["recovery_strategy"] == "Lift +50 mm and re-center."
    assert params["override_action"] == "safe_retreat"
    assert params["anchor_pixel_uv"] == "[300, 240]"

    # 3. Directive computes live relative delta_to_pregrasp_mm / xy_error_mm / delta_to_grasp_z_mm.
    env = MockRoboDojoEnv(task="stack_blocks")
    ctrl = DualSystemRunner(
        benchmark=env,
        lower_policy=lambda _m: {},
        upper_policy=None,
        config=DualSystemConfig(),
        episode_id="stack_blocks--run1",
        instruction="Stack blocks.",
        output_dir=tmp_path / "rel_delta",
    )
    ctrl.plan = EpisodePlan(
        subgoals=[Subgoal(id="sg_1", summary="Grasp cube", target_cue="cube", assigned_arm="right")]
    )
    ctrl.grounded_anchor = {
        "recommended_pregrasp_xyz_mm": [200.0, -50.0, 860.0],
        "recommended_grasp_z_mm": 790.0,
    }
    d = ctrl._build_directive_dict(
        tcp_summary={"right": {"xyz_mm": [160.0, -20.0, 900.0]}}
    )
    ga = d["grounded_anchor"]
    assert ga["active_arm_for_delta"] == "right"
    assert ga["delta_to_pregrasp_mm"] == [40.0, -30.0, -40.0]
    assert ga["xy_error_mm"] == 50.0
    assert ga["delta_to_grasp_z_mm"] == -110.0


def test_lower_json_protocol_parser_context_and_end_to_end(tmp_path: Path):
    from robodojo_dual.context import _extract_assistant_action
    from robodojo_dual.protocol import (
        format_lower_action_json,
        lower_system_prompt,
        parse_lower_action,
        parse_lower_action_json,
    )

    # 1. System prompt switches cleanly between XML and JSON modes.
    json_sys = lower_system_prompt("general_pickup--run1", lower_protocol="json")
    assert "EXACTLY ONE complete JSON object" in json_sys
    assert '"stage":"move_to"' in json_sys

    # 2. Parse Step-2279 JSON actions (with <think>, fenced JSON, extra horizon_ticks).
    move_json = (
        "<think>pitch top-down first</think>\n"
        '{"stage":"move_to","observation_id":"obs-1","role":"right",'
        '"delta_position_mm":[0,0,-25],"delta_rotation_vector_deg":[-30,0,0],'
        '"gripper_command":"hold","horizon_ticks":30}'
    )
    parsed = parse_lower_action(move_json, protocol="json")
    assert parsed["stage"] == "move_to"
    assert parsed["delta_mm"] == [0.0, 0.0, -25.0]
    assert parsed["rotation_vector_deg"] == [-30.0, 0.0, 0.0]
    roundtrip = json.loads(format_lower_action_json(parsed))
    assert roundtrip["stage"] == "move_to"
    assert roundtrip["delta_position_mm"] == [0.0, 0.0, -25.0]

    # Context serializer extracts JSON assistant actions for Block-2 rollovers.
    extracted = _extract_assistant_action({"role": "assistant", "content": move_json})
    assert extracted == {
        "stage": "move_to",
        "role": "right",
        "delta_mm": [0.0, 0.0, -25.0],
        "gripper": "hold",
    }

    # motion_traj, mark_point, bbox, move_toward_pixel, move_toward_start.
    traj_json = json.dumps(
        {
            "stage": "motion_traj",
            "schema_version": "interactive-keynodes-mm-rotvec-v1",
            "observation_id": "obs-1",
            "role": "left",
            "gripper_command": "hold",
            "knots": [
                {"tick": 0, "position_base_mm": [100, 0, 900], "rotation_vector_deg": [0, 0, 0]},
                {"tick": 1, "position_base_mm": [100, 0, 870], "rotation_vector_deg": [0, 0, 0]},
            ],
        }
    )
    traj = parse_lower_action_json(f"```json\n{traj_json}\n```")
    assert traj["stage"] == "motion_traj"
    assert len(traj["waypoints"]) == 2

    mp = parse_lower_action_json(
        '{"stage":"mark_point","observation_id":"obs-1","camera":"wrist","point_xy_px":[120,240]}'
    )
    assert mp == {
        "stage": "mark_point",
        "observation_id": "obs-1",
        "camera": "wrist",
        "pixel": [120, 240],
    }

    # Guardrails: finish forbidden, plunge rejected unless clamped, close+descend rejected.
    with pytest.raises(ValueError, match="Do not call finish"):
        parse_lower_action_json('{"stage":"finish","observation_id":"obs-1"}')
    with pytest.raises(ValueError, match="Unsafe downward move"):
        parse_lower_action_json(
            '{"stage":"move_to","observation_id":"obs-1","role":"right",'
            '"delta_position_mm":[0,0,-65],"delta_rotation_vector_deg":[0,0,0],"gripper_command":"hold"}'
        )
    clamped = parse_lower_action_json(
        '{"stage":"move_to","observation_id":"obs-1","role":"right",'
        '"delta_position_mm":[160,0,-80],"delta_rotation_vector_deg":[-45,0,0],"gripper_command":"hold"}',
        auto_clamp_move_to=True,
    )
    assert clamped["delta_mm"][2] >= -40.0
    assert "_clamped_from" in clamped

    # 3. End-to-end MockRoboDojoEnv dry-run in JSON mode + 5-image log-depth layout.
    rc = cli_main(
        [
            "--dry-run",
            "--lower-protocol",
            "json",
            "--include-log-depth",
            "--output-dir",
            str(tmp_path / "json_dry_run"),
        ]
    )
    assert rc == 0
    res = json.loads((tmp_path / "json_dry_run" / "RESULT.json").read_text(encoding="utf-8"))
    assert res["success"] is True
    assert res["reason"] == "native_success"





