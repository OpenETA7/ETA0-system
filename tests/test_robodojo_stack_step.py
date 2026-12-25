"""Test single, measured steps under the same physical checks as live execution."""
import json

import numpy as np
import pytest

from robodojo_dual.adapter import SubstepConfig, plan_cartesian_knots, validate_physical_action
from robodojo_dual.config import DualSystemConfig
from robodojo_dual.protocol import parse_lower_action, summarize_tcp_mm, enforce_runtime_guardrails
from robodojo_dual.stack_step import compile_stack_step


def target(stage, pixel=(277,209)):
    return dict(stage=stage, role="left", point_xy_px=pixel, top_z_mm=799.5,
                target_tcp_mm=[-125., -50., 783.5 if stage=="pick_step" else 820.])


def request(stage):
    return json.dumps(dict(stage=stage, role="left", point_xy_px=[277,209], observation_id="o"))


@pytest.mark.parametrize("stage",["pick_step","place_step"])
def test_stack_tool_requires_correct_phase_arm_and_target(stage):
    with pytest.raises(ValueError):
        parse_lower_action(request(stage),protocol="json")
    act=parse_lower_action(request(stage),protocol="json",allow_stack_step=True)
    for invalid in (None,target(stage,(310,209)),dict(target(stage),role="right")):
        with pytest.raises(ValueError):
            compile_stack_step(act,invalid,{},False,40)


@pytest.mark.parametrize("stage",["pick_step","place_step"])
def test_each_macro_checked_and_never_open_or_close_before_target(stage):
    act=parse_lower_action(request(stage),protocol="json",allow_stack_step=True)
    g=target(stage)
    picking=stage=="pick_step"
    pose=np.eye(4)
    pose[:3,:3]=[[-1,0,0],[0,0,1],[0,1,0]] if picking else np.diag([-1,1,-1])
    pose[:3,3]=[-.315,-.213,.917]
    hand=float(picking)
    transitions=0
    for i in range(20):
        state={"tcp_poses":{"left":pose.tolist()},"gripper_open":{"left":hand>.5}}
        a,mode=compile_stack_step(act,g,state,hand<.5,40)
        validate_physical_action(a,expected_obs_id="o",cfg=SubstepConfig())
        enforce_runtime_guardrails(a,tcp_summary=summarize_tcp_mm(state),
                                   config=DualSystemConfig(),must_be_top_down=True)
        if a["gripper"]!="hold":
            transitions+=1
            assert np.linalg.norm(pose[:3,3]*1000-g["target_tcp_mm"]) < 3.
            assert not any(a["delta_mm"])
            assert a["gripper"]==("close" if picking else "open")
        knots,stop=plan_cartesian_knots(pose,a,current_g=hand,cfg=SubstepConfig())
        assert knots and not stop
        pose,hand=knots[-1]
        if mode=="lift_checked":
            break
    assert transitions==1 and mode=="lift_checked" and pose[2,3]>.844


def test_focus_retains_inspection_and_unmeasured_fallback():
    from robodojo_dual.stack_step import tool_hint
    assert "move_to" in tool_hint(None)
    for stage in ("pick_step", "place_step"):
        hint = tool_hint(target(stage))
        assert stage in hint and "mark_point" in hint and "move_to" not in hint


def test_checked_yaw_step_when_above_rotated_cube():
    act=parse_lower_action(request("pick_step"),protocol="json",allow_stack_step=True)
    g=dict(target("pick_step"),square_yaw_deg=-39.)
    pose=np.diag([-1.,1.,-1.,1.])
    pose[:3,3]=[-.125,-.050,.880]
    state={"tcp_poses":{"left":pose},"gripper_open":{"left":True}}
    for angle in (-27,-12):
        a,mode=compile_stack_step(act,g,state,False,40)
        assert mode=="align_jaws" and a["rotation_vector_deg"]==[0.,0.,angle]
        assert a["gripper"]=="hold" and a["delta_mm"][2]==0
        knots,stop=plan_cartesian_knots(pose,a,current_g=1.,cfg=SubstepConfig())
        assert not stop
        pose=knots[-1][0]
        state["tcp_poses"]["left"]=pose
    _,mode=compile_stack_step(act,g,state,False,40)
    assert mode=="approach"


def test_long_reach_stays_checked_and_near_vertical():
    from robodojo_dual.stack_step import reach_hint
    pose=np.eye(4)
    pose[:3,:3]=[[-1,0,0],[0,0,1],[0,1,0]]
    pose[:3,3]=[-.300,-.207,.922]
    starts={"left":pose.copy()}
    assert "reach_direction" not in reach_hint(target("place_step"), starts)
    close=dict(target("pick_step"),target_tcp_mm=[-275.,-120.,782.])
    assert reach_hint(close,starts) is close
    g=reach_hint(dict(target("pick_step"),target_tcp_mm=[0.,-20.,782.]),starts)
    act=parse_lower_action(request("pick_step"),protocol="json",allow_stack_step=True)
    seen=[]
    for _ in range(24):
        state={"tcp_poses":{"left":pose},"gripper_open":{"left":True}}
        a,mode=compile_stack_step(act,g,state,False,40)
        validate_physical_action(a,expected_obs_id="o",cfg=SubstepConfig())
        enforce_runtime_guardrails(a,tcp_summary=summarize_tcp_mm(state),
                                   config=DualSystemConfig(),must_be_top_down=True)
        seen.append(mode)
        if mode=="close":
            break
        knots,stop=plan_cartesian_knots(pose,a,current_g=1.,cfg=SubstepConfig())
        assert knots and not stop
        pose=knots[-1][0]
    assert "lower_reach" in seen and seen[-1]=="close"
    assert 5. < np.rad2deg(np.arccos(-pose[2,2])) < 10.
    assert np.linalg.norm(pose[:3,3]*1000 - g["target_tcp_mm"]) < 3.
