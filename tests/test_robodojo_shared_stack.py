"""Shared tabletop locations must be observed, selected, and cleared before switching hands."""
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image
import pytest

from robodojo_dual.shared_stack import chosen_site, clear_target, table_sites
from robodojo_dual.stack_step import compile_stack_step
from robodojo_dual.stack_geometry import Face


def start():
    poses = {}
    for role, x in [("left", -.3), ("right", .3)]:
        poses[role] = np.diag([-1.,1.,-1.,1.])
        poses[role][:3,3] = [x, -.16, .92]
    return poses


def observation(blocked=False):
    d = np.full((480,640), .75)
    if blocked:
        d[240:335,310:331] = .71
    cal = NS(image_size_wh=(640,480), reference_frame="world", observation_id="o",
             K_image_px=[[450,0,320],[0,450,240],[0,0,1]],
             T_reference_from_camera_optical=[[1,0,0,0],[0,-1,0,0],[0,0,-1,1.5],[0,0,0,1]])
    return NS(robot=NS(observation_id="o"), query_views={"external":NS(
        image=Image.new("RGB",(640,480)), depth=d, calibration=cal)})


def test_shared_space_rejects_obstructions_and_unselected_pixels():
    opts = table_sites(observation(), start())
    assert opts and all(abs(o.xy[0]) < 5 and o.z == 750 for o in opts)
    assert chosen_site(opts, [8,10], 35) is None
    assert chosen_site(opts, opts[0].uv, None) is None
    assert chosen_site(opts, opts[0].uv, 35).side == 35
    assert not table_sites(observation(True), start())


@pytest.mark.parametrize("role", ["left", "right"])
def test_withdraw_empty_hand_before_switching_arms(role):
    sg = NS(action_phase="approach_and_grasp", assigned_arm="left" if role=="right" else "right")
    state = {"tcp_poses":start(), "gripper_open":{role:True}}
    pose = state["tcp_poses"][role]
    pose[:3,3] = [0.,-.1,.84]
    support = Face((0.,-100.),815.,32.,(320,245),120)
    target = clear_target(sg,role,state,support,start())
    request = dict(role=role, pixel=[320,245], stage="clear_step", observation_id="o")
    with pytest.raises(ValueError):
        compile_stack_step(request,target,state,True,40)
    for i in range(6):
        target = clear_target(sg,role,state,support,start())
        if target is None:
            break
        a, kind = compile_stack_step(request,target,state,False,40)
        assert kind == ("withdraw_up" if i == 0 else "withdraw_side")
        assert a["gripper"] == "hold" and np.linalg.norm(a["delta_mm"]) <= 66.
        pose[:3,3] += np.array(a["delta_mm"])/1000
    assert target is None and abs(pose[0,3]) >= .183
    assert pose[0,3] * start()[role][0,3] > 0


def test_named_base_move_and_explicit_coordinate_required():
    from robodojo_dual.shared_stack import is_base_move
    goal = NS(action_phase="transport_and_place", id="sg_2", summary="base_move")
    assert not is_base_move(goal, False)
    assert is_base_move(goal, True)
    assert chosen_site(table_sites(observation(),start()), [301,234], 30) is None
    goal.summary = "Do not use base_move"
    assert not is_base_move(goal, True)
    goal.id = "base_move"
    assert is_base_move(goal, False)
    goal.action_phase = "approach_and_grasp"
    assert not is_base_move(goal, True)


def test_prompt_choice_depends_on_the_plan_and_not_the_layout_name():
    from robodojo_dual.shared_stack import simple_single_arm_plan
    phases = ["approach_and_grasp", "transport_and_place"] * 2
    goals = [NS(action_phase=p,id=str(i),summary="",assigned_arm="left") for i,p in enumerate(phases)]
    plan = NS(source="upper_vlm", subgoals=goals)
    assert simple_single_arm_plan(plan)
    goals[1].summary = "base_move"
    assert not simple_single_arm_plan(plan)
    goals[1].summary = ""
    goals[2].assigned_arm = "right"
    assert not simple_single_arm_plan(plan)
    goals.clear()
    assert not simple_single_arm_plan(plan)
