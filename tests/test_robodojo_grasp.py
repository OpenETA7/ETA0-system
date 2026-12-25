from types import SimpleNamespace as NS
import numpy as np

from robodojo_dual.grasp import retry_pick, screen_grasp, top_down_pose
from robodojo_dual.supervisor import EpisodePlan, Subgoal
from robodojo_dual.adapter import plan_cartesian_knots, SubstepConfig


def test_ik_screen_skips_unreachable_place_and_never_moves():
    tried = []
    def check(role, poses):
        assert role == "left"
        tried.append(poses)
        return 5 if len(tried)==1 else len(poses)
    anchor = dict(target_face=dict(top_center_mm=[1,2,800]),recommended_grasp_z_mm=780.)
    yaw, probes = screen_grasp(NS(reachable_prefix=check), "left", anchor, [90,11,820], 10)
    assert yaw == 100 and len(probes)==2 and probes[0]["reachable"]==5
    assert np.allclose(tried[1][-1][:3,3], [.09,.011,.82])
    assert np.isclose(np.linalg.det(tried[1][-1][:3,:3]),1.)


def test_reacquire_never_rewinds_verified_layers_or_switches_arms():
    pick = Subgoal("p","pick","cube","left",status="completed")
    place = Subgoal("q","place","tower","left","transport_and_place",status="active")
    plan = EpisodePlan([Subgoal("0","first","base",status="completed"),pick,place])
    trigger = NS(kind="placement_check",role="left")
    decision = NS(verdict="retry_current",target_verified="false",anchor_pixel_uv=None,anchor_bbox_xyxy=None)
    retries = {}
    def retry(opened=True):
        return retry_pick(plan, trigger, decision, {"gripper_open":{"left":opened}}, retries)
    assert retry() is None
    decision.anchor_pixel_uv=[101,102]
    assert retry(False) is None
    assert retry() is pick and place.status=="pending" and plan.active_index()==1
    assert pick.anchor_pixel_uv == [101,102]
    trigger.kind="grasp_check"
    trigger.role="right"
    assert retry() is None
    trigger.role="left"
    assert retry() is pick and retry() is None
    assert plan.subgoals[0].status=="completed"


def test_slow_transport_only_when_closed():
    pose=top_down_pose(0,[10,20,790])
    act=dict(stage="move_to",role="left",gripper="hold",delta_mm=[0,0,78],rotation_vector_deg=[0,0,0])
    def knots(grip,enabled):
        return plan_cartesian_knots(pose,act,current_g=grip,cfg=SubstepConfig(gentle_transport=enabled))[0]
    assert len(knots(1,True))==len(knots(1,False))
    assert len(knots(0,True))>len(knots(0,False))
    assert np.allclose(knots(0,True)[-1][0],knots(0,False)[-1][0])
