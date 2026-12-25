import json
from types import SimpleNamespace

import numpy as np
import pytest

from robodojo_dual.adapter import rotvec_deg_to_matrix
from robodojo_dual.config import DualSystemConfig, canonical_task_name
from robodojo_dual.protocol import (
    enforce_runtime_guardrails,
    lower_system_prompt,
    parse_lower_action,
    summarize_tcp_mm,
)
from robodojo_dual.refinement import NoProgress, matches_milestone, refine_motion

CFG = DualSystemConfig(enable_motion_refinement=True)


def pose(z=0.93):
    tcp = np.eye(4)
    tcp[:3, :3] = rotvec_deg_to_matrix([90, 0, 0])
    tcp[2, 3] = z
    return tcp


def request():
    return dict(stage="move_to", role="left", observation_id="o1", delta_mm=[50, 10, -30],
                rotation_vector_deg=[0, 0, 0], gripper="hold")


def test_pitch_is_measured_and_move_rechecked():
    tcp = pose()
    for _ in range(3):
        p = {"left": tcp.tolist()}
        cmd, why = refine_motion(request(), p, CFG, top_down=True, holding=False)
        assert why == "pitch_before_descent" and cmd["delta_mm"][2] == 0
        assert cmd["gripper"] == "hold" and np.linalg.norm(cmd["rotation_vector_deg"]) <= 30
        state = summarize_tcp_mm({"tcp_poses": p})
        enforce_runtime_guardrails(cmd, tcp_summary=state, config=CFG, must_be_top_down=True)
        with pytest.raises(ValueError, match="lock"):
            enforce_runtime_guardrails(cmd, tcp_summary=state, config=CFG, single_arm_lock="right")
        tcp[:3, :3] = rotvec_deg_to_matrix(cmd["rotation_vector_deg"]) @ tcp[:3, :3]
    assert tcp[2, 2] < -0.99


def test_low_arm_clears_before_pitch_and_no_automatic_load_rotation():
    p = {"left": pose(0.79)}
    cmd, reason = refine_motion(request(), p, CFG, top_down=True, holding=False)
    assert reason == "clear_before_pitch" and cmd["delta_mm"] == [0, 0, 35]
    assert refine_motion(request(), p, CFG, top_down=True, holding=True) == (request(), None)


def test_split_trajectory_leaves_no_pending_grip():
    content = json.dumps(dict(stage="motion_traj", role="left", observation_id="o1",
                              gripper_command="open", knots=[
        dict(tick=i, position_base_mm=[0, 0, z], rotation_vector_deg=[90, 0, 0])
        for i, z in enumerate([920, 820])]))
    with pytest.raises(ValueError, match="downward"):
        parse_lower_action(content, protocol="json")
    a = parse_lower_action(content, protocol="json", split_long_descent=True)
    assert a["_split"] and len(a["waypoints"]) == 1 and a["waypoints"][0]["gripper"] == "hold"


def test_milestone_is_phase_and_role_specific():
    sg = SimpleNamespace(action_phase="transport_and_place", assigned_arm="left")
    event = SimpleNamespace(kind="grasp_check", role="left")
    assert not matches_milestone(sg, event)
    event.kind = "placement_check"
    assert matches_milestone(sg, event)
    event.role = "right"
    assert not matches_milestone(sg, event)


def test_retreat_trigger_is_bounded_and_requires_zero_steps():
    seen = NoProgress()
    def fb(n):
        return {"steps":[{"receipt":{"stop":{"reason":"physical_contact_penetration_limit"},
                                      "substeps_executed":n}}]}
    assert not seen.record(fb(0))
    assert not seen.record(fb(1))
    assert [seen.record(fb(0)) for _ in range(8)] == [False,True]*3+[False,False]


def test_real_worker_routing():
    for suffix in ("", "--run3", "--arm3_event_dual_reset--s2"):
        ep = "plug_in_charger" + suffix
        assert canonical_task_name(ep) == "plug_in_charger"
        assert "RETURN-TO-ORIGIN REQUIREMENT:" in lower_system_prompt(ep)


def test_dont_sweep_the_released_layer_off_the_tower():
    from robodojo_dual.refinement import protect_release
    pose = np.eye(4)
    pose[2,3] = .855
    state = dict(gripper_open={"right":True}, tcp_poses={"right":pose})
    move = dict(stage="move_to", observation_id="o", role="right", delta_mm=[-96.,18.,-4.],
                rotation_vector_deg=[1.,3.,0.], gripper="hold")
    assert protect_release(move,state,None) is move
    for a in (move, dict(move,stage="motion_traj"), dict(move,stage="move_toward_pixel")):
        safe = protect_release(a,state,855.)
        assert safe["observation_id"] == "o" and safe["role"] == "right"
        assert safe["delta_mm"] == [0.,0.,50.] and safe["gripper"] == "hold"
        assert safe["rotation_vector_deg"] == [0.,0.,0.]
    already_up = dict(move,delta_mm=[0.,0.,60.],rotation_vector_deg=[0.,0.,0.])
    assert protect_release(already_up,state,855.) is already_up
    state["gripper_open"]["right"] = False
    assert protect_release(move,state,855.) is move


def test_post_release_guard_never_locks_out_an_alternative_after_ik_failure():
    from robodojo_dual.detectors import MilestoneDetector
    from robodojo_dual.config import DualSystemConfig
    m = MilestoneDetector(DualSystemConfig())
    def step(cmd, after):
        return m.record_execution(action=dict(stage="move_to",role="left",gripper=cmd),
            feedback={"steps":[{"receipt":{"substeps_executed":1}}]},
            tcp_before={"left":{"xyz_mm":[0.,0.,820.]}},tcp_after={"left":{"xyz_mm":[0.,0.,after]}})
    for _ in range(2):
        step("close",820.)
        step("open",820.)
        assert m.pending_release_z("left") == 820.
        m.mark_release_guarded("left")
        assert m.pending_release_z("left") is None
        assert step("hold",865.).kind=="placement_check"
