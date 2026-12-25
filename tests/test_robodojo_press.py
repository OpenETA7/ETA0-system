"""Press primitive regressions. Simulated work is never credited as a Native success."""
from dataclasses import replace
import json
import numpy as np
import pytest

from robodojo_dual.cli import MockRoboDojoEnv
from robodojo_dual.config import DualSystemConfig
from robodojo_dual.controller import DualSystemRunner
from robodojo_dual.press import Button
from robodojo_dual.protocol import parse_lower_action


def request(role="right", pixel=(100, 200)):
    return json.dumps(dict(stage="press_step", role=role, observation_id="obs", point_xy_px=pixel))


def state(z, opened=False, x=0):
    matrix = np.diag([-1., 1., -1., 1.])
    matrix[0, 3], matrix[2, 3] = x/1000, z/1000
    return {"tcp_poses": {"right": matrix.tolist()}, "gripper_open": {"right": opened}}


def receipt(n):
    return {"steps": [{"receipt": {"substeps_executed": n, "reached_target": n > 0}}]}


def test_press_requires_opt_in_and_correct_target():
    with pytest.raises(ValueError):
        parse_lower_action(request(), protocol="json")
    cap = Button("right", (100, 200), (0, 0, 800), 3)
    for bad in (request(role="left"), request(pixel=(140, 200))):
        action = parse_lower_action(bad, protocol="json", allow_press_step=True)
        with pytest.raises(ValueError):
            cap.compile(action, state(870), 40)


def test_no_count_for_failed_motion_or_open_jaws():
    cap = Button("right", (100, 200), (0, 0, 800), 3)
    for s in (state(803, True), state(803, x=15), state(822)):
        assert not cap.observe(s, receipt(1))
    assert not cap.observe(state(803), receipt(0))
    assert not cap.down
    assert cap.observe(state(803), receipt(1)) == "estimated_contact"
    assert not cap.observe(state(805), receipt(1))
    assert not cap.observe(state(830), receipt(0))
    assert not cap.observe(state(812), receipt(2))
    assert cap.observe(state(830), receipt(2)) == "estimated_release"
    assert not cap.observe(state(830), receipt(2))
    assert cap.cycles == 1


def test_one_checked_step_at_a_time():
    cap = Button("right", (100, 200), (0, 0, 800), 2)
    req = parse_lower_action(request(), protocol="json", allow_press_step=True)
    for s, expected in [(state(810, x=50), "clear"), (state(875, True), "close_empty"),
                        (state(885, x=100), "center"), (state(902), "approach"),
                        (state(828), "stroke")]:
        act, mode = cap.compile(req, s, 30)
        assert mode == expected
        assert act["delta_mm"][2] >= -30 and np.linalg.norm(act["delta_mm"]) <= 98.
        assert act["gripper"] == "hold" or act["delta_mm"] == [0, 0, 0]


@pytest.mark.parametrize("focus", [False, True])
def test_two_press_groups_model_invoked_no_unearned_success(tmp_path, focus):
    class Env(MockRoboDojoEnv):
        def execute(self, action):
            feedback = super().execute(action)
            for step in feedback["steps"]:
                step["receipt"].update(native_score=23.5, native_success=False, native_terminal=False)
                step["receipt"]["substeps_executed"] = int(step["receipt"].get("reached_target", False))
            return feedback

        def observe(self):
            obs = super().observe()
            if not self.gripper_open["right"] and self.poses["right"][2, 3] < .807:
                u, v = self.target_external_pixel()
                obs.query_views["external"].depth[v-14:v+14, u-18:u+18] += .008
            return obs

    env = Env(task="press_by_number", target_xyz_m=(0.12, -0.04, 0.80), table_z_m=0.765)
    u, v = env.target_external_pixel()
    def reply(text):
        return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}

    def upper(messages):
        assert "repeat_count" in messages[0]["content"]
        groups = "".join(f"""<subgoal><summary>press cap</summary><assigned_arm>right</assigned_arm>
<action_phase>insert_or_press</action_phase><anchor_pixel_uv>{u} {v}</anchor_pixel_uv>
<repeat_count>{n}</repeat_count></subgoal>""" for n in (2, 1))
        return reply(f"<tool_call><function=submit_plan><parameter=subgoals>{groups}</parameter></function></tool_call>")

    def lower(messages):
        assert "press_step" in messages[0]["content"]
        if focus:
            assert "button tool" in messages[0]["content"]
            assert "RETURN-TO-ORIGIN REQUIREMENT:" in messages[0]["content"]
            if "press_ledger" in str(messages[-1]["content"]):
                assert any('"press_ledger"' in part.get("text","") for part in messages[-1]["content"])
        assert all(k not in str(messages) for k in ("native_score", "native_terminal", "native_success"))
        content = str(messages[-1]["content"])
        if "press_ledger" in content:
            return reply(request(pixel=(u, v)).replace('"obs"', json.dumps(env.observation_id)))
        return reply(json.dumps(dict(stage="move_toward_start", observation_id=env.observation_id,
                                     role="right", max_step_mm=90, max_rotation_deg=25)))

    config = DualSystemConfig(mode="event_dual", lower_protocol="json", enable_press_step=True,
                              enable_motion_refinement=True, focus_press_prompt=focus, max_lower_calls=20, max_actions=35,
                              enable_auto_return_to_origin_override=True)
    class Runner(DualSystemRunner):
        def _maybe_run_auto_return_home(self, *args):
            if focus and not self.resume_home and not getattr(self, "limited", False):
                self.limited = True
                # Reproduce the first budget boundary mid-home. The staged
                # runner increases it on the subsequent loop iteration.
                self.budget.config = replace(config, max_actions=self.budget.physical_macros + 1)
                try:
                    return super()._maybe_run_auto_return_home(*args)
                finally:
                    self.budget.config = config
            return super()._maybe_run_auto_return_home(*args)

    runner = Runner(benchmark=env, lower_policy=lower, upper_policy=upper, config=config,
                              episode_id="press_by_number--test", instruction="Press the buttons.",
                              output_dir=tmp_path)
    result = runner.run()
    assert not result.success
    events = [json.loads(s) for s in (tmp_path/"events.jsonl").read_text().splitlines()]
    assert not [e for e in events if e["event"] == "rejection"]
    assert any("native_score" in str(e) for e in events if e["event"] == "execution")
    assert [e["group"] for e in events if e["event"] == "press_edge"] == [0, 0, 0, 0, 1, 1]
    if focus:
        assert sum(e["event"] == "resume_home_after_budget" for e in events) == 1
        assert np.linalg.norm(env.start_poses["right"][:3, 3]-env.poses["right"][:3, 3]) < .008
    assert runner.return_to_origin_unlocked
    assert all(env.gripper_open.values())


def test_visible_stroke_overrides_tcp_and_requires_return_of_surface():
    cap = Button("right", (100, 200), (0, 0, 800), 3)
    assert not cap.observe(state(803), receipt(1), depression_mm=2.7)
    assert cap.observe(state(806.1), receipt(1), depression_mm=7.6) == "estimated_contact"
    assert not cap.observe(state(830), receipt(1), depression_mm=7.6)
    assert cap.observe(state(835), receipt(1), depression_mm=.3) == "estimated_release"
    assert cap.cycles == 1


def test_occlusion_is_not_observed_depression():
    env = MockRoboDojoEnv(task="press_by_number", target_xyz_m=(0.12, -0.04, .800),table_z_m=.765)
    obs = env.observe()
    cap = Button("right", env.target_external_pixel(), (120, -40, 800), 1)
    assert abs(cap.depression(obs)) < .1
    obs.query_views["external"].depth[:] = np.nan
    assert cap.depression(obs) is None


def test_spring_return_requires_observed_clearance_and_stays_at_target():
    from robodojo_dual.adapter import SubstepConfig, plan_cartesian_knots
    from robodojo_dual.protocol import enforce_runtime_guardrails, summarize_tcp_mm
    cap = Button("right", (100, 200), (0, 0, 800), 2, settle=True)
    req = parse_lower_action(request(), protocol="json", allow_press_step=True)
    assert cap.observe(state(803), receipt(1), 7.99) == "estimated_contact"
    cmd, mode = cap.compile(req, state(803), 40)
    assert mode == "lift" and cmd["stage"] == "motion_traj"
    enforce_runtime_guardrails(cmd, tcp_summary=summarize_tcp_mm(state(803)),
                               config=DualSystemConfig(), must_be_top_down=True)
    knots, stop = plan_cartesian_knots(np.asarray(state(803)["tcp_poses"]["right"]), cmd, current_g=0., cfg=SubstepConfig())
    assert not stop and len(knots) >= 7
    assert all(np.allclose(t[:2, 3], 0) and grip==0 for t,grip in knots)
    assert all(np.diff([t[2, 3] for t,grip in knots])>=0)
    assert not cap.observe(state(853),receipt(7),1.19)
    hold, mode = cap.compile(req,state(853),40)
    assert mode == "settle" and all(k["xyz_mm"] == [0,0,853] for k in hold["waypoints"])
    assert cap.observe(state(853),receipt(4),.15)=="estimated_release"
    assert cap.cycles==1 and not cap.down
