"""Opt-in post-release motion, benchmark compatibility and archived failure counts."""

from __future__ import annotations

import hashlib
import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_physical_release_audit import _make_fake_adapter

from eta0.physical_release_audit import (
    AUDIT_SCHEMA,
    CONTACT_FAILURE,
    run_mujoco_release_audit,
    run_physical_release_audit,
    run_post_release_retract_diagnostic,
)
from research.config import ResearchConfig, load_research_config
from research.paper_stats import ARM0, ARM2B, CONTEXT_ARMS, REPORTS
from scripts.analyze_grazing_failures import analyze_grazing_failures

_ANGULAR_FAILURE = "target_angular_velocity_exceeded"
_PREDICATE_FAILURE = "native_predicate_failed_after_release"


def _retractable_adapter(
    monkeypatch,
    *,
    frame="site",
    predicate_drops=False,
    grazing=True,
    moving_before=False,
    moving_after=False,
    max_joint_travel=1.0,
    lift_scale=0.4,
):
    adapter, sim = _make_fake_adapter()
    sim.model.jnt_limited = np.ones(sim.model.njnt, dtype=bool)
    sim.model.jnt_range = np.array([[-3.0, 3.0]] * sim.model.njnt)
    q_start = sim.data.qpos[:7].copy()
    sim.model.jnt_range[0, 1] = q_start[0] + max_joint_travel
    adapter.env.robots[0].eef_site_id = 0
    sim.data.site_xpos = np.zeros((1, 3))
    sim.data.xpos = np.zeros((sim.model.nbody, 3))
    sim.joint_targets = []
    sim.gripper_commands = []
    sim.jacobian_calls = 0
    fake_step = sim.step

    def position(q):
        # Test a world-frame Jacobian with a known lift axis and two cross-coupled joints.
        dq = q - q_start
        return np.array([dq[1] + dq[2], dq[3], 0.5 + lift_scale * dq[0]])

    def separation():
        return sim.data.site_xpos[0, 2] - 0.5

    def forward():
        wrist = position(sim.data.qpos[:7])
        sim.data.site_xpos[0] = wrist
        sim.data.xpos[3] = wrist
        in_contact = grazing and sim.steps > 0 and separation() < 0.012
        sim.data.contact = [SimpleNamespace(geom1=1, geom2=2)] if in_contact else []
        sim.data.ncon = len(sim.data.contact)
        moving = moving_after if separation() >= 0.012 else moving_before
        sim.data.qvel[12] = 0.08 if moving else 0.0

    def step():
        q = sim.data.qpos[:7]
        qvel = sim.data.qvel[:7]
        torque = sim.data.ctrl[:7] - sim.data.qfrc_bias[:7]
        # Recover the commanded reference from the PD torque and integrate a unit-inertia arm.
        sim.joint_targets.append(q + (torque + 30.0 * qvel) / 300.0)
        sim.gripper_commands.append(sim.data.ctrl[7:9].copy())
        qvel += torque * 0.002
        q += qvel * 0.002
        fake_step()

    def jacobian(model, data, translational, rotational, frame_id):
        assert model is sim.model and data is sim.data
        assert frame_id == (0 if frame == "site" else 3)
        sim.jacobian_calls += 1
        epsilon = 1e-6
        for i, dq in enumerate(epsilon * np.eye(7)):
            q = data.qpos[:7]
            translational[:, i] = (position(q + dq) - position(q - dq)) / (2 * epsilon)
        rotational[0, 4] = 1.0

    api_name = "mj_jacSite" if frame == "site" else "mj_jacBody"
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(**{api_name: jacobian}))
    sim.forward = forward
    sim.step = step
    adapter.env.check_success = lambda: not (predicate_drops and separation() >= 0.012)
    return adapter, sim


def test_default_audit_preserves_v1_schema_and_state(monkeypatch):
    old_adapter, old_sim = _retractable_adapter(monkeypatch)
    legacy = run_mujoco_release_audit(old_adapter)
    adapter, sim = _retractable_adapter(monkeypatch)
    explicit_off = run_physical_release_audit(
        adapter, enable_retract_diagnostic=False, retract_z_m=0.03
    )
    expected = {
        "schema_version": AUDIT_SCHEMA,
        "status": "audited",
        "strict_release_pass": False,
        "hold_seconds": 1.5,
        "substeps": 750,
        "timestep_s": 0.002,
        "kp": 300.0,
        "kd": 30.0,
        "open_target_m": 0.04,
        "predicate_before": True,
        "predicate_after": True,
        "openness_before": 0.25,
        "openness_after": 1.0,
        "gripper_width_before_mm": 20.0,
        "gripper_width_after_mm": 80.0,
        "contact_before": 0,
        "contact_after": 1,
        "contact_pairs_after": [
            {
                "robot_geom": "gripper0_left_finger",
                "robot_body": "gripper0_eef",
                "target_geom": "bowl_1_geom",
                "target_body": "bowl_1_main",
            }
        ],
        "max_lin_vel_mps": 0.0,
        "max_ang_vel_radps": 0.0,
        "fastest_target_body": None,
        "failure_reasons": [CONTACT_FAILURE],
    }
    assert legacy == explicit_off == expected
    assert sim.steps == old_sim.steps == 750
    assert sim.jacobian_calls == 0
    np.testing.assert_array_equal(sim.data.qpos, old_sim.data.qpos)
    np.testing.assert_array_equal(sim.data.ctrl, old_sim.data.ctrl)


@pytest.mark.parametrize("frame", ["site", "body"])
def test_pure_grazing_recovery_preserves_standard_result(monkeypatch, frame):
    adapter, sim = _retractable_adapter(monkeypatch, frame=frame)
    audit = run_physical_release_audit(adapter)
    original = deepcopy(audit)
    diagnostic = run_post_release_retract_diagnostic(adapter, audit)
    assert audit == original
    assert audit["strict_release_pass"] is False
    assert diagnostic == {
        "status": "audited",
        "retract_z_m": 0.03,
        "achieved_retract_z_m": pytest.approx(0.03, abs=0.0001),
        "retract_substeps": 250,
        "settle_substeps": 250,
        "openness_after_retract": 1.0,
        "contact_before_retract": 1,
        "contact_after_retract": 0,
        "max_lin_vel_after_retract": 0.0,
        "max_ang_vel_after_retract": 0.0,
        "predicate_after_retract": True,
        "retract_release_pass": True,
        "recovered_from_grazing": True,
    }
    assert sim.steps == 1250 and sim.jacobian_calls == 250
    np.testing.assert_array_equal(sim.gripper_commands, np.tile([0.04, -0.04], (1250, 1)))


@pytest.mark.parametrize(
    "scenario, passed, predicate, angular_velocity",
    [
        ({"predicate_drops": True}, False, False, 0.0),
        ({"moving_after": True}, False, True, 0.08),
        ({"moving_before": True}, True, True, 0.0),
    ],
)
def test_retract_does_not_count_instability_as_grazing_recovery(
    monkeypatch, scenario, passed, predicate, angular_velocity
):
    adapter, _ = _retractable_adapter(monkeypatch, **scenario)
    audit = run_physical_release_audit(adapter, enable_retract_diagnostic=True)
    assert audit["strict_release_pass"] is False
    assert audit["predicate_after"] is True and audit["contact_after"] == 1
    diagnostic = audit["retract_diagnostic"]
    assert diagnostic["contact_after_retract"] == 0
    assert diagnostic["predicate_after_retract"] is predicate
    assert diagnostic["max_ang_vel_after_retract"] == angular_velocity
    assert diagnostic["retract_release_pass"] is passed
    assert diagnostic["recovered_from_grazing"] is False


def test_passing_audit_never_runs_the_retract(monkeypatch):
    adapter, sim = _retractable_adapter(monkeypatch, grazing=False)
    audit = run_physical_release_audit(adapter, enable_retract_diagnostic=True)
    assert audit["strict_release_pass"] is True
    assert audit["retract_diagnostic"] == {"status": "skipped_already_passed"}
    assert sim.steps == 750 and sim.jacobian_calls == 0


def test_predicate_drop_at_standard_endpoint_never_runs_the_retract():
    adapter, sim = _make_fake_adapter(contacts_after=[(1, 2)], predicate_after=False)
    audit = run_physical_release_audit(adapter, enable_retract_diagnostic=True)
    assert audit["strict_release_pass"] is False
    assert audit["retract_diagnostic"] == {"status": "skipped_ineligible_failure"}
    assert sim.steps == 750


@pytest.mark.parametrize("mujoco_module", [None, SimpleNamespace()])
def test_retract_skips_cleanly_when_jacobian_is_unavailable(monkeypatch, mujoco_module):
    monkeypatch.setitem(sys.modules, "mujoco", mujoco_module)
    adapter, sim = _make_fake_adapter(contacts_after=[(1, 2)])
    audit = run_physical_release_audit(adapter, enable_retract_diagnostic=True)
    assert audit["strict_release_pass"] is False
    diagnostic = audit["retract_diagnostic"]
    assert diagnostic["status"] == "skipped_no_jacobian"
    assert diagnostic["retract_substeps"] == diagnostic["settle_substeps"] == 0
    assert diagnostic["retract_release_pass"] is None
    assert sim.steps == 750


def test_jacobian_error_leaves_standard_audit_intact(monkeypatch):
    adapter, sim = _retractable_adapter(monkeypatch)

    def bad_jacobian(model, data, jacp, jacr, frame_id):
        jacp[2, 0] = np.nan

    monkeypatch.setattr(sys.modules["mujoco"], "mj_jacSite", bad_jacobian)
    audit = run_physical_release_audit(adapter, enable_retract_diagnostic=True)
    assert audit["status"] == "audited" and audit["strict_release_pass"] is False
    assert audit["retract_diagnostic"]["status"] == "error"
    assert audit["retract_diagnostic"]["retract_substeps"] == 0
    assert sim.steps == 750


def test_retract_ramp_has_smooth_endpoints_and_constant_settle_target(monkeypatch):
    adapter, sim = _retractable_adapter(monkeypatch)
    initial = sim.data.qpos[:7].copy()
    run_physical_release_audit(adapter, enable_retract_diagnostic=True, retract_z_m=0.02)
    targets = np.array(sim.joint_targets[750:])
    ramp = np.vstack((initial, targets[:250]))
    deltas = np.diff(ramp, axis=0)
    assert np.all(deltas[:, 0] > 0)
    assert np.abs(deltas).max() <= 0.002
    assert deltas[[0, -1], 0].max() < 0.001 * deltas[:, 0].max()
    assert ramp[-1, 0] - initial[0] == pytest.approx(0.02 / 0.4, abs=0.0001)
    np.testing.assert_allclose(targets[250:], np.tile(ramp[-1], (250, 1)), atol=1e-12)
    np.testing.assert_allclose(ramp[:, 1:], np.tile(initial[1:], (251, 1)))


def test_retract_clamps_joint_limit_and_maximum_increment(monkeypatch):
    adapter, sim = _retractable_adapter(monkeypatch, max_joint_travel=0.2, lift_scale=0.04)
    initial = sim.data.qpos[:7].copy()
    audit = run_physical_release_audit(adapter, enable_retract_diagnostic=True)
    targets = np.vstack((initial, sim.joint_targets[750:]))
    max_delta = np.abs(np.diff(targets, axis=0)).max()
    assert max_delta == pytest.approx(0.002)
    assert targets[:, 0].max() <= sim.model.jnt_range[0, 1] + 1e-12
    assert targets[-1, 0] == pytest.approx(sim.model.jnt_range[0, 1])
    assert audit["retract_diagnostic"]["contact_after_retract"] == 1
    assert audit["retract_diagnostic"]["recovered_from_grazing"] is False


def test_research_config_loads_legacy_json_and_requires_boolean_opt_in(tmp_path):
    path = tmp_path / "research.json"
    legacy = b'{"arm_name":"archived","routing_mode":"always_direct","rescue_mode":"off"}'
    path.write_bytes(legacy)
    config = load_research_config(path)
    assert config.post_placement_retract_diagnostic is False
    assert config.to_record()["config_sha256"] == hashlib.sha256(legacy).hexdigest()
    assert "post_placement_retract_diagnostic" not in ResearchConfig().to_record()
    path.write_text('{"post_placement_retract_diagnostic":true}')
    assert load_research_config(path).to_record()["post_placement_retract_diagnostic"] is True
    path.write_text('{"post_placement_retract_diagnostic":"false"}')
    with pytest.raises(ValueError, match="must be a boolean"):
        load_research_config(path)


@pytest.mark.parametrize("enabled", [False, True])
def test_research_cli_writes_retract_only_with_config_opt_in(tmp_path, monkeypatch, enabled):
    from eta0 import run as eta0_run
    from examples.dry_run import FakeRobot, fake_policy

    adapter, sim = _retractable_adapter(monkeypatch)

    class Robot(FakeRobot):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.instruction = "Place the bowl"
            self.meta = {}
            self.env, self.p = adapter.env, adapter.p

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "eta0.rollout_libero_minimal",
        SimpleNamespace(ACTION_PROMPT="Use fake_step.", LiberoAdapter=Robot),
    )
    monkeypatch.setattr(eta0_run.ChatEndpoint, "count", lambda *a: 100)
    monkeypatch.setattr(
        eta0_run.ChatEndpoint, "post", lambda self, url, payload: fake_policy(payload["messages"])
    )
    monkeypatch.delenv("ETA0_LIBERO_ROOT", raising=False)
    client = tmp_path / "client.json"
    client.write_text('{"base_url":"unused","model":"27b","api_key":""}')
    config_path = tmp_path / "research.json"
    config = {"routing_mode": "always_direct", "rescue_mode": "off"}
    if enabled:
        config["post_placement_retract_diagnostic"] = True
    config_path.write_text(json.dumps(config))
    output = tmp_path / "episode"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eta0-run",
            "--mode",
            "research-v2",
            "--research-config",
            str(config_path),
            "--task",
            "0",
            "--initial-index",
            "0",
            "--executor-client",
            str(client),
            "--output",
            str(output),
            "--instruction-mode",
            "original",
            "--no-completion-query",
        ],
    )

    eta0_run.main()
    result = json.loads((output / "rollout/RESULT.json").read_text())
    assert result["success"] is True and result["actions"] == 1
    audit = result["release_audit"]
    assert audit["strict_release_pass"] is False
    assert ("retract_diagnostic" in audit) is enabled
    if enabled:
        assert audit["retract_diagnostic"]["recovered_from_grazing"] is True
    assert sim.steps == (1250 if enabled else 750)


def test_analyze_grazing_failures_counts_archived_reports(tmp_path):
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    outputs = tmp_path / "outputs"
    cases = [
        {"case_id": f"case{i}", "category": "control", "suite": "libero_goal", "task_id": i}
        for i in range(2)
    ]
    raw = json.dumps({"cases": cases}).encode()
    (manifests / "fixture.json").write_bytes(raw)
    specs = {
        "p1_1234": {ARM0: [[CONTACT_FAILURE], None], ARM2B: [[_ANGULAR_FAILURE], []]},
        "p1_2027": {ARM0: [[], None], ARM2B: [[CONTACT_FAILURE, _ANGULAR_FAILURE], None]},
        "p2": {
            CONTEXT_ARMS["legacy"]: [None, [_PREDICATE_FAILURE]],
            CONTEXT_ARMS["prefix_stable"]: [[], []],
            CONTEXT_ARMS["stage_c"]: [[], []],
        },
    }

    def result_for(arm, reasons):
        return {
            "schema_version": "research-v2-result-v1",
            "arm_name": arm,
            "initial_external_rgb_sha256": "shared",
            "elapsed_s": 1.0,
            "actions": 1,
            "success": reasons is not None,
            "release_audit": {
                "schema_version": AUDIT_SCHEMA,
                "status": "audited",
                "hold_seconds": 1.5,
                "strict_release_pass": not reasons,
                "failure_reasons": reasons,
                "predicate_after": _PREDICATE_FAILURE not in (reasons or []),
                "retract_diagnostic": {"retract_release_pass": True},
            },
        }

    for key, arms in specs.items():
        report = {
            "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "arms": list(arms),
            "summary": {
                arm: {"total_cases": 2, "completed": 2, "successes": sum(r is not None for r in rs)}
                for arm, rs in arms.items()
            },
            "cases": [
                {
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "arms": {arm: result_for(arm, rs[i]) for arm, rs in arms.items()},
                }
                for i, case in enumerate(cases)
            ],
        }
        path = outputs / REPORTS[key][0] / "pilot-report.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(report))

    analysis = analyze_grazing_failures(outputs, manifests)
    overall = analysis["overall"]
    assert overall["native_positives"] == 10
    assert overall["strict_failures"] == 4
    assert overall["contact_failures"] == 2
    assert overall["pure_grazing"] == overall["mixed_contact_failures"] == 1
    assert overall["velocity_failures"] == 2 and overall["pure_velocity"] == 1
    assert overall["predicate_drops"] == 1
    assert len(overall["failure_combinations"]) == 4
    assert [task["strict_failures"] for task in analysis["by_task"]] == [3, 1]
    assert analysis["by_arm"][ARM0]["pure_grazing"] == 1
    assert analysis["by_arm"][ARM2B]["mixed_contact_failures"] == 1
    assert sum(row["strict_failures"] for row in analysis["by_task_and_arm"]) == 4
