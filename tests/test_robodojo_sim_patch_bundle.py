"""Unit tests for the reproducible RoboDojo Sim_Patch bundle and model-free replay auditor."""

from __future__ import annotations

import importlib.util
import json
import py_compile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = REPO_ROOT / "deploy" / "robodojo" / "sim_patch_bundle"


def _load_replay_module():
    spec = importlib.util.spec_from_file_location(
        "replay_physics_audit", BUNDLE_DIR / "replay_physics_audit.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_upstream_pins_and_manifests():
    pins = json.loads((BUNDLE_DIR / "UPSTREAM_PINS.json").read_text(encoding="utf-8"))
    assert pins["upstreams"]["robodojo"]["commit"] == "d419d611ff7c5541be986c43e63420fa70e792c8"
    assert pins["upstreams"]["sim_patch"]["commit"] == "cb96c8820a061cd838ee9631936bb4226f12435c"
    assert (
        pins["upstreams"]["robodojo_assets_hf"]["commit"]
        == "7289160159f99f9a65d3dc56921b053e14676326"
    )

    home42 = json.loads((BUNDLE_DIR / "home42.json").read_text(encoding="utf-8"))
    layouts = json.loads((BUNDLE_DIR / "layouts.json").read_text(encoding="utf-8"))
    assert len(home42) == 42
    assert len(layouts) == 42


def test_bundle_python_scripts_compile():
    for name in (
        "dispatch.py",
        "yicloud_simpatch_worker.py",
        "monitor.py",
        "final_audit.py",
        "replay_physics_audit.py",
    ):
        py_compile.compile(str(BUNDLE_DIR / name), doraise=True)


def test_replay_auditor_detects_joint_jump_and_compares_traces(tmp_path: Path):
    mod = _load_replay_module()

    substeps = [
        {"left_arm": [0.0, 0.1, 0.2, 0.0, 0.0, 0.0]},
        {"left_arm": [0.05, 0.12, 0.22, 0.01, 0.0, 0.0]},
        {"left_arm": [0.05, 0.12, 7.426, 0.01, 0.0, 0.0]},  # 7.206 rad jump!
    ]
    cont = mod.analyze_joint_continuity(substeps, jump_threshold_rad=1.5)
    assert cont["checked_joint_pairs"] == 2
    assert cont["discontinuous_step_count"] == 1
    assert cont["max_adjacent_jump_rad"] > 7.2

    ep_dir = tmp_path / "ep_pack_objects_into_box_s0"
    ep_dir.mkdir()
    (ep_dir / "SUMMARY.json").write_text(
        json.dumps(
            {
                "task_name": "pack_objects_into_box",
                "seed_index": 0,
                "status": "ok",
                "native_success": False,
                "native_score": 0.0,
                "unstable_envs": [],
            }
        )
    )
    (ep_dir / "layout.json").write_text('{"seed": 0}')
    (ep_dir / "substeps.jsonl").write_text("\n".join(json.dumps({"action": a}) for a in substeps) + "\n")
    audit = mod.audit_recorded_episode(ep_dir)
    assert audit["layout_sha256"]
    assert audit["joint_continuity"]["discontinuous_step_count"] == 1

    cmp_res = mod.compare_replay_traces(
        {
            "layout_sha256": audit["layout_sha256"],
            "native_success": True,
            "native_score": 100.0,
            "final_tcp_mm": {"right": [300.0, -100.0, 820.0]},
        },
        {
            "layout_sha256": audit["layout_sha256"],
            "native_success": True,
            "native_score": 100.0,
            "final_tcp_mm": {"right": [302.0, -101.0, 821.0]},
        },
    )
    assert cmp_res["same_layout_hash"] is True
    assert cmp_res["success_match"] is True
    assert cmp_res["within_pos_tolerance"] is True
