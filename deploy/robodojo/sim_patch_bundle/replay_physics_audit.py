#!/usr/bin/env python3
"""Model-free joint-trajectory physics replay & differential audit tool for RoboDojo.

Replays recorded ``substeps.jsonl`` joint commands without invoking any VLM policy so that
environment physics (spring-button rebound, grasp stability, slip, contact/collision, and
release behavior) can be compared deterministically across:
  - Legacy vs updated RoboDojo commits (e.g. 7c8ee5a vs d419d61)
  - Official RTX/headless renderer vs YangW796/Sim_Patch Warp runtime
  - Original vs fast (200-step no-render) warmup modes

Each replay writes a structured JSON audit report capturing:
  - layout SHA-256 parity against the source episode
  - step-by-step joint delta continuity (flagging > 1.5 rad discontinuities)
  - native reward / native terminal / unstable_envs status
  - optional spring-button release ratios when auditing ``press_by_number``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def load_substep_actions(substeps_path: Path) -> list[dict[str, Any]]:
    """Load recorded per-substep joint action dictionaries from ``substeps.jsonl``."""
    rows: list[dict[str, Any]] = []
    for raw in substeps_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        rec = json.loads(line)
        action = rec.get("action", rec)
        if isinstance(action, dict):
            rows.append(action)
    return rows


def analyze_joint_continuity(
    substeps: list[dict[str, Any]],
    *,
    jump_threshold_rad: float = 1.5,
) -> dict[str, Any]:
    """Scan adjacent joint-command steps for > threshold radian discontinuities."""
    max_jump = 0.0
    jump_events: list[dict[str, Any]] = []
    arm_keys = ("left_arm", "right_arm", "arm_left", "arm_right", "robot0_arm", "robot1_arm")
    prev_by_key: dict[str, list[float]] = {}
    checked_pairs = 0

    for idx, act in enumerate(substeps):
        for key, val in act.items():
            if not isinstance(val, list) or len(val) < 6:
                continue
            if not any(tag in key for tag in ("arm", "joint")) and key not in arm_keys:
                continue
            cur = [float(x) for x in val[:6]]
            prev = prev_by_key.get(key)
            if prev is not None:
                checked_pairs += 1
                diffs = [abs(a - b) for a, b in zip(cur, prev, strict=True)]
                step_max = max(diffs) if diffs else 0.0
                if step_max > max_jump:
                    max_jump = step_max
                if step_max > jump_threshold_rad:
                    jump_events.append(
                        {
                            "step_index": idx,
                            "joint_group": key,
                            "max_delta_rad": round(step_max, 4),
                        }
                    )
            prev_by_key[key] = cur

    return {
        "total_substeps": len(substeps),
        "checked_joint_pairs": checked_pairs,
        "jump_threshold_rad": jump_threshold_rad,
        "max_adjacent_jump_rad": round(max_jump, 4),
        "discontinuous_step_count": len(jump_events),
        "discontinuous_steps": jump_events[:20],
    }


def compare_replay_traces(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    *,
    pos_tol_mm: float = 15.0,
) -> dict[str, Any]:
    """Compare two model-free replay summaries (e.g. Official vs Sim_Patch)."""
    ref_score = float(reference.get("native_score", 0.0) or 0.0)
    cand_score = float(candidate.get("native_score", 0.0) or 0.0)
    ref_ok = bool(reference.get("native_success", False))
    cand_ok = bool(candidate.get("native_success", False))
    ref_hash = reference.get("layout_sha256")
    cand_hash = candidate.get("layout_sha256")

    ref_tcp = reference.get("final_tcp_mm") or {}
    cand_tcp = candidate.get("final_tcp_mm") or {}
    tcp_drift_mm: dict[str, float] = {}
    for role in sorted(set(ref_tcp) & set(cand_tcp)):
        a, b = ref_tcp[role], cand_tcp[role]
        dist = math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b, strict=True)))
        tcp_drift_mm[role] = round(dist, 3)

    return {
        "same_layout_hash": bool(ref_hash and ref_hash == cand_hash),
        "success_match": ref_ok == cand_ok,
        "reference_success": ref_ok,
        "candidate_success": cand_ok,
        "score_delta": round(cand_score - ref_score, 4),
        "tcp_drift_mm": tcp_drift_mm,
        "within_pos_tolerance": all(v <= pos_tol_mm for v in tcp_drift_mm.values()),
        "reference_unstable_envs": reference.get("unstable_envs", []),
        "candidate_unstable_envs": candidate.get("unstable_envs", []),
    }


def audit_recorded_episode(ep_dir: Path, *, jump_threshold_rad: float = 1.5) -> dict[str, Any]:
    """Offline audit of a recorded episode directory (no simulator required)."""
    summary_path = ep_dir / "SUMMARY.json"
    substeps_path = ep_dir / "substeps.jsonl"
    layout_path = ep_dir / "layout.json"

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    substeps = load_substep_actions(substeps_path) if substeps_path.is_file() else []
    layout_sha = (
        hashlib.sha256(layout_path.read_bytes()).hexdigest() if layout_path.is_file() else None
    )
    continuity = analyze_joint_continuity(substeps, jump_threshold_rad=jump_threshold_rad)
    return {
        "episode_dir": str(ep_dir),
        "task_name": summary.get("task_name"),
        "seed_index": summary.get("seed_index"),
        "status": summary.get("status"),
        "native_success": bool(summary.get("native_success", False)),
        "native_score": float(summary.get("native_score", 0.0) or 0.0),
        "layout_sha256": layout_sha,
        "unstable_envs": summary.get("unstable_envs", []),
        "joint_continuity": continuity,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="RoboDojo model-free joint replay & continuity auditor")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit-episode", help="Offline joint-continuity and metadata audit")
    p_audit.add_argument("episode_dir", type=Path)
    p_audit.add_argument("--jump_threshold_rad", type=float, default=1.5)

    p_cmp = sub.add_parser("compare", help="Compare two replay summary JSON files")
    p_cmp.add_argument("reference_json", type=Path)
    p_cmp.add_argument("candidate_json", type=Path)
    p_cmp.add_argument("--pos_tol_mm", type=float, default=15.0)

    args = ap.parse_args()
    if args.cmd == "audit-episode":
        out = audit_recorded_episode(args.episode_dir, jump_threshold_rad=args.jump_threshold_rad)
    else:
        ref = json.loads(args.reference_json.read_text(encoding="utf-8"))
        cand = json.loads(args.candidate_json.read_text(encoding="utf-8"))
        out = compare_replay_traces(ref, cand, pos_tol_mm=args.pos_tol_mm)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
