"""APC-preserving Dual-System Controller for RoboDojo (System-2 VLM + ETA0-preview-27B-1204).

Key architectural guarantees:
1. Immutable Static Prefix: `messages[0]["content"]` is NEVER modified during an episode so
   vLLM Automatic Prefix Caching (APC) stays at ~65-68% hit rate even across multi-room batches.
2. Event-Driven Supervision: System-2 is called ONLY on Turn 0, milestone boundaries (post-grasp
   lift, post-release lift), deterministic stalls (repeated stops/rejections/stagnation), or
   low-frequency gated heartbeats — never every 2-3 turns blindly.
3. Three High-Leverage Deterministic Override Hooks:
   - Visual Grounding Anchor (`anchor_pixel` / `anchor_bbox` -> calibrated RGB-D 3D mm, 0 physics)
   - Safe Retreat (`move_to(0, 0, +50, hold)` when trapped in collision/penetration)
   - Return-to-Origin Gate (blocks premature `move_toward_start`; optionally executes deterministic
     safe open -> lift clear -> `move_toward_start` once Upper visually confirms placement)
4. Non-Amnesic Clean-Session Handoff (`recovery_policy="hint_and_reset"`): clears poisoned lower
   history while preserving static `messages[0]` and injecting the subgoal ledger + anchor.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from robodojo_dual.config import DualSystemConfig
from robodojo_dual.context import RoboDojoFourBlockSerializer
from robodojo_dual.detectors import (
    EpisodeBudget,
    MilestoneDetector,
    StallDetector,
    extract_stop_reasons,
)
from robodojo_dual.primitives import (
    RoboDojoBenchmark,
    bbox_query,
    compile_gripper_control,
    compile_move_toward_pixel,
    compile_move_toward_start,
    compile_safe_retreat,
    distance_to_start_mm_deg,
    encode_pil_png,
    mark_point_query,
    render_log_depth_pil,
)
from robodojo_dual.protocol import (
    enforce_runtime_guardrails,
    format_supervisor_directive_xml,
    lower_system_prompt,
    parse_lower_action,
    summarize_tcp_mm,
)
from robodojo_dual.supervisor import (
    CAMERA_FRAME_NOTICE,
    EpisodePlan,
    UpperPolicyFn,
    UpperSupervisor,
)
from tcp_overlay import render_tcp_overlay

LowerPolicyFn = Callable[[list[dict[str, Any]]], dict[str, Any]]


@dataclass
class DualSystemResult:
    episode_id: str
    arm_name: str
    mode: str
    reason: str
    success: bool
    budget: dict[str, Any]
    plan_source: str
    subgoals_completed: int
    subgoals_total: int
    return_to_origin_unlocked: bool
    session_resets: int
    overrides_executed: dict[str, int]
    output_dir: str
    context_layout: str = "stage_compact"
    stage_stride: int | None = 6
    stage_rollovers: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "arm_name": self.arm_name,
            "mode": self.mode,
            "reason": self.reason,
            "success": self.success,
            "budget": self.budget,
            "plan_source": self.plan_source,
            "subgoals_completed": self.subgoals_completed,
            "subgoals_total": self.subgoals_total,
            "return_to_origin_unlocked": self.return_to_origin_unlocked,
            "session_resets": self.session_resets,
            "overrides_executed": self.overrides_executed,
            "output_dir": self.output_dir,
            "context_layout": self.context_layout,
            "stage_stride": self.stage_stride,
            "stage_rollovers": self.stage_rollovers,
        }


def _text_part(value: Any) -> dict[str, Any]:
    return {
        "type": "text",
        "text": value if isinstance(value, str) else json.dumps(value, ensure_ascii=False),
    }


def _strip_reasoning_for_request(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip historical `reasoning_content` so requests stay compact and APC-friendly."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "assistant" and "reasoning_content" in msg:
            cleaned.append({k: v for k, v in msg.items() if k != "reasoning_content"})
        else:
            cleaned.append(msg)
    return cleaned


class DualSystemRunner:
    """Runs one RoboDojo episode under the Event-Driven Dual-System architecture."""

    def __init__(
        self,
        *,
        benchmark: RoboDojoBenchmark,
        lower_policy: LowerPolicyFn,
        upper_policy: UpperPolicyFn | None,
        config: DualSystemConfig,
        episode_id: str,
        instruction: str,
        output_dir: str | Path,
        receipt_observer: Any = None,
    ) -> None:
        config.validate()
        self.benchmark = benchmark
        self.lower_policy = lower_policy
        self.config = config
        self.episode_id = episode_id
        self.instruction = instruction
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.receipt_observer = receipt_observer

        self.supervisor = UpperSupervisor(upper_policy, config)
        self.budget = EpisodeBudget(config=config)
        self.milestones = MilestoneDetector(config)
        self.stalls = StallDetector(config)

        # Immutable static system prompt (100% unchanged across turns for vLLM APC).
        self.static_system_prompt = lower_system_prompt(
            episode_id,
            allow_continuous_gripper=config.allow_continuous_gripper,
            lower_protocol=config.lower_protocol,
        )
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.static_system_prompt}
        ]
        self.observation_msg_indices: list[int] = []
        self.query_preview_index: int | None = None
        self.serializer: RoboDojoFourBlockSerializer | None = (
            RoboDojoFourBlockSerializer(
                episode_id=episode_id,
                instruction=instruction,
                layout=config.context_layout,
                stage_stride=config.stage_stride,
                include_init_image=config.include_init_image,
            )
            if config.context_layout != "legacy_batch_evict"
            else None
        )

        self.start_poses: dict[str, np.ndarray] = {}
        self.plan: EpisodePlan | None = None
        self.return_to_origin_unlocked: bool = False
        self.grounded_anchor: dict[str, Any] | None = None
        self.last_audit: dict[str, Any] | None = None
        self.recent_actions: list[dict[str, Any]] = []
        self.session_resets: int = 0
        self.observation_serial: int = 0
        self.overrides_executed: dict[str, int] = {
            "anchor_grounding": 0,
            "safe_retreat": 0,
            "return_to_origin_steps": 0,
        }
        self._pending_handoff_banner: str | None = None

    def _log_event(self, kind: str, **data: Any) -> None:
        record = {"event": kind, "t_s": round(self.budget.elapsed_seconds, 3), **data}
        with (self.out / "events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def _is_native_done(self) -> tuple[bool, str | None]:
        if self.benchmark.success():
            return True, "native_success"
        if self.receipt_observer is not None:
            terminal_id = self.receipt_observer.observe_terminal()
            if terminal_id is not None:
                return True, "native_terminal"
        return False, None

    def _capture_observation(self) -> tuple[Any, Any, dict[str, Any], dict[str, dict[str, Any]]]:
        obs = self.benchmark.observe()
        tcp_summary = summarize_tcp_mm(obs.state)
        if not self.start_poses:
            for role, mat in ((obs.state or {}).get("tcp_poses") or {}).items():
                if role in ("left", "right"):
                    self.start_poses[role] = np.asarray(mat, dtype=float)
        overlay, meta = render_tcp_overlay(obs.wrist_rgb, obs.wrist_camera, obs.robot)
        self.observation_serial += 1
        folder = self.out / f"obs-{self.budget.physical_macros:03d}-{self.observation_serial:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        obs.external_rgb.save(folder / "external.png")
        obs.wrist_rgb.save(folder / "wrist_raw.png")
        overlay.save(folder / "wrist_overlay.png")
        (folder / "overlay.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return obs, overlay, meta, tcp_summary

    def _run_grounding_override(
        self,
        obs: Any,
        *,
        pixel_uv: list[int] | None = None,
        bbox_xyxy: list[int] | None = None,
    ) -> dict[str, Any] | None:
        """Execute zero-physics calibrated RGB-D grounding requested by Upper VLM."""
        if not self.config.enable_visual_grounding_override:
            return None
        obs_id = obs.robot.observation_id
        try:
            if bbox_xyxy is not None:
                res, _ = bbox_query(
                    {
                        "stage": "bbox",
                        "observation_id": obs_id,
                        "camera": "external",
                        "bbox_xyxy_px": bbox_xyxy,
                    },
                    obs,
                )
                if res.get("geometry_available"):
                    anchor = {
                        "source": "upper_bbox_rgbd",
                        "camera": "external",
                        "bbox_xyxy_px": res["bbox_xyxy_px"],
                        "center_pixel_uv": res["center_pixel"],
                        "object_q10_mm": res["world_xyz_quantiles_mm"]["q10"],
                        "object_q50_mm": res["world_xyz_quantiles_mm"]["q50"],
                        "object_q90_mm": res["world_xyz_quantiles_mm"]["q90"],
                        "estimated_height_mm": res["estimated_object_height_mm"],
                        "recommended_pregrasp_xyz_mm": res["recommended_pregrasp_xyz_mm"],
                        "recommended_grasp_z_mm": res["recommended_grasp_z_mm"],
                    }
                    self.grounded_anchor = anchor
                    self.overrides_executed["anchor_grounding"] += 1
                    self._log_event("override_grounding", anchor=anchor)
                    return anchor
            if pixel_uv is not None:
                res, _ = mark_point_query(
                    {
                        "stage": "mark_point",
                        "observation_id": obs_id,
                        "camera": "external",
                        "pixel": pixel_uv,
                    },
                    obs,
                )
                if res.get("geometry_available"):
                    surf = res["visible_surface_world_mm"]
                    anchor = {
                        "source": "upper_pixel_rgbd",
                        "camera": "external",
                        "pixel_uv": res["pixel"],
                        "visible_surface_world_mm": surf,
                        "recommended_pregrasp_xyz_mm": [surf[0], surf[1], round(surf[2] + 50.0, 1)],
                        "recommended_grasp_z_mm": round(surf[2] + 10.0, 1),
                    }
                    self.grounded_anchor = anchor
                    self.overrides_executed["anchor_grounding"] += 1
                    self._log_event("override_grounding", anchor=anchor)
                    return anchor
        except Exception as exc:
            self._log_event("override_grounding_skipped", error=str(exc))
        return None

    def _build_directive_dict(
        self, tcp_summary: dict[str, dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        assert self.plan is not None
        sg = self.plan.active_subgoal()
        safety: dict[str, Any] = {
            "must_be_top_down": sg.must_be_top_down,
            "max_single_dz_mm": -abs(self.config.max_downward_step_mm),
            "allow_finish": False,
        }
        if self.grounded_anchor and "recommended_grasp_z_mm" in self.grounded_anchor:
            safety["recommended_grasp_z_mm"] = self.grounded_anchor["recommended_grasp_z_mm"]
        if self.plan.single_arm_lock:
            safety["single_arm_lock"] = self.plan.single_arm_lock

        assigned_arm = self.plan.single_arm_lock or sg.assigned_arm
        anchor_out: dict[str, Any] | None = (
            dict(self.grounded_anchor) if isinstance(self.grounded_anchor, dict) else None
        )
        if anchor_out is not None and isinstance(tcp_summary, dict):
            target_xyz = anchor_out.get("recommended_pregrasp_xyz_mm") or anchor_out.get(
                "visible_surface_world_mm"
            )
            role = assigned_arm if assigned_arm in ("left", "right") else None
            if role is None and isinstance(target_xyz, list) and len(target_xyz) == 3:
                # Pick closer available arm in XY when assigned_arm == "either"
                best_role: str | None = None
                best_dist = float("inf")
                for cand in ("left", "right"):
                    c_xyz = (tcp_summary.get(cand) or {}).get("xyz_mm")
                    if isinstance(c_xyz, list) and len(c_xyz) == 3:
                        d = math.hypot(target_xyz[0] - c_xyz[0], target_xyz[1] - c_xyz[1])
                        if d < best_dist:
                            best_dist = d
                            best_role = cand
                role = best_role
            tcp_xyz = (tcp_summary.get(role) or {}).get("xyz_mm") if role else None
            if (
                role is not None
                and isinstance(target_xyz, list)
                and len(target_xyz) == 3
                and isinstance(tcp_xyz, list)
                and len(tcp_xyz) == 3
            ):
                dx = round(float(target_xyz[0]) - float(tcp_xyz[0]), 1)
                dy = round(float(target_xyz[1]) - float(tcp_xyz[1]), 1)
                dz_pre = round(float(target_xyz[2]) - float(tcp_xyz[2]), 1)
                anchor_out["active_arm_for_delta"] = role
                anchor_out["delta_to_pregrasp_mm"] = [dx, dy, dz_pre]
                anchor_out["xy_error_mm"] = round(math.hypot(dx, dy), 1)
                gz = anchor_out.get("recommended_grasp_z_mm")
                if isinstance(gz, (int, float)):
                    anchor_out["delta_to_grasp_z_mm"] = round(float(gz) - float(tcp_xyz[2]), 1)

        directive: dict[str, Any] = {
            "current_subgoal_id": sg.id,
            "progress": self.plan.progress_str(),
            "subgoal_summary": sg.summary,
            "target_object_visual_cue": sg.target_cue,
            "assigned_arm": assigned_arm,
            "required_action_phase": sg.action_phase,
            "return_to_origin_unlocked": self.return_to_origin_unlocked
            if self.plan.requires_return_to_origin
            else None,
            "forbidden_actions": sg.forbidden_actions or None,
            "grounded_anchor": anchor_out,
            "safety_constraints": safety,
            "last_audit": self.last_audit,
        }
        return directive

    def _reset_lower_session(self, *, reason: str) -> None:
        """Non-Amnesic Clean-Session Handoff: preserves static messages[0] for APC hits."""
        assert self.plan is not None
        self.session_resets += 1
        self.messages = [{"role": "system", "content": self.static_system_prompt}]
        self.observation_msg_indices = []
        self.query_preview_index = None
        if self.serializer is not None:
            self.serializer.reset_session()
        handoff = {
            "handoff_reason": reason,
            "original_goal": self.instruction,
            "completed_and_remaining_subgoals": self.plan.ledger_summary(),
            "camera_and_frame_notice": CAMERA_FRAME_NOTICE,
            "last_audit": self.last_audit,
            "grounded_anchor": self.grounded_anchor,
        }
        self._pending_handoff_banner = (
            "<handoff_packet>\n"
            + json.dumps(handoff, ensure_ascii=False, indent=2)
            + "\n</handoff_packet>"
        )
        self._log_event("lower_session_reset", session_resets=self.session_resets, reason=reason)

    def _append_observation_message(
        self,
        *,
        obs: Any,
        overlay: Any,
        overlay_meta: dict[str, Any],
        tcp_summary: dict[str, dict[str, Any]],
    ) -> None:
        context = {
            "task": self.instruction,
            "observation_id": obs.robot.observation_id,
            "reference_frame": obs.robot.reference_frame,
            "tcp_summary_mm": tcp_summary,
            "measured_state": obs.state,
            "overlay_notice": overlay_meta.get("notice", ""),
            "budget_remaining": {
                "lower_calls_left": max(0, self.config.max_lower_calls - self.budget.lower_calls),
                "actions_left": max(0, self.config.max_actions - self.budget.physical_macros),
            },
        }
        parts: list[dict[str, Any]] = [
            _text_part("External RGB"),
            encode_pil_png(obs.external_rgb),
        ]
        if self.config.include_log_depth:
            qviews = getattr(obs, "query_views", None) or {}
            ext_view = qviews.get("external")
            if ext_view is not None and getattr(ext_view, "depth", None) is not None:
                parts.extend(
                    [
                        _text_part("External log-depth display; not a metric depth array"),
                        encode_pil_png(render_log_depth_pil(ext_view.depth)),
                    ]
                )
            parts.extend([_text_part("Wrist raw RGB"), encode_pil_png(obs.wrist_rgb)])
            wrist_view = qviews.get("wrist")
            if wrist_view is not None and getattr(wrist_view, "depth", None) is not None:
                parts.extend(
                    [
                        _text_part("Wrist log-depth display; not a metric depth array"),
                        encode_pil_png(render_log_depth_pil(wrist_view.depth)),
                    ]
                )
        parts.extend(
            [
                _text_part("Wrist RGB with measured TCP overlay"),
                encode_pil_png(overlay),
                _text_part(context),
            ]
        )
        if self._pending_handoff_banner:
            parts.append(_text_part(self._pending_handoff_banner))
            self._pending_handoff_banner = None
        if self.plan is not None and self.config.mode != "single":
            parts.append(
                _text_part(
                    format_supervisor_directive_xml(
                        self._build_directive_dict(tcp_summary=tcp_summary)
                    )
                )
            )

        self.messages.append({"role": "user", "content": parts})
        self.observation_msg_indices.append(len(self.messages) - 1)

        if self.serializer is None:
            # Legacy APC-aligned staged image eviction (kept for controlled A/B ablations).
            evict_batch = 3
            overflow = len(self.observation_msg_indices) - self.config.keep_observations
            if overflow >= evict_batch:
                evict_upto = (overflow // evict_batch) * evict_batch
                for idx in self.observation_msg_indices[:evict_upto]:
                    self.messages[idx]["content"] = [
                        _text_part("[Older image omitted; text retained.]")
                        if part.get("type") == "image_url"
                        else part
                        for part in self.messages[idx]["content"]
                    ]

    def _execute_physical_action(
        self,
        *,
        compiled_action: dict[str, Any],
        obs: Any,
        tcp_before: dict[str, dict[str, Any]],
        is_override: bool = False,
        override_tag: str | None = None,
    ) -> tuple[dict[str, Any], Any, Any, dict[str, Any], dict[str, dict[str, Any]]]:
        self.benchmark.validate_action(compiled_action, obs)
        self._log_event(
            "override_action_started" if is_override else "action_started",
            action=compiled_action,
            override_tag=override_tag,
        )
        feedback = self.benchmark.execute(compiled_action)
        self.budget.physical_macros += 1
        if is_override:
            self.budget.override_macros += 1
        self._log_event(
            "override_execution" if is_override else "execution",
            feedback=feedback,
            override_tag=override_tag,
        )
        new_obs, new_overlay, new_meta, tcp_after = self._capture_observation()
        self.recent_actions.append(
            {
                "macro": self.budget.physical_macros,
                "override": override_tag,
                "action": {k: v for k, v in compiled_action.items() if k != "observation_id"},
                "stops": extract_stop_reasons(feedback),
                "tcp_after_mm": {r: info["xyz_mm"] for r, info in tcp_after.items()},
            }
        )
        self.recent_actions = self.recent_actions[-12:]
        return feedback, new_obs, new_overlay, new_meta, tcp_after

    def _execute_safe_retreat_override(
        self,
        *,
        obs: Any,
        tcp_before: dict[str, dict[str, Any]],
        role: str,
        reopen: bool,
    ) -> tuple[Any, Any, dict[str, Any], dict[str, dict[str, Any]]] | None:
        if not self.config.enable_safe_retreat_override:
            return None
        ok, _ = self.budget.can_execute_macro()
        if not ok:
            return None
        retreat = compile_safe_retreat(
            observation_id=obs.robot.observation_id,
            role=role,
            retreat_z_mm=self.config.safe_retreat_z_mm,
            reopen=reopen,
        )
        try:
            feedback, new_obs, new_overlay, new_meta, tcp_after = self._execute_physical_action(
                compiled_action=retreat,
                obs=obs,
                tcp_before=tcp_before,
                is_override=True,
                override_tag="reopen_and_retreat" if reopen else "safe_retreat",
            )
            self.overrides_executed["safe_retreat"] += 1
            if reopen:
                self.milestones.mark_grasp_failed(role)
            self.messages.append(
                {
                    "role": "user",
                    "content": [
                        _text_part(
                            {
                                "supervisor_override_executed": "reopen_and_retreat"
                                if reopen
                                else "safe_retreat",
                                "action": {
                                    k: v for k, v in retreat.items() if k != "observation_id"
                                },
                                "execution": feedback,
                            }
                        )
                    ],
                }
            )
            return new_obs, new_overlay, new_meta, tcp_after
        except Exception as exc:
            self._log_event("override_retreat_failed", error=str(exc))
            return None

    def _maybe_run_auto_return_home(
        self,
        obs: Any,
        overlay: Any,
        meta: dict[str, Any],
        tcp_summary: dict[str, dict[str, Any]],
    ) -> tuple[Any, Any, dict[str, Any], dict[str, dict[str, Any]]]:
        """Optional deterministic Return-to-Origin override once Upper verifies task completion."""
        if not (
            self.config.enable_auto_return_to_origin_override and self.return_to_origin_unlocked
        ):
            return obs, overlay, meta, tcp_summary

        for role in ("left", "right"):
            if role not in self.start_poses:
                continue
            # 1. Open gripper if still marked holding.
            if self.milestones.holding_by_role.get(role, False):
                ok, _ = self.budget.can_execute_macro()
                if not ok:
                    return obs, overlay, meta, tcp_summary
                open_act = compile_gripper_control(
                    {
                        "stage": "gripper_control",
                        "observation_id": obs.robot.observation_id,
                        "role": role,
                        "gripper": "open",
                    }
                )
                _, obs, overlay, meta, tcp_summary = self._execute_physical_action(
                    compiled_action=open_act,
                    obs=obs,
                    tcp_before=tcp_summary,
                    is_override=True,
                    override_tag="return_home_open",
                )
                self.milestones.mark_grasp_failed(role)
                self.overrides_executed["return_to_origin_steps"] += 1
                done, _ = self._is_native_done()
                if done:
                    return obs, overlay, meta, tcp_summary

            # 2. Lift clear above workspace if below return_home_safe_z_mm.
            curr_z = (tcp_summary.get(role) or {}).get("xyz_mm", [0.0, 0.0, 999.0])[2]
            if isinstance(curr_z, (int, float)) and curr_z < self.config.return_home_safe_z_mm:
                ok, _ = self.budget.can_execute_macro()
                if not ok:
                    return obs, overlay, meta, tcp_summary
                lift_dz = min(100.0, max(30.0, self.config.return_home_safe_z_mm - float(curr_z)))
                lift_act = compile_safe_retreat(
                    observation_id=obs.robot.observation_id,
                    role=role,
                    retreat_z_mm=lift_dz,
                    reopen=False,
                )
                _, obs, overlay, meta, tcp_summary = self._execute_physical_action(
                    compiled_action=lift_act,
                    obs=obs,
                    tcp_before=tcp_summary,
                    is_override=True,
                    override_tag="return_home_lift",
                )
                self.overrides_executed["return_to_origin_steps"] += 1
                done, _ = self._is_native_done()
                if done:
                    return obs, overlay, meta, tcp_summary

            # 3. Step smoothly toward measured start pose (bounded to <= 8 steps per arm).
            for _ in range(8):
                pos_err, rot_err = distance_to_start_mm_deg(obs, role, self.start_poses)
                if pos_err <= 8.0 and rot_err <= 3.0:
                    break
                ok, _ = self.budget.can_execute_macro()
                if not ok:
                    return obs, overlay, meta, tcp_summary
                home_act = compile_move_toward_start(
                    {
                        "stage": "move_toward_start",
                        "observation_id": obs.robot.observation_id,
                        "role": role,
                        "max_step_mm": 100.0,
                        "max_rotation_deg": 30.0,
                    },
                    obs,
                    self.start_poses,
                )
                feedback, obs, overlay, meta, tcp_summary = self._execute_physical_action(
                    compiled_action=home_act,
                    obs=obs,
                    tcp_before=tcp_summary,
                    is_override=True,
                    override_tag="return_home_step",
                )
                self.overrides_executed["return_to_origin_steps"] += 1
                done, _ = self._is_native_done()
                if done or extract_stop_reasons(feedback):
                    break
        return obs, overlay, meta, tcp_summary

    def _finish(self, reason: str) -> DualSystemResult:
        success = bool(self.benchmark.success())
        assert self.plan is not None
        res = DualSystemResult(
            episode_id=self.episode_id,
            arm_name=self.config.arm_name,
            mode=self.config.mode,
            reason=reason,
            success=success,
            budget=self.budget.summary(),
            plan_source=self.plan.source,
            subgoals_completed=sum(1 for sg in self.plan.subgoals if sg.status == "completed"),
            subgoals_total=len(self.plan.subgoals),
            return_to_origin_unlocked=self.return_to_origin_unlocked,
            session_resets=self.session_resets,
            overrides_executed=dict(self.overrides_executed),
            output_dir=str(self.out),
            context_layout=self.config.context_layout,
            stage_stride=(
                self.config.stage_stride if self.config.context_layout == "stage_compact" else None
            ),
            stage_rollovers=self.serializer.rollovers if self.serializer is not None else 0,
        )
        (self.out / "RESULT.json").write_text(
            json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        self._log_event("episode_finished", result=res.to_dict())
        return res

    def run(self) -> DualSystemResult:
        obs, overlay, meta, tcp_summary = self._capture_observation()

        # Turn 0: System-2 Plan + Initial RGB-D Visual Grounding (zero physics).
        self.plan = self.supervisor.plan_episode(
            episode_id=self.episode_id,
            instruction=self.instruction,
            external_rgb=obs.external_rgb,
            wrist_overlay_rgb=overlay,
            tcp_summary=tcp_summary,
            budget=self.budget,
        )
        self._log_event(
            "turn0_plan",
            source=self.plan.source,
            single_arm_lock=self.plan.single_arm_lock,
            requires_return_to_origin=self.plan.requires_return_to_origin,
            subgoals=[sg.to_dict() for sg in self.plan.subgoals],
        )
        first_sg = self.plan.active_subgoal()
        if first_sg.anchor_bbox_xyxy or first_sg.anchor_pixel_uv:
            self._run_grounding_override(
                obs,
                pixel_uv=first_sg.anchor_pixel_uv,
                bbox_xyxy=first_sg.anchor_bbox_xyxy,
            )

        need_append_obs = True

        while True:
            done, done_reason = self._is_native_done()
            if done:
                return self._finish(done_reason or "native_success")

            can_lower, stop_reason = self.budget.can_call_lower()
            if not can_lower:
                return self._finish(stop_reason or "lower_call_budget")
            can_macro, macro_stop = self.budget.can_execute_macro()
            if not can_macro:
                return self._finish(macro_stop or "action_budget")

            if need_append_obs:
                self._append_observation_message(
                    obs=obs, overlay=overlay, overlay_meta=meta, tcp_summary=tcp_summary
                )
                need_append_obs = False

            # Build System-1 lower request via volatility-ordered 4-block serializer (or legacy).
            if self.serializer is not None:
                req_messages, layout_meta = self.serializer.build_wire(
                    self.messages,
                    subgoal_ledger=self.plan.ledger_summary() if self.plan is not None else None,
                    grounded_anchor=self.grounded_anchor,
                )
                if layout_meta["rolled_over"]:
                    self._log_event("context_stage_rollover", **layout_meta)
            else:
                req_messages = _strip_reasoning_for_request(self.messages)
            t0 = time.monotonic()
            response = self.lower_policy(req_messages)
            self.budget.lower_wall_seconds += time.monotonic() - t0
            self.budget.lower_calls += 1
            self._log_event("lower_response", lower_call=self.budget.lower_calls)

            choice = response["choices"][0]
            message = choice["message"]
            self.messages.append(
                {
                    "role": "assistant",
                    **{k: message[k] for k in ("content", "reasoning_content") if k in message},
                }
            )

            active_sg = self.plan.active_subgoal()
            default_role = self.plan.single_arm_lock or (
                active_sg.assigned_arm
                if active_sg.assigned_arm in ("left", "right")
                else (obs.state or {}).get("active_wrist_role")
            )

            clamped_from: dict[str, Any] | None = None
            try:
                if choice.get("finish_reason") not in (None, "stop"):
                    raise ValueError(
                        f"incomplete generation: finish_reason={choice.get('finish_reason')!r}"
                    )
                raw_action = parse_lower_action(
                    message.get("content") or "",
                    protocol=self.config.lower_protocol,
                    default_role=default_role,
                    max_downward_step_mm=self.config.max_downward_step_mm,
                    forbid_close_while_descending=self.config.forbid_close_while_descending,
                    allow_continuous_gripper=self.config.allow_continuous_gripper,
                    auto_clamp_move_to=self.config.auto_clamp_move_to,
                )
                clamped_from = raw_action.pop("_clamped_from", None)
                if raw_action.get("observation_id") != obs.robot.observation_id:
                    raise ValueError(
                        f"stale observation_id {raw_action.get('observation_id')!r}; "
                        f"expected {obs.robot.observation_id!r}"
                    )
                enforce_runtime_guardrails(
                    raw_action,
                    tcp_summary=tcp_summary,
                    config=self.config,
                    single_arm_lock=self.plan.single_arm_lock,
                    must_be_top_down=active_sg.must_be_top_down,
                    requires_return_to_origin=self.plan.requires_return_to_origin,
                    return_to_origin_unlocked=self.return_to_origin_unlocked,
                    last_stop_reason_by_role=self.stalls.last_stop_reason_by_role,
                    holding_by_role=self.milestones.holding_by_role,
                )

                stage = raw_action["stage"]
                if stage in ("mark_point", "bbox"):
                    if stage == "mark_point":
                        q_res, q_img = mark_point_query(raw_action, obs)
                    else:
                        q_res, q_img = bbox_query(raw_action, obs)
                    self.budget.query_calls += 1
                    if self.serializer is None and self.query_preview_index is not None:
                        self.messages[self.query_preview_index]["content"] = [
                            p
                            for p in self.messages[self.query_preview_index]["content"]
                            if p.get("type") != "image_url"
                        ]
                    self.messages.append({"role": "user", "content": [_text_part(q_res), q_img]})
                    self.query_preview_index = len(self.messages) - 1
                    self._log_event(f"{stage}_returned", result=q_res)
                    continue

                if stage == "move_toward_pixel":
                    compiled_action = compile_move_toward_pixel(
                        raw_action, obs, max_downward_step_mm=self.config.max_downward_step_mm
                    )
                elif stage == "move_toward_start":
                    compiled_action = compile_move_toward_start(raw_action, obs, self.start_poses)
                elif stage == "gripper_control":
                    compiled_action = compile_gripper_control(raw_action)
                else:
                    compiled_action = raw_action

                self.benchmark.validate_action(compiled_action, obs)
            except (ValueError, TypeError, KeyError) as exc:
                self.budget.rejections += 1
                self._log_event("rejection", error=str(exc))
                self.messages.append({"role": "user", "content": [_text_part(f"Rejected: {exc}")]})

                # Escalate repeated rejections to System-2 recovery.
                if self.config.mode == "event_dual":
                    rej_signal = self.stalls.record_rejection(
                        str(exc), active_role=str(default_role or "right")
                    )
                    if rej_signal is not None:
                        rec = self.supervisor.diagnose_recovery(
                            episode_id=self.episode_id,
                            instruction=self.instruction,
                            plan=self.plan,
                            signal=rej_signal,
                            external_rgb=obs.external_rgb,
                            wrist_overlay_rgb=overlay,
                            tcp_summary=tcp_summary,
                            recent_events=self.recent_actions,
                            budget=self.budget,
                        )
                        if rec is not None:
                            self.stalls.note_upper_intervention()
                            self.last_audit = {
                                "status": "recovery_after_rejections",
                                "diagnosis": rec.diagnosis,
                                "correction": rec.recovery_strategy,
                                "uncertainty": rec.uncertainty,
                            }
                            self._log_event(
                                "supervisor_recovery",
                                trigger=rej_signal.kind,
                                decision=rec.__dict__,
                            )
                            if rec.anchor_bbox_xyxy or rec.anchor_pixel_uv:
                                self._run_grounding_override(
                                    obs,
                                    pixel_uv=rec.anchor_pixel_uv,
                                    bbox_xyxy=rec.anchor_bbox_xyxy,
                                )
                            if (
                                rec.reset_lower_context
                                and self.config.recovery_policy == "hint_and_reset"
                            ):
                                self._reset_lower_session(reason=rej_signal.summary)
                                need_append_obs = True
                            else:
                                self.messages.append(
                                    {
                                        "role": "user",
                                        "content": [
                                            _text_part(
                                                format_supervisor_directive_xml(
                                                    self._build_directive_dict(
                                                        tcp_summary=tcp_summary
                                                    )
                                                )
                                            )
                                        ],
                                    }
                                )
                continue

            # Execute validated physical action once (never auto-retry!).
            tcp_before = tcp_summary
            feedback, obs, overlay, meta, tcp_summary = self._execute_physical_action(
                compiled_action=compiled_action,
                obs=obs,
                tcp_before=tcp_before,
                is_override=False,
            )
            need_append_obs = True

            # Append crisp execution feedback + H8.1 reminders.
            model_feedback: dict[str, Any] = {"execution": feedback}
            if clamped_from is not None:
                model_feedback["step_clamped_guidance"] = (
                    f"Requested move {clamped_from} exceeded single-step limits and was safely "
                    f"scaled along the same direction to delta={compiled_action.get('delta_mm')} "
                    f"rot={compiled_action.get('rotation_vector_deg')}. Continue with another "
                    "step if further travel is needed."
                )
            stops = extract_stop_reasons(feedback)
            if "physical_contact_penetration_limit" in stops:
                model_feedback["contact_stop_guidance"] = (
                    "Stopped by physical_contact_penetration_limit. Do not repeat a downward move; "
                    "retreat upward (+50 mm, hold), check tcp_summary_mm, and keep pitch <= 5 deg."
                )
            if "ik_candidates_in_collision" in stops or "ik_search_no_valid_solution" in stops:
                model_feedback["collision_stop_guidance"] = (
                    "Stopped by IK collision/no-solution — the arm DID NOT MOVE! "
                    "If holding an object, DO NOT open in mid-air; take a shorter step or lift."
                )
            self.messages.append({"role": "user", "content": [_text_part(model_feedback)]})

            # Immediately check official benchmark completion before any upper calls.
            done, done_reason = self._is_native_done()
            if done:
                return self._finish(done_reason or "native_success")

            # Always record physical telemetry (holding & stop state) in every mode so safety
            # guardrails (e.g., mid-air open after IK stop) remain active across all ablations.
            milestone = self.milestones.record_execution(
                action=compiled_action,
                feedback=feedback,
                tcp_before=tcp_before,
                tcp_after=tcp_summary,
            )
            stall_signal = self.stalls.record_execution(
                action=compiled_action,
                feedback=feedback,
                tcp_after=tcp_summary,
            )

            if self.config.mode != "event_dual":
                continue

            if milestone is not None:
                ver = self.supervisor.verify_milestone(
                    episode_id=self.episode_id,
                    instruction=self.instruction,
                    plan=self.plan,
                    trigger=milestone,
                    external_rgb=obs.external_rgb,
                    wrist_overlay_rgb=overlay,
                    tcp_summary=tcp_summary,
                    recent_events=self.recent_actions,
                    budget=self.budget,
                )
                if ver is not None:
                    self.stalls.note_upper_intervention()
                    self._log_event(
                        "supervisor_verify", trigger=milestone.kind, decision=ver.__dict__
                    )
                    self.last_audit = {
                        "status": f"{milestone.kind}:{ver.verdict}",
                        "target_verified": ver.target_verified,
                        "observed_state": ver.observed_state,
                        "correction": ver.correction,
                        "uncertainty": ver.uncertainty,
                    }
                    if milestone.kind == "grasp_check" and ver.target_verified == "false":
                        self.milestones.mark_grasp_failed(milestone.role)
                    if ver.target_verified == "true":
                        if ver.verdict == "passed":
                            next_sg = self.plan.advance()
                            self.grounded_anchor = None
                            if (
                                next_sg is not None
                                and next_sg.action_phase == "return_to_origin"
                                and all(
                                    sg.status == "completed"
                                    for sg in self.plan.subgoals
                                    if sg.action_phase != "return_to_origin"
                                )
                            ):
                                self.return_to_origin_unlocked = True
                            elif next_sg is not None and (
                                next_sg.anchor_bbox_xyxy or next_sg.anchor_pixel_uv
                            ):
                                self._run_grounding_override(
                                    obs,
                                    pixel_uv=next_sg.anchor_pixel_uv,
                                    bbox_xyxy=next_sg.anchor_bbox_xyxy,
                                )
                        elif ver.verdict == "advance_to_return_home":
                            if milestone.kind == "placement_check" or not any(
                                sg.status != "completed"
                                for sg in self.plan.subgoals
                                if sg.action_phase != "return_to_origin"
                            ):
                                for sg in self.plan.subgoals:
                                    sg.status = (
                                        "active"
                                        if sg.action_phase == "return_to_origin"
                                        else "completed"
                                    )
                                self.return_to_origin_unlocked = True
                                self.grounded_anchor = None

                        if (
                            ver.override_action == "unlock_return_home"
                            and milestone.kind == "placement_check"
                        ):
                            self.return_to_origin_unlocked = True
                    if (
                        ver.override_action in ("anchor_pixel", "anchor_bbox")
                        or ver.anchor_bbox_xyxy
                        or ver.anchor_pixel_uv
                    ):
                        self._run_grounding_override(
                            obs, pixel_uv=ver.anchor_pixel_uv, bbox_xyxy=ver.anchor_bbox_xyxy
                        )
                    if ver.override_action in ("safe_retreat", "reopen_and_retreat"):
                        retreated = self._execute_safe_retreat_override(
                            obs=obs,
                            tcp_before=tcp_summary,
                            role=milestone.role,
                            reopen=(ver.override_action == "reopen_and_retreat"),
                        )
                        if retreated is not None:
                            obs, overlay, meta, tcp_summary = retreated

                    if self.return_to_origin_unlocked:
                        obs, overlay, meta, tcp_summary = self._maybe_run_auto_return_home(
                            obs, overlay, meta, tcp_summary
                        )
                continue

            # Event-Driven System-2 Check #2: Deterministic Stall or Heartbeat Recovery.
            if stall_signal is not None:
                rec = self.supervisor.diagnose_recovery(
                    episode_id=self.episode_id,
                    instruction=self.instruction,
                    plan=self.plan,
                    signal=stall_signal,
                    external_rgb=obs.external_rgb,
                    wrist_overlay_rgb=overlay,
                    tcp_summary=tcp_summary,
                    recent_events=self.recent_actions,
                    budget=self.budget,
                )
                if rec is not None:
                    self.stalls.note_upper_intervention()
                    self._log_event(
                        "supervisor_recovery", trigger=stall_signal.kind, decision=rec.__dict__
                    )
                    self.last_audit = {
                        "status": f"recovery:{stall_signal.kind}",
                        "diagnosis": rec.diagnosis,
                        "correction": rec.recovery_strategy,
                        "uncertainty": rec.uncertainty,
                    }
                    if rec.assigned_arm in ("left", "right") and self.plan.single_arm_lock is None:
                        self.plan.active_subgoal().assigned_arm = rec.assigned_arm
                    if rec.anchor_bbox_xyxy or rec.anchor_pixel_uv:
                        self._run_grounding_override(
                            obs, pixel_uv=rec.anchor_pixel_uv, bbox_xyxy=rec.anchor_bbox_xyxy
                        )
                    if rec.override_action in ("safe_retreat", "reopen_and_retreat"):
                        retreated = self._execute_safe_retreat_override(
                            obs=obs,
                            tcp_before=tcp_summary,
                            role=stall_signal.role,
                            reopen=(rec.override_action == "reopen_and_retreat"),
                        )
                        if retreated is not None:
                            obs, overlay, meta, tcp_summary = retreated
                    if rec.reset_lower_context and self.config.recovery_policy == "hint_and_reset":
                        self._reset_lower_session(reason=stall_signal.summary)


def run_dual_episode(
    *,
    benchmark: RoboDojoBenchmark,
    lower_policy: LowerPolicyFn,
    upper_policy: UpperPolicyFn | None,
    config: DualSystemConfig,
    episode_id: str,
    instruction: str,
    output_dir: str | Path,
    receipt_observer: Any = None,
) -> DualSystemResult:
    """Convenience entry point to execute one RoboDojo episode with the dual-system harness."""
    runner = DualSystemRunner(
        benchmark=benchmark,
        lower_policy=lower_policy,
        upper_policy=upper_policy,
        config=config,
        episode_id=episode_id,
        instruction=instruction,
        output_dir=output_dir,
        receipt_observer=receipt_observer,
    )
    return runner.run()
