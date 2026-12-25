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

from robodojo_dual.config import DualSystemConfig, canonical_task_name
from robodojo_dual import container_geometry as geometry
from robodojo_dual import transfer
from robodojo_dual.grasp import retry_pick, screen_grasp
from robodojo_dual.press import FOCUSED_PROMPT, LOWER_HINT, ground_buttons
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
from robodojo_dual.refinement import NoProgress, matches_milestone, refine_motion, protect_release
from robodojo_dual.shared_stack import (
    CLEAR_HINT, clear_target, chosen_site, table_sites, is_base_move, simple_single_arm_plan,
)
from robodojo_dual.stack_step import (
    PROMPT as STACK_PROMPT, FOCUSED_PROMPT as FOCUSED_STACK_PROMPT,
    compile_stack_step, tool_target, tool_hint, reach_hint,
)
from robodojo_dual.stack_geometry import (
    compare_release, stack_anchor, support_at, tabletop, previous_support, resolve_face,
    top_from_comparison, wrist_release, measured_square_axis,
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


def _policy_view(value: Any) -> Any:
    """Keep evaluation-only receipt fields in logs and out of model observations."""
    if isinstance(value, dict):
        return {k: _policy_view(v) for k, v in value.items()
                if k not in ("native_score", "native_success", "native_terminal")}
    if isinstance(value, (list, tuple)):
        return [_policy_view(v) for v in value]
    return value


def _text_part(value: Any) -> dict[str, Any]:
    return {
        "type": "text",
        "text": value if isinstance(value, str) else json.dumps(_policy_view(value), ensure_ascii=False),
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
        self.blocked = {role: NoProgress() for role in ("left", "right")}

        # Immutable static system prompt (100% unchanged across turns for vLLM APC).
        self.static_system_prompt = lower_system_prompt(
            episode_id,
            allow_continuous_gripper=config.allow_continuous_gripper,
            lower_protocol=config.lower_protocol,
        )
        self.use_press = (config.enable_press_step and config.mode == "event_dual"
                          and config.lower_protocol == "json"
                          and canonical_task_name(episode_id) == "press_by_number")
        self.buttons = {}
        self.stack_enabled = config.enable_stack_feedback and canonical_task_name(episode_id) in (
            "stack_blocks", "stack_blocks_by_language")
        self.stack_table = self.stack_support = self.stack_item = self.stack_pixel = None
        self.stack_tools = (self.stack_enabled and config.enable_stack_step
                            and config.lower_protocol == "json" and config.mode == "event_dual")
        task = canonical_task_name(episode_id)
        self.container_task = (task if config.container_geometry and task in geometry.TASKS
                               and config.mode=="event_dual" and config.lower_protocol=="json" else None)
        self.stack_tools = self.stack_tools or bool(self.container_task)
        self.destinations = {}
        self.container_item = None
        self.retries = {}
        self.transfer = bool(self.container_task and config.transfer_planning)
        self.relay_sites = {}
        self.relay_turns = {}
        self.transfer_drops = {}
        self.bin_history = (transfer.BinReleaseHistory()
                            if self.transfer and self.container_task==geometry.BIN else None)
        self.recheck_after_open = None
        self.pending_sag = None
        self.pending_rim = None
        self.transfer_clear = None
        self.stable = (config.stable_grasp and self.stack_tools) or self.transfer
        if self.stable and hasattr(benchmark, "coord"):
            from dataclasses import replace
            benchmark.coord.cfg = replace(
                benchmark.coord.cfg, gentle_transport=True, guard_ik_continuity=self.transfer
            )
        self.focus_stack = self.stack_tools and config.focus_stack_prompt
        if self.stack_tools:
            task_prompt = self.static_system_prompt
            home = task_prompt.rpartition("RETURN-TO-ORIGIN REQUIREMENT:")
            detail = task_prompt.partition("## Official Task Details")
            prompt = FOCUSED_STACK_PROMPT if config.focus_stack_prompt else STACK_PROMPT
            self.stack_suffix = (
                detail[1] + detail[2] if detail[1] else home[1] + home[2] if home[1] else ""
            )
            self.static_system_prompt = prompt + self.stack_suffix
        if self.container_task:
            self.static_system_prompt = FOCUSED_STACK_PROMPT + self.stack_suffix + (
                "\nThe field block_tool handles objects and containers. A cyan circle marks "
                "the projected TCP goal, yellow is the jaw axis. Use the tool's point_xy_px "
                "for the object or opening even when the TCP is above it. A rim grasp is offset "
                "from the center. Verify that the same object moves with the hand before transfer.")
        if self.transfer:
            self.static_system_prompt += CLEAR_HINT + (
                " A temporary tabletop placement is an intermediate step. Use clear_step on the "
                "empty donor before the opposite arm picks up. Follow the updated assigned hand. "
                "If no tool is shown, choose short checked moves from the new observation.")
        self.shared_stack = self.stack_enabled and self.stack_tools and config.enable_shared_stack
        self.table_sites = []
        self.previous_place_role = None
        if self.shared_stack:
            self.static_system_prompt += CLEAR_HINT
        self.initial_supports = {}
        self.last_verified_top = None
        if self.use_press:
            self.static_system_prompt += LOWER_HINT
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
        self.resume_home = False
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

    def _block_target(self, obs):
        sg = self.plan.active_subgoal()
        if self.transfer and getattr(self,"recheck_after_open",None):
            pending_id,hand=self.recheck_after_open
            if pending_id!=sg.id:
                self.recheck_after_open=None
            elif obs.state["gripper_open"][hand]:
                self.recheck_after_open=None
                self.grounded_anchor=None
                self._ground_stack(obs,sg)
                self._log_event("reacquire_open",subgoal=sg.id,measured=bool(self.grounded_anchor))
            else:
                return None
        if self.transfer and self.pending_rim==sg.id:
            role = self.plan.single_arm_lock or sg.assigned_arm
            drop = self.transfer_drops.get(sg.id)
            if drop and not obs.state["gripper_open"][role]:
                z = np.asarray(obs.state["tcp_poses"][role])[2,3]*1000.
                if z>=drop["cruise_mm"]-5.:
                    # Retry only once after lift, before moving sideways. Always
                    # recompute from the original target to avoid double offsets.
                    self.pending_rim = None
                    try:
                        self.grounded_anchor = self._measured_drop(obs,sg,role,drop)
                    except (ValueError,RuntimeError,KeyError,np.linalg.LinAlgError) as exc:
                        self._log_event("rim_retry_unavailable",error=str(exc))
        if self.transfer and self.transfer_clear and not self.plan.single_arm_lock:
            donor,site = self.transfer_clear
            clearance = clear_target(sg,donor,obs.state,site,self.start_poses)
            if clearance:
                return clearance
            self.transfer_clear = None
            if sg.id in self.relay_sites and sg.action_phase=="approach_and_grasp":
                self.grounded_anchor = None
                self._ground_stack(obs,sg)
        if self.shared_stack and not self.plan.single_arm_lock:
            clearance = clear_target(sg, self.previous_place_role, obs.state,
                                     self.last_verified_top, self.start_poses)
            if clearance:
                return clearance
        target = tool_target(sg, self.grounded_anchor, self.plan.single_arm_lock)
        return reach_hint(target, self.start_poses) if self.config.low_reach_approach else target

    def _screen_pick(self, obs, sg, anchor, yaw, destination=None, symmetry=90):
        role = self.plan.single_arm_lock or sg.assigned_arm
        if role not in ("left", "right") or yaw is None:
            return
        pose = np.asarray(obs.state["tcp_poses"][role])
        # Minimal rotation taking the approach axis to straight down.
        axis = pose[:3, 2]
        jaw = pose[:3, 0]
        projected = jaw[:2] + axis[:2]*jaw[2]/max(1e-6, 1.-axis[2])
        current = math.degrees(math.atan2(projected[1],projected[0]))
        yaw = current + (yaw-current+symmetry/2)%symmetry-symmetry/2
        try:
            selected, trials = screen_grasp(self.benchmark, role, anchor, destination, yaw, symmetry)
        except (RuntimeError, ValueError, KeyError) as exc:
            self._log_event("ik_screen_unavailable", error=str(exc))
            return
        self._log_event("ik_screen", role=role, trials=trials, selected=selected)
        if selected is not None:
            anchor["jaw_yaw_deg"] = selected

    def _opening(self, obs, sg):
        if not sg.anchor_pixel_uv or sg.action_phase!="transport_and_place":
            return None
        dest = geometry.opening(obs, sg.anchor_pixel_uv, self.stack_table, self.container_task)
        if dest:
            self.destinations[sg.id] = dest
        return self.destinations.get(sg.id)

    def _plan_transfer(self, obs, sg, pick, dest_sg, drop):
        role = self.plan.single_arm_lock or sg.assigned_arm
        task = self.container_task
        probes = []
        if task==geometry.BOX and dest_sg.id not in self.relay_sites:
            options=transfer.box_landings(obs,pick,drop,self.stack_table)
            self._log_event("alternate_rows",subgoal=sg.id,options=options)
            drop=dict(drop,landing_options=options)
        # A staged object can never trigger another relay for that same pair.
        fixed = bool(self.plan.single_arm_lock or sg.id in self.relay_sites or dest_sg.id in self.relay_sites)
        route = transfer.choose_route(self.benchmark,obs,self.start_poses,task,self.stack_table,
                                      pick,drop,role,fixed,probes)
        if not route and task==geometry.BOWL and probes:
            for alternative,landing in transfer.alternate_rim_grasps(obs,pick,drop):
                route=transfer.choose_route(self.benchmark,obs,self.start_poses,task,self.stack_table,
                                            alternative,landing,role,True,probes)
                if route:
                    pick,drop=alternative,landing
                    self._log_event("rim_reach",subgoal=sg.id,offset=pick["offset_mm"],
                                    axis=pick["axis_deg"],role=role)
                    break
        self._log_event("ik_screen", role=role, trials=probes,
                        selected=route.first.yaw if route else None)
        if not route:
            self._log_event("no_transfer_path", subgoal=sg.id)
            self.last_audit = dict(status="no_complete_route",
                                   correction="Do not repeat an unreachable vertical approach. "
                                   "Use a different wrist angle or a shorter approach.")
            return None
        if route.site:
            pair = transfer.stage_anchors(obs,route.site,pick,self.stack_table)
            if not pair:
                return None
            drop = pair[0]
        inserted = transfer.assign_route(self.plan,route)
        if inserted:
            stage,receive=inserted
            self.relay_sites[stage.id]=self.relay_sites[receive.id]=route.site
            if "turn_deg" in pick:
                self.relay_turns[receive.id] = pick["turn_deg"]
            dest_sg=stage
        self._log_event("transfer_route", old_arm=role, assigned=route.first.role,
                        receiver=route.recipient.role if route.recipient else None,
                        site=list(route.site.uv) if route.site else None,
                        cruise=route.first.cruise, subgoal=sg.id,
                        landing=(route.recipient or route.first).landing)
        pick,drop = route.first.bind(pick,drop)
        self.transfer_drops[dest_sg.id] = drop
        return pick

    def _measured_drop(self, obs, sg, role, drop):
        if self.container_task != geometry.BOWL:
            return drop
        item = self.container_item
        measured = transfer.held_rim(obs,role,item,self.stack_table)
        self._log_event("held_rim", subgoal=sg.id, measurement=measured)
        if measured and measured["rim_above_tcp_mm"]<=-39.:
            if not transfer.consistent_sag(self.pending_sag,measured):
                self.pending_sag = measured
                self._log_event("sag_needs_confirmation",subgoal=sg.id)
                return drop
            self._log_event("sag_confirmed",subgoal=sg.id)
        if measured:
            adjusted = transfer.compensate(drop,item,measured)
            adjusted["target_face"]["top_pixel"] = geometry.reproject(obs,transfer.point(adjusted,True))
            prefix = transfer.check_drop(self.benchmark,obs,role,item,adjusted)
            self._log_event("compensation_screen",reachable=prefix,total=4,adjusted=adjusted)
            if prefix!=4 and measured["rim_above_tcp_mm"]<=-39.:
                cruise=max(drop["cruise_mm"],adjusted["recommended_release_z_mm"]+5.)
                if cruise<adjusted["cruise_mm"]:
                    adjusted=dict(adjusted,cruise_mm=cruise,clearance_mm=cruise)
                    prefix=transfer.check_drop(self.benchmark,obs,role,item,adjusted)
                    self._log_event("compensation_screen",reachable=prefix,total=4,adjusted=adjusted)
            if prefix==4:
                drop = adjusted
        return drop

    def _container_target(self, obs, sg):
        task = self.container_task
        role = self.plan.single_arm_lock or sg.assigned_arm
        table = self.stack_table
        if not task or table is None or role not in ("left","right"):
            return None
        if sg.action_phase=="transport_and_place":
            if self.transfer:
                drop = self.transfer_drops.get(sg.id)
                if drop and self.container_item:
                    result = self._measured_drop(obs,sg,role,drop)
                    if self.container_task==geometry.BOWL and result is drop:
                        self.pending_rim = sg.id
                    return result
                return None
            return geometry.place(obs, task, self._opening(obs, sg), self.container_item, table)
        if sg.action_phase!="approach_and_grasp":
            return None
        self.container_item = None
        if self.transfer:
            self.transfer_drops.clear()
            self.pending_sag = None
            self.pending_rim = None
        anchor = geometry.pickup(obs,sg,task,table,role)
        if not anchor:
            return None
        if self.transfer and task==geometry.BIN and anchor["target_face"]["top_center_mm"][2]-table>118.:
            anchor["upright"] = True
        if self.transfer and sg.id in self.relay_turns:
            anchor["turn_deg"] = self.relay_turns[sg.id]
        self.container_item = anchor
        idx = self.plan.active_index()+1
        dest = None
        if idx<len(self.plan.subgoals):
            if self.transfer:
                target = self.plan.subgoals[idx]
                if target.action_phase!="transport_and_place":
                    return None
                if target.id in self.relay_sites:
                    pair = transfer.stage_anchors(obs,self.relay_sites[target.id],anchor,table)
                    drop = pair[0] if pair else None
                else:
                    drop = geometry.place(obs,task,self._opening(obs,target),anchor,table)
                if not drop:
                    return None
                self.container_item = self._plan_transfer(obs,sg,anchor,target,drop)
                return self.container_item
            opening = self._opening(obs, self.plan.subgoals[idx])
            drop = geometry.place(obs,task,opening,anchor,table)
            if drop:
                dest = [*drop["target_face"]["top_center_mm"][:2],drop["recommended_release_z_mm"]]
        self._screen_pick(obs,sg,anchor,anchor["axis_deg"],dest,180)
        return anchor

    def _ground_stack(self, obs, sg):
        if self.container_task:
            try:
                if self.transfer and self.transfer_clear and sg.id in self.relay_sites and sg.action_phase=="approach_and_grasp":
                    return
                anchor = self._container_target(obs,sg)
                if anchor:
                    self.grounded_anchor = anchor
                self._log_event("container_target", subgoal=sg.id, anchor=anchor)
            except (ValueError, RuntimeError, KeyError, np.linalg.LinAlgError) as exc:
                self._log_event("container_unavailable",error=str(exc))
            return
        if not self.stack_enabled or self.stack_table is None:
            return
        placing = sg.action_phase == "transport_and_place"
        if not placing and sg.action_phase != "approach_and_grasp":
            return
        if not placing:
            self.stack_item = None
        self.stack_support = None
        uv = sg.anchor_pixel_uv
        if not uv and sg.anchor_bbox_xyxy:
            a,b,c,d = sg.anchor_bbox_xyxy
            uv = [(a+c)//2,(b+d)//2]
        if placing and self.stack_pixel:
            uv = self.stack_pixel
        if not uv:
            return
        cached = False
        staging = (self.shared_stack and not self.stack_pixel
                   and is_base_move(sg, self.config.allow_shared_summary))
        if staging:
            face = chosen_site(self.table_sites, uv, self.stack_item)
        elif self.config.remember_stack_support:
            face = resolve_face(obs, uv, self.stack_table)
            if placing:
                reference = self.last_verified_top or self.initial_supports.get(sg.id)
                if face is None or (reference and face.z > reference.z+17.):
                    previous = previous_support(obs, reference, self.stack_table)
                    if previous:
                        face, cached = previous, True
        else:
            face = support_at(obs, uv, self.stack_table)
        if face is None:
            self._log_event("stack_uncertain", pixel=uv)
            return
        if not placing:
            self.stack_item = face.side
        else:
            self.stack_support = face
        anchor = stack_anchor(face,self.stack_table,sg.action_phase,self.stack_item)
        if anchor:
            self.grounded_anchor = anchor
            if self.stable and not placing:
                nxt = self.plan.subgoals[self.plan.active_index()+1:self.plan.active_index()+2]
                dest = None
                if nxt and nxt[0].action_phase == "transport_and_place":
                    support = self.last_verified_top or self.initial_supports.get(nxt[0].id)
                    if self.shared_stack and is_base_move(nxt[0], self.config.allow_shared_summary):
                        support = chosen_site(self.table_sites, nxt[0].anchor_pixel_uv, face.side) if nxt[0].anchor_pixel_uv else None
                    if support:
                        dest = [*support.xy, support.z+face.side*.5+3.]
                self._screen_pick(obs, sg, anchor, measured_square_axis(obs, face), dest)
            if not placing and self.config.align_square_grasp:
                yaw = measured_square_axis(obs, face)
                if yaw is not None:
                    anchor["square_yaw_deg"] = yaw
            if staging:
                anchor["source"] = "shared_table_site"
                anchor["guidance"] = "Stage the bottom block on the selected empty tabletop. Check clearance."
            if cached:
                anchor["source"] = "previously_visible_support"
                anchor["visibility"] = "Occluded. Confirm from the live wrist view before release."
            self._log_event("stack_face", phase=sg.action_phase, anchor=anchor)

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
                release = anchor_out.get("recommended_release_z_mm")
                if release is not None:
                    anchor_out["delta_to_release_z_mm"] = round(release-float(tcp_xyz[2]),1)
                gz = anchor_out.get("recommended_grasp_z_mm")
                if isinstance(gz, (int, float)):
                    anchor_out["delta_to_grasp_z_mm"] = round(float(gz) - float(tcp_xyz[2]), 1)

        button = getattr(self, "buttons", {}).get(self.plan.active_index())
        if button:
            safety.pop("recommended_grasp_z_mm", None)
            anchor_out = {"press_ledger": button.directive()}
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
        if self.stack_tools and self.plan is not None:
            context["block_tool"] = self._block_target(obs)
        if self.buttons and self.config.focus_press_prompt:
            button = self.buttons.get(self.plan.active_index())
            if button:
                context["press_ledger"] = button.directive()
        display = obs.external_rgb
        if self.container_task and context.get("block_tool"):
            try:
                display = geometry.annotated(obs,context["block_tool"])
            except (ValueError,KeyError,np.linalg.LinAlgError) as exc:
                self._log_event("projection_unavailable",error=str(exc))
        parts: list[dict[str, Any]] = [
            _text_part("External RGB"),
            encode_pil_png(display),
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

        if self.focus_stack and not self.return_to_origin_unlocked:
            hint = tool_hint(context.get("block_tool"))
            tool = context.get("block_tool")
            if self.transfer and self.recheck_after_open:
                hint += (" A missed grasp was visually verified. Reopen the empty "
                         f"{self.recheck_after_open[1]} gripper in place before retrying.")
            elif self.transfer and tool and tool["stage"]=="place_step":
                hint += (f" Use place_step with role={tool['role']} and point_xy_px={tool['point_xy_px']} "
                         "for every lift, transit, descent and release. Manual shortcuts can collide "
                         "with the rim. If the target is wrong, inspect with mark_point.")
            parts.append(_text_part(hint))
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
                    self.resume_home = True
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
                    self.resume_home = True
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
                    self.resume_home = True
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

        planning_options = {}
        if self.shared_stack:
            try:
                self.table_sites = table_sites(obs, self.start_poses)
            except (ValueError, KeyError, np.linalg.LinAlgError) as exc:
                self._log_event("shared_space_unavailable", error=str(exc))
            planning_options["shared_pixels"] = [list(s.uv) for s in self.table_sites]
            self._log_event("shared_options", **planning_options)

        # Turn 0: System-2 Plan + Initial RGB-D Visual Grounding (zero physics).
        self.plan = self.supervisor.plan_episode(
            episode_id=self.episode_id,
            **planning_options,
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
        if self.stack_enabled and self.stack_tools and self.config.adapt_stack_prompt:
            if simple_single_arm_plan(self.plan):
                self.focus_stack = False
                self.static_system_prompt = STACK_PROMPT + self.stack_suffix
                self.messages = [{"role": "system", "content": self.static_system_prompt}]
            self._log_event("stack_prompt", focused=self.focus_stack)
        if self.container_task:
            try:
                self.stack_table = tabletop(obs)
                if self.stack_table is not None:
                    for step in self.plan.subgoals:
                        self._opening(obs,step)
            except (ValueError,KeyError,np.linalg.LinAlgError) as exc:
                self._log_event("container_unavailable",error=str(exc))
        if self.stack_enabled:
            try:
                self.stack_table = tabletop(obs)
                if self.config.remember_stack_support:
                    for sg in self.plan.subgoals:
                        if sg.action_phase == "transport_and_place" and sg.anchor_pixel_uv:
                            self.initial_supports[sg.id] = resolve_face(obs,sg.anchor_pixel_uv,self.stack_table)
            except ValueError as exc:
                self._log_event("stack_depth_unavailable", error=str(exc))
        if self.use_press and self.plan.source == "upper_vlm":
            try:
                self.buttons = ground_buttons(self.plan, obs)
                for button in self.buttons.values():
                    button.settle = self.config.settle_button_release
                self._log_event("press_targets", targets=[b.directive() for b in self.buttons.values()])
                if self.buttons and self.config.focus_press_prompt:
                    # Pick a static tool-specific prefix before the first policy request.
                    task_prompt = lower_system_prompt(self.episode_id, lower_protocol="json")
                    home = task_prompt.rpartition("RETURN-TO-ORIGIN REQUIREMENT:")
                    self.static_system_prompt = FOCUSED_PROMPT + (home[1] + home[2] if home[1] else "")
                    self.messages = [{"role": "system", "content": self.static_system_prompt}]
            except ValueError as exc:
                self._log_event("press_disabled", error=str(exc))
        if not self.buttons and (first_sg.anchor_bbox_xyxy or first_sg.anchor_pixel_uv):
            self._run_grounding_override(
                obs,
                pixel_uv=first_sg.anchor_pixel_uv,
                bbox_xyxy=first_sg.anchor_bbox_xyxy,
            )

        self._ground_stack(obs, first_sg)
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

            if self.resume_home and self.return_to_origin_unlocked:
                self.resume_home = False
                self._log_event("resume_home_after_budget")
                obs, overlay, meta, tcp_summary = self._maybe_run_auto_return_home(
                    obs, overlay, meta, tcp_summary
                )
                need_append_obs = True
                continue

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

            button = self.buttons.get(self.plan.active_index())
            press_mode = None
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
                    split_long_descent=self.config.enable_motion_refinement,
                    allow_press_step=button is not None,
                    allow_stack_step=self.stack_tools,
                )
                clamped_from = raw_action.pop("_clamped_from", None)
                if raw_action.get("observation_id") != obs.robot.observation_id:
                    raise ValueError(
                        f"stale observation_id {raw_action.get('observation_id')!r}; "
                        f"expected {obs.robot.observation_id!r}"
                    )
                if raw_action["stage"] in ("pick_step", "place_step", "clear_step") and self.stack_tools:
                    request = raw_action
                    target = self._block_target(obs)
                    raw_action, step_mode = compile_stack_step(
                        request, target, obs.state, self.milestones.holding_by_role[request["role"]],
                        self.config.max_downward_step_mm,
                    )
                    self._log_event("block_request", request=request, mode=step_mode, target=target)
                if raw_action["stage"] == "press_step" and button:
                    request = raw_action
                    raw_action, press_mode = button.compile(request, obs.state, self.config.max_downward_step_mm)
                    self._log_event("press_request", request=request, mode=press_mode)
                if (self.stack_enabled or self.container_task) and self.config.guard_stack_release:
                    lifted = protect_release(
                        raw_action, obs.state,
                        self.milestones.pending_release_z(raw_action.get("role", "")),
                    )
                    if lifted is not raw_action:
                        self.milestones.mark_release_guarded(lifted["role"])
                        self._log_event("motion_refined", reason="release_clearance",
                                        request=raw_action, action=lifted)
                        raw_action = lifted
                refinement = None
                if self.config.enable_motion_refinement:
                    split = raw_action.pop("_split", False)
                    raw_action, refinement = refine_motion(
                        raw_action, obs.state.get("tcp_poses", {}), self.config,
                        top_down=active_sg.must_be_top_down,
                        holding=self.milestones.holding_by_role.get(raw_action.get("role"), False),
                    )
                    if split and not refinement:
                        refinement = "split_descent"
                    if refinement:
                        self._log_event("motion_refined", reason=refinement, action=raw_action)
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

            if self.bin_history is not None:
                hand = self.plan.single_arm_lock or active_sg.assigned_arm
                self.bin_history.observe(active_sg,hand,self.destinations.get(active_sg.id),
                                         obs,overlay,self.milestones.holding_by_role.get(hand,False))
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
            if refinement:
                model_feedback["partial_motion"] = {
                    "reason": refinement, "executed_request": compiled_action,
                    "next": "Gripper held. Re-read measured pose and issue the next checked action.",
                }
            if clamped_from is not None and not refinement:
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

            if button:
                # Closing empty jaws is not a pickup. Use measured down/up cycles,
                # even if the policy chose an ordinary motion instead of press_step.
                milestone = None
                if compiled_action.get("role") == button.role:
                    try:
                        depression = button.depression(obs)
                    except ValueError:
                        depression = None
                    edge = button.observe(obs.state, feedback, depression_mm=depression)
                    self._log_event("press_measurement", group=self.plan.active_index(),
                                    cap_displacement_mm=depression, mode=press_mode)
                    if edge:
                        self._log_event("press_edge", edge=edge, mode=press_mode,
                                        group=self.plan.active_index(), ledger=button.directive())
                        if button.cycles == button.repeats:
                            following = self.plan.advance()
                            self.grounded_anchor = None
                            self.last_audit = None
                            self._reset_lower_session(reason="Estimated complete presses, next target")
                            if following and following.action_phase == "return_to_origin":
                                self.return_to_origin_unlocked = True
                                obs, overlay, meta, tcp_summary = self._maybe_run_auto_return_home(
                                    obs, overlay, meta, tcp_summary
                                )
                        continue
                # Intentional repeated strokes are not spatial stagnation.
                if press_mode and not stops:
                    continue

            if self.config.enable_motion_refinement:
                role = compiled_action["role"]
                if self.blocked[role].record(feedback):
                    recovery = self._execute_safe_retreat_override(
                        obs=obs, tcp_before=tcp_summary, role=role, reopen=False
                    )
                    if recovery is not None:
                        obs, overlay, meta, tcp_summary = recovery
                        self.grounded_anchor = None
                        self.last_audit = {
                            "status": "zero_substeps",
                            "correction": "Inspect the new pose after retreat. Re-localize from current RGB-D. "
                            "Keep the grip unchanged and choose a different approach.",
                        }
                        self._reset_lower_session(reason="Two blocked motions with zero substeps")
                        self._log_event("blocked_recovery", role=role, stops=stops)
                        continue

            if milestone is not None:
                comparison = None
                if self.stack_enabled and milestone.kind == "placement_check":
                    comparison = compare_release(obs,self.stack_support,self.stack_table)
                    if comparison is None and self.config.enable_wrist_stack:
                        try:
                            comparison = wrist_release(obs, self.stack_support, self.stack_item)
                        except (ValueError, KeyError, np.linalg.LinAlgError) as exc:
                            self._log_event("stack_wrist_unavailable", error=str(exc))
                    if comparison:
                        milestone.details["measured_stack"] = comparison
                        self._log_event("stack_measurement", measurement=comparison)
                history = None
                if self.bin_history is not None and milestone.kind=="placement_check":
                    history = self.bin_history.take(active_sg,milestone.role)
                    self._log_event("bin_release_views",subgoal=active_sg.id,frames=len(history or []))
                ver = self.supervisor.verify_milestone(
                    **({"release_views":history} if history else {}),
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
                    compatible = not self.config.enable_motion_refinement or matches_milestone(
                        self.plan.active_subgoal(), milestone
                    )
                    if self.stable and compatible:
                        retry = retry_pick(self.plan, milestone, ver, obs.state, self.retries)
                        if retry:
                            self.milestones.mark_grasp_failed(milestone.role)
                            self.grounded_anchor = None
                            if (self.transfer and milestone.kind=="grasp_check"
                                    and not obs.state["gripper_open"][milestone.role]):
                                self.recheck_after_open = (retry.id,milestone.role)
                            else:
                                self._ground_stack(obs, retry)
                            self._log_event("reacquire", trigger=milestone.kind, subgoal=retry.id,
                                            measured=bool(self.grounded_anchor), pixel=retry.anchor_pixel_uv)
                            self._reset_lower_session(reason="Visual failure, reacquire the same object from current RGB-D")
                            continue
                    if ver.target_verified == "true" and not compatible:
                        self._log_event("phase_held", phase=active_sg.action_phase,
                                        trigger=milestone.kind, role=milestone.role)
                        self.last_audit["status"] = "intermediate_only"
                    if ver.target_verified == "true" and compatible:
                        if ver.verdict == "passed":
                            if self.transfer and milestone.kind=="placement_check":
                                site=self.relay_sites.get(active_sg.id)
                                if site is None and self.container_task==geometry.BOWL:
                                    dest=self.destinations.get(active_sg.id)
                                    if dest:
                                        site=transfer.Face(tuple(dest[0]),dest[1],0.,tuple(active_sg.anchor_pixel_uv),dest[2])
                                self.transfer_clear=(milestone.role,site) if site else None
                            if self.shared_stack and milestone.kind == "placement_check":
                                self.previous_place_role = milestone.role
                            if comparison:
                                self.stack_pixel = comparison["new_top"]["top_pixel"]
                                self.last_verified_top = top_from_comparison(comparison)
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
                            if next_sg:
                                self._ground_stack(obs, next_sg)
                                if self.stack_enabled or self.container_task:
                                    self._reset_lower_session(reason="Verified manipulation subgoal, use new target")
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
                    if not ((self.stack_enabled or self.container_task) and compatible and ver.verdict == "passed"
                            and ver.target_verified == "true") and (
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
