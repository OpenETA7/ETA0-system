"""System-2 Upper Supervisor (frontier VLM) using strict XML <tool_call> interfaces.

Responsibilities:
1. Turn-0 scene grounding & subgoal decomposition (`submit_plan`)
2. Event-triggered visual closed-loop verification (`verify_subgoal`)
3. Stall / heartbeat surgical recovery (`diagnose_recovery`)

Anti-failure invariants from prior LIBERO & RoboDojo experiments:
- Never emits low-level 6-DoF deltas or frequent periodic micromanagement.
- Never declares benchmark completion or aborts a running episode early.
- Uses explicit appearance, landmark relations, and calibrated external pixel coordinates
  rather than assuming image left/right aligns with world frame axes.
- Strictly uses `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`.
"""

from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robodojo_dual.config import (
    DETAILED_INSTRUCTIONS,
    RETURN_TO_ORIGIN_TASKS,
    SINGLE_ARM_TASKS,
    DualSystemConfig,
    canonical_task_name,
)
from robodojo_dual.detectors import EpisodeBudget, MilestoneTrigger, StallSignal
from robodojo_dual.press import PLAN_HINT
from robodojo_dual.shared_stack import SHARED_HINT
from robodojo_dual.primitives import encode_pil_jpeg
from robodojo_dual.protocol import (
    parse_bool_str,
    parse_optional_int_vec,
    parse_upper_xml_tool_call,
)

UpperPolicyFn = Callable[[list[dict[str, Any]]], dict[str, Any]]

CAMERA_FRAME_NOTICE = (
    "Camera image left/right may NOT align with robot world X/Y axes. "
    "Always identify objects by color, shape, relative visual landmarks, and exact external "
    "image pixel coordinates [u, v] or [x0, y0, x1, y1] rather than vague left/right directions."
)

_VALID_ARMS = frozenset({"left", "right", "either"})
_VALID_PHASES = frozenset(
    {
        "pitch_top_down",
        "approach_and_grasp",
        "transport_and_place",
        "push_align",
        "insert_or_press",
        "return_to_origin",
    }
)
_VALID_VERDICTS = frozenset({"passed", "retry_current", "replan", "advance_to_return_home"})
_VALID_OVERRIDES = frozenset(
    {
        "none",
        "safe_retreat",
        "reopen_and_retreat",
        "anchor_pixel",
        "anchor_bbox",
        "switch_arm",
        "unlock_return_home",
    }
)


_PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
PLAN_SYSTEM_PROMPT = (_PROMPT_DIR / "upper_plan.txt").read_text(encoding="utf-8")
VERIFY_SYSTEM_PROMPT = (_PROMPT_DIR / "upper_verify.txt").read_text(encoding="utf-8")
RECOVERY_SYSTEM_PROMPT = (_PROMPT_DIR / "upper_recovery.txt").read_text(encoding="utf-8")


@dataclass
class Subgoal:
    id: str
    summary: str
    target_cue: str
    assigned_arm: str = "either"
    action_phase: str = "approach_and_grasp"
    must_be_top_down: bool = True
    forbidden_actions: str = ""
    anchor_pixel_uv: list[int] | None = None
    anchor_bbox_xyxy: list[int] | None = None
    status: str = "pending"  # pending | active | completed
    repeat_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "summary": self.summary,
            "target_cue": self.target_cue,
            "assigned_arm": self.assigned_arm,
            "action_phase": self.action_phase,
            "must_be_top_down": self.must_be_top_down,
            "forbidden_actions": self.forbidden_actions,
            "anchor_pixel_uv": self.anchor_pixel_uv,
            "anchor_bbox_xyxy": self.anchor_bbox_xyxy,
            "status": self.status,
            **({"repeat_count": self.repeat_count} if self.repeat_count else {}),
        }


@dataclass
class EpisodePlan:
    subgoals: list[Subgoal]
    single_arm_lock: str | None = None
    requires_return_to_origin: bool = False
    task_notes: str = ""
    source: str = "upper_vlm"

    def active_index(self) -> int:
        for idx, sg in enumerate(self.subgoals):
            if sg.status == "active":
                return idx
        for idx, sg in enumerate(self.subgoals):
            if sg.status == "pending":
                sg.status = "active"
                return idx
        return max(0, len(self.subgoals) - 1)

    def active_subgoal(self) -> Subgoal:
        return self.subgoals[self.active_index()]

    def advance(self) -> Subgoal | None:
        idx = self.active_index()
        self.subgoals[idx].status = "completed"
        if idx + 1 < len(self.subgoals):
            self.subgoals[idx + 1].status = "active"
            return self.subgoals[idx + 1]
        return None

    def progress_str(self) -> str:
        done = sum(1 for sg in self.subgoals if sg.status == "completed")
        return f"{done}/{len(self.subgoals)} subgoals completed"

    def ledger_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "id": sg.id,
                "status": sg.status,
                "summary": sg.summary,
                "assigned_arm": sg.assigned_arm,
                "action_phase": sg.action_phase,
            }
            for sg in self.subgoals
        ]


@dataclass
class VerificationDecision:
    verdict: str
    target_verified: str
    observed_state: str
    correction: str
    override_action: str = "none"
    anchor_pixel_uv: list[int] | None = None
    anchor_bbox_xyxy: list[int] | None = None
    uncertainty: str = ""


@dataclass
class RecoveryDecision:
    diagnosis: str
    recovery_strategy: str
    override_action: str = "none"
    assigned_arm: str = "keep"
    anchor_pixel_uv: list[int] | None = None
    anchor_bbox_xyxy: list[int] | None = None
    reset_lower_context: bool = False
    uncertainty: str = ""


def _parse_subgoals_param(raw: str) -> list[Subgoal]:
    text = raw.strip()
    if not text:
        raise ValueError("subgoals parameter is empty")

    # Preferred format: XML <subgoal>...</subgoal> elements.
    if "<subgoal" in text:
        wrapped = f"<root>{text}</root>"
        try:
            root = ET.fromstring(wrapped)
        except ET.ParseError as exc:
            raise ValueError(f"malformed <subgoal> XML: {exc}") from exc
        nodes = [el for el in root.iter("subgoal")]
        if not nodes:
            raise ValueError("no <subgoal> elements found")
        out: list[Subgoal] = []
        for idx, node in enumerate(nodes, start=1):
            fields = {child.tag.strip(): (child.text or "").strip() for child in node}
            sg_id = fields.get("id") or f"sg_{idx}"
            summary = fields.get("summary") or ""
            if not summary:
                raise ValueError(f"subgoal {sg_id} missing <summary>")
            arm = (fields.get("assigned_arm") or "either").lower()
            if arm not in _VALID_ARMS:
                arm = "either"
            phase = (fields.get("action_phase") or "approach_and_grasp").lower()
            if phase not in _VALID_PHASES:
                phase = "approach_and_grasp"
            forbid = fields.get("forbidden_actions") or ""
            if forbid.lower() in ("none", "n/a", "null"):
                forbid = ""
            out.append(
                Subgoal(
                    id=sg_id,
                    repeat_count=int(fields["repeat_count"]) if fields.get("repeat_count", "").isdecimal() else 0,
                    summary=summary,
                    target_cue=fields.get("target_cue") or summary,
                    assigned_arm=arm,
                    action_phase=phase,
                    must_be_top_down=parse_bool_str(fields.get("must_be_top_down"), default=True),
                    forbidden_actions=forbid,
                    anchor_pixel_uv=parse_optional_int_vec(
                        fields.get("anchor_pixel_uv"), 2, "anchor_pixel_uv"
                    ),
                    anchor_bbox_xyxy=parse_optional_int_vec(
                        fields.get("anchor_bbox_xyxy"), 4, "anchor_bbox_xyxy"
                    ),
                    status="active" if idx == 1 else "pending",
                )
            )
        return out[:8]

    # Tolerant fallback: JSON list inside <parameter=subgoals>...</parameter>.
    try:
        items = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"subgoals must be <subgoal> XML or JSON array: {exc}") from exc
    if not isinstance(items, list) or not items:
        raise ValueError("subgoals JSON must be a non-empty list")
    out = []
    for idx, item in enumerate(items[:8], start=1):
        if not isinstance(item, dict) or not item.get("summary"):
            raise ValueError(f"subgoal #{idx} missing summary")
        arm = str(item.get("assigned_arm") or "either").lower()
        phase = str(item.get("action_phase") or "approach_and_grasp").lower()
        px = item.get("anchor_pixel_uv")
        box = item.get("anchor_bbox_xyxy")
        out.append(
            Subgoal(
                id=str(item.get("id") or f"sg_{idx}"),
                summary=str(item["summary"]),
                target_cue=str(item.get("target_cue") or item["summary"]),
                assigned_arm=arm if arm in _VALID_ARMS else "either",
                action_phase=phase if phase in _VALID_PHASES else "approach_and_grasp",
                must_be_top_down=bool(item.get("must_be_top_down", True)),
                forbidden_actions=str(item.get("forbidden_actions") or ""),
                anchor_pixel_uv=[int(round(x)) for x in px]
                if isinstance(px, list) and len(px) == 2
                else None,
                anchor_bbox_xyxy=[int(round(x)) for x in box]
                if isinstance(box, list) and len(box) == 4
                else None,
                status="active" if idx == 1 else "pending",
            )
        )
    return out


def fallback_plan(episode_id: str, instruction: str) -> EpisodePlan:
    """Deterministic zero-upper-call fallback plan when upper VLM is disabled or unavailable."""
    task = canonical_task_name(episode_id)
    requires_home = task in RETURN_TO_ORIGIN_TASKS
    must_top_down = task != "align_blocks"
    phase = "push_align" if task == "align_blocks" else "approach_and_grasp"
    subgoals = [
        Subgoal(
            id="sg_1",
            summary=instruction.strip() or f"Complete RoboDojo task {task}",
            target_cue=instruction.strip() or task,
            assigned_arm="either",
            action_phase=phase,
            must_be_top_down=must_top_down,
            forbidden_actions="Do not pick up blocks; push along the tabletop with the set square."
            if task == "align_blocks"
            else "",
            status="active",
        )
    ]
    if requires_home:
        subgoals.append(
            Subgoal(
                id="sg_return_home",
                summary=(
                    "Open both grippers, lift clear (z >= 880 mm), and return both arms "
                    "to their initial poses."
                ),
                target_cue="Initial start poses for left and right arms",
                assigned_arm="either",
                action_phase="return_to_origin",
                must_be_top_down=False,
                status="pending",
            )
        )
    return EpisodePlan(
        subgoals=subgoals,
        single_arm_lock=None,
        requires_return_to_origin=requires_home,
        task_notes="Fallback single-stage plan (upper planner disabled or unavailable).",
        source="fallback",
    )


def _extract_reply_text(response: dict[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("upper VLM response missing choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    if not isinstance(content, str) or not content.strip():
        raise ValueError("upper VLM response has empty content")
    return content


class UpperSupervisor:
    """Bounded, XML-native System-2 supervisor for RoboDojo."""

    def __init__(self, policy: UpperPolicyFn | None, config: DualSystemConfig) -> None:
        self.policy = policy
        self.config = config

    def _call_with_xml_retry(
        self,
        *,
        system_prompt: str,
        user_parts: list[dict[str, Any]],
        allowed_functions: frozenset[str],
        budget: EpisodeBudget,
        parser: Callable[[dict[str, str]], Any],
        is_turn0: bool = False,
    ) -> Any:
        if self.policy is None:
            return None
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_parts},
        ]
        attempts = 1 + max(0, self.config.upper_parse_retries)
        for attempt in range(attempts):
            ok, _reason = budget.can_call_upper(is_turn0=is_turn0)
            if not ok:
                return None
            t0 = time.monotonic()
            try:
                response = self.policy(messages)
            except Exception:
                budget.upper_wall_seconds += time.monotonic() - t0
                budget.upper_calls += 1
                return None
            budget.upper_wall_seconds += time.monotonic() - t0
            budget.upper_calls += 1
            try:
                raw = _extract_reply_text(response)
                _, params = parse_upper_xml_tool_call(raw, allowed_functions=allowed_functions)
                return parser(params)
            except (ValueError, TypeError, KeyError) as exc:
                if attempt + 1 >= attempts:
                    return None
                assistant_content = ""
                choices = response.get("choices") if isinstance(response, dict) else None
                if isinstance(choices, list) and choices:
                    msg = choices[0].get("message") or {}
                    assistant_content = str(msg.get("content") or "")
                messages.append({"role": "assistant", "content": assistant_content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"XML format/value error: {exc}. Reply with EXACTLY ONE valid "
                            "<tool_call><function=...><parameter=...>...</parameter>"
                            "</function></tool_call>."
                        ),
                    }
                )
        return None

    def plan_episode(
        self,
        *,
        episode_id: str,
        instruction: str,
        external_rgb: Any,
        wrist_overlay_rgb: Any,
        tcp_summary: dict[str, Any],
        budget: EpisodeBudget,
        shared_pixels: list[list[int]] | None = None,
    ) -> EpisodePlan:
        task = canonical_task_name(episode_id)
        default_home = task in RETURN_TO_ORIGIN_TASKS
        if not self.config.enable_turn0_plan or self.policy is None:
            return fallback_plan(episode_id, instruction)

        payload = {
            "episode_id": episode_id,
            "task": task,
            "instruction": instruction,
            "official_task_details": DETAILED_INSTRUCTIONS.get(task, ""),
            "known_return_to_origin_task": default_home,
            "single_arm_recommended": task in SINGLE_ARM_TASKS,
            "tcp_summary_mm": tcp_summary,
        }
        if self.config.container_geometry and task in ("put_bottles_into_dustbin","stack_bowls","pack_objects_into_box"):
            payload["geometry_guidance"] = (
                "Use explicit left/right pairs, one approach_and_grasp then one transport_and_place "
                "for each loose item, same arm within a pair. Supply anchor_pixel_uv at object center "
                "and tight anchor_bbox_xyxy for each pickup. Give the visible opening center for each "
                "place. Start with the easiest reachable object. Bowls use automatic rim offset, "
                "give the full bowl center. Keep one bowl as base within reach of both hands. "
                + ("For bottles start with a lying bottle if present, using the nearest arm. "
                   "Use the visible bin opening for every final release." if self.config.transfer_planning else
                   "For bottles start with the one closest to the bin, using the bin-side hand."))
            if self.config.transfer_planning:
                payload["geometry_guidance"] += (
                    " Prefer compact, low objects within reach first. Do not lock a hand unless required "
                    "by the task. The harness checks reach and can add an intermediate tabletop handoff.")
        if self.config.container_geometry and task=="pack_objects_into_box":
            payload["packing_axis"] = (
                "In each pickup target_cue include LEFT_END=[u,v] using the current pixel of the "
                "car front, shoe toe, hammer head or toothbrush head which should ultimately face left. "
                "Choose a placement pixel in a free row of the opening, clear of the flaps.")
        if shared_pixels:
            payload["shared_table_pixels_uv"] = shared_pixels
        user_parts = [
            {
                "type": "text",
                "text": (
                    "Initial External RGB (use pixel coordinates [u, v] in this image for anchors):"
                ),
            },
            encode_pil_jpeg(external_rgb),
            {"type": "text", "text": "Initial Wrist RGB with TCP overlay:"},
            encode_pil_jpeg(wrist_overlay_rgb),
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)},
        ]

        def _parse_plan(params: dict[str, str]) -> EpisodePlan:
            subgoals = _parse_subgoals_param(params.get("subgoals", ""))
            if self.config.enable_press_step and task == "press_by_number":
                for sg in subgoals:
                    if sg.action_phase != "return_to_origin" and (
                        sg.action_phase != "insert_or_press" or not 1 <= sg.repeat_count <= 20
                        or not sg.anchor_pixel_uv or sg.assigned_arm == "either"
                    ):
                        raise ValueError("Each button needs repeat_count, center pixel, left or right arm")
            lock_raw = (params.get("single_arm_lock") or "none").strip().lower()
            single_arm_lock = lock_raw if lock_raw in ("left", "right") else None
            req_home = default_home or parse_bool_str(
                params.get("requires_return_to_origin"), default=default_home
            )
            if req_home and not any(sg.action_phase == "return_to_origin" for sg in subgoals):
                subgoals.append(
                    Subgoal(
                        id="sg_return_home",
                        summary=(
                            "Open both grippers, lift clear (z >= 880 mm), and return both arms "
                            "to their initial poses."
                        ),
                        target_cue="Initial start poses for left and right arms",
                        assigned_arm="either",
                        action_phase="return_to_origin",
                        must_be_top_down=False,
                        status="pending",
                    )
                )
            return EpisodePlan(
                subgoals=subgoals,
                single_arm_lock=single_arm_lock,
                requires_return_to_origin=req_home,
                task_notes=(params.get("task_notes") or "").strip(),
                source="upper_vlm",
            )

        plan = self._call_with_xml_retry(
            system_prompt=(
                PLAN_SYSTEM_PROMPT.replace("1 to 6", "1 to 8") + SHARED_HINT
                if shared_pixels else
                PLAN_SYSTEM_PROMPT + PLAN_HINT
                if self.config.enable_press_step and task == "press_by_number" else
                PLAN_SYSTEM_PROMPT.replace("1 to 6", "1 to 8")
                + "\nUse separate approach_and_grasp and transport_and_place subgoals per "
                "pick-and-place object. Never advance to the next object before placement. "
                "For stacking, keep the bottom object still and prefer one reachable arm for "
                "the entire stack. Specify the destination in placement cues. "
                "The runner adds required arm return automatically. Keep XML concise."
                if self.config.enable_motion_refinement else PLAN_SYSTEM_PROMPT
            ),
            user_parts=user_parts,
            allowed_functions=frozenset({"submit_plan"}),
            budget=budget,
            parser=_parse_plan,
            is_turn0=True,
        )
        return plan if plan is not None else fallback_plan(episode_id, instruction)

    def verify_milestone(
        self,
        *,
        episode_id: str,
        instruction: str,
        plan: EpisodePlan,
        trigger: MilestoneTrigger,
        external_rgb: Any,
        wrist_overlay_rgb: Any,
        tcp_summary: dict[str, Any],
        recent_events: list[dict[str, Any]],
        budget: EpisodeBudget,
        release_views=None,
    ) -> VerificationDecision | None:
        if not self.config.enable_milestone_qa or self.policy is None:
            return None
        payload = {
            "episode_id": episode_id,
            "instruction": instruction,
            "milestone_trigger": {
                "kind": trigger.kind,
                "role": trigger.role,
                "reason": trigger.reason,
                "details": trigger.details,
            },
            "active_subgoal": plan.active_subgoal().to_dict(),
            "subgoal_ledger": plan.ledger_summary(),
            "requires_return_to_origin": plan.requires_return_to_origin,
            "tcp_summary_mm": tcp_summary,
            "recent_actions": recent_events[-5:],
        }
        user_parts = [
            {"type": "text", "text": "Latest External RGB:"},
            encode_pil_jpeg(external_rgb),
            {"type": "text", "text": "Latest Wrist RGB with measured TCP overlay:"},
            encode_pil_jpeg(wrist_overlay_rgb),
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)},
        ]

        if (self.config.stable_grasp or (self.config.transfer_planning and canonical_task_name(episode_id) in
                ("stack_bowls","pack_objects_into_box","put_bottles_into_dustbin"))) and trigger.kind in ("grasp_check", "placement_check"):
            user_parts.append({"type":"text", "text":
                "On a confirmed miss or drop, return retry_current and target_verified=false. "
                "Give anchor_pixel_uv on the visible loose object's top, NOT its destination. "
                "If invisible, still held, or ambiguous, omit that pixel. Never regrasp a completed layer."})
        if (self.config.transfer_planning and canonical_task_name(episode_id)=="stack_bowls"
                and trigger.kind=="placement_check"):
            user_parts.append({"type":"text","text":
                "Inspect both views for a stable stack with a level base and the released bowl "
                "supported inside the previous one. A modest tilt of a nested upper bowl or "
                "offset between visible rims alone does not indicate failure. If the new bowl "
                "is resting securely in the stack and clear of the fingers, pass this placement. "
                "Retry if it is perched outside, slipping, held or has fallen."})
        if (release_views and self.config.transfer_planning and trigger.kind=="placement_check"
                and canonical_task_name(episode_id)=="put_bottles_into_dustbin"):
            for label,image in release_views:
                user_parts.extend([{"type":"text","text":label},encode_pil_jpeg(image)])
            user_parts.append({"type":"text","text":
                "These earlier views precede the latest images above. Check the same bottle's path "
                "into the bin and its release. It may be hidden below the rim afterwards. "
                "A clear entry, empty fingers and no rebound outside can verify placement. "
                "Disappearance alone is inconclusive. If uncertain, specify a single useful view "
                "to inspect without disturbing any other item."})
        if self.config.transfer_planning and plan.active_subgoal().id.startswith("relay_put_"):
            user_parts.append({"type":"text","text":
                "This is a temporary transfer, not final placement. Verify the object was released "
                "stably on the shared spot. Use passed if so. Do not unlock home."})
        if trigger.details.get("measured_stack"):
            user_parts.append({"type":"text", "text":
                "Use the measured_stack data for 3D support, with RGB to confirm object identity. "
                "A stable cube on the correct support does not need perfect overlap. Compare lateral "
                "offset to the support half-width. Do not infer displacement from image Y alone. "
                "If the order is correct and the stack is stable, pass this placement and continue."})

        def _parse_verify(params: dict[str, str]) -> VerificationDecision:
            verdict = (params.get("verdict") or "retry_current").strip().lower()
            if verdict not in _VALID_VERDICTS:
                verdict = "retry_current"
            override = (params.get("override_action") or "none").strip().lower()
            if override not in _VALID_OVERRIDES:
                override = "none"
            target_verified = (params.get("target_verified") or "uncertain").strip().lower()
            if target_verified not in ("true", "false", "uncertain"):
                target_verified = "uncertain"
            return VerificationDecision(
                verdict=verdict,
                target_verified=target_verified,
                observed_state=(params.get("observed_state") or "").strip(),
                correction=""
                if (params.get("correction") or "").strip().lower() == "none"
                else (params.get("correction") or "").strip(),
                override_action=override,
                anchor_pixel_uv=parse_optional_int_vec(
                    params.get("anchor_pixel_uv"), 2, "anchor_pixel_uv"
                ),
                anchor_bbox_xyxy=parse_optional_int_vec(
                    params.get("anchor_bbox_xyxy"), 4, "anchor_bbox_xyxy"
                ),
                uncertainty=(params.get("uncertainty") or "").strip(),
            )

        return self._call_with_xml_retry(
            system_prompt=(
                VERIFY_SYSTEM_PROMPT
                + "\nA secure grasp only verifies approach_and_grasp. For transport_and_place "
                "look for release at the correct target and a stable placement; open empty "
                "fingers after a correct release are expected. If misplaced, give a fresh "
                "anchor for regrasp. Do not ask to release an object already held securely "
                "during transport. Only unlock home when all manipulations are verified."
                if self.config.enable_motion_refinement else VERIFY_SYSTEM_PROMPT
            ),
            user_parts=user_parts,
            allowed_functions=frozenset({"verify_subgoal"}),
            budget=budget,
            parser=_parse_verify,
        )

    def diagnose_recovery(
        self,
        *,
        episode_id: str,
        instruction: str,
        plan: EpisodePlan,
        signal: StallSignal,
        external_rgb: Any,
        wrist_overlay_rgb: Any,
        tcp_summary: dict[str, Any],
        recent_events: list[dict[str, Any]],
        budget: EpisodeBudget,
    ) -> RecoveryDecision | None:
        if not self.config.enable_stall_recovery or self.policy is None:
            return None
        payload = {
            "episode_id": episode_id,
            "instruction": instruction,
            "stall_signal": {
                "kind": signal.kind,
                "role": signal.role,
                "summary": signal.summary,
                "details": signal.details,
            },
            "active_subgoal": plan.active_subgoal().to_dict(),
            "subgoal_ledger": plan.ledger_summary(),
            "single_arm_lock": plan.single_arm_lock,
            "requires_return_to_origin": plan.requires_return_to_origin,
            "tcp_summary_mm": tcp_summary,
            "recent_actions": recent_events[-6:],
        }
        user_parts = [
            {"type": "text", "text": "Latest External RGB:"},
            encode_pil_jpeg(external_rgb),
            {"type": "text", "text": "Latest Wrist RGB with measured TCP overlay:"},
            encode_pil_jpeg(wrist_overlay_rgb),
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)},
        ]

        def _parse_recovery(params: dict[str, str]) -> RecoveryDecision:
            override = (params.get("override_action") or "none").strip().lower()
            # Recovery cannot unlock return-to-origin without verified placement QA.
            if override not in _VALID_OVERRIDES or override == "unlock_return_home":
                override = "none"
            arm = (params.get("assigned_arm") or "keep").strip().lower()
            if arm not in ("left", "right", "keep"):
                arm = "keep"
            reset_ctx = parse_bool_str(
                params.get("reset_lower_context"),
                default=(self.config.recovery_policy == "hint_and_reset"),
            )
            return RecoveryDecision(
                diagnosis=(params.get("diagnosis") or "").strip(),
                recovery_strategy=(params.get("recovery_strategy") or "").strip(),
                override_action=override,
                assigned_arm=arm,
                anchor_pixel_uv=parse_optional_int_vec(
                    params.get("anchor_pixel_uv"), 2, "anchor_pixel_uv"
                ),
                anchor_bbox_xyxy=parse_optional_int_vec(
                    params.get("anchor_bbox_xyxy"), 4, "anchor_bbox_xyxy"
                ),
                reset_lower_context=reset_ctx,
                uncertainty=(params.get("uncertainty") or "").strip(),
            )

        return self._call_with_xml_retry(
            system_prompt=RECOVERY_SYSTEM_PROMPT,
            user_parts=user_parts,
            allowed_functions=frozenset({"diagnose_recovery"}),
            budget=budget,
            parser=_parse_recovery,
        )
