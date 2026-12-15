"""Anti-contamination System 2 -> System 1 handoff contract and conflict telemetry.

Encodes empirically validated dual-system handoff invariants from ACL 2027:
1. Strip raw System 2 clarification questions by default (eliminates packaging /
   attribute contamination; +21.9 pp in paired dev ablation).
2. Block unverified slow-brain visual prose (``vision_inline``) by default.
3. Keep optional 2D/3D visual anchors strictly advisory alongside clean confirmed
   text, with graceful fallback to ``text_slot_only`` on invalid coordinates.
4. Provide white-box Fast-Brain conflict telemetry (distance between Slow Brain's
   visual anchor and ETA0-27B's own first visual query; Rank AUC = 1.00 on
   detecting slow-brain mis-pointing).
5. Support persistent confirmation echo on late confirmations (until the next
   physical action executes), while blocking post-fold full-prompt refreshes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from eta0.architecture.user_simulator import assert_no_privileged_leak


class HandoffContaminationError(ValueError):
    """Raised when a System 2 -> System 1 handoff violates an anti-contamination invariant."""


class HandoffMode(str, Enum):
    """Supported System 2 -> System 1 intent transfer channels."""

    TEXT_SLOT_ONLY = "text_slot_only"
    TEXT_NAME_DESC = "text_name_desc"
    VISUAL_ANCHOR_ADVISORY = "visual_anchor_advisory"


@dataclass(frozen=True)
class HandoffPolicyConfig:
    """Enforceable anti-contamination policy for System 2 -> System 1 handoff."""

    mode: HandoffMode = HandoffMode.TEXT_SLOT_ONLY
    strip_upper_question: bool = True
    allow_slow_vision_text: bool = False
    allow_full_prompt_refresh_after_fold: bool = False
    late_confirmation_echo: bool = True
    conflict_pixel_threshold_px: float = 45.0
    conflict_metric_threshold_mm: float = 80.0


@dataclass(frozen=True)
class VisualAnchor:
    """Advisory, fallible 2D/3D visual cue emitted by a black-box Slow Brain."""

    camera: str
    point_xy_px: tuple[float, float] | None = None
    bbox_xyxy_px: tuple[float, float, float, float] | None = None
    point_base_m: tuple[float, float, float] | None = None
    image_size_wh: tuple[int, int] = (512, 512)
    label: str = ""

    def center_xy_px(self) -> tuple[float, float] | None:
        if self.point_xy_px is not None:
            return (float(self.point_xy_px[0]), float(self.point_xy_px[1]))
        if self.bbox_xyxy_px is not None:
            x0, y0, x1, y1 = self.bbox_xyxy_px
            return (0.5 * (float(x0) + float(x1)), 0.5 * (float(y0) + float(y1)))
        return None

    def is_valid(self) -> bool:
        w, h = self.image_size_wh
        if w <= 0 or h <= 0:
            return False
        center = self.center_xy_px()
        if center is None:
            return False
        u, v = center
        if not (math.isfinite(u) and math.isfinite(v)):
            return False
        if not (0.0 <= u < w and 0.0 <= v < h):
            return False
        if self.bbox_xyxy_px is not None:
            x0, y0, x1, y1 = self.bbox_xyxy_px
            if not (0.0 <= x0 < x1 <= w and 0.0 <= y0 < y1 <= h):
                return False
        if self.point_base_m is not None:
            if not all(math.isfinite(val) for val in self.point_base_m):
                return False
        return True

    def to_advisory_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "advisory_only": True,
            "camera": self.camera,
            "notice": (
                "Fallible slow-brain visual cue. Never override the user's confirmed "
                "text intent; verify against live RGB and depth before moving."
            ),
        }
        center = self.center_xy_px()
        if center is not None:
            payload["point_xy_px"] = [round(center[0], 1), round(center[1], 1)]
        if self.bbox_xyxy_px is not None:
            payload["bbox_xyxy_px"] = [round(float(v), 1) for v in self.bbox_xyxy_px]
        if self.point_base_m is not None:
            payload["point_base_mm"] = [round(float(v) * 1000.0, 1) for v in self.point_base_m]
        if self.label:
            payload["label"] = self.label
        return payload


@dataclass
class HandoffPacket:
    """Validated, contamination-audited intent handoff delivered to System 1."""

    resolved_instruction: str
    effective_mode: HandoffMode
    user_confirmations: tuple[str, ...]
    name_description: str | None = None
    visual_anchor: VisualAnchor | None = None
    anchor_fallback_to_text: bool = False
    late_confirmation: bool = False
    late_echo_active: bool = False
    stripped_upper_questions: int = 0
    privileged_spec_upper_bound: bool = False
    audit_flags: dict[str, Any] = field(default_factory=dict)

    def render_initial_prompt(self) -> str:
        """Render clean System 1 handoff text (never including stripped upper questions)."""
        lines = [self.resolved_instruction.strip()]
        if self.user_confirmations:
            lines.append("Confirmed user specification: " + " ".join(self.user_confirmations))
        if self.name_description:
            lines.append(f"Item reference: {self.name_description.strip()}")
        if self.visual_anchor is not None:
            c = self.visual_anchor.center_xy_px()
            pos_str = (
                f" (~{[round(v * 1000.0, 1) for v in self.visual_anchor.point_base_m]} mm)"
                if self.visual_anchor.point_base_m is not None
                else ""
            )
            lines.append(
                f"Advisory visual cue on {self.visual_anchor.camera} at px "
                f"{[round(c[0], 1), round(c[1], 1)] if c else None}{pos_str} "
                "(fallible; verify against current observation and never override text)."
            )
        return "\n".join(lines)

    def render_late_echo(self) -> str | None:
        """Return concise persistent confirmation echo while waiting for next physical action."""
        if not self.late_echo_active or not self.user_confirmations:
            return None
        return "Reminder of user confirmation: " + " ".join(self.user_confirmations)

    def mark_next_physical_action_executed(self) -> None:
        """Deactivate late-confirmation echo once the next physical action has fired."""
        self.late_echo_active = False

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "effective_mode": self.effective_mode.value,
            "user_confirmations_count": len(self.user_confirmations),
            "has_name_description": self.name_description is not None,
            "has_visual_anchor": self.visual_anchor is not None,
            "anchor_fallback_to_text": self.anchor_fallback_to_text,
            "late_confirmation": self.late_confirmation,
            "stripped_upper_questions": self.stripped_upper_questions,
            "privileged_spec_upper_bound": self.privileged_spec_upper_bound,
            "audit_flags": dict(self.audit_flags),
        }


class AntiContaminationHandoffBuilder:
    """Constructs and audits ``HandoffPacket`` instances under ``HandoffPolicyConfig``."""

    def __init__(self, policy: HandoffPolicyConfig | None = None):
        self.policy = policy or HandoffPolicyConfig()

    def build(
        self,
        *,
        original_prompt: str,
        resolved_instruction: str,
        user_confirmations: list[str] | tuple[str, ...] = (),
        upper_questions: list[str] | tuple[str, ...] = (),
        name_description: str | None = None,
        slow_vision_text: str | None = None,
        visual_anchor: VisualAnchor | None = None,
        actions_executed_so_far: int = 0,
        privileged_spec_upper_bound: bool = False,
    ) -> HandoffPacket:
        """Assemble a contamination-free handoff packet for System 1 (ETA0-27B)."""
        # 1. Block unverified slow-brain visual text guesses (Batch L failure mode).
        if slow_vision_text and slow_vision_text.strip() and not self.policy.allow_slow_vision_text:
            raise HandoffContaminationError(
                "Unverified slow-brain visual text ('vision_inline') is forbidden by "
                "AntiContaminationHandoffBuilder (allow_slow_vision_text=False)."
            )

        clean_instruction = resolved_instruction.strip() or original_prompt.strip()
        assert_no_privileged_leak(clean_instruction)

        clean_confirmations = tuple(c.strip() for c in user_confirmations if c and c.strip())
        for conf in clean_confirmations:
            assert_no_privileged_leak(conf)

        # 2. Enforce stripping of raw System 2 clarification questions (Batch N/O invariant).
        stripped_q = 0
        if self.policy.strip_upper_question and upper_questions:
            stripped_q = len([q for q in upper_questions if q and q.strip()])
            for q in upper_questions:
                q_clean = (q or "").strip()
                if q_clean and len(q_clean) >= 12 and q_clean.lower() in clean_instruction.lower():
                    raise HandoffContaminationError(
                        "Raw System 2 clarification question leaked into resolved_instruction "
                        "despite strip_upper_question=True."
                    )

        # 3. Validate mode-specific channel payloads with safe fallback.
        eff_mode = self.policy.mode
        clean_name_desc: str | None = None
        if eff_mode == HandoffMode.TEXT_NAME_DESC and name_description and name_description.strip():
            clean_name_desc = name_description.strip()
            assert_no_privileged_leak(clean_name_desc)

        eff_anchor: VisualAnchor | None = None
        anchor_fallback = False
        if eff_mode == HandoffMode.VISUAL_ANCHOR_ADVISORY:
            if visual_anchor is not None and visual_anchor.is_valid():
                eff_anchor = visual_anchor
            else:
                eff_mode = HandoffMode.TEXT_SLOT_ONLY
                anchor_fallback = True

        late_conf = actions_executed_so_far > 0 and len(clean_confirmations) > 0
        late_echo = late_conf and self.policy.late_confirmation_echo

        return HandoffPacket(
            resolved_instruction=clean_instruction,
            effective_mode=eff_mode,
            user_confirmations=clean_confirmations,
            name_description=clean_name_desc,
            visual_anchor=eff_anchor,
            anchor_fallback_to_text=anchor_fallback,
            late_confirmation=late_conf,
            late_echo_active=late_echo,
            stripped_upper_questions=stripped_q,
            privileged_spec_upper_bound=privileged_spec_upper_bound,
            audit_flags={
                "strip_upper_question": self.policy.strip_upper_question,
                "allow_slow_vision_text": self.policy.allow_slow_vision_text,
                "allow_full_prompt_refresh_after_fold": (
                    self.policy.allow_full_prompt_refresh_after_fold
                ),
            },
        )

    def should_refresh_full_prompt_after_fold(self) -> bool:
        """Return whether full-instruction refresh is permitted at Stage-C fold (False default)."""
        return self.policy.allow_full_prompt_refresh_after_fold


@dataclass(frozen=True)
class ConflictAssessment:
    """White-box Fast-Brain vs Slow-Brain visual anchor conflict assessment."""

    comparable: bool
    conflict_detected: bool
    pixel_distance_px: float | None
    metric_distance_mm: float | None
    recommended_action: str  # "keep_anchor" | "fallback_to_text_only" | "not_applicable"
    reason: str


class FastBrainConflictMonitor:
    """Detects Slow-Brain visual mis-pointing using deployment-observable Fast-Brain queries.

    Uses zero privileged masks: compares Slow Brain's ``VisualAnchor`` against
    ETA0-27B's own first visual query (``mark_point`` / ``bbox`` center) or 3D
    target backprojection.
    """

    def __init__(
        self,
        *,
        pixel_threshold_px: float = 45.0,
        metric_threshold_mm: float = 80.0,
    ):
        self.pixel_threshold_px = float(pixel_threshold_px)
        self.metric_threshold_mm = float(metric_threshold_mm)
        self.assessments: list[ConflictAssessment] = []

    def assess(
        self,
        anchor: VisualAnchor | None,
        *,
        fast_camera: str | None = None,
        fast_point_xy_px: tuple[float, float] | None = None,
        fast_point_base_m: tuple[float, float, float] | None = None,
    ) -> ConflictAssessment:
        if anchor is None or not anchor.is_valid():
            res = ConflictAssessment(
                comparable=False,
                conflict_detected=False,
                pixel_distance_px=None,
                metric_distance_mm=None,
                recommended_action="not_applicable",
                reason="No active slow-brain visual anchor to compare.",
            )
            self.assessments.append(res)
            return res

        px_dist: float | None = None
        mm_dist: float | None = None
        anchor_px = anchor.center_xy_px()
        if (
            anchor_px is not None
            and fast_point_xy_px is not None
            and (fast_camera is None or fast_camera == anchor.camera)
        ):
            px_dist = float(
                np.linalg.norm(
                    np.asarray(anchor_px, dtype=np.float64)
                    - np.asarray(fast_point_xy_px, dtype=np.float64)
                )
            )

        if anchor.point_base_m is not None and fast_point_base_m is not None:
            mm_dist = float(
                np.linalg.norm(
                    np.asarray(anchor.point_base_m, dtype=np.float64)
                    - np.asarray(fast_point_base_m, dtype=np.float64)
                )
                * 1000.0
            )

        if px_dist is None and mm_dist is None:
            res = ConflictAssessment(
                comparable=False,
                conflict_detected=False,
                pixel_distance_px=None,
                metric_distance_mm=None,
                recommended_action="not_applicable",
                reason="Camera mismatch or missing fast-brain point for anchor comparison.",
            )
            self.assessments.append(res)
            return res

        px_conflict = px_dist is not None and px_dist > self.pixel_threshold_px
        mm_conflict = mm_dist is not None and mm_dist > self.metric_threshold_mm
        conflict = px_conflict or mm_conflict
        if conflict:
            res = ConflictAssessment(
                comparable=True,
                conflict_detected=True,
                pixel_distance_px=round(px_dist, 2) if px_dist is not None else None,
                metric_distance_mm=round(mm_dist, 2) if mm_dist is not None else None,
                recommended_action="fallback_to_text_only",
                reason=(
                    f"Slow-brain anchor diverges from fast-brain first query "
                    f"(px={px_dist}, mm={mm_dist}); drop advisory anchor and trust confirmed text."
                ),
            )
        else:
            res = ConflictAssessment(
                comparable=True,
                conflict_detected=False,
                pixel_distance_px=round(px_dist, 2) if px_dist is not None else None,
                metric_distance_mm=round(mm_dist, 2) if mm_dist is not None else None,
                recommended_action="keep_anchor",
                reason="Slow-brain anchor aligns with fast-brain first query.",
            )
        self.assessments.append(res)
        return res

    def summary(self) -> dict[str, Any]:
        return {
            "total_assessments": len(self.assessments),
            "comparable_count": sum(1 for a in self.assessments if a.comparable),
            "conflicts_detected": sum(1 for a in self.assessments if a.conflict_detected),
            "pixel_threshold_px": self.pixel_threshold_px,
            "metric_threshold_mm": self.metric_threshold_mm,
        }
