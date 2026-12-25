"""Unified budget accounting, milestone visual-QA triggers, and deterministic stall detection."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from robodojo_dual.config import DualSystemConfig


def extract_stop_reasons(feedback: dict[str, Any] | None) -> list[str]:
    """Extract all physical stop reasons reported in a RoboDojo `execute()` feedback dict."""
    if not isinstance(feedback, dict):
        return []
    reasons: list[str] = []
    for step in feedback.get("steps") or ():
        if not isinstance(step, dict):
            continue
        receipt = step.get("receipt")
        if isinstance(receipt, dict):
            stop = receipt.get("stop")
            if isinstance(stop, dict) and stop.get("reason"):
                reasons.append(str(stop["reason"]))
            elif receipt.get("reached_target") is False:
                reasons.append("target_not_reached")
        err = step.get("error")
        if isinstance(err, dict) and err.get("code"):
            reasons.append(str(err["code"]))
        elif isinstance(err, str) and err:
            reasons.append(err)
    return reasons


def _openness_to_cmd(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return "open" if float(value) >= 0.5 else "close"
    except (TypeError, ValueError):
        return None


def extract_gripper_commands(
    action: dict[str, Any], feedback: dict[str, Any] | None
) -> list[tuple[str, str]]:
    """Return [(role, 'open'|'close'), ...] actually executed (never infer after a stopped move)."""
    events: list[tuple[str, str]] = []
    role = str(action.get("role") or "")
    steps = list((feedback or {}).get("steps") or ())
    has_explicit_gripper_step = False
    for step in steps:
        if not isinstance(step, dict):
            continue
        if step.get("tool") == "gripper_control":
            has_explicit_gripper_step = True
            receipt = step.get("receipt") or {}
            if step.get("error") or receipt.get("reached_target") is False:
                continue
            cmd = _openness_to_cmd(receipt.get("requested_openness"))
            if cmd is not None:
                events.append((role, cmd))
    if events:
        return events
    # Never infer a gripper state change if any step stopped/errored, or if an explicit
    # gripper_control step was reported without a valid completion receipt.
    if extract_stop_reasons(feedback) or has_explicit_gripper_step:
        return []
    # When move_to / motion_traj succeeded cleanly (including when feedback["steps"] reports
    # tool="move_to" / "motion_traj" rather than a separate tool="gripper_control" step),
    # read the executed gripper command from the action or its waypoints.
    stage = action.get("stage")
    if stage in ("move_to", "gripper_control"):
        if action.get("gripper") in ("open", "close"):
            events.append((role, str(action["gripper"])))
        else:
            cmd = _openness_to_cmd(action.get("gripper_openness"))
            if cmd is not None:
                events.append((role, cmd))
    elif stage == "motion_traj":
        for wp in action.get("waypoints") or ():
            if not isinstance(wp, dict):
                continue
            if wp.get("gripper") in ("open", "close"):
                events.append((role, str(wp["gripper"])))
            else:
                cmd = _openness_to_cmd(wp.get("gripper_openness"))
                if cmd is not None:
                    events.append((role, cmd))
    return events


@dataclass
class EpisodeBudget:
    """Single unified wall-clock and call/macro budget across System-1 and System-2."""

    config: DualSystemConfig
    start_monotonic: float = field(default_factory=time.monotonic)
    lower_calls: int = 0
    upper_calls: int = 0
    physical_macros: int = 0
    override_macros: int = 0
    rejections: int = 0
    query_calls: int = 0
    upper_wall_seconds: float = 0.0
    lower_wall_seconds: float = 0.0

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.start_monotonic)

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.config.max_wall_seconds - self.elapsed_seconds)

    def can_call_lower(self) -> tuple[bool, str | None]:
        if self.elapsed_seconds >= self.config.max_wall_seconds:
            return False, "wall_time_budget"
        if self.lower_calls >= self.config.max_lower_calls:
            return False, "lower_call_budget"
        return True, None

    def can_execute_macro(self) -> tuple[bool, str | None]:
        if self.elapsed_seconds >= self.config.max_wall_seconds:
            return False, "wall_time_budget"
        if self.physical_macros >= self.config.max_actions:
            return False, "action_budget"
        return True, None

    def can_call_upper(self, *, is_turn0: bool = False) -> tuple[bool, str | None]:
        if self.config.mode == "single" or self.config.max_upper_calls <= 0:
            return False, "upper_disabled"
        if self.elapsed_seconds >= self.config.max_wall_seconds:
            return False, "wall_time_budget"
        if self.upper_calls >= self.config.max_upper_calls:
            return False, "upper_call_budget"
        # Prevent LIBERO-v1-style upper latency starvation after Turn 0.
        if not is_turn0 and self.elapsed_seconds > 15.0:
            if (
                self.upper_wall_seconds / max(self.elapsed_seconds, 1e-6)
            ) >= self.config.max_upper_wall_ratio:
                return False, "upper_wall_ratio_cap"
        return True, None

    def summary(self) -> dict[str, Any]:
        elapsed = self.elapsed_seconds
        return {
            "lower_calls": self.lower_calls,
            "upper_calls": self.upper_calls,
            "physical_macros": self.physical_macros,
            "override_macros": self.override_macros,
            "rejections": self.rejections,
            "query_calls": self.query_calls,
            "elapsed_seconds": round(elapsed, 2),
            "upper_wall_seconds": round(self.upper_wall_seconds, 2),
            "lower_wall_seconds": round(self.lower_wall_seconds, 2),
            "upper_wall_ratio": round(self.upper_wall_seconds / elapsed, 3) if elapsed > 0 else 0.0,
        }


@dataclass
class MilestoneTrigger:
    kind: str  # grasp_check | placement_check
    role: str
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


class MilestoneDetector:
    """Detects physical milestone boundaries (post-grasp/post-release lift) from public state."""

    def __init__(self, config: DualSystemConfig) -> None:
        self.config = config
        self.holding_by_role: dict[str, bool] = {"left": False, "right": False}
        self._pending_grasp_z: dict[str, float | None] = {"left": None, "right": None}
        self._guarded_release: set[str] = set()
        self._pending_release_z: dict[str, float | None] = {"left": None, "right": None}

    def record_execution(
        self,
        *,
        action: dict[str, Any],
        feedback: dict[str, Any] | None,
        tcp_before: dict[str, dict[str, Any]],
        tcp_after: dict[str, dict[str, Any]],
    ) -> MilestoneTrigger | None:
        role = str(action.get("role") or "")
        if role not in ("left", "right"):
            return None

        z_after = (tcp_after.get(role) or {}).get("xyz_mm", [None, None, None])[2]
        z_before = (tcp_before.get(role) or {}).get("xyz_mm", [None, None, None])[2]

        for grip_role, cmd in extract_gripper_commands(action, feedback):
            if grip_role not in ("left", "right"):
                continue
            if cmd == "close":
                self.holding_by_role[grip_role] = True
                if isinstance(z_before, (int, float)) and isinstance(z_after, (int, float)):
                    self._pending_grasp_z[grip_role] = min(float(z_before), float(z_after))
                elif isinstance(z_after, (int, float)):
                    self._pending_grasp_z[grip_role] = float(z_after)
                elif isinstance(z_before, (int, float)):
                    self._pending_grasp_z[grip_role] = float(z_before)
                self._pending_release_z[grip_role] = None
            elif cmd == "open":
                was_holding = self.holding_by_role.get(grip_role, False)
                self.holding_by_role[grip_role] = False
                self._pending_grasp_z[grip_role] = None
                if was_holding:
                    self._guarded_release.discard(grip_role)
                    if isinstance(z_before, (int, float)) and isinstance(z_after, (int, float)):
                        self._pending_release_z[grip_role] = min(float(z_before), float(z_after))
                    elif isinstance(z_after, (int, float)):
                        self._pending_release_z[grip_role] = float(z_after)

        # Check whether a closed arm has now lifted enough for post-grasp visual QA.
        grasp_z = self._pending_grasp_z.get(role)
        if grasp_z is not None and isinstance(z_after, (int, float)):
            lifted_mm = float(z_after) - grasp_z
            if lifted_mm >= self.config.grasp_lift_trigger_mm:
                self._pending_grasp_z[role] = None
                return MilestoneTrigger(
                    kind="grasp_check",
                    role=role,
                    reason=f"arm_{role}_closed_and_lifted_{lifted_mm:.1f}mm",
                    details={
                        "close_z_mm": round(grasp_z, 1),
                        "current_z_mm": round(float(z_after), 1),
                        "lift_mm": round(lifted_mm, 1),
                    },
                )

        # Check whether a just-released arm has lifted clear for post-placement visual QA.
        rel_z = self._pending_release_z.get(role)
        if rel_z is not None and isinstance(z_after, (int, float)):
            lifted_mm = float(z_after) - rel_z
            if lifted_mm >= self.config.release_lift_trigger_mm:
                self._pending_release_z[role] = None
                return MilestoneTrigger(
                    kind="placement_check",
                    role=role,
                    reason=f"arm_{role}_released_and_lifted_{lifted_mm:.1f}mm",
                    details={
                        "release_z_mm": round(rel_z, 1),
                        "current_z_mm": round(float(z_after), 1),
                        "lift_mm": round(lifted_mm, 1),
                    },
                )
        return None

    def pending_release_z(self, role: str) -> float | None:
        return None if role in self._guarded_release else self._pending_release_z.get(role)

    def mark_release_guarded(self, role: str) -> None:
        # The first clearance attempt can be unreachable. Keep the visual milestone
        # pending, but let the next checked model request change the approach.
        self._guarded_release.add(role)

    def mark_grasp_failed(self, role: str) -> None:
        if role in self.holding_by_role:
            self.holding_by_role[role] = False
            self._pending_grasp_z[role] = None


@dataclass
class StallSignal:
    kind: str  # repeated_physical_stop | repeated_rejection | spatial_stagnation | heartbeat
    role: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


class StallDetector:
    """Deterministic stall & gated-heartbeat detector built from public receipts and TCP poses."""

    def __init__(self, config: DualSystemConfig) -> None:
        self.config = config
        self.consecutive_stops: int = 0
        self.consecutive_rejections: int = 0
        self.last_stop_reason_by_role: dict[str, str] = {}
        self._recent_stops: list[str] = []
        self._pose_history_by_role: dict[str, list[tuple[float, float, float]]] = {
            "left": [],
            "right": [],
        }
        self._macros_since_upper: int = 0
        self._total_macros: int = 0

    def note_upper_intervention(self) -> None:
        self._macros_since_upper = 0
        self.consecutive_stops = 0
        self.consecutive_rejections = 0

    def record_rejection(self, error: str, *, active_role: str) -> StallSignal | None:
        self.consecutive_rejections += 1
        if self.consecutive_rejections >= self.config.stall_consecutive_rejections:
            count = self.consecutive_rejections
            self.consecutive_rejections = 0
            return StallSignal(
                kind="repeated_rejection",
                role=active_role,
                summary=(
                    f"{count} consecutive action schema/guardrail rejections "
                    f"(latest: {error[:160]})"
                ),
                details={"consecutive_rejections": count, "last_error": error},
            )
        return None

    def record_execution(
        self,
        *,
        action: dict[str, Any],
        feedback: dict[str, Any] | None,
        tcp_after: dict[str, dict[str, Any]],
    ) -> StallSignal | None:
        self.consecutive_rejections = 0
        self._total_macros += 1
        self._macros_since_upper += 1
        role = str(action.get("role") or "right")
        reasons = extract_stop_reasons(feedback)

        if reasons:
            self.consecutive_stops += 1
            self.last_stop_reason_by_role[role] = reasons[-1]
            self._recent_stops.append(reasons[-1])
            self._recent_stops = self._recent_stops[-6:]
            if self.consecutive_stops >= self.config.stall_consecutive_stops:
                count = self.consecutive_stops
                self.consecutive_stops = 0  # Reset so an upper API blip cannot cause a retry storm
                return StallSignal(
                    kind="repeated_physical_stop",
                    role=role,
                    summary=(
                        f"{count} consecutive physical stops on arm {role}: "
                        f"{', '.join(self._recent_stops[-count:])}"
                    ),
                    details={
                        "consecutive_stops": count,
                        "reasons": list(self._recent_stops[-count:]),
                    },
                )
        else:
            self.consecutive_stops = 0
            self.last_stop_reason_by_role.pop(role, None)

        # Track spatial stagnation when arm executes moves without gripper changes.
        had_gripper_cmd = bool(extract_gripper_commands(action, feedback))
        xyz = (tcp_after.get(role) or {}).get("xyz_mm")
        if role in self._pose_history_by_role and isinstance(xyz, list) and len(xyz) == 3:
            if had_gripper_cmd:
                self._pose_history_by_role[role] = [(float(xyz[0]), float(xyz[1]), float(xyz[2]))]
            else:
                hist = self._pose_history_by_role[role]
                hist.append((float(xyz[0]), float(xyz[1]), float(xyz[2])))
                win = self.config.stall_stagnation_window
                if len(hist) > win:
                    del hist[:-win]
                if len(hist) == win:
                    p0, p1 = hist[0], hist[-1]
                    net_disp = math.sqrt(sum((a - b) ** 2 for a, b in zip(p0, p1, strict=True)))
                    max_span = max(
                        math.sqrt(sum((a - b) ** 2 for a, b in zip(p0, p, strict=True)))
                        for p in hist[1:]
                    )
                    if net_disp < self.config.stall_stagnation_threshold_mm and max_span < 35.0:
                        self._pose_history_by_role[role] = [hist[-1]]
                        return StallSignal(
                            kind="spatial_stagnation",
                            role=role,
                            summary=(
                                f"Arm {role} moved only {net_disp:.1f} mm net "
                                f"(max span {max_span:.1f} mm) over {win} consecutive actions"
                            ),
                            details={
                                "window": win,
                                "net_disp_mm": round(net_disp, 1),
                                "max_span_mm": round(max_span, 1),
                            },
                        )

        # Low-frequency heartbeat check (suppressed if upper already intervened recently).
        hb = self.config.heartbeat_interval_macros
        if (
            hb > 0
            and self._macros_since_upper >= hb
            and self._macros_since_upper >= self.config.heartbeat_min_gap_macros
        ):
            macros_gap = self._macros_since_upper
            self._macros_since_upper = 0  # Prevent retry storms if upper call fails/skips
            return StallSignal(
                kind="heartbeat",
                role=role,
                summary=f"Periodic visual audit after {macros_gap} macros without supervision",
                details={"macros_since_upper": macros_gap, "total_macros": self._total_macros},
            )
        return None
