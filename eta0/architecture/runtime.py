"""Unified 3-Tier ETA0-System v3 Runtime (System 2 <-> System 1 <-> System 0).

Composes:
- Human / RewardGroundedUserSimulator (strictly behind dialogue boundary), OR
  explicit opt-in ``privileged_spec_upper_bound`` ceiling ablation;
- System 2 SlowBrainClarifier (clarification + slot-fill + optional advisory anchor);
- AntiContaminationHandoffBuilder + FastBrainConflictMonitor;
- System 1 Fast Brain via ``eta0.harness.run`` (Stage-C K=6 bounded context);
- System 0 Motion Safety Gate (CPU kinematic/collision or GPU cuRobo + safe retract).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from eta0.architecture.handoff import (
    AntiContaminationHandoffBuilder,
    FastBrainConflictMonitor,
    HandoffPacket,
    HandoffPolicyConfig,
    VisualAnchor,
)
from eta0.architecture.user_simulator import (
    GroundedTaskSpec,
    RewardGroundedUserSimulator,
    UserReply,
    build_privileged_spec_upper_bound,
)
from eta0.harness import Benchmark, run
from eta0.system0 import System0Config, System0MotionGate, build_system0_gate


@dataclass(frozen=True)
class SlowBrainProposal:
    """Output emitted by System 2 after optional dialogue with the User Simulator."""

    resolved_instruction: str
    upper_questions: tuple[str, ...] = ()
    user_confirmations: tuple[str, ...] = ()
    name_description: str | None = None
    slow_vision_text: str | None = None
    visual_anchor: VisualAnchor | None = None


class SlowBrainClarifier(Protocol):
    """Pluggable System 2 interface (VLM / Codex CLI proxy / deterministic rule)."""

    def clarify_and_prepare(
        self,
        user_prompt: str,
        ask_user: Any | None,
    ) -> SlowBrainProposal:
        """Interact ONLY via ``ask_user(question) -> UserReply`` (never reads BDDL/reward)."""
        ...


@dataclass(frozen=True)
class ThreeTierConfig:
    """Top-level configuration for the 3-tier ETA0-System v3 runtime."""

    handoff: HandoffPolicyConfig = HandoffPolicyConfig()
    system0: System0Config = System0Config(mode="cpu")
    context_layout: str = "stage_compact"
    stage_stride: int = 6
    include_init_image: bool = False
    max_calls: int = 80
    max_actions: int = 32
    max_user_turns: int = 3
    # Explicit ablation switch ONLY: bypasses dialogue and feeds natural-language
    # reward/BDDL specification directly. Permanently flagged in telemetry.
    privileged_spec_upper_bound: bool = False


@dataclass
class ThreeTierEpisodeResult:
    """Complete audited outcome of one 3-tier episode."""

    success: bool
    reason: str
    handoff_packet: HandoffPacket
    harness_result: dict[str, Any]
    boundary_audit: dict[str, Any]
    user_simulator_summary: dict[str, Any] | None = None
    conflict_summary: dict[str, Any] = field(default_factory=dict)
    system0_telemetry: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "reason": self.reason,
            "boundary_audit": dict(self.boundary_audit),
            "handoff": self.handoff_packet.to_audit_dict(),
            "user_simulator": self.user_simulator_summary,
            "conflict_monitor": dict(self.conflict_summary),
            "system0": self.system0_telemetry,
            "harness": dict(self.harness_result),
        }


class ThreeTierRuntime:
    """Orchestrates System 2 <-> System 1 <-> System 0 with strict boundary auditing."""

    def __init__(
        self,
        config: ThreeTierConfig | None = None,
        *,
        curobo_engine: Any | None = None,
    ):
        self.config = config or ThreeTierConfig()
        self.handoff_builder = AntiContaminationHandoffBuilder(self.config.handoff)
        self.conflict_monitor = FastBrainConflictMonitor(
            pixel_threshold_px=self.config.handoff.conflict_pixel_threshold_px,
            metric_threshold_mm=self.config.handoff.conflict_metric_threshold_mm,
        )
        self.system0_gate: System0MotionGate | None = build_system0_gate(
            self.config.system0, curobo_engine=curobo_engine
        )

    def prepare_handoff(
        self,
        *,
        user_prompt: str,
        clarifier: SlowBrainClarifier | None = None,
        task_spec: GroundedTaskSpec | None = None,
        actions_executed_so_far: int = 0,
    ) -> tuple[HandoffPacket, RewardGroundedUserSimulator | None]:
        """Run System 2 clarification (or explicit privileged ceiling ablation) + handoff audit."""
        if self.config.privileged_spec_upper_bound:
            if task_spec is None:
                raise ValueError(
                    "privileged_spec_upper_bound=True requires a GroundedTaskSpec"
                )
            brief = build_privileged_spec_upper_bound(task_spec)
            packet = self.handoff_builder.build(
                original_prompt=user_prompt,
                resolved_instruction=brief.instruction_text,
                actions_executed_so_far=actions_executed_so_far,
                privileged_spec_upper_bound=True,
            )
            return packet, None

        user_sim = (
            RewardGroundedUserSimulator(task_spec, max_turns=self.config.max_user_turns)
            if task_spec is not None
            else None
        )

        if clarifier is None:
            packet = self.handoff_builder.build(
                original_prompt=user_prompt,
                resolved_instruction=user_prompt,
                actions_executed_so_far=actions_executed_so_far,
                privileged_spec_upper_bound=False,
            )
            return packet, user_sim

        recorded_questions: list[str] = []
        recorded_answers: list[str] = []

        def _ask_boundary(question: str) -> UserReply:
            if user_sim is None:
                raise RuntimeError("clarifier attempted to ask user without a UserSimulator")
            recorded_questions.append(question)
            reply = user_sim.ask(question)
            if reply.hit:
                recorded_answers.append(reply.text)
            return reply

        proposal = clarifier.clarify_and_prepare(
            user_prompt, _ask_boundary if user_sim is not None else None
        )
        all_questions = tuple(recorded_questions) + tuple(proposal.upper_questions)
        all_answers = (
            tuple(proposal.user_confirmations)
            if proposal.user_confirmations
            else tuple(recorded_answers)
        )
        packet = self.handoff_builder.build(
            original_prompt=user_prompt,
            resolved_instruction=proposal.resolved_instruction,
            user_confirmations=all_answers,
            upper_questions=all_questions,
            name_description=proposal.name_description,
            slow_vision_text=proposal.slow_vision_text,
            visual_anchor=proposal.visual_anchor,
            actions_executed_so_far=actions_executed_so_far,
            privileged_spec_upper_bound=False,
        )
        return packet, user_sim

    def run_episode(
        self,
        benchmark: Benchmark,
        fast_brain_policy: Any,
        *,
        user_prompt: str,
        action_prompt: str,
        output_dir: Path,
        clarifier: SlowBrainClarifier | None = None,
        task_spec: GroundedTaskSpec | None = None,
        extra_harness_kwargs: dict[str, Any] | None = None,
    ) -> ThreeTierEpisodeResult:
        """Execute a complete audited System 2 -> System 1 -> System 0 episode."""
        packet, user_sim = self.prepare_handoff(
            user_prompt=user_prompt,
            clarifier=clarifier,
            task_spec=task_spec,
            actions_executed_so_far=0,
        )
        instruction_for_s1 = packet.render_initial_prompt()

        def _on_step_boundary(**kwargs: Any) -> dict[str, Any] | None:
            kind = kwargs.get("kind")
            if kind == "execution":
                packet.mark_next_physical_action_executed()
                return None
            echo = packet.render_late_echo()
            if echo:
                return {"action": "inject_hint", "hint": echo, "detail": "late_confirmation_echo"}
            return None

        harness_kwargs: dict[str, Any] = {
            "instruction": instruction_for_s1,
            "action_prompt": action_prompt,
            "output_dir": output_dir,
            "max_calls": self.config.max_calls,
            "max_actions": self.config.max_actions,
            "context_layout": self.config.context_layout,
            "stage_stride": self.config.stage_stride,
            "include_init_image": self.config.include_init_image,
            "on_step_boundary": _on_step_boundary,
            "system0_gate": self.system0_gate,
        }
        if extra_harness_kwargs:
            harness_kwargs.update(extra_harness_kwargs)

        harness_result = run(benchmark, fast_brain_policy, **harness_kwargs)

        boundary_audit = {
            "leakage_boundary_intact": not self.config.privileged_spec_upper_bound,
            "privileged_spec_upper_bound": self.config.privileged_spec_upper_bound,
            "non_privileged_deployment_valid": not self.config.privileged_spec_upper_bound,
            "strip_upper_question": self.config.handoff.strip_upper_question,
            "allow_slow_vision_text": self.config.handoff.allow_slow_vision_text,
            "allow_full_prompt_refresh_after_fold": (
                self.config.handoff.allow_full_prompt_refresh_after_fold
            ),
            "system0_mode": self.config.system0.mode,
            "system0_backend": (
                self.system0_gate.backend.name if self.system0_gate is not None else "disabled"
            ),
        }

        return ThreeTierEpisodeResult(
            success=bool(harness_result.get("success", False)),
            reason=str(harness_result.get("reason", "unknown")),
            handoff_packet=packet,
            harness_result=harness_result,
            boundary_audit=boundary_audit,
            user_simulator_summary=user_sim.summary() if user_sim is not None else None,
            conflict_summary=self.conflict_monitor.summary(),
            system0_telemetry=(
                self.system0_gate.telemetry() if self.system0_gate is not None else None
            ),
        )
