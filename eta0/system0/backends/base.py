"""Abstract protocol shared by all System 0 motion safety backends."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from eta0.system0.types import (
    MotionProposal,
    SafeRetractPlan,
    SafetySceneContext,
    SafetyVerdict,
)


@runtime_checkable
class MotionSafetyBackend(Protocol):
    """Interface for pluggable kinematic, collision, and safe-retract backends."""

    @property
    def name(self) -> str: ...

    def is_available(self) -> bool: ...

    def validate_proposal(
        self, proposal: MotionProposal, scene: SafetySceneContext
    ) -> SafetyVerdict: ...

    def plan_safe_retract(
        self,
        current_position_base_m: tuple[float, float, float],
        current_quaternion_wxyz: tuple[float, float, float, float],
        scene: SafetySceneContext,
        *,
        preferred_direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
        distance_m: float = 0.04,
        steps: int = 4,
    ) -> SafeRetractPlan: ...
