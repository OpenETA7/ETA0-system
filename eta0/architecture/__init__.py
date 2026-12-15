"""ETA0-System v3 3-tier architecture: User Simulator, Anti-Contamination Handoff, Runtime."""

from eta0.architecture.handoff import (
    AntiContaminationHandoffBuilder,
    ConflictAssessment,
    FastBrainConflictMonitor,
    HandoffContaminationError,
    HandoffMode,
    HandoffPacket,
    HandoffPolicyConfig,
    VisualAnchor,
)
from eta0.architecture.runtime import (
    SlowBrainClarifier,
    SlowBrainProposal,
    ThreeTierConfig,
    ThreeTierEpisodeResult,
    ThreeTierRuntime,
)
from eta0.architecture.user_simulator import (
    FORBIDDEN_PRIVILEGED_TOKENS,
    GoalPredicate,
    GroundedTaskSpec,
    PrivilegedLeakError,
    PrivilegedSpecBrief,
    RewardGroundedUserSimulator,
    UserReply,
    assert_no_privileged_leak,
    build_privileged_spec_upper_bound,
    humanize_sim_symbol,
    parse_bddl_goal_predicates,
)

__all__ = [
    "AntiContaminationHandoffBuilder",
    "ConflictAssessment",
    "FORBIDDEN_PRIVILEGED_TOKENS",
    "FastBrainConflictMonitor",
    "GoalPredicate",
    "GroundedTaskSpec",
    "HandoffContaminationError",
    "HandoffMode",
    "HandoffPacket",
    "HandoffPolicyConfig",
    "PrivilegedLeakError",
    "PrivilegedSpecBrief",
    "RewardGroundedUserSimulator",
    "SlowBrainClarifier",
    "SlowBrainProposal",
    "ThreeTierConfig",
    "ThreeTierEpisodeResult",
    "ThreeTierRuntime",
    "UserReply",
    "VisualAnchor",
    "assert_no_privileged_leak",
    "build_privileged_spec_upper_bound",
    "humanize_sim_symbol",
    "parse_bddl_goal_predicates",
]
