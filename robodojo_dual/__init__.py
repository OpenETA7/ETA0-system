"""Event-driven dual-system prototype for RoboDojo (System-2 VLM + ETA0-preview-27B-1204)."""

from robodojo_dual.config import (
    CORE_TASKS,
    DETAILED_INSTRUCTIONS,
    RETURN_TO_ORIGIN_TASKS,
    SINGLE_ARM_TASKS,
    DualSystemConfig,
    load_config,
)
from robodojo_dual.context import (
    ROBODOJO_CONTEXT_LAYOUTS,
    RoboDojoFourBlockSerializer,
    build_robodojo_stage_snapshot,
)
from robodojo_dual.controller import DualSystemResult, DualSystemRunner, run_dual_episode
from robodojo_dual.detectors import EpisodeBudget, MilestoneDetector, StallDetector
from robodojo_dual.primitives import (
    RoboDojoBenchmark,
    RoboDojoObservation,
    bbox_query,
    compile_move_toward_pixel,
    compile_move_toward_start,
    compile_safe_retreat,
    mark_point_query,
)
from robodojo_dual.protocol import (
    format_lower_action_xml,
    format_supervisor_directive_xml,
    lower_system_prompt,
    parse_lower_action_xml,
    parse_upper_xml_tool_call,
    summarize_tcp_mm,
)

__all__ = [
    "CORE_TASKS",
    "DETAILED_INSTRUCTIONS",
    "DualSystemConfig",
    "DualSystemResult",
    "DualSystemRunner",
    "EpisodeBudget",
    "MilestoneDetector",
    "RETURN_TO_ORIGIN_TASKS",
    "ROBODOJO_CONTEXT_LAYOUTS",
    "RoboDojoBenchmark",
    "RoboDojoFourBlockSerializer",
    "RoboDojoObservation",
    "SINGLE_ARM_TASKS",
    "StallDetector",
    "bbox_query",
    "build_robodojo_stage_snapshot",
    "compile_move_toward_pixel",
    "compile_move_toward_start",
    "compile_safe_retreat",
    "format_lower_action_xml",
    "format_supervisor_directive_xml",
    "load_config",
    "lower_system_prompt",
    "mark_point_query",
    "parse_lower_action_xml",
    "parse_upper_xml_tool_call",
    "run_dual_episode",
    "summarize_tcp_mm",
]
