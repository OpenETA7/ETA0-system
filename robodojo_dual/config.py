"""Configuration, official public task details, and priors for RoboDojo dual-system."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

CORE_TASKS = (
    "general_pickup",
    "cover_blocks",
    "deposit_coin",
    "align_blocks",
    "build_tower",
    "stack_blocks",
)

# Official RoboDojo tasks whose native evaluator checks all_robot_back_to_origin().
RETURN_TO_ORIGIN_TASKS = frozenset(
    {
        "align_blocks",
        "arrange_largest_number",
        "build_tower",
        "classify_objects",
        "classify_objects_by_language",
        "cover_blocks",
        "deposit_coin",
        "fasten_screws",
        "fill_egg_holder",
        "fill_pen_holder",
        "fold_clothes",
        "hang_mugs",
        "imitate_sorting_sequence",
        "insert_tubes",
        "make_toast",
        "organize_table",
        "pack_objects_into_box",
        "play_stacking_toy",
        "play_tic_tac_toe",
        "pour_balls_into_vase",
        "pour_by_language",
        "plug_in_charger",
        "press_by_number",
        "push_T",
        "put_bottles_into_dustbin",
        "solve_equation",
        "sort_nesting_dolls_by_size",
        "stack_blocks",
        "stack_blocks_by_language",
        "stack_bowls",
        "store_laptop_and_headphones",
        "store_tools_in_toolbox",
        "swap_T",
        "swap_blocks",
        "sweep_blocks",
    }
)

# Tasks where Wave 0-7 showed arm flip-flopping hurts execution cleanliness.
SINGLE_ARM_TASKS = frozenset({"general_pickup", "deposit_coin"})

# Verbatim public task details from RoboDojo gen_detailed_instruction() (no private state).
DETAILED_INSTRUCTIONS: dict[str, str] = {
    "general_pickup": (
        "## Official Task Details\n"
        "Read the current language instruction, identify the requested target object among the "
        "objects in the scene, and pick it up. Confirm that the object taken is the requested "
        "one rather than a nearby distractor. Lift the target clearly above its initial "
        "supporting surface and keep it under stable control. Raise the target by more than "
        "10 cm relative to its initial height. Finish with the target still held in the "
        "gripper, without releasing it. Returning both arms to their initial poses is not "
        "required."
    ),
    "cover_blocks": (
        "## Official Task Details\n"
        "Observe and remember the color of the block at every position, then cover all blocks "
        "from left to right with inverted cups. Once all blocks are covered, recall the color "
        "beneath each cup and uncover the blocks in the order red, green, then blue. Keep the "
        "cups inverted and avoid moving the blocks or changing the association between colors "
        "and positions. Confirm the correct object at each stage before proceeding. Fully open "
        "both grippers and return both arms to their initial poses."
    ),
    "deposit_coin": (
        "## Official Task Details\n"
        "Remove the coin from its holder and deposit it completely into the coin bank through "
        "the slot. Confirm that the coin itself is being handled and that it actually enters "
        "the opening rather than remaining above it, resting on an edge, or becoming stuck in "
        "the slot. If it has not fully entered, continue correcting its placement until the "
        "entire coin is inside the bank. Release the coin, then fully open both grippers and "
        "return both arms to their initial poses."
    ),
    "align_blocks": (
        "## Official Task Details\n"
        "Use the set square to push all target blocks on the table into a straight row with "
        "consistent orientation. Keep every block supported by the tabletop throughout the "
        "task and do not pick up the blocks. Check whether the row is straight and whether any "
        "individual block is rotated or protruding, and correct the remaining differences. "
        "Once all blocks are stably aligned, fully open both grippers and return both arms to "
        "their initial poses."
    ),
    "build_tower": (
        "## Official Task Details\n"
        "Assemble the complete tower from bottom to top: place the large board on the white "
        "supports standing on the table, add the remaining white supports on the large board "
        "to carry the smaller board, then add the thin top board and green triangular block. "
        "For each of the two pairs of white supports—the pair beneath the large board and the "
        "pair supporting the smaller board—use one support that started on the left side of "
        "the table and one that started on the right. The white supports must bear weight on "
        "their broad faces while preserving their original upper faces. Center every layer "
        "over its supports, align the boards' long edges, and keep the triangular block's "
        "bottom edge parallel to the top board's long edge. Let each layer stabilize before "
        "continuing and correct any misalignment or tilting. Release all pieces, fully open "
        "both grippers and return both arms to their initial poses."
    ),
    "stack_blocks": (
        "## Official Task Details\n"
        "Stack all target blocks in the scene into one complete, stable tower, centering each "
        "upper block on the block below it. Choose the stacking order according to the actual "
        "shapes and positions, ensuring stable support between layers. After each placement, "
        "check whether the new block is displaced, tilted, or disturbing the existing "
        "structure, and repair any misalignment or collapse before continuing. Finish with the "
        "entire tower standing independently without gripper support. Fully open both grippers "
        "and return both arms to their initial poses."
    ),
}

_VALID_MODES = frozenset({"single", "plan_and_ground", "event_dual"})
_VALID_RECOVERY_POLICIES = frozenset({"hint_only", "hint_and_reset"})
_VALID_CONTEXT_LAYOUTS = frozenset({"stage_compact", "prefix_stable", "legacy_batch_evict"})
_VALID_LOWER_PROTOCOLS = frozenset({"xml", "json"})


def canonical_task_name(episode_id: str) -> str:
    """Extract canonical RoboDojo task name from an episode id such as `general_pickup--run2`."""
    raw = (episode_id or "").strip()
    return raw.partition("--")[0]


@dataclass(frozen=True)
class DualSystemConfig:
    """Versioned configuration for RoboDojo event-driven dual-system runs and ablations."""

    arm_name: str = "arm2_event_dual_hint"
    mode: str = "event_dual"  # single | plan_and_ground | event_dual

    # Unified episode budgets
    max_lower_calls: int = 80
    max_upper_calls: int = 12
    max_actions: int = 40
    max_wall_seconds: float = 900.0
    max_upper_wall_ratio: float = 0.45  # Prevent LIBERO-v1-style upper latency starvation

    # Lower executor (ETA0-preview-27B-1204 XML / Step-2279 JSON) settings
    lower_protocol: str = "xml"  # xml | json
    include_log_depth: bool = False  # Optional 5-image log-depth layout (Step-2279 JSON)
    lower_reasoning_effort: str = "low"  # Critical: avoids 200-412s xhigh thinking loops
    lower_temperature: float = 0.6
    lower_max_tokens: int = 10240
    keep_observations: int = 6  # Used only when context_layout == "legacy_batch_evict"
    context_layout: str = "stage_compact"  # stage_compact | prefix_stable | legacy_batch_evict
    stage_stride: int = 6  # CPAL 2027 bounded-context Pareto knee (min TTFT, 80%+ KV hit)
    include_init_image: bool = True  # Pin Turn-0 external RGB into Block 1 (e.g. cover_blocks)

    # Upper supervisor (frontier VLM) settings
    upper_temperature: float = 0.2
    upper_max_tokens: int = 2048
    upper_parse_retries: int = 2
    enable_turn0_plan: bool = True
    enable_milestone_qa: bool = True
    enable_stall_recovery: bool = True
    enable_visual_grounding_override: bool = True
    enable_safe_retreat_override: bool = True
    enable_return_to_origin_gate: bool = True
    enable_auto_return_to_origin_override: bool = (
        False  # Opt-in deterministic home return once unlocked
    )

    enable_motion_refinement: bool = False
    enable_press_step: bool = False
    focus_press_prompt: bool = False
    settle_button_release: bool = False
    enable_stack_feedback: bool = False
    remember_stack_support: bool = False
    enable_stack_step: bool = False
    enable_wrist_stack: bool = False
    focus_stack_prompt: bool = False
    enable_shared_stack: bool = False
    guard_stack_release: bool = False
    allow_shared_summary: bool = False
    align_square_grasp: bool = False
    low_reach_approach: bool = False
    stable_grasp: bool = False
    transfer_planning: bool = False
    container_geometry: bool = False
    adapt_stack_prompt: bool = False

    # Event trigger thresholds (low-frequency, high-leverage)
    grasp_lift_trigger_mm: float = 45.0
    release_lift_trigger_mm: float = 25.0
    stall_consecutive_stops: int = 2
    stall_consecutive_rejections: int = 3
    stall_stagnation_window: int = 4
    stall_stagnation_threshold_mm: float = 12.0
    heartbeat_interval_macros: int = 7  # 0 disables periodic heartbeat
    heartbeat_min_gap_macros: int = 3  # Suppress heartbeat if upper intervened recently
    recovery_policy: str = "hint_only"  # hint_only | hint_and_reset

    # H8.1 hard safety guardrails
    max_downward_step_mm: float = 40.0
    forbid_close_while_descending: bool = True
    enforce_top_down_before_descent: bool = True
    top_down_max_pitch_deg: float = 20.0
    enforce_single_arm_lock: bool = True
    forbid_midair_open_after_ik_stop: bool = True
    safe_retreat_z_mm: float = 50.0
    return_home_safe_z_mm: float = 880.0
    allow_continuous_gripper: bool = False  # Ready for checked_control.py openness in [0, 1]
    auto_clamp_move_to: bool = False  # Safely scale oversized move_to deltas along same direction

    def validate(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(
                f"Unsupported mode {self.mode!r}; expected one of {sorted(_VALID_MODES)}"
            )
        if self.recovery_policy not in _VALID_RECOVERY_POLICIES:
            raise ValueError(
                f"Unsupported recovery_policy {self.recovery_policy!r}; "
                f"expected one of {sorted(_VALID_RECOVERY_POLICIES)}"
            )
        if self.context_layout not in _VALID_CONTEXT_LAYOUTS:
            raise ValueError(
                f"Unsupported context_layout {self.context_layout!r}; "
                f"expected one of {sorted(_VALID_CONTEXT_LAYOUTS)}"
            )
        if self.lower_protocol not in _VALID_LOWER_PROTOCOLS:
            raise ValueError(
                f"Unsupported lower_protocol {self.lower_protocol!r}; "
                f"expected one of {sorted(_VALID_LOWER_PROTOCOLS)}"
            )
        for name in ("max_lower_calls", "max_actions", "keep_observations", "stage_stride"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        if self.max_upper_calls < 0:
            raise ValueError("max_upper_calls must be >= 0")
        if self.max_wall_seconds <= 0:
            raise ValueError("max_wall_seconds must be > 0")
        if not (0.0 < self.max_upper_wall_ratio <= 1.0):
            raise ValueError("max_upper_wall_ratio must be in (0, 1]")
        if self.max_downward_step_mm <= 0 or self.max_downward_step_mm > 100.0:
            raise ValueError("max_downward_step_mm must be in (0, 100]")
        if self.safe_retreat_z_mm <= 0 or self.safe_retreat_z_mm > 100.0:
            raise ValueError("safe_retreat_z_mm must be in (0, 100]")
        if self.heartbeat_interval_macros < 0:
            raise ValueError("heartbeat_interval_macros must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> DualSystemConfig:
    """Load and validate a DualSystemConfig JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a JSON object")
    known = set(DualSystemConfig.__dataclass_fields__)
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"Unknown config field(s): {', '.join(unknown)}")
    cfg = DualSystemConfig(**data)
    cfg.validate()
    return cfg
