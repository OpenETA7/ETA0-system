"""Zero-leakage Reward/BDDL-Grounded User Simulator and explicit Privileged Upper Bound.

Architectural boundary rule:
- Only the ``RewardGroundedUserSimulator`` (standing in for the human user in
  simulation) is permitted to read simulator BDDL / reward predicates.
- System 2 (Slow Brain), System 1 (ETA0-27B), and System 0 (MotionGate) NEVER
  access BDDL or reward objects directly; they receive only natural-language
  answers to clarification questions via ``ask(question)``.
- An explicit opt-in ``PrivilegedSpecUpperBound`` ablation switch is provided
  solely for measuring the non-ambiguous specification ceiling; every output
  from it is permanently stamped with ``privileged_spec_upper_bound=True`` and
  ``non_privileged_deployment_valid=False``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from unicodedata import normalize

FORBIDDEN_PRIVILEGED_TOKENS: tuple[str, ...] = (
    "bddl",
    "native_success",
    "satisfied_in_last_evaluation",
    "requirement_id",
    "robot0_base",
    "gripper0_",
    "initial_state",
    "akita_black_bowl_",
    "wooden_cabinet_",
    "flat_stove_",
    "porcelain_mug_",
    "white_yellow_mug_",
)
_INTERNAL_ID_SUFFIX_RE = re.compile(r"\b[a-z][a-z0-9_]*_\d+(?:_[a-z0-9_]+)?\b")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")

DEFAULT_NEUTRAL_USER_REPLY = (
    "Could you be more specific? Please ask about which object, target destination, "
    "or appliance state you want me to clarify."
)


class PrivilegedLeakError(ValueError):
    """Raised when internal simulator/BDDL identifiers cross the human dialogue boundary."""


def assert_no_privileged_leak(text: str) -> str:
    """Verify a dialogue utterance or synthesized prompt contains zero simulator internals."""
    low = normalize("NFKC", text).lower()
    for token in FORBIDDEN_PRIVILEGED_TOKENS:
        if token in low:
            raise PrivilegedLeakError(f"privileged simulator token leaked into text: {token!r}")
    match = _INTERNAL_ID_SUFFIX_RE.search(low)
    if match:
        raise PrivilegedLeakError(
            f"simulator instance identifier leaked into text: {match.group(0)!r}"
        )
    return text


def humanize_sim_symbol(symbol: str) -> str:
    """Convert a simulator entity/region symbol into clean natural English without IDs."""
    raw = symbol.strip().lower()
    if not raw:
        return ""
    # Handle common LIBERO region suffixes cleanly.
    region_phrases = (
        ("_top_region", "top of the {base}"),
        ("_middle_region", "middle drawer of the {base}"),
        ("_bottom_region", "bottom drawer of the {base}"),
        ("_contain_region", "inside the {base}"),
        ("_cook_region", "the {base}"),
        ("_heating_region", "the {base}"),
        ("_left_region", "left side of the {base}"),
        ("_right_region", "right side of the {base}"),
        ("_region", "the {base}"),
        ("_side", "the {base}"),
    )
    template = "{base}"
    stem = raw
    for suffix, tmpl in region_phrases:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            template = tmpl
            break
    # Strip trailing instance index (_1, _2, ...) and verbose brand prefixes.
    stem = re.sub(r"_\d+$", "", stem)
    stem = re.sub(r"\bakita_black_bowl\b", "black bowl", stem)
    stem = re.sub(r"\bflat_stove\b", "stove", stem)
    stem = re.sub(r"\bmain_table\b", "table", stem)
    stem = re.sub(r"\bkitchen_table\b", "kitchen table", stem)
    stem = re.sub(r"\bliving_room_table\b", "table", stem)
    stem = re.sub(r"\bstudy_table\b", "desk", stem)
    base = " ".join(stem.split("_")).strip()
    return template.format(base=base)


@dataclass(frozen=True)
class GoalPredicate:
    """One parsed simulator reward / BDDL goal condition."""

    relation: str  # e.g. "on", "in", "open", "close", "turnon", "turnoff"
    args: tuple[str, ...]  # raw simulator symbols (kept strictly inside User Simulator)

    def to_natural_phrase(self) -> str:
        rel = self.relation.lower()
        clean_args = [humanize_sim_symbol(a) for a in self.args]
        if rel == "on" and len(clean_args) == 2:
            return f"put the {clean_args[0]} on {clean_args[1]}"
        if rel == "in" and len(clean_args) == 2:
            return f"put the {clean_args[0]} in {clean_args[1]}"
        if rel == "open" and len(clean_args) == 1:
            return f"open the {clean_args[0]}"
        if rel == "close" and len(clean_args) == 1:
            return f"close the {clean_args[0]}"
        if rel == "turnon" and len(clean_args) == 1:
            return f"turn on the {clean_args[0]}"
        if rel == "turnoff" and len(clean_args) == 1:
            return f"turn off the {clean_args[0]}"
        return f"{rel} " + " ".join(clean_args)


@dataclass(frozen=True)
class GroundedTaskSpec:
    """Grounded reward/BDDL specification owned exclusively by the User Simulator.

    Never pass this object to System 2, System 1, or System 0 during normal
    (non-privileged) execution.
    """

    task_name: str
    ambiguous_prompt: str
    predicates: tuple[GoalPredicate, ...]
    slot_answers: dict[str, str] = field(default_factory=dict)
    slot_keywords: dict[str, tuple[str, ...]] = field(default_factory=dict)
    canonical_instruction: str = ""

    def resolved_slots(self) -> dict[str, str]:
        """Derive clean, non-leaking natural-language slot answers from predicates + overrides."""
        derived: dict[str, str] = {}
        objects: list[str] = []
        destinations: list[str] = []
        state_actions: list[str] = []

        for pred in self.predicates:
            rel = pred.relation.lower()
            if rel in ("on", "in") and len(pred.args) == 2:
                obj = humanize_sim_symbol(pred.args[0])
                dst = humanize_sim_symbol(pred.args[1])
                if obj and obj not in objects:
                    objects.append(obj)
                if dst and dst not in destinations:
                    destinations.append(dst)
            elif rel in ("open", "close", "turnon", "turnoff") and len(pred.args) >= 1:
                state_actions.append(pred.to_natural_phrase())

        if objects:
            derived["target_object"] = f"The {', and the '.join(objects)}."
        if destinations:
            derived["destination"] = f"Place it on/in {', and '.join(destinations)}."
        if state_actions:
            derived["container_state"] = "; ".join(state_actions).capitalize() + "."
        if self.predicates:
            seq = "; then ".join(p.to_natural_phrase() for p in self.predicates)
            derived["goal_sequence"] = f"Specifically: {seq}."

        merged = dict(derived)
        merged.update(self.slot_answers)
        for value in merged.values():
            assert_no_privileged_leak(value)
        return merged

    @classmethod
    def from_bddl(
        cls,
        bddl_text: str,
        *,
        task_name: str = "bddl_task",
        ambiguous_prompt: str = "",
        slot_answers: dict[str, str] | None = None,
        slot_keywords: dict[str, tuple[str, ...]] | None = None,
    ) -> GroundedTaskSpec:
        """Parse a LIBERO/PDDL BDDL file's ``(:language ...)`` and ``(:goal ...)`` blocks."""
        lang_match = re.search(r"\(:language\s+([^\)]+)\)", bddl_text, re.IGNORECASE)
        canonical = " ".join(lang_match.group(1).split()) if lang_match else ""
        predicates = parse_bddl_goal_predicates(bddl_text)
        return cls(
            task_name=task_name,
            ambiguous_prompt=ambiguous_prompt or canonical,
            predicates=predicates,
            slot_answers=dict(slot_answers or {}),
            slot_keywords=dict(slot_keywords or {}),
            canonical_instruction=canonical,
        )

    @classmethod
    def from_reward_conditions(
        cls,
        conditions: list[dict[str, Any]],
        *,
        task_name: str = "reward_task",
        ambiguous_prompt: str = "",
        slot_answers: dict[str, str] | None = None,
        slot_keywords: dict[str, tuple[str, ...]] | None = None,
    ) -> GroundedTaskSpec:
        """Build a ``GroundedTaskSpec`` from structured simulator reward condition dicts."""
        preds = tuple(
            GoalPredicate(
                relation=str(c["relation"]).strip().lower(),
                args=tuple(str(a) for a in c.get("args", ())),
            )
            for c in conditions
        )
        canonical = "; ".join(p.to_natural_phrase() for p in preds)
        return cls(
            task_name=task_name,
            ambiguous_prompt=ambiguous_prompt or canonical,
            predicates=preds,
            slot_answers=dict(slot_answers or {}),
            slot_keywords=dict(slot_keywords or {}),
            canonical_instruction=canonical,
        )


def parse_bddl_goal_predicates(bddl_text: str) -> tuple[GoalPredicate, ...]:
    """Extract atomic goal predicates from a BDDL ``(:goal ...)`` S-expression."""
    goal_start = re.search(r"\(:goal\b", bddl_text, re.IGNORECASE)
    if not goal_start:
        return ()
    # Balanced-parenthesis slice of (:goal ...).
    depth = 0
    end_idx = goal_start.start()
    for idx in range(goal_start.start(), len(bddl_text)):
        ch = bddl_text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                end_idx = idx + 1
                break
    goal_block = bddl_text[goal_start.start() : end_idx]
    # Find leaf S-expressions like (On ketchup_1 basket_1_contain_region) or (Close drawer_1).
    leaf_re = re.compile(r"\(([A-Za-z_][A-Za-z0-9_-]*)\s+([^\(\)]+)\)")
    predicates: list[GoalPredicate] = []
    for rel, raw_args in leaf_re.findall(goal_block):
        low_rel = rel.lower()
        if low_rel in ("and", "or", "not", ":goal"):
            continue
        args = tuple(tok.strip() for tok in raw_args.split() if tok.strip())
        if args:
            predicates.append(GoalPredicate(relation=low_rel, args=args))
    return tuple(predicates)


DEFAULT_SLOT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "target_object": (
        "which item",
        "which object",
        "which one",
        "what item",
        "what object",
        "which bowl",
        "which mug",
        "which bottle",
        "which can",
        "pick up",
        "grab",
        "哪一个",
        "哪个",
        "什么物品",
        "どれ",
        "どの",
    ),
    "destination": (
        "where",
        "which plate",
        "which drawer",
        "which basket",
        "which shelf",
        "destination",
        "put it",
        "place it",
        "放到哪",
        "放哪",
        "哪边",
        "どこ",
        "どちら",
    ),
    "container_state": (
        "open",
        "close",
        "shut",
        "leave it",
        "turn on",
        "turn off",
        "关闭",
        "打开",
        "关上",
        "閉める",
        "開ける",
    ),
    "goal_sequence": (
        "order",
        "first",
        "then",
        "both",
        "exact goal",
        "clarify the task",
        "顺序",
        "先",
        "順番",
    ),
}


@dataclass(frozen=True)
class UserReply:
    """Structured response emitted across the Human <-> System 2 dialogue boundary."""

    text: str
    hit: bool
    resolved_slots: tuple[str, ...]
    turn_index: int
    leak_audit_passed: bool = True


class RewardGroundedUserSimulator:
    """Human user simulator backed by simulator BDDL/reward predicates (zero leakage).

    System 2 may only call ``ask(question)`` and receives a natural-language
    ``UserReply`` strictly filtered through ``assert_no_privileged_leak``.
    """

    def __init__(self, spec: GroundedTaskSpec, *, max_turns: int = 3):
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self._spec = spec
        self._slot_answers = spec.resolved_slots()
        self._slot_keywords: dict[str, tuple[str, ...]] = {
            k: tuple(v) for k, v in DEFAULT_SLOT_KEYWORDS.items()
        }
        for k, v in spec.slot_keywords.items():
            self._slot_keywords[k] = tuple(v)
        self.max_turns = max_turns
        self.turns_used = 0
        self.resolved_slot_names: list[str] = []
        self.dialogue_history: list[dict[str, Any]] = []

    def ask(self, question: str) -> UserReply:
        """Answer a natural-language clarification question without leaking simulator internals."""
        if self.turns_used >= self.max_turns:
            raise RuntimeError(f"user simulator clarification budget exhausted ({self.max_turns})")
        self.turns_used += 1
        q_norm = normalize("NFKC", question or "").casefold()

        matched_slots: list[str] = []
        for slot_name, answer in self._slot_answers.items():
            if not answer:
                continue
            keywords = self._slot_keywords.get(slot_name, ())
            if any(_keyword_matches(q_norm, kw) for kw in keywords):
                matched_slots.append(slot_name)

        if matched_slots:
            pieces = [self._slot_answers[s].strip() for s in matched_slots]
            reply_text = " ".join(pieces)
            hit = True
            for s in matched_slots:
                if s not in self.resolved_slot_names:
                    self.resolved_slot_names.append(s)
        else:
            reply_text = DEFAULT_NEUTRAL_USER_REPLY
            hit = False

        assert_no_privileged_leak(reply_text)
        reply = UserReply(
            text=reply_text,
            hit=hit,
            resolved_slots=tuple(matched_slots),
            turn_index=self.turns_used,
            leak_audit_passed=True,
        )
        self.dialogue_history.append(
            {
                "turn": self.turns_used,
                "question": question,
                "answer": reply.text,
                "hit": reply.hit,
                "resolved_slots": list(reply.resolved_slots),
            }
        )
        return reply

    def summary(self) -> dict[str, Any]:
        return {
            "mode": "reward_grounded_user_simulator",
            "privileged_spec_upper_bound": False,
            "non_privileged_deployment_valid": True,
            "turns_used": self.turns_used,
            "max_turns": self.max_turns,
            "resolved_slots": list(self.resolved_slot_names),
            "available_slots": sorted(self._slot_answers.keys()),
            "dialogue_history": list(self.dialogue_history),
        }


def _keyword_matches(normalized_question: str, keyword: str) -> bool:
    kw = normalize("NFKC", keyword).casefold().strip()
    if not kw:
        return False
    if _CJK_RE.search(kw):
        return kw in normalized_question
    pattern = rf"(?<![a-z0-9_]){re.escape(kw)}(?![a-z0-9_])"
    return re.search(pattern, normalized_question) is not None


@dataclass(frozen=True)
class PrivilegedSpecBrief:
    """Explicit ceiling-ablation specification brief derived directly from reward/BDDL."""

    instruction_text: str
    privileged_spec_upper_bound: bool = True
    non_privileged_deployment_valid: bool = False
    ablation_warning: str = "PRIVILEGED_REWARD_SPEC_CEILING_ONLY"
    predicate_count: int = 0


def build_privileged_spec_upper_bound(spec: GroundedTaskSpec) -> PrivilegedSpecBrief:
    """Translate reward/BDDL predicates into a clean natural-language ceiling-ablation brief.

    WARNING: For ablation ceiling measurement ONLY. Bypasses human dialogue and
    must NEVER be reported as a non-privileged deployment result.
    """
    if spec.predicates:
        clauses = [p.to_natural_phrase() for p in spec.predicates]
        brief = "Complete the following exact task requirements: " + "; and ".join(clauses) + "."
    elif spec.canonical_instruction:
        brief = spec.canonical_instruction.strip()
    else:
        brief = spec.ambiguous_prompt.strip()
    assert_no_privileged_leak(brief)
    return PrivilegedSpecBrief(
        instruction_text=brief,
        privileged_spec_upper_bound=True,
        non_privileged_deployment_valid=False,
        predicate_count=len(spec.predicates),
    )
