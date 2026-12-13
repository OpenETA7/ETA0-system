"""Volatility-ordered 4-block prefix-stable & stage-compacted context serializer for RoboDojo.

Applies CPAL 2027's embodied context parsimony principles to dual-arm RoboDojo rollouts:

  Block 1 (Episode-Static Prefix):
    Immutable static system prompt (+ optional pinned initial external RGB scene frame).
    Bit-identical across every turn t = 1..T, across stage rollovers, and across System-2
    non-amnesic session resets — maximizing vLLM APC KV-cache reuse (and preserving initial
    visual memory on tasks such as `cover_blocks`).

  Block 2 (Stage Snapshot v_m):
    Deterministic, zero-LLM-call bounded state fold of earlier observations: dual-arm TCP
    boundary pose, subgoal ledger, confirmed 3D landmarks from mark_point/bbox queries,
    grounded System-2 anchor, compact executed actions, and recent rejections/errors.
    Empty in Stage 0 and in `prefix_stable` (K=inf); refreshed only every K observations
    in `stage_compact` (default K=6).

  Block 3 (Within-Stage Append-Only History):
    Strictly append-only turns within the current K-observation stage — zero in-place
    image eviction and zero in-place visual-query preview mutation.

  Block 4 (Dynamic Turn Tail):
    Current observation, live TCP overlay, budget counters, and supervisor directive
    strictly at the end of the request.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

ROBODOJO_CONTEXT_LAYOUTS = frozenset({"stage_compact", "prefix_stable", "legacy_batch_evict"})
STAGE_SNAPSHOT_SCHEMA = "robodojo-four-block-stage-snapshot-v1"

_SNAPSHOT_NOTICE = (
    "Deterministic state snapshot of earlier RoboDojo observations. "
    "Live images, measured dual-arm TCP poses, and directives below take precedence."
)
_XML_ACTION_RE = re.compile(r"<action>.*?</action>", re.DOTALL)


def canonical_messages_sha256(messages: list[dict[str, Any]]) -> str:
    """Return a deterministic SHA-256 hex digest of a serialized message list."""
    payload = json.dumps(
        messages,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _text_parts(message: dict[str, Any]) -> list[str]:
    content = message.get("content")
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        ]
    return []


def _has_image_part(message: dict[str, Any]) -> bool:
    content = message.get("content")
    if not isinstance(content, list):
        return False
    return any(isinstance(part, dict) and part.get("type") == "image_url" for part in content)


def _first_image_part(message: dict[str, Any]) -> dict[str, Any] | None:
    content = message.get("content")
    if not isinstance(content, list):
        return None
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            return copy.deepcopy(part)
    return None


def _try_parse_json(raw: str) -> Any:
    raw = raw.strip()
    if not raw or raw[0] not in "{[":
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None


def _round_vec(values: Any, digits: int = 1) -> list[float] | None:
    if not isinstance(values, (list, tuple)) or not values:
        return None
    out: list[float] = []
    for item in values:
        try:
            num = round(float(item), digits)
        except (TypeError, ValueError):
            return None
        out.append(0.0 if num == 0 else num)
    return out


def _strip_reasoning_copy(msg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(msg)
    if out.get("role") == "assistant":
        out.pop("reasoning_content", None)
        out.pop("reasoning", None)
    return out


def _extract_observation_meta(message: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """Extract (observation_id, compact_tcp_summary) from a RoboDojo observation message."""
    for raw in _text_parts(message):
        parsed = _try_parse_json(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("observation_id"), str):
            obs_id = parsed["observation_id"]
            tcp = parsed.get("tcp_summary_mm")
            compact_tcp: dict[str, Any] = {}
            if isinstance(tcp, dict):
                for role, info in tcp.items():
                    if isinstance(info, dict):
                        entry: dict[str, Any] = {}
                        if info.get("xyz_mm") is not None:
                            entry["xyz_mm"] = _round_vec(info["xyz_mm"])
                        if info.get("pitch_from_top_down_deg") is not None:
                            try:
                                pitch_val = float(info["pitch_from_top_down_deg"])
                                entry["pitch_deg"] = round(pitch_val, 1)
                            except (TypeError, ValueError):
                                pass
                        if entry:
                            compact_tcp[str(role)] = entry
            return obs_id, compact_tcp
    return None, {}


def _extract_assistant_action(message: dict[str, Any]) -> dict[str, Any] | None:
    if message.get("role") != "assistant":
        return None
    content = message.get("content")
    if not isinstance(content, str):
        return None
    match = _XML_ACTION_RE.search(content)
    if match:
        try:
            root = ET.fromstring(match.group(0))
        except ET.ParseError:
            return None
        fields = {child.tag: (child.text or "").strip() for child in root if not len(child)}
        stage = fields.get("stage")
        if not stage:
            return None
        rec: dict[str, Any] = {"stage": stage}
        if fields.get("role"):
            rec["role"] = fields["role"]
        if fields.get("delta_position_mm"):
            vec = _round_vec(fields["delta_position_mm"].replace(",", " ").split())
            if vec is not None:
                rec["delta_mm"] = vec
        if fields.get("gripper_command"):
            rec["gripper"] = fields["gripper_command"]
        if fields.get("camera"):
            rec["cam"] = fields["camera"]
        return rec

    # Fallback: Step-2279 pure JSON action object (with optional <think> / code fence).
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[1]
    cleaned = cleaned.strip()
    if cleaned.startswith("```") and cleaned.endswith("```") and "\n" in cleaned:
        cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    parsed = _try_parse_json(cleaned)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("stage"), str):
        return None
    rec = {"stage": str(parsed["stage"])}
    if isinstance(parsed.get("role"), str) and parsed["role"]:
        rec["role"] = parsed["role"]
    delta_raw = parsed.get("delta_position_mm") or parsed.get("delta_mm")
    if isinstance(delta_raw, list):
        vec = _round_vec(delta_raw)
        if vec is not None:
            rec["delta_mm"] = vec
    grip = parsed.get("gripper_command") or parsed.get("gripper")
    if isinstance(grip, str) and grip:
        rec["gripper"] = grip
    if isinstance(parsed.get("camera"), str) and parsed["camera"]:
        rec["cam"] = parsed["camera"]
    return rec


def _extract_query_landmark(message: dict[str, Any], obs_id: str) -> dict[str, Any] | None:
    if message.get("role") != "user" or not _has_image_part(message):
        return None
    for raw in _text_parts(message):
        parsed = _try_parse_json(raw)
        if not isinstance(parsed, dict):
            continue
        stage = parsed.get("stage")
        if stage not in {"mark_point", "bbox"}:
            continue
        rec: dict[str, Any] = {"obs": obs_id, "stage": stage}
        if parsed.get("camera"):
            rec["cam"] = str(parsed["camera"])
        if parsed.get("geometry_valid") is False:
            rec["valid"] = False
            if parsed.get("invalid_reason"):
                rec["reason"] = str(parsed["invalid_reason"])
            return rec
        for coord_key in ("surface_point_reference_mm", "point_world_mm", "center_world_mm"):
            if parsed.get(coord_key) is not None:
                vec = _round_vec(parsed[coord_key])
                if vec is not None:
                    rec["xyz_mm"] = vec
                    break
        if "xyz_mm" not in rec and isinstance(parsed.get("axis_percentiles_mm"), dict):
            axes = parsed["axis_percentiles_mm"]
            p50 = []
            for axis in ("x", "y", "z"):
                ad = axes.get(axis)
                if isinstance(ad, dict) and ad.get("p50") is not None:
                    try:
                        p50.append(round(float(ad["p50"]), 1))
                    except (TypeError, ValueError):
                        p50 = []
                        break
            if len(p50) == 3:
                rec["bbox_p50_mm"] = p50
        if parsed.get("optical_depth_mm") is not None:
            try:
                rec["depth_mm"] = round(float(parsed["optical_depth_mm"]), 1)
            except (TypeError, ValueError):
                pass
        if parsed.get("point_xy_px") is not None:
            rec["px"] = parsed["point_xy_px"]
        elif parsed.get("bbox_xyxy_px") is not None:
            rec["bbox_px"] = parsed["bbox_xyxy_px"]
        return rec
    return None


def _extract_execution_or_override(message: dict[str, Any]) -> dict[str, Any] | None:
    if message.get("role") != "user" or _has_image_part(message):
        return None
    for raw in _text_parts(message):
        parsed = _try_parse_json(raw)
        if not isinstance(parsed, dict):
            continue
        if "supervisor_override_executed" in parsed:
            return {
                "override": str(parsed["supervisor_override_executed"]),
                "stops": _compact_stops(parsed.get("execution")),
            }
        if "execution" in parsed or "executed_ticks" in parsed or "arm_results" in parsed:
            fb = parsed.get("execution") if isinstance(parsed.get("execution"), dict) else parsed
            out: dict[str, Any] = {}
            if fb.get("executed_ticks") is not None:
                out["ticks"] = fb["executed_ticks"]
            stops = _compact_stops(fb)
            if stops:
                out["stops"] = stops
            if fb.get("error"):
                out["error"] = str(fb["error"])[:120]
            return out
    return None


def _compact_stops(feedback: Any) -> list[str]:
    if not isinstance(feedback, dict):
        return []
    stops: list[str] = []
    if feedback.get("stop_reason"):
        stops.append(str(feedback["stop_reason"]))
    if feedback.get("interrupted"):
        stops.append("interrupted")
    arm_results = feedback.get("arm_results")
    if isinstance(arm_results, dict):
        for role, res in sorted(arm_results.items()):
            if isinstance(res, dict) and res.get("stop_reason"):
                stops.append(f"{role}:{res['stop_reason']}")
    return stops


def _extract_rejection(message: dict[str, Any]) -> str | None:
    if message.get("role") != "user" or _has_image_part(message):
        return None
    for raw in _text_parts(message):
        txt = raw.strip()
        if txt.startswith("Rejected:"):
            return txt[:160]
    return None


@dataclass(frozen=True)
class ObservationSegment:
    obs_id: str
    start_idx: int
    end_idx: int


def partition_observation_segments(messages: list[dict[str, Any]]) -> list[ObservationSegment]:
    """Split messages[1:] into contiguous physical-observation segments."""
    starts: list[tuple[int, str]] = []
    seen: set[str] = set()
    for idx in range(1, len(messages)):
        msg = messages[idx]
        if msg.get("role") != "user" or not _has_image_part(msg):
            continue
        obs_id, _ = _extract_observation_meta(msg)
        if obs_id and obs_id not in seen:
            seen.add(obs_id)
            starts.append((idx, obs_id))
    segments: list[ObservationSegment] = []
    for i, (start_idx, obs_id) in enumerate(starts):
        end_idx = starts[i + 1][0] if i + 1 < len(starts) else len(messages)
        segments.append(ObservationSegment(obs_id=obs_id, start_idx=start_idx, end_idx=end_idx))
    return segments


def build_robodojo_stage_snapshot(
    messages: list[dict[str, Any]],
    folded_segments: list[ObservationSegment],
    *,
    episode_id: str,
    instruction: str,
    stage_index: int,
    stage_stride: int,
    subgoal_ledger: Any = None,
    grounded_anchor: dict[str, Any] | None = None,
    max_actions: int = 24,
    max_landmarks: int = 12,
    max_errors: int = 6,
    max_snapshot_bytes: int = 4096,
) -> dict[str, Any]:
    """Deterministically fold earlier RoboDojo observations into Block 2 snapshot v_m."""
    actions: list[dict[str, Any]] = []
    landmarks: list[dict[str, Any]] = []
    errors: list[str] = []
    total_actions = 0
    total_queries = 0
    total_rejections = 0
    latest_obs_id = ""
    latest_tcp: dict[str, Any] = {}

    for seg in folded_segments:
        oid, tcp = _extract_observation_meta(messages[seg.start_idx])
        if oid:
            latest_obs_id = oid
        if tcp:
            latest_tcp = tcp
        pending_action: dict[str, Any] | None = None
        for idx in range(seg.start_idx + 1, seg.end_idx):
            msg = messages[idx]
            role = msg.get("role")
            if role == "assistant":
                pending_action = _extract_assistant_action(msg)
                continue
            if role != "user":
                continue
            lm = _extract_query_landmark(msg, seg.obs_id)
            if lm is not None:
                total_queries += 1
                landmarks.append(lm)
                pending_action = None
                continue
            rej = _extract_rejection(msg)
            if rej is not None:
                total_rejections += 1
                errors.append(f"{seg.obs_id}: {rej}")
                pending_action = None
                continue
            outcome = _extract_execution_or_override(msg)
            if outcome is not None:
                total_actions += 1
                entry: dict[str, Any] = {"obs": seg.obs_id}
                if pending_action:
                    entry.update(pending_action)
                entry.update({k: v for k, v in outcome.items() if v})
                actions.append(entry)
                if outcome.get("error"):
                    errors.append(f"{seg.obs_id}: {outcome['error']}")
                pending_action = None

    snapshot: dict[str, Any] = {
        "schema_version": STAGE_SNAPSHOT_SCHEMA,
        "episode_id": episode_id,
        "task": instruction,
        "stage_index": stage_index,
        "stage_stride": stage_stride,
        "compacted_observations": len(folded_segments),
        "observation_range": (
            [folded_segments[0].obs_id, folded_segments[-1].obs_id] if folded_segments else []
        ),
        "totals": {
            "actions": total_actions,
            "queries": total_queries,
            "rejections": total_rejections,
        },
        "latest_state": {"observation_id": latest_obs_id, "tcp_mm": latest_tcp},
        "subgoal_ledger": subgoal_ledger,
        "grounded_anchor": grounded_anchor,
        "confirmed_landmarks": landmarks[-max_landmarks:],
        "recent_actions": actions[-max_actions:],
        "recent_errors": errors[-max_errors:],
    }

    def encoded_len(obj: dict[str, Any]) -> int:
        return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    while encoded_len(snapshot) > max_snapshot_bytes:
        if len(snapshot["recent_actions"]) > 1:
            snapshot["recent_actions"].pop(0)
        elif len(snapshot["confirmed_landmarks"]) > 1:
            snapshot["confirmed_landmarks"].pop(0)
        elif len(snapshot["recent_errors"]) > 1:
            snapshot["recent_errors"].pop(0)
        elif snapshot["recent_actions"]:
            snapshot["recent_actions"].pop(0)
        elif snapshot["confirmed_landmarks"]:
            snapshot["confirmed_landmarks"].pop(0)
        elif snapshot["recent_errors"]:
            snapshot["recent_errors"].pop(0)
        else:
            break
    return snapshot


def format_stage_snapshot_message(snapshot: dict[str, Any]) -> dict[str, Any]:
    compact = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    body = f"<stage_snapshot>{compact}</stage_snapshot>\n{_SNAPSHOT_NOTICE}"
    return {"role": "user", "content": [{"type": "text", "text": body}]}


class RoboDojoFourBlockSerializer:
    """Volatility-ordered 4-block wire serializer for RoboDojo System-1 lower requests."""

    def __init__(
        self,
        *,
        episode_id: str,
        instruction: str,
        layout: str = "stage_compact",
        stage_stride: int = 6,
        include_init_image: bool = True,
        max_snapshot_bytes: int = 4096,
    ) -> None:
        if layout not in ("stage_compact", "prefix_stable"):
            raise ValueError(f"Unsupported 4-block layout: {layout!r}")
        if type(stage_stride) is not int or stage_stride < 1:
            raise ValueError("stage_stride must be a positive integer")
        self.episode_id = episode_id
        self.instruction = instruction
        self.layout = layout
        self.stage_stride = stage_stride
        self.include_init_image = bool(include_init_image)
        self.max_snapshot_bytes = max_snapshot_bytes

        # Frozen on Turn 0 so Block 1 stays bit-identical across rollovers AND session resets.
        self._pinned_init_image: dict[str, Any] | None = None
        self.last_stage_index = 0
        self.rollovers = 0
        self._cached_stage_key: tuple[int, int] | None = None
        self._cached_snapshot_msg: dict[str, Any] | None = None
        self._cached_snapshot_bytes = 0
        self._session_epoch = 0

    def reset_session(self) -> None:
        """Reset stage counter on a System-2 clean-session handoff while keeping Block 1 pinned."""
        self._session_epoch += 1
        self.last_stage_index = 0
        self._cached_stage_key = None
        self._cached_snapshot_msg = None
        self._cached_snapshot_bytes = 0

    def _build_block1(
        self,
        messages: list[dict[str, Any]],
        segments: list[ObservationSegment],
    ) -> list[dict[str, Any]]:
        block1: list[dict[str, Any]] = [copy.deepcopy(messages[0])]
        if self.include_init_image:
            if self._pinned_init_image is None and segments:
                self._pinned_init_image = _first_image_part(messages[segments[0].start_idx])
            if self._pinned_init_image is not None:
                block1.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    f"Initial episode external RGB reference for {self.episode_id} "
                                    f"({self.instruction}). Preserve initial object colors/layout; "
                                    "use live observations below for current state."
                                ),
                            },
                            copy.deepcopy(self._pinned_init_image),
                        ],
                    }
                )
        return block1

    def build_wire(
        self,
        messages: list[dict[str, Any]],
        *,
        subgoal_ledger: Any = None,
        grounded_anchor: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not messages or messages[0].get("role") != "system":
            raise ValueError("messages must begin with a system message")
        segments = partition_observation_segments(messages)
        block1 = self._build_block1(messages, segments)
        n_obs = len(segments)
        if n_obs == 0:
            tail = [_strip_reasoning_copy(m) for m in messages[1:]]
            wire = block1 + tail
            return wire, {
                "layout": self.layout,
                "stage_index": 0,
                "stage_stride": None if self.layout == "prefix_stable" else self.stage_stride,
                "total_observations": 0,
                "active_observations": 0,
                "compacted_observations": 0,
                "rolled_over": False,
                "rollovers": self.rollovers,
                "snapshot_bytes": 0,
                "block1_sha256": canonical_messages_sha256(block1),
                "prefix_sha256": canonical_messages_sha256(wire[:-1]),
            }

        if self.layout == "prefix_stable":
            stage_index = 0
            folded_count = 0
            stage_start_idx = segments[0].start_idx
            block2: list[dict[str, Any]] = []
            snapshot_bytes = 0
        else:
            stage_index = (n_obs - 1) // self.stage_stride
            folded_count = stage_index * self.stage_stride
            stage_start_idx = segments[folded_count].start_idx
            if stage_index == 0:
                block2 = []
                snapshot_bytes = 0
            else:
                cache_key = (self._session_epoch, stage_index)
                if self._cached_stage_key != cache_key or self._cached_snapshot_msg is None:
                    snap = build_robodojo_stage_snapshot(
                        messages,
                        segments[:folded_count],
                        episode_id=self.episode_id,
                        instruction=self.instruction,
                        stage_index=stage_index,
                        stage_stride=self.stage_stride,
                        subgoal_ledger=subgoal_ledger,
                        grounded_anchor=grounded_anchor,
                        max_snapshot_bytes=self.max_snapshot_bytes,
                    )
                    snap_msg = format_stage_snapshot_message(snap)
                    self._cached_stage_key = cache_key
                    self._cached_snapshot_msg = snap_msg
                    self._cached_snapshot_bytes = len(
                        snap_msg["content"][0]["text"].encode("utf-8")
                    )
                block2 = [copy.deepcopy(self._cached_snapshot_msg)]
                snapshot_bytes = self._cached_snapshot_bytes

        tail = [_strip_reasoning_copy(m) for m in messages[stage_start_idx:]]
        wire = block1 + block2 + tail
        rolled_over = stage_index > self.last_stage_index
        if rolled_over:
            self.rollovers += 1
        self.last_stage_index = stage_index

        meta = {
            "layout": self.layout,
            "stage_index": stage_index,
            "stage_stride": None if self.layout == "prefix_stable" else self.stage_stride,
            "total_observations": n_obs,
            "active_observations": n_obs - folded_count,
            "compacted_observations": folded_count,
            "rolled_over": rolled_over,
            "rollovers": self.rollovers,
            "snapshot_bytes": snapshot_bytes,
            "block1_sha256": canonical_messages_sha256(block1),
            "prefix_sha256": canonical_messages_sha256(wire[:-1]),
        }
        return wire, meta
