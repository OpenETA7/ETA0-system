"""Native ETA0-27B-1204 <action> XML protocol, H8.1 guardrails, and Upper <tool_call> parser.

Strictly aligns with:
1. Lower System-1 (`ETA0-preview-27B-1204`):
   - `<action><stage>TOOL</stage>...</action>` wire format (0/607 rejections in Wave 6-7)
   - Whitespace-separated numeric vectors (no JSON brackets/commas required)
   - Nested `<knots><knot>` trajectories, dual-arm `<role>left|right</role>`
   - Strictly forbids `<stage>finish</stage>` (0 supervised examples in 1204)
   - H8.1 hard safety guardrails (dz < -40 mm, descending+close, slanted descent, arm/home gates)
2. Upper System-2 (Frontier VLM):
   - `<tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>` XML
3. APC-safe `<supervisor_directive>` XML serialization injected into the latest user turn only.
"""

from __future__ import annotations

import html
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from robodojo_dual.config import (
    DETAILED_INSTRUCTIONS,
    RETURN_TO_ORIGIN_TASKS,
    SINGLE_ARM_TASKS,
    DualSystemConfig,
    canonical_task_name,
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_ACTION_RE = re.compile(r"<action\b[^>]*>.*?</action>", re.S)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_FUNC_RE = re.compile(r"<function\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*?)</function>", re.S)
_PARAM_RE = re.compile(
    r"<parameter\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*?)(?:</parameter\s*>|</\1\s*>|(?=<parameter\s*=|\Z))",
    re.S,
)
_GRIPPER_VALUES = frozenset({"open", "close", "hold"})
_ROLES = frozenset({"left", "right"})
_CAMERAS = frozenset({"external", "wrist"})


_PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
STATIC_LOWER_SYSTEM_PROMPT = (_PROMPT_DIR / "lower_h81_system.txt").read_text(encoding="utf-8")
STATIC_LOWER_JSON_SYSTEM_PROMPT = (_PROMPT_DIR / "lower_h81_json_system.txt").read_text(
    encoding="utf-8"
)


def lower_system_prompt(
    episode_id: str,
    *,
    allow_continuous_gripper: bool = False,
    lower_protocol: str = "xml",
) -> str:
    """Build the 100% immutable static system prompt for one RoboDojo task (APC-safe)."""
    if lower_protocol not in ("xml", "json"):
        raise ValueError(f"Unsupported lower_protocol {lower_protocol!r}; expected 'xml' or 'json'")
    task = canonical_task_name(episode_id)
    base_prompt = (
        STATIC_LOWER_JSON_SYSTEM_PROMPT if lower_protocol == "json" else STATIC_LOWER_SYSTEM_PROMPT
    )
    parts = [base_prompt.rstrip()]
    if allow_continuous_gripper:
        if lower_protocol == "json":
            parts.append(
                "## Optional Continuous Gripper Control\n"
                "When grasping wide rigid blocks/objects, you may optionally include "
                '`"gripper_openness": 0.35` (float in [0.0, 1.0]) on `move_to` '
                "or `gripper_control` to close firmly without over-squeezing."
            )
        else:
            parts.append(
                "## Optional Continuous Gripper Control\n"
                "When grasping wide rigid blocks/objects, you may optionally include "
                "`<gripper_openness>0.35</gripper_openness>` (float in [0.0, 1.0]) on `move_to` "
                "or `gripper_control` to close firmly without over-squeezing."
            )
    detail = DETAILED_INSTRUCTIONS.get(task, "")
    if detail:
        parts.append(detail)
    if task in SINGLE_ARM_TASKS:
        role_hint = '`"role"`' if lower_protocol == "json" else "`<role>`"
        parts.append(
            "SINGLE-ARM LOCK: Choose ONE arm at the start (prefer the arm assigned by "
            "<supervisor_directive> or closest to the target) and keep using THAT SAME "
            f"{role_hint} for the entire episode."
        )
    if task in RETURN_TO_ORIGIN_TASKS:
        parts.append(
            "RETURN-TO-ORIGIN REQUIREMENT: This task requires both grippers fully open and both "
            "arms returned to their initial poses after all objects are placed stably. Do NOT "
            "call `move_toward_start` until the manipulation stages are complete."
        )
    return "\n\n".join(parts) + "\n"


def strip_think(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks before parsing executable XML."""
    cleaned = _THINK_RE.sub("", text)
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[1]
    return cleaned.strip()


def _parse_float_vec(raw: str, length: int, name: str) -> list[float]:
    cleaned = raw.strip().replace("[", " ").replace("]", " ").replace(",", " ")
    parts = cleaned.split()
    if len(parts) != length:
        raise ValueError(f"{name} requires {length} numbers, got {len(parts)} ({raw!r})")
    vals: list[float] = []
    for tok in parts:
        val = float(tok)
        if not math.isfinite(val):
            raise ValueError(f"non-finite value in {name}: {tok!r}")
        vals.append(val)
    return vals


def _parse_int_vec(raw: str, length: int, name: str) -> list[int]:
    return [int(round(v)) for v in _parse_float_vec(raw, length, name)]


def _extract_child_map(elem: ET.Element) -> dict[str, ET.Element]:
    fields: dict[str, ET.Element] = {}
    for child in elem:
        tag = child.tag.strip()
        if tag in fields:
            if (child.text or "").strip() != (fields[tag].text or "").strip():
                raise ValueError(f"duplicate conflicting <{tag}> inside <{elem.tag}>")
        fields[tag] = child
    return fields


def _leaf(fields: dict[str, ET.Element], *names: str, required: bool = True) -> str | None:
    for name in names:
        elem = fields.get(name)
        if elem is not None:
            val = (elem.text or "").strip()
            if val:
                return val
    if required:
        raise ValueError(f"missing required XML field: {' or '.join(names)}")
    return None


def _parse_openness(
    fields: dict[str, ET.Element], *, allow_continuous_gripper: bool
) -> float | None:
    raw = _leaf(fields, "gripper_openness", "openness", required=False)
    if raw is None:
        return None
    if not allow_continuous_gripper:
        raise ValueError(
            "continuous gripper_openness is disabled in this environment; use open/close/hold"
        )
    val = float(raw)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"gripper_openness must be in [0.0, 1.0], got {raw!r}")
    return round(val, 4)


def _parse_knots_to_waypoints(knots_elem: ET.Element, default_gripper: str) -> list[dict[str, Any]]:
    if not len(knots_elem):
        raise ValueError("<knots> must contain at least one <knot>")
    waypoints: list[dict[str, Any]] = []
    prev_tick: int | None = None
    for knot_elem in knots_elem:
        if knot_elem.tag not in ("knot", "waypoint"):
            raise ValueError(f"unexpected child <{knot_elem.tag}> inside <knots>")
        kfields = _extract_child_map(knot_elem)
        tick_raw = _leaf(kfields, "tick", required=False)
        tick = int(round(float(tick_raw))) if tick_raw is not None else len(waypoints)
        if prev_tick is not None and tick <= prev_tick:
            raise ValueError(
                f"<knots> ticks must be strictly increasing (got {tick} after {prev_tick})"
            )
        prev_tick = tick
        pos = _parse_float_vec(
            _leaf(kfields, "position_base_mm", "xyz_mm", "position_mm") or "", 3, "position_base_mm"
        )
        rot = _parse_float_vec(
            _leaf(kfields, "rotation_vector_deg", "rotation_deg") or "", 3, "rotation_vector_deg"
        )
        grip = _leaf(kfields, "gripper_command", "gripper", required=False) or default_gripper
        if grip not in _GRIPPER_VALUES:
            raise ValueError(f"invalid gripper in knot: {grip!r}")
        waypoints.append({"xyz_mm": pos, "rotation_vector_deg": rot, "gripper": grip})
    if len(waypoints) > 4:
        raise ValueError(
            f"motion_traj accepts 1 to 4 knots, got {len(waypoints)}; split into shorter steps."
        )
    return waypoints


def summarize_tcp_mm(measured_state: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Derive mm XYZ and top-down pitch angle purely from public observation.state."""
    poses = (measured_state or {}).get("tcp_poses") or {}
    out: dict[str, dict[str, Any]] = {}
    for role, mat in poses.items():
        if not (
            isinstance(mat, list)
            and len(mat) >= 3
            and all(isinstance(r, list) and len(r) >= 4 for r in mat[:3])
        ):
            continue
        nz = max(-1.0, min(1.0, -float(mat[2][2])))
        pitch_deg = round(math.degrees(math.acos(nz)), 1)
        out[role] = {
            "xyz_mm": [
                round(float(mat[0][3]) * 1000.0, 1),
                round(float(mat[1][3]) * 1000.0, 1),
                round(float(mat[2][3]) * 1000.0, 1),
            ],
            "pointing_axis_z": [
                round(float(mat[0][2]), 2),
                round(float(mat[1][2]), 2),
                round(float(mat[2][2]), 2),
            ],
            "pitch_from_top_down_deg": pitch_deg,
            "is_top_down": pitch_deg <= 5.0,
        }
    return out


def parse_lower_action_xml(
    content: str,
    *,
    default_role: str | None = None,
    max_downward_step_mm: float = 40.0,
    forbid_close_while_descending: bool = True,
    allow_continuous_gripper: bool = False,
    auto_clamp_move_to: bool = False,
) -> dict[str, Any]:
    """Parse native ETA0-preview-27B-1204 `<action><stage>...</stage>...</action>` XML."""
    if not isinstance(content, str):
        raise ValueError("empty model reply")
    text = strip_think(content)
    if not text:
        raise ValueError("empty model reply after stripping <think>")
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    matches = _ACTION_RE.findall(text)
    if len(matches) != 1:
        raise ValueError(f"expected exactly one <action>...</action> element, found {len(matches)}")
    raw_xml = matches[0]
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError as exc:
        raise ValueError(f"malformed <action> XML: {exc}") from exc
    if root.tag != "action":
        raise ValueError(f"expected root <action>, got <{root.tag}>")

    fields = _extract_child_map(root)
    stage = _leaf(fields, "stage")
    obs_id = _leaf(fields, "observation_id", "observationId")

    if stage == "finish":
        raise ValueError(
            "Do not call finish — RoboDojo automatically evaluates completion after every move. "
            "Inspect the latest images, tcp_summary_mm, and <supervisor_directive>, then emit "
            "one checked physical move."
        )

    if stage == "mark_point":
        camera = _leaf(fields, "camera")
        if camera not in _CAMERAS:
            raise ValueError(f"invalid camera: {camera!r}")
        px = _parse_int_vec(_leaf(fields, "point_xy_px", "pixel") or "", 2, "point_xy_px")
        return {"stage": "mark_point", "observation_id": obs_id, "camera": camera, "pixel": px}

    if stage == "bbox":
        camera = _leaf(fields, "camera")
        if camera not in _CAMERAS:
            raise ValueError(f"invalid camera: {camera!r}")
        box = _parse_int_vec(_leaf(fields, "bbox_xyxy_px", "bbox") or "", 4, "bbox_xyxy_px")
        return {"stage": "bbox", "observation_id": obs_id, "camera": camera, "bbox_xyxy_px": box}

    role = _leaf(fields, "role", required=False) or default_role or "right"
    if role not in _ROLES:
        raise ValueError(f"invalid role {role!r}; expected 'left' or 'right'")

    if stage == "move_to":
        delta = _parse_float_vec(
            _leaf(fields, "delta_position_mm", "delta_mm") or "", 3, "delta_position_mm"
        )
        rot = _parse_float_vec(
            _leaf(fields, "delta_rotation_vector_deg", "rotation_vector_deg") or "",
            3,
            "delta_rotation_vector_deg",
        )
        grip = _leaf(fields, "gripper_command", "gripper")
        if grip not in _GRIPPER_VALUES:
            raise ValueError(f"invalid gripper_command: {grip!r}")
        openness = _parse_openness(fields, allow_continuous_gripper=allow_continuous_gripper)
        if forbid_close_while_descending and grip == "close" and delta[2] < -5.0:
            raise ValueError(
                "Never combine downward translation with gripper_command=close. "
                "Descend with hold first, then close in place with delta_position_mm = 0 0 0."
            )
        clamped_from: dict[str, Any] | None = None
        max_dz = abs(max_downward_step_mm)
        if auto_clamp_move_to:
            orig_delta = list(delta)
            orig_rot = list(rot)
            scale = 1.0
            if delta[2] < -max_dz:
                scale = min(scale, max_dz / abs(delta[2]))
            norm_d = math.sqrt(sum(v * v for v in delta))
            if norm_d > 98.0:
                scale = min(scale, 98.0 / norm_d)
            max_abs_d = max(abs(v) for v in delta)
            if max_abs_d > 98.0:
                scale = min(scale, 98.0 / max_abs_d)
            if scale < 1.0:
                delta = [round(v * scale, 1) for v in delta]
                if delta[2] < -max_dz:
                    delta[2] = round(-max_dz, 1)
            rot_scale = 1.0
            norm_r = math.sqrt(sum(v * v for v in rot))
            if norm_r > 29.5:
                rot_scale = min(rot_scale, 29.5 / norm_r)
            max_abs_r = max(abs(v) for v in rot)
            if max_abs_r > 29.5:
                rot_scale = min(rot_scale, 29.5 / max_abs_r)
            if rot_scale < 1.0:
                rot = [round(v * rot_scale, 2) for v in rot]
            if scale < 1.0 or rot_scale < 1.0:
                clamped_from = {"delta_mm": orig_delta, "rotation_vector_deg": orig_rot}
        elif delta[2] < -max_dz:
            raise ValueError(
                f"Unsafe downward move dz={delta[2]:.1f} mm (< -{max_dz:.0f} "
                "mm) risks penetrating the table. Split descent into checked -20 to -35 mm steps."
            )
        out: dict[str, Any] = {
            "stage": "move_to",
            "observation_id": obs_id,
            "role": role,
            "delta_mm": delta,
            "rotation_vector_deg": rot,
            "gripper": grip,
        }
        if clamped_from is not None:
            out["_clamped_from"] = clamped_from
        if openness is not None:
            out["openness"] = openness
        return out

    if stage == "gripper_control":
        grip = _leaf(fields, "gripper_command", "gripper")
        if grip not in ("open", "close"):
            raise ValueError(f"gripper_control requires open or close, got {grip!r}")
        openness = _parse_openness(fields, allow_continuous_gripper=allow_continuous_gripper)
        out = {
            "stage": "gripper_control",
            "observation_id": obs_id,
            "role": role,
            "gripper": grip,
        }
        if openness is not None:
            out["openness"] = openness
        return out

    if stage == "motion_traj":
        default_grip = _leaf(fields, "gripper_command", "gripper", required=False) or "hold"
        if default_grip not in _GRIPPER_VALUES:
            raise ValueError(f"invalid gripper_command: {default_grip!r}")
        knots_elem = fields["knots"] if "knots" in fields else fields.get("waypoints")
        if knots_elem is None:
            raise ValueError("motion_traj requires <knots><knot>...</knot></knots>")
        waypoints = _parse_knots_to_waypoints(knots_elem, default_grip)
        for i in range(1, len(waypoints)):
            dz = waypoints[i]["xyz_mm"][2] - waypoints[i - 1]["xyz_mm"][2]
            if dz < -abs(max_downward_step_mm):
                raise ValueError(
                    f"Unsafe downward knot drop dz={dz:.1f} mm (< -{abs(max_downward_step_mm):.0f}"
                    " mm) in motion_traj. Use short checked downward steps (-20 to -35 mm)."
                )
        return {
            "stage": "motion_traj",
            "observation_id": obs_id,
            "role": role,
            "waypoints": waypoints,
        }

    if stage == "move_toward_pixel":
        camera = _leaf(fields, "camera")
        if camera not in _CAMERAS:
            raise ValueError(f"invalid camera: {camera!r}")
        px = _parse_int_vec(_leaf(fields, "point_xy_px", "pixel") or "", 2, "point_xy_px")
        offset = _parse_float_vec(_leaf(fields, "offset_world_mm") or "", 3, "offset_world_mm")
        max_step = float(_leaf(fields, "max_step_mm") or "")
        if not math.isfinite(max_step) or not (0.0 < max_step <= 100.0):
            raise ValueError(f"max_step_mm must be in (0, 100], got {max_step!r}")
        out = {
            "stage": "move_toward_pixel",
            "observation_id": obs_id,
            "role": role,
            "camera": camera,
            "pixel": px,
            "offset_world_mm": offset,
            "max_step_mm": max_step,
        }
        jaw_raw = _leaf(fields, "jaw_axis_pixels", required=False)
        if jaw_raw is not None:
            pts = _parse_int_vec(jaw_raw, 4, "jaw_axis_pixels")
            out["jaw_axis_pixels"] = [[pts[0], pts[1]], [pts[2], pts[3]]]
        return out

    if stage == "move_toward_start":
        max_step = float(_leaf(fields, "max_step_mm") or "")
        max_rot = float(_leaf(fields, "max_rotation_deg") or "")
        if not math.isfinite(max_step) or not (0.0 < max_step <= 100.0):
            raise ValueError(f"max_step_mm must be in (0, 100], got {max_step!r}")
        if not math.isfinite(max_rot) or not (0.0 < max_rot <= 30.0):
            raise ValueError(f"max_rotation_deg must be in (0, 30], got {max_rot!r}")
        return {
            "stage": "move_toward_start",
            "observation_id": obs_id,
            "role": role,
            "max_step_mm": max_step,
            "max_rotation_deg": max_rot,
        }

    raise ValueError(f"unsupported <stage>: {stage!r}")


def _json_pick(obj: dict[str, Any], *names: str, required: bool = True) -> Any:
    for name in names:
        if name in obj and obj[name] is not None:
            val = obj[name]
            if isinstance(val, str):
                val = val.strip()
                if not val:
                    continue
            return val
    if required:
        raise ValueError(f"missing required JSON field: {' or '.join(names)}")
    return None


def _parse_json_float_vec(raw: Any, length: int, name: str) -> list[float]:
    if isinstance(raw, str):
        return _parse_float_vec(raw, length, name)
    if not isinstance(raw, (list, tuple)) or len(raw) != length:
        raise ValueError(f"{name} requires {length} numbers, got {raw!r}")
    vals: list[float] = []
    for item in raw:
        if isinstance(item, bool):
            raise ValueError(f"boolean not allowed in {name}: {item!r}")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"non-finite value in {name}: {item!r}")
        vals.append(val)
    return vals


def _parse_json_int_vec(raw: Any, length: int, name: str) -> list[int]:
    return [int(round(v)) for v in _parse_json_float_vec(raw, length, name)]


def _parse_json_openness(
    obj: dict[str, Any], *, allow_continuous_gripper: bool
) -> float | None:
    raw = _json_pick(obj, "gripper_openness", "openness", required=False)
    if raw is None:
        return None
    if not allow_continuous_gripper:
        raise ValueError(
            "continuous gripper_openness is disabled in this environment; use open/close/hold"
        )
    if isinstance(raw, bool):
        raise ValueError(f"gripper_openness must be a float in [0.0, 1.0], got {raw!r}")
    val = float(raw)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"gripper_openness must be in [0.0, 1.0], got {raw!r}")
    return round(val, 4)


def _extract_single_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```") and "\n" in cleaned:
        cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    if not cleaned:
        raise ValueError("empty JSON model reply")
    decoder = json.JSONDecoder()
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("expected a single JSON object {...}, found no '{'")
    if cleaned[:start].strip():
        raise ValueError("unexpected leading text before JSON action object")
    try:
        obj, end = decoder.raw_decode(cleaned, start)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON action: {exc}") from exc
    if cleaned[end:].strip():
        raise ValueError("unexpected trailing text after JSON action object")
    if not isinstance(obj, dict):
        raise ValueError(f"expected JSON object for action, got {type(obj).__name__}")
    return obj


def parse_lower_action_json(
    content: str,
    *,
    default_role: str | None = None,
    max_downward_step_mm: float = 40.0,
    forbid_close_while_descending: bool = True,
    allow_continuous_gripper: bool = False,
    auto_clamp_move_to: bool = False,
    split_long_descent: bool = False,
    allow_press_step: bool = False,
    allow_stack_step: bool = False,
) -> dict[str, Any]:
    """Parse Step-2279 native single-JSON-object lower actions with H8.1 guardrails."""
    if not isinstance(content, str):
        raise ValueError("empty model reply")
    text = strip_think(content)
    if not text:
        raise ValueError("empty model reply after stripping <think>")

    obj = _extract_single_json_object(text)
    stage = str(_json_pick(obj, "stage"))
    obs_id = str(_json_pick(obj, "observation_id", "observationId"))

    if stage == "finish":
        raise ValueError(
            "Do not call finish — RoboDojo automatically evaluates completion after every move. "
            "Inspect the latest images, tcp_summary_mm, and <supervisor_directive>, then emit "
            "one checked physical move."
        )

    if stage == "mark_point":
        camera = str(_json_pick(obj, "camera"))
        if camera in ("wrist_left", "wrist_right", "left_wrist", "right_wrist"):
            camera = "wrist"
        elif camera in ("head", "cam_head", "agentview"):
            camera = "external"
        if camera not in _CAMERAS:
            raise ValueError(f"invalid camera: {camera!r}")
        px = _parse_json_int_vec(_json_pick(obj, "point_xy_px", "pixel"), 2, "point_xy_px")
        return {"stage": "mark_point", "observation_id": obs_id, "camera": camera, "pixel": px}

    if stage == "bbox":
        camera = str(_json_pick(obj, "camera"))
        if camera in ("wrist_left", "wrist_right", "left_wrist", "right_wrist"):
            camera = "wrist"
        elif camera in ("head", "cam_head", "agentview"):
            camera = "external"
        if camera not in _CAMERAS:
            raise ValueError(f"invalid camera: {camera!r}")
        box = _parse_json_int_vec(_json_pick(obj, "bbox_xyxy_px", "bbox"), 4, "bbox_xyxy_px")
        return {"stage": "bbox", "observation_id": obs_id, "camera": camera, "bbox_xyxy_px": box}

    role = str(_json_pick(obj, "role", required=False) or default_role or "right")
    if role not in _ROLES:
        raise ValueError(f"invalid role {role!r}; expected 'left' or 'right'")

    if ((stage == "press_step" and allow_press_step)
            or (stage in ("pick_step", "place_step", "clear_step") and allow_stack_step)):
        pixel = _parse_json_int_vec(_json_pick(obj, "point_xy_px"), 2, "point_xy_px")
        return {"stage": stage, "observation_id": obs_id, "role": role, "pixel": pixel}

    if stage == "move_to":
        delta = _parse_json_float_vec(
            _json_pick(obj, "delta_position_mm", "delta_mm"), 3, "delta_position_mm"
        )
        rot = _parse_json_float_vec(
            _json_pick(obj, "delta_rotation_vector_deg", "rotation_vector_deg"),
            3,
            "delta_rotation_vector_deg",
        )
        grip = str(_json_pick(obj, "gripper_command", "gripper"))
        if grip not in _GRIPPER_VALUES:
            raise ValueError(f"invalid gripper_command: {grip!r}")
        openness = _parse_json_openness(obj, allow_continuous_gripper=allow_continuous_gripper)
        if forbid_close_while_descending and grip == "close" and delta[2] < -5.0:
            raise ValueError(
                "Never combine downward translation with gripper_command=close. "
                "Descend with hold first, then close in place with delta_position_mm = [0, 0, 0]."
            )
        clamped_from: dict[str, Any] | None = None
        max_dz = abs(max_downward_step_mm)
        if auto_clamp_move_to:
            orig_delta = list(delta)
            orig_rot = list(rot)
            scale = 1.0
            if delta[2] < -max_dz:
                scale = min(scale, max_dz / abs(delta[2]))
            norm_d = math.sqrt(sum(v * v for v in delta))
            if norm_d > 98.0:
                scale = min(scale, 98.0 / norm_d)
            max_abs_d = max(abs(v) for v in delta)
            if max_abs_d > 98.0:
                scale = min(scale, 98.0 / max_abs_d)
            if scale < 1.0:
                delta = [round(v * scale, 1) for v in delta]
                if delta[2] < -max_dz:
                    delta[2] = round(-max_dz, 1)
            rot_scale = 1.0
            norm_r = math.sqrt(sum(v * v for v in rot))
            if norm_r > 29.5:
                rot_scale = min(rot_scale, 29.5 / norm_r)
            max_abs_r = max(abs(v) for v in rot)
            if max_abs_r > 29.5:
                rot_scale = min(rot_scale, 29.5 / max_abs_r)
            if rot_scale < 1.0:
                rot = [round(v * rot_scale, 2) for v in rot]
            if scale < 1.0 or rot_scale < 1.0:
                clamped_from = {"delta_mm": orig_delta, "rotation_vector_deg": orig_rot}
        elif delta[2] < -max_dz:
            raise ValueError(
                f"Unsafe downward move dz={delta[2]:.1f} mm (< -{max_dz:.0f} "
                "mm) risks penetrating the table. Split descent into checked -20 to -35 mm steps."
            )
        out: dict[str, Any] = {
            "stage": "move_to",
            "observation_id": obs_id,
            "role": role,
            "delta_mm": delta,
            "rotation_vector_deg": rot,
            "gripper": grip,
        }
        if clamped_from is not None:
            out["_clamped_from"] = clamped_from
        if openness is not None:
            out["openness"] = openness
        return out

    if stage == "gripper_control":
        grip = str(_json_pick(obj, "gripper_command", "gripper"))
        if grip not in ("open", "close"):
            raise ValueError(f"gripper_control requires open or close, got {grip!r}")
        openness = _parse_json_openness(obj, allow_continuous_gripper=allow_continuous_gripper)
        out = {
            "stage": "gripper_control",
            "observation_id": obs_id,
            "role": role,
            "gripper": grip,
        }
        if openness is not None:
            out["openness"] = openness
        return out

    if stage == "motion_traj":
        default_grip = str(_json_pick(obj, "gripper_command", "gripper", required=False) or "hold")
        if default_grip not in _GRIPPER_VALUES:
            raise ValueError(f"invalid gripper_command: {default_grip!r}")
        knots_raw = _json_pick(obj, "knots", "waypoints")
        if not isinstance(knots_raw, list) or not knots_raw:
            raise ValueError("motion_traj requires a non-empty knots list")
        waypoints: list[dict[str, Any]] = []
        prev_tick: int | None = None
        for idx, knot in enumerate(knots_raw):
            if not isinstance(knot, dict):
                raise ValueError(f"motion_traj knot #{idx} must be a JSON object")
            tick_raw = _json_pick(knot, "tick", required=False)
            tick = int(round(float(tick_raw))) if tick_raw is not None else len(waypoints)
            if prev_tick is not None and tick <= prev_tick:
                raise ValueError(
                    f"knots ticks must be strictly increasing (got {tick} after {prev_tick})"
                )
            prev_tick = tick
            pos = _parse_json_float_vec(
                _json_pick(knot, "position_base_mm", "xyz_mm", "position_mm"),
                3,
                "position_base_mm",
            )
            rot = _parse_json_float_vec(
                _json_pick(knot, "rotation_vector_deg", "rotation_deg"),
                3,
                "rotation_vector_deg",
            )
            grip = str(
                _json_pick(knot, "gripper_command", "gripper", required=False) or default_grip
            )
            if grip not in _GRIPPER_VALUES:
                raise ValueError(f"invalid gripper in knot: {grip!r}")
            waypoints.append({"xyz_mm": pos, "rotation_vector_deg": rot, "gripper": grip})
        if len(waypoints) > 4:
            raise ValueError(
                f"motion_traj accepts 1 to 4 knots, got {len(waypoints)}; split into shorter steps."
            )
        for i in range(1, len(waypoints)):
            dz = waypoints[i]["xyz_mm"][2] - waypoints[i - 1]["xyz_mm"][2]
            if dz < -abs(max_downward_step_mm):
                if split_long_descent:
                    # All coordinates have been parsed. Discard the entire suffix;
                    # the first segment is still checked against the measured pose.
                    return {
                        "stage": "motion_traj",
                        "observation_id": obs_id,
                        "role": role,
                        "waypoints": [{**w, "gripper": "hold"} for w in waypoints[:i]],
                        "_split": True,
                    }
                raise ValueError(
                    f"Unsafe downward knot drop dz={dz:.1f} mm (< -{abs(max_downward_step_mm):.0f}"
                    " mm) in motion_traj. Use short checked downward steps (-20 to -35 mm)."
                )
        return {
            "stage": "motion_traj",
            "observation_id": obs_id,
            "role": role,
            "waypoints": waypoints,
        }

    if stage == "move_toward_pixel":
        camera = str(_json_pick(obj, "camera"))
        if camera in ("wrist_left", "wrist_right", "left_wrist", "right_wrist"):
            camera = "wrist"
        elif camera in ("head", "cam_head", "agentview"):
            camera = "external"
        if camera not in _CAMERAS:
            raise ValueError(f"invalid camera: {camera!r}")
        px = _parse_json_int_vec(_json_pick(obj, "point_xy_px", "pixel"), 2, "point_xy_px")
        offset = _parse_json_float_vec(_json_pick(obj, "offset_world_mm"), 3, "offset_world_mm")
        max_step = float(_json_pick(obj, "max_step_mm"))
        if not math.isfinite(max_step) or not (0.0 < max_step <= 100.0):
            raise ValueError(f"max_step_mm must be in (0, 100], got {max_step!r}")
        out = {
            "stage": "move_toward_pixel",
            "observation_id": obs_id,
            "role": role,
            "camera": camera,
            "pixel": px,
            "offset_world_mm": offset,
            "max_step_mm": max_step,
        }
        jaw_raw = _json_pick(obj, "jaw_axis_pixels", required=False)
        if jaw_raw is not None:
            if (
                isinstance(jaw_raw, list)
                and len(jaw_raw) == 2
                and all(isinstance(p, list) for p in jaw_raw)
            ):
                p0 = _parse_json_int_vec(jaw_raw[0], 2, "jaw_axis_pixels[0]")
                p1 = _parse_json_int_vec(jaw_raw[1], 2, "jaw_axis_pixels[1]")
                out["jaw_axis_pixels"] = [p0, p1]
            else:
                pts = _parse_json_int_vec(jaw_raw, 4, "jaw_axis_pixels")
                out["jaw_axis_pixels"] = [[pts[0], pts[1]], [pts[2], pts[3]]]
        return out

    if stage == "move_toward_start":
        max_step = float(_json_pick(obj, "max_step_mm"))
        max_rot = float(_json_pick(obj, "max_rotation_deg"))
        if not math.isfinite(max_step) or not (0.0 < max_step <= 100.0):
            raise ValueError(f"max_step_mm must be in (0, 100], got {max_step!r}")
        if not math.isfinite(max_rot) or not (0.0 < max_rot <= 30.0):
            raise ValueError(f"max_rotation_deg must be in (0, 30], got {max_rot!r}")
        return {
            "stage": "move_toward_start",
            "observation_id": obs_id,
            "role": role,
            "max_step_mm": max_step,
            "max_rotation_deg": max_rot,
        }

    raise ValueError(f"unsupported stage: {stage!r}")


def parse_lower_action(
    content: str,
    *,
    protocol: str = "xml",
    default_role: str | None = None,
    max_downward_step_mm: float = 40.0,
    forbid_close_while_descending: bool = True,
    allow_continuous_gripper: bool = False,
    auto_clamp_move_to: bool = False,
    split_long_descent: bool = False,
    allow_press_step: bool = False,
    allow_stack_step: bool = False,
) -> dict[str, Any]:
    """Dispatch lower action parsing to XML (1204) or JSON (Step-2279) wire protocol."""
    fn = parse_lower_action_json if protocol == "json" else parse_lower_action_xml
    if protocol not in ("xml", "json"):
        raise ValueError(f"Unsupported lower_protocol {protocol!r}; expected 'xml' or 'json'")
    return fn(
        content,
        default_role=default_role,
        max_downward_step_mm=max_downward_step_mm,
        forbid_close_while_descending=forbid_close_while_descending,
        allow_continuous_gripper=allow_continuous_gripper,
        auto_clamp_move_to=auto_clamp_move_to,
        **({"split_long_descent": split_long_descent, "allow_press_step": allow_press_step, "allow_stack_step": allow_stack_step} if protocol == "json" else {}),
    )


def format_lower_action_json(action: dict[str, Any]) -> str:
    """Serialize a canonical RoboDojo action dict into Step-2279 compact JSON."""
    payload: dict[str, Any] = {"stage": action["stage"]}
    if "observation_id" in action:
        payload["observation_id"] = action["observation_id"]
    if "role" in action:
        payload["role"] = action["role"]
    if "camera" in action:
        payload["camera"] = action["camera"]
    if "pixel" in action:
        payload["point_xy_px"] = action["pixel"]
    if "bbox_xyxy_px" in action:
        payload["bbox_xyxy_px"] = action["bbox_xyxy_px"]
    if "offset_world_mm" in action:
        payload["offset_world_mm"] = action["offset_world_mm"]
    if "delta_mm" in action:
        payload["delta_position_mm"] = action["delta_mm"]
    if "rotation_vector_deg" in action:
        payload["delta_rotation_vector_deg"] = action["rotation_vector_deg"]
    if "gripper" in action:
        payload["gripper_command"] = action["gripper"]
    if "openness" in action:
        payload["gripper_openness"] = action["openness"]
    if "max_step_mm" in action:
        payload["max_step_mm"] = action["max_step_mm"]
    if "max_rotation_deg" in action:
        payload["max_rotation_deg"] = action["max_rotation_deg"]
    if "waypoints" in action:
        payload["schema_version"] = "interactive-keynodes-mm-rotvec-v1"
        payload["knots"] = [
            {
                "tick": idx,
                "position_base_mm": wp["xyz_mm"],
                "rotation_vector_deg": wp["rotation_vector_deg"],
            }
            for idx, wp in enumerate(action["waypoints"])
        ]
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def enforce_runtime_guardrails(
    action: dict[str, Any],
    *,
    tcp_summary: dict[str, dict[str, Any]],
    config: DualSystemConfig,
    single_arm_lock: str | None = None,
    must_be_top_down: bool = False,
    requires_return_to_origin: bool = False,
    return_to_origin_unlocked: bool = False,
    last_stop_reason_by_role: dict[str, str] | None = None,
    holding_by_role: dict[str, bool] | None = None,
) -> None:
    """Apply H8.1 + Dual-System stateful safety guardrails before any physics executes."""
    stage = action.get("stage")
    role = action.get("role")

    if stage in ("mark_point", "bbox"):
        return

    if config.enforce_single_arm_lock and single_arm_lock in _ROLES and role != single_arm_lock:
        raise ValueError(
            f"Single-arm lock active for role={single_arm_lock!r}; do not switch to role={role!r}. "
            f"Keep using <role>{single_arm_lock}</role>."
        )

    if (
        stage == "move_toward_start"
        and requires_return_to_origin
        and config.enable_return_to_origin_gate
        and not return_to_origin_unlocked
    ):
        raise ValueError(
            "Return-to-origin gate is still locked because manipulation subgoals are not yet "
            "verified complete. Finish the current subgoal first; <supervisor_directive> will "
            "unlock return_to_origin once all objects are stably placed."
        )

    arm_info = tcp_summary.get(role or "") or {}
    pitch_deg = arm_info.get("pitch_from_top_down_deg")
    curr_xyz = arm_info.get("xyz_mm")

    # Apply full segment-by-segment descent, close, and slant checks to motion_traj too.
    if stage == "motion_traj":
        prev_z = float(curr_xyz[2]) if isinstance(curr_xyz, list) and len(curr_xyz) == 3 else None
        for idx, wp in enumerate(action.get("waypoints") or ()):
            wp_z = float(wp["xyz_mm"][2])
            dz = (wp_z - prev_z) if prev_z is not None else 0.0
            if prev_z is not None and dz < -abs(config.max_downward_step_mm):
                raise ValueError(
                    f"Unsafe downward motion_traj segment #{idx} dz={dz:.1f} mm "
                    f"(< -{abs(config.max_downward_step_mm):.0f} mm). Use shorter checked steps."
                )
            if config.forbid_close_while_descending and wp.get("gripper") == "close" and dz < -5.0:
                raise ValueError(
                    f"motion_traj knot #{idx} combines downward drop (dz={dz:.1f} mm) with close. "
                    "Descend with hold first, then close in place."
                )
            if (
                config.enforce_top_down_before_descent
                and must_be_top_down
                and isinstance(pitch_deg, (int, float))
                and pitch_deg >= config.top_down_max_pitch_deg
            ):
                if wp.get("gripper") == "close" or (prev_z is not None and dz < -15.0):
                    raise ValueError(
                        f"Refused motion_traj knot #{idx} while arm {role} is slanted "
                        f"(pitch_from_top_down_deg={pitch_deg:.1f} deg). Pitch top-down first."
                    )
            prev_z = wp_z

    if (
        config.enforce_top_down_before_descent
        and must_be_top_down
        and isinstance(pitch_deg, (int, float))
    ):
        if pitch_deg >= config.top_down_max_pitch_deg:
            if stage == "move_toward_pixel":
                raise ValueError(
                    f"Arm {role} pitch_from_top_down_deg={pitch_deg:.1f} deg "
                    f"(>= {config.top_down_max_pitch_deg:.0f} deg). `move_toward_pixel` keeps "
                    "wrist orientation fixed. Pitch top-down first with "
                    "<delta_rotation_vector_deg>-30 0 0</delta_rotation_vector_deg>."
                )
            if stage == "gripper_control" and action.get("gripper") == "close":
                raise ValueError(
                    f"Refused closing gripper while arm {role} is slanted "
                    f"(pitch_from_top_down_deg={pitch_deg:.1f} deg). Pitch to vertical top-down "
                    "(<= 5 deg) first to prevent lower-finger table contact."
                )
            if stage == "move_to":
                dz = float(action["delta_mm"][2])
                rot = action["rotation_vector_deg"]
                rot_norm = math.sqrt(sum(float(x) * float(x) for x in rot))
                if action.get("gripper") == "close":
                    raise ValueError(
                        f"Refused closing gripper while arm {role} is slanted "
                        f"(pitch_from_top_down_deg={pitch_deg:.1f} deg). Pitch top-down first."
                    )
                if dz < -15.0 and rot_norm < 5.0:
                    raise ValueError(
                        f"Refused descending dz={dz:.1f} mm while arm {role} is slanted "
                        f"(pitch_from_top_down_deg={pitch_deg:.1f} deg). Pitch top-down first with "
                        "<delta_rotation_vector_deg>-30 0 0</delta_rotation_vector_deg>."
                    )

    if config.forbid_midair_open_after_ik_stop and role in _ROLES:
        last_stop = (last_stop_reason_by_role or {}).get(role)
        is_holding = bool((holding_by_role or {}).get(role))
        wants_open = (
            (stage == "gripper_control" and action.get("gripper") == "open")
            or (
                stage == "move_to"
                and action.get("gripper") == "open"
                and all(abs(x) < 1e-3 for x in action["delta_mm"])
            )
            or (
                stage == "motion_traj"
                and any(wp.get("gripper") == "open" for wp in (action.get("waypoints") or ()))
            )
        )
        if (
            wants_open
            and is_holding
            and last_stop in ("ik_candidates_in_collision", "ik_search_no_valid_solution")
        ):
            raise ValueError(
                f"Previous move for {role} stopped with {last_stop} — the arm DID NOT reach "
                "the placement target! Do NOT open the gripper in mid-air while holding an "
                "object; take a shorter checked descent (-20 to -30 mm) or lateral step first."
            )


def _fmt_vec(vals: list[float] | list[int]) -> str:
    return " ".join(str(v) for v in vals)


def format_lower_action_xml(action: dict[str, Any]) -> str:
    """Serialize a RoboDojo action dict into canonical `<action>` XML."""
    stage = action["stage"]
    parts = ["<action>", f"<stage>{html.escape(str(stage))}</stage>"]
    if "observation_id" in action:
        parts.append(
            f"<observation_id>{html.escape(str(action['observation_id']))}</observation_id>"
        )
    if "role" in action:
        parts.append(f"<role>{html.escape(str(action['role']))}</role>")
    if "camera" in action:
        parts.append(f"<camera>{html.escape(str(action['camera']))}</camera>")
    if "pixel" in action:
        parts.append(f"<point_xy_px>{_fmt_vec(action['pixel'])}</point_xy_px>")
    if "bbox_xyxy_px" in action:
        parts.append(f"<bbox_xyxy_px>{_fmt_vec(action['bbox_xyxy_px'])}</bbox_xyxy_px>")
    if "offset_world_mm" in action:
        parts.append(f"<offset_world_mm>{_fmt_vec(action['offset_world_mm'])}</offset_world_mm>")
    if "delta_mm" in action:
        parts.append(f"<delta_position_mm>{_fmt_vec(action['delta_mm'])}</delta_position_mm>")
    if "rotation_vector_deg" in action:
        parts.append(
            f"<delta_rotation_vector_deg>{_fmt_vec(action['rotation_vector_deg'])}</delta_rotation_vector_deg>"
        )
    if "gripper" in action:
        parts.append(f"<gripper_command>{html.escape(str(action['gripper']))}</gripper_command>")
    if "openness" in action:
        parts.append(f"<gripper_openness>{action['openness']}</gripper_openness>")
    if "max_step_mm" in action:
        parts.append(f"<max_step_mm>{action['max_step_mm']}</max_step_mm>")
    if "max_rotation_deg" in action:
        parts.append(f"<max_rotation_deg>{action['max_rotation_deg']}</max_rotation_deg>")
    if "waypoints" in action:
        knots = ["<knots>"]
        for idx, wp in enumerate(action["waypoints"]):
            knots.append(
                f"<knot><tick>{idx}</tick>"
                f"<position_base_mm>{_fmt_vec(wp['xyz_mm'])}</position_base_mm>"
                f"<rotation_vector_deg>{_fmt_vec(wp['rotation_vector_deg'])}</rotation_vector_deg></knot>"
            )
        knots.append("</knots>")
        parts.append("".join(knots))
    parts.append("</action>")
    return "".join(parts)


_UPPER_PLAIN_PARAM_KEYS = (
    "diagnosis",
    "recovery_strategy",
    "override_action",
    "assigned_arm",
    "anchor_pixel_uv",
    "anchor_bbox_xyxy",
    "reset_lower_context",
    "uncertainty",
    "verdict",
    "target_verified",
    "observed_state",
    "correction",
    "single_arm_lock",
    "requires_return_to_origin",
    "task_notes",
    "subgoals",
)


def parse_upper_xml_tool_call(
    content: str,
    *,
    allowed_functions: frozenset[str] | set[str],
) -> tuple[str, dict[str, str]]:
    """Strictly parse one `<tool_call><function=...><parameter=...>...</function></tool_call>`."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("empty upper supervisor reply")
    text = strip_think(content)
    if not text:
        raise ValueError("empty upper supervisor reply after stripping <think>")
    blocks = _TOOL_CALL_RE.findall(text)
    if len(blocks) != 1:
        raise ValueError(
            f"expected exactly one <tool_call>...</tool_call> block, found {len(blocks)}"
        )
    funcs = _FUNC_RE.findall(blocks[0])
    if len(funcs) != 1:
        raise ValueError(
            f"expected exactly one <function=...> block inside <tool_call>, found {len(funcs)}"
        )
    func_name, body = funcs[0][0].strip(), funcs[0][1]
    if func_name not in allowed_functions:
        raise ValueError(
            f"unexpected upper function {func_name!r}; allowed: {sorted(allowed_functions)}"
        )
    params: dict[str, str] = {}
    for pname, pval in _PARAM_RE.findall(body):
        key = pname.strip()
        if key in params:
            raise ValueError(f"duplicate XML parameter <parameter={key}>")
        params[key] = pval.strip()
    # Rescue plain top-level <KEY>VALUE</KEY> fields when frontier VLMs drop `parameter=` after
    # the first field (strip <subgoal>...</subgoal> first so nested subgoal fields never leak).
    body_no_subgoals = re.sub(r"<subgoal\b[^>]*>.*?</subgoal\s*>", "", body, flags=re.S)
    for key in _UPPER_PLAIN_PARAM_KEYS:
        if key in params:
            continue
        search_src = body if key == "subgoals" else body_no_subgoals
        m = re.search(rf"<{re.escape(key)}\s*>(.*?)</{re.escape(key)}\s*>", search_src, re.S)
        if m is not None:
            params[key] = m.group(1).strip()
    if not params:
        raise ValueError(f"no <parameter=...> entries parsed inside <function={func_name}>")
    return func_name, params


def parse_bool_str(raw: str | None, *, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    low = raw.strip().lower()
    if low in ("true", "1", "yes"):
        return True
    if low in ("false", "0", "no"):
        return False
    raise ValueError(f"expected boolean string, got {raw!r}")


def parse_optional_int_vec(raw: str | None, length: int, name: str) -> list[int] | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in ("none", "null", "n/a", "[]"):
        return None
    return _parse_int_vec(cleaned, length, name)


def format_supervisor_directive_xml(directive: dict[str, Any]) -> str:
    """Render compact, APC-safe `<supervisor_directive>` XML for the current user turn."""

    def _tag(name: str, val: Any) -> str:
        if val is None or val == "":
            return ""
        if isinstance(val, bool):
            text_val = "true" if val else "false"
        elif isinstance(val, list):
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
                text_val = " ".join(str(x) for x in val)
            else:
                text_val = "; ".join(str(x) for x in val)
        elif isinstance(val, dict):
            text_val = json.dumps(val, ensure_ascii=True, separators=(",", ":"))
        else:
            text_val = str(val)
        return f"  <{name}>{html.escape(text_val)}</{name}>"

    lines = ["<supervisor_directive>"]
    ordered_keys = (
        "current_subgoal_id",
        "progress",
        "subgoal_summary",
        "target_object_visual_cue",
        "assigned_arm",
        "required_action_phase",
        "return_to_origin_unlocked",
        "forbidden_actions",
    )
    for key in ordered_keys:
        row = _tag(key, directive.get(key))
        if row:
            lines.append(row)

    anchor = directive.get("grounded_anchor")
    if isinstance(anchor, dict) and anchor:
        lines.append("  <grounded_anchor>")
        for k, v in anchor.items():
            row = _tag(k, v)
            if row:
                lines.append("  " + row)
        lines.append("  </grounded_anchor>")

    safety = directive.get("safety_constraints")
    if isinstance(safety, dict) and safety:
        lines.append("  <safety_constraints>")
        for k, v in safety.items():
            row = _tag(k, v)
            if row:
                lines.append("  " + row)
        lines.append("  </safety_constraints>")

    audit = directive.get("last_audit")
    if isinstance(audit, dict) and audit:
        lines.append("  <last_audit>")
        for k, v in audit.items():
            row = _tag(k, v)
            if row:
                lines.append("  " + row)
        lines.append("  </last_audit>")

    lines.append("</supervisor_directive>")
    return "\n".join(lines)
