"""Calibrated RGB-D visual queries and deterministic override primitive compilers for RoboDojo.

Operates strictly on public `Observation` data (`external_rgb`, `wrist_rgb`, `query_views`,
`state["tcp_poses"]`, `robot.observation_id`). Executes zero private simulator queries.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Protocol

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class QueryViewLike:
    image: Image.Image
    calibration: Any
    depth: np.ndarray | None = None


@dataclass
class RoboDojoObservation:
    """Minimal duck-typed observation matching RoboDojo `cohort_loop.Observation`."""

    external_rgb: Image.Image
    wrist_rgb: Image.Image
    wrist_camera: Any
    robot: Any
    state: dict[str, Any]
    query_views: dict[str, Any] = field(default_factory=dict)


class RoboDojoBenchmark(Protocol):
    """Exact protocol exposed by RoboDojo's `Adapter` / checked Host."""

    def observe(self) -> Any: ...
    def validate_action(self, action: dict[str, Any], observation: Any) -> None: ...
    def execute(self, action: dict[str, Any]) -> dict[str, Any]: ...
    def success(self) -> bool: ...


def encode_pil_png(image: Image.Image) -> dict[str, Any]:
    stream = BytesIO()
    image.convert("RGB").save(stream, format="PNG")
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
        },
    }


def encode_pil_jpeg(image: Image.Image, *, quality: int = 88) -> dict[str, Any]:
    stream = BytesIO()
    image.convert("RGB").save(stream, format="JPEG", quality=quality)
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
        },
    }


def render_log_depth_pil(depth_m: np.ndarray) -> Image.Image:
    """Render a registered metric depth array (metres) as a log-normalized grayscale RGB image."""
    arr = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(arr) & (arr > 1e-4)
    out = np.zeros(arr.shape[:2], dtype=np.uint8)
    if np.any(valid):
        log_d = np.log(np.clip(arr[valid], 1e-4, 1e3))
        lo = float(np.percentile(log_d, 1.0))
        hi = float(np.percentile(log_d, 99.0))
        if hi - lo < 1e-6:
            scaled = np.full_like(log_d, 128.0)
        else:
            scaled = np.clip((log_d - lo) / (hi - lo), 0.0, 1.0) * 255.0
        out[valid] = np.rint(scaled).astype(np.uint8)
    return Image.fromarray(out, mode="L").convert("RGB")


def _rotation_matrix_to_rotvec_deg(rot: np.ndarray) -> list[float]:
    """Convert a 3x3 rotation matrix to a world axis-angle vector in degrees."""
    r = np.asarray(rot, dtype=float)
    trace = float(np.trace(r))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    theta = math.acos(cos_theta)
    if theta < 1e-8:
        return [0.0, 0.0, 0.0]
    if abs(math.pi - theta) < 1e-5:
        # 180-deg fallback from diagonal
        diag = np.maximum(0.0, (np.diag(r) + 1.0) / 2.0)
        axis = np.sqrt(diag)
        if r[0, 1] < 0:
            axis[1] = -axis[1]
        if r[0, 2] < 0:
            axis[2] = -axis[2]
        norm = float(np.linalg.norm(axis))
        axis = axis / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0])
    else:
        axis = np.array(
            [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]],
            dtype=float,
        ) / (2.0 * math.sin(theta))
    deg = math.degrees(theta)
    return [round(float(v * deg), 2) for v in axis]


def _get_query_view(obs: Any, camera: str) -> Any:
    views = getattr(obs, "query_views", None) or {}
    if camera not in views:
        raise ValueError(f"Camera {camera!r} not available in observation.query_views")
    view = views[camera]
    cal = view.calibration
    if cal.reference_frame != "world":
        raise ValueError(f"Expected world reference_frame, got {cal.reference_frame!r}")
    if cal.observation_id != obs.robot.observation_id:
        raise ValueError("Calibration observation_id does not match current observation")
    width, height = cal.image_size_wh
    if view.image.size != (width, height):
        raise ValueError("RGB image dimensions differ from calibration")
    if view.depth is None or tuple(view.depth.shape) != (height, width):
        raise ValueError("No registered optical depth matching RGB dimensions")
    return view


def _project_pixels_to_world_m(
    cal: Any,
    us: np.ndarray,
    vs: np.ndarray,
    zs: np.ndarray,
) -> np.ndarray:
    """Project optical-Z depth pixels (u, v, z_m) into world 3-D coordinates (N, 3) in metres."""
    k_inv = np.linalg.inv(np.asarray(cal.K_image_px, dtype=float))
    rays = k_inv @ np.vstack([us.astype(float), vs.astype(float), np.ones_like(us, dtype=float)])
    pts_cam = rays * (zs.astype(float) / rays[2])
    pts_h = np.vstack([pts_cam, np.ones((1, pts_cam.shape[1]), dtype=float)])
    t_world = np.asarray(cal.T_reference_from_camera_optical, dtype=float)
    return (t_world @ pts_h)[:3].T


def mark_point_query(action: dict[str, Any], obs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read-only calibrated RGB-D single-pixel 3-D measurement with zoomed crosshair preview."""
    camera = action.get("camera")
    if (
        camera not in ("external", "wrist")
        or action.get("observation_id") != obs.robot.observation_id
    ):
        raise ValueError("Select a current observation camera (external or wrist)")
    px = action.get("pixel")
    if not (isinstance(px, list) and len(px) == 2 and all(type(v) is int for v in px)):
        raise ValueError("pixel must be [u, v] integers")
    view = _get_query_view(obs, camera)
    cal = view.calibration
    width, height = cal.image_size_wh
    u, v = px
    if not (0 <= u < width and 0 <= v < height):
        raise ValueError(f"pixel [{u}, {v}] outside image bounds ({width}x{height})")

    depth_val = float(view.depth[v, u])
    result: dict[str, Any] = {
        "stage": "mark_point",
        "camera": camera,
        "pixel": [u, v],
        "observation_id": obs.robot.observation_id,
    }
    if math.isfinite(depth_val) and depth_val > 0.0:
        pt_m = _project_pixels_to_world_m(cal, np.array([u]), np.array([v]), np.array([depth_val]))[
            0
        ]
        result["visible_surface_world_m"] = [round(float(x), 4) for x in pt_m]
        result["visible_surface_world_mm"] = [round(float(x) * 1000.0, 1) for x in pt_m]
        result["geometry_available"] = True
    else:
        result["geometry_available"] = False

    radius = 48
    left, top = max(0, u - radius), max(0, v - radius)
    right, bottom = min(width, u + radius), min(height, v + radius)
    crop = view.image.crop((left, top, right, bottom)).convert("RGB")
    draw = ImageDraw.Draw(crop)
    cx, cy = u - left, v - top
    draw.line((cx - 10, cy, cx + 10, cy), fill="red", width=2)
    draw.line((cx, cy - 10, cx, cy + 10), fill="red", width=2)
    draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), outline="yellow", width=1)
    return result, encode_pil_png(crop)


def bbox_query(action: dict[str, Any], obs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read-only calibrated RGB-D bounding-box query returning mm quantiles & grasp-height hint."""
    camera = action.get("camera")
    if (
        camera not in ("external", "wrist")
        or action.get("observation_id") != obs.robot.observation_id
    ):
        raise ValueError("Select a current observation camera (external or wrist)")
    box = action.get("bbox_xyxy_px")
    if not (isinstance(box, list) and len(box) == 4 and all(type(v) is int for v in box)):
        raise ValueError("bbox_xyxy_px must be 4 integers [x0, y0, x1, y1]")
    view = _get_query_view(obs, camera)
    cal = view.calibration
    width, height = cal.image_size_wh
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(
            f"bbox_xyxy_px {box} must satisfy 0 <= x0 < x1 <= {width} and 0 <= y0 < y1 <= {height}"
        )

    depth_crop = np.asarray(view.depth[y0:y1, x0:x1], dtype=float)
    valid_mask = np.isfinite(depth_crop) & (depth_crop > 0.0)
    valid_count = int(valid_mask.sum())
    result: dict[str, Any] = {
        "stage": "bbox",
        "camera": camera,
        "bbox_xyxy_px": [x0, y0, x1, y1],
        "center_pixel": [(x0 + x1) // 2, (y0 + y1) // 2],
        "valid_depth_pixels": valid_count,
        "total_pixels": int(depth_crop.size),
        "observation_id": obs.robot.observation_id,
    }
    if valid_count > 0:
        ys, xs = np.nonzero(valid_mask)
        pts_world = _project_pixels_to_world_m(cal, xs + x0, ys + y0, depth_crop[ys, xs])
        # Filter out foreground robot-arm occlusion pixels (start arms sit at z ~ 0.90-0.96 m).
        z_raw = pts_world[:, 2]
        q10_z, q50_z = float(np.quantile(z_raw, 0.10)), float(np.quantile(z_raw, 0.50))
        if q10_z < 0.85:
            z_cap = min(0.89, max(q10_z + 0.12, q50_z + 0.06))
            obj_mask = z_raw <= z_cap
            if int(obj_mask.sum()) >= max(10, int(0.15 * len(z_raw))):
                pts_world = pts_world[obj_mask]
        q10, q50, q90 = np.quantile(pts_world, [0.1, 0.5, 0.9], axis=0)
        q10_mm = [round(float(v) * 1000.0, 1) for v in q10]
        q50_mm = [round(float(v) * 1000.0, 1) for v in q50]
        q90_mm = [round(float(v) * 1000.0, 1) for v in q90]
        height_mm = round(max(0.0, q90_mm[2] - q10_mm[2]), 1)
        # Explicit separation of tabletop/low z vs object top z (solves Bottleneck #6).
        if height_mm <= 18.0:
            rec_grasp_z = round(q90_mm[2] + 10.0, 1)
        else:
            rec_grasp_z = round(max(q10_mm[2] + 12.0, q90_mm[2] - min(18.0, 0.45 * height_mm)), 1)
        pregrasp_z = round(min(915.0, q90_mm[2] + 50.0), 1)
        result["world_xyz_quantiles_mm"] = {"q10": q10_mm, "q50": q50_mm, "q90": q90_mm}
        result["world_xyz_quantiles_m"] = {
            "q10": [round(float(v), 4) for v in q10],
            "q50": [round(float(v), 4) for v in q50],
            "q90": [round(float(v), 4) for v in q90],
        }
        result["estimated_object_height_mm"] = height_mm
        result["recommended_pregrasp_xyz_mm"] = [q50_mm[0], q50_mm[1], pregrasp_z]
        result["recommended_grasp_z_mm"] = rec_grasp_z
        result["geometry_available"] = True
    else:
        result["geometry_available"] = False

    pad = 32
    left, top = max(0, x0 - pad), max(0, y0 - pad)
    right, bottom = min(width, x1 + pad), min(height, y1 + pad)
    crop = view.image.crop((left, top, right, bottom)).convert("RGB")
    draw = ImageDraw.Draw(crop)
    draw.rectangle((x0 - left, y0 - top, x1 - left - 1, y1 - top - 1), outline="red", width=2)
    return result, encode_pil_png(crop)


def compile_move_toward_pixel(
    action: dict[str, Any],
    obs: Any,
    *,
    max_downward_step_mm: float = 40.0,
) -> dict[str, Any]:
    """Compile `move_toward_pixel` into a bounded checked `move_to` using calibrated RGB-D."""
    mark_res, _ = mark_point_query(
        {
            "stage": "mark_point",
            "observation_id": action["observation_id"],
            "camera": action["camera"],
            "pixel": action["pixel"],
        },
        obs,
    )
    if not mark_res.get("geometry_available"):
        raise ValueError(
            f"No valid depth at pixel {action['pixel']} in camera {action['camera']!r}"
        )
    surface_mm = np.asarray(mark_res["visible_surface_world_mm"], dtype=float)
    offset_mm = np.asarray(action["offset_world_mm"], dtype=float)
    role = action["role"]
    poses = (obs.state or {}).get("tcp_poses") or {}
    if role not in poses:
        raise ValueError(f"Missing tcp_poses[{role!r}] in observation.state")
    curr_mm = np.asarray(poses[role], dtype=float)[:3, 3] * 1000.0
    target_mm = surface_mm + offset_mm
    delta = target_mm - curr_mm
    max_step = min(100.0, float(action["max_step_mm"]))
    norm = float(np.linalg.norm(delta))
    if norm > max_step and norm > 1e-6:
        delta = delta * (max_step / norm)
    # Also enforce H8.1 downward plunge cap on compiled move_toward_pixel!
    if delta[2] < -abs(max_downward_step_mm):
        scale = abs(max_downward_step_mm) / abs(float(delta[2]))
        delta = delta * scale
    return {
        "stage": "move_to",
        "observation_id": action["observation_id"],
        "role": role,
        "delta_mm": [round(float(x), 2) for x in delta],
        "rotation_vector_deg": [0.0, 0.0, 0.0],
        "gripper": "hold",
    }


def compile_move_toward_start(
    action: dict[str, Any],
    obs: Any,
    start_poses: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compile `move_toward_start` into a bounded `move_to` returning toward initial TCP pose."""
    role = action["role"]
    if role not in start_poses:
        raise ValueError(f"No recorded start pose for role={role!r}")
    poses = (obs.state or {}).get("tcp_poses") or {}
    if role not in poses:
        raise ValueError(f"Missing current tcp_poses[{role!r}] in observation.state")
    curr = np.asarray(poses[role], dtype=float)
    start = np.asarray(start_poses[role], dtype=float)
    delta_mm = (start[:3, 3] - curr[:3, 3]) * 1000.0
    max_step = min(100.0, float(action["max_step_mm"]))
    dnorm = float(np.linalg.norm(delta_mm))
    if dnorm > max_step and dnorm > 1e-6:
        delta_mm = delta_mm * (max_step / dnorm)

    r_delta = start[:3, :3] @ curr[:3, :3].T
    rotvec_deg = np.asarray(_rotation_matrix_to_rotvec_deg(r_delta), dtype=float)
    max_rot = min(30.0, float(action["max_rotation_deg"]))
    rnorm = float(np.linalg.norm(rotvec_deg))
    if rnorm > max_rot and rnorm > 1e-6:
        rotvec_deg = rotvec_deg * (max_rot / rnorm)

    # Rounding each component separately can cross the adapter's norm cap.
    def quantize(vec, limit):
        rounded = np.round(vec, 2)
        if np.linalg.norm(rounded) > limit:
            rounded = np.trunc(vec * 100) / 100
        return rounded.tolist()

    return {
        "stage": "move_to",
        "observation_id": action["observation_id"],
        "role": role,
        "delta_mm": quantize(delta_mm, max_step),
        "rotation_vector_deg": quantize(rotvec_deg, max_rot),
        "gripper": "hold",
    }


def compile_gripper_control(action: dict[str, Any]) -> dict[str, Any]:
    """Compile `gripper_control` into a zero-translation checked `move_to`."""
    out: dict[str, Any] = {
        "stage": "move_to",
        "observation_id": action["observation_id"],
        "role": action["role"],
        "delta_mm": [0.0, 0.0, 0.0],
        "rotation_vector_deg": [0.0, 0.0, 0.0],
        "gripper": action["gripper"],
    }
    if "openness" in action:
        out["openness"] = action["openness"]
    return out


def compile_safe_retreat(
    *,
    observation_id: str,
    role: str,
    retreat_z_mm: float = 50.0,
    reopen: bool = False,
) -> dict[str, Any]:
    """Deterministic vertical escape primitive (Safe Retreat Override Hook)."""
    dz = max(10.0, min(100.0, float(retreat_z_mm)))
    return {
        "stage": "move_to",
        "observation_id": observation_id,
        "role": role,
        "delta_mm": [0.0, 0.0, round(dz, 1)],
        "rotation_vector_deg": [0.0, 0.0, 0.0],
        "gripper": "open" if reopen else "hold",
    }


def distance_to_start_mm_deg(
    obs: Any,
    role: str,
    start_poses: dict[str, np.ndarray],
) -> tuple[float, float]:
    """Measure Euclidean translation (mm) and geodesic rotation (deg) error from start pose."""
    poses = (obs.state or {}).get("tcp_poses") or {}
    if role not in poses or role not in start_poses:
        return (0.0, 0.0)
    curr = np.asarray(poses[role], dtype=float)
    start = np.asarray(start_poses[role], dtype=float)
    pos_err = float(np.linalg.norm((start[:3, 3] - curr[:3, 3]) * 1000.0))
    r_delta = start[:3, :3] @ curr[:3, :3].T
    rot_err = float(np.linalg.norm(_rotation_matrix_to_rotvec_deg(r_delta)))
    return (round(pos_err, 2), round(rot_err, 2))
