#!/usr/bin/env python3
"""Diverse Multi-Asset P0 Micro-Skill Data Factory v2 (8x4090D, Lustre-backed).

Generates 100% procedural, Eval_Layout-disjoint trajectories across 3 P0 micro-skills:
  - fm1_fine_place: 5 archetypes (stack_flat, into_bowl, into_cup_mug, into_pen_holder, into_box_plate)
  - fm2_ik_escape:  real CuRobo ik_search_no_valid_solution -> pure +Z/inward retreat -> top-down -> clean move
  - fm3_regrasp:    verified empty air-grasp beside diverse objects amid tabletop clutter -> reopen+lift -> re-center -> verified lift

Domain randomization every episode:
  - 20 curated visually-distinct tabletop MDL materials (woods, marble, granite, concrete, ceramic, linen, slate, metal)
  - 14 room color themes + continuous HDRI intensity [550, 1750]
  - 12+ graspable Rigid categories (>100 models) & 8 container/target categories (bowls, cups, mugs, pen_holder, jewelry_box, plate, basket, blocks/cubes/bricks)
  - Randomized +/-35 deg Z-yaw, randomized left/right arm, JPEG quality=93 frames (~55 KB/frame)
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import types
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

faulthandler.enable()

# Curated 20 visually distinct, verified non-transparent MDL tabletop materials
TABLE_MATERIALS = [
    "material_0122",  # Mahogany Planks
    "material_0126",  # Plywood
    "material_0123",  # Oak
    "material_0070",  # Veneer Walnut
    "material_0121",  # Mahogany
    "material_0083",  # Marble
    "material_0079",  # Granite Dark
    "material_0078",  # Fieldstone
    "material_0020",  # Concrete Block
    "material_0090",  # Porcelain Tile Linen
    "material_0161",  # Fabric Denim
    "material_0100",  # Leather Black
    "material_0110",  # Plaster
    "material_0074",  # Ceramic Smooth Fired
    "material_0094",  # Slate
    "material_0113",  # Bamboo
    "material_0116",  # Birch
    "material_0568",  # Wood Tiles Pine
    "material_0046",  # Steel Blued
    "material_0035",  # Brushed Antique Copper
]

ROOM_THEMES = [
    "Simple_Room_nolight",
    "Simple_Room",
    "Simple_Room_azure",
    "Simple_Room_blue",
    "Simple_Room_deep_blue",
    "Simple_Room_green",
    "Simple_Room_lime",
    "Simple_Room_orange",
    "Simple_Room_pink",
    "Simple_Room_purple",
    "Simple_Room_red",
    "Simple_Room_teal",
    "Simple_Room_yellow",
]

# Physically-verified graspable Rigid manipulands: (category, valid_ids, approx_height_m, compact_for_cup_or_pen_holder, natural_name)
GRASPABLES = [
    ("block",       [5, 8, 11, 14, 17],         0.030, True,  "block"),
    ("block",       [6, 9, 12, 15, 18],         0.035, True,  "block"),
    ("cube",        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 0.032, True, "cube"),
    ("small_cube",  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 0.020, True, "small cube"),
    ("brick",       [1, 2],                     0.034, True,  "brick"),
    ("mahjong",     list(range(20)),            0.033, False, "mahjong tile"),
    ("factory_nut", [0, 1, 2, 3, 4],            0.020, True,  "hex nut"),
    ("egg",         [0],                        0.058, True,  "egg"),
    ("wooden_toy",  [1, 3, 4],                  0.064, False, "wooden toy"),
    ("tape_roll",   [0],                        0.026, False, "tape roll"),
]

COMPACT_GRASPABLES = [g for g in GRASPABLES if g[3] and g[2] <= 0.065]
FLAT_STACK_OBJECTS = [
    ("block", [5, 8, 11, 14, 17], 0.030, True, "block"),
    ("block", [6, 9, 12, 15, 18], 0.035, True, "block"),
    ("cube",  [0, 1, 2, 3, 7, 8, 9], 0.035, True, "cube"),
    ("brick", [1, 2], 0.034, True, "brick"),
]

# Containers / placement targets: (obj_type, category, ids, approx_height_m, xy_tol_mm, natural_name, archetype)
BOWL_TARGETS = [
    ("Rigid", "bowl",      [1, 2, 3, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15], 0.060, 32.0, "bowl", "into_bowl"),
    ("Rigid", "wine_bowl", [0, 1, 2],                                     0.040, 28.0, "bowl", "into_bowl"),
]
CUP_MUG_TARGETS = [
    ("Rigid", "cup", [1, 6, 7],                       0.072, 24.0, "cup", "into_cup_mug"),
    ("Rigid", "mug", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],  0.072, 26.0, "mug", "into_cup_mug"),
]
PEN_HOLDER_TARGETS = [
    ("Rigid", "pen_holder", [0], 0.120, 25.0, "pen holder", "into_pen_holder"),
]
BOX_PLATE_TARGETS = [
    ("Rigid",    "jewelry_box", [0],       0.052, 34.0, "box",    "into_box_plate"),
    ("Rigid",    "plate",       [2],       0.036, 32.0, "plate",  "into_box_plate"),
    ("Geometry", "basket",      [2, 3, 4], 0.077, 40.0, "basket", "into_box_plate"),
]

# Visual clutter distractors placed on opposite side / back of table
CLUTTER_RIGIDS = [
    ("bowl", [1, 2, 3, 5, 7, 9, 10], 0.060),
    ("mug", [0, 1, 2, 3, 4, 5, 6, 7], 0.072),
    ("cup", [1, 6, 7], 0.072),
    ("plate", [2], 0.036),
    ("pen_holder", [0], 0.120),
    ("jewelry_box", [0], 0.052),
    ("block", [5, 6, 8, 9, 11, 12, 14, 15], 0.035),
    ("cube", [0, 1, 2, 3, 4, 5], 0.035),
    ("mahjong", [0, 2, 4, 6, 8], 0.033),
    ("can", [0], 0.138),
    ("glue", [0], 0.120),
    ("wooden_toy", [1, 3, 4], 0.064),
]

TABLE_TOP_Z = 0.765
SESSION_TABLE_MATERIALS = list(TABLE_MATERIALS)
SESSION_ROOM_THEMES = list(ROOM_THEMES)


class _NoOpWsModelClient:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def call(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}


def _xml_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _dict_to_xml_children(obj: Any) -> str:
    if obj is None:
        return ""
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, (int, float)):
        return str(obj)
    if isinstance(obj, str):
        return _xml_escape(obj)
    if isinstance(obj, (list, tuple)):
        if obj and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            return " ".join(str(x) for x in obj)
        if obj and all(isinstance(x, (list, tuple)) and x and all(isinstance(v, (int, float)) for v in x) for x in obj):
            return "".join(f"<item>{' '.join(str(v) for v in row)}</item>" for row in obj)
        return "".join(f"<item>{_dict_to_xml_children(x)}</item>" for x in obj)
    if isinstance(obj, dict):
        parts = []
        for k, v in obj.items():
            if v is None:
                continue
            parts.append(f"<{k}>{_dict_to_xml_children(v)}</{k}>")
        return "".join(parts)
    return _xml_escape(str(obj))


def matrix_to_rotvec_deg(R: np.ndarray) -> list[float]:
    r = np.asarray(R, dtype=float)
    tr = float(np.trace(r))
    cos_t = max(-1.0, min(1.0, (tr - 1.0) / 2.0))
    theta = math.acos(cos_t)
    if theta < 1e-8:
        return [0.0, 0.0, 0.0]
    if abs(math.pi - theta) < 1e-5:
        diag = np.maximum(0.0, (np.diag(r) + 1.0) / 2.0)
        axis = np.sqrt(diag)
        if r[0, 1] < 0:
            axis[1] = -axis[1]
        if r[0, 2] < 0:
            axis[2] = -axis[2]
        n = float(np.linalg.norm(axis))
        axis = axis / n if n > 1e-12 else np.array([1.0, 0.0, 0.0])
    else:
        axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=float)
        axis = axis / max(1e-12, float(np.linalg.norm(axis)))
    return [round(float(x), 1) for x in (axis * math.degrees(theta))]


def format_observation_xml(
    obs: Any,
    *,
    frame: int,
    task_text: str,
    overlay_notice: str,
    prev_execution: dict[str, Any] | None = None,
) -> str:
    role = obs.state.get("active_wrist_role", "right")
    obs_id = obs.robot.observation_id
    tcp_poses = obs.state.get("tcp_poses", {})
    grip_openness = obs.state.get("gripper_openness", {"left": 1.0, "right": 1.0})

    arms_xml_dict: dict[str, Any] = {}
    for arm_role in ("left", "right"):
        if arm_role in tcp_poses:
            T = np.asarray(tcp_poses[arm_role], dtype=float)
            pos_mm = [round(float(x) * 1000.0, 1) for x in T[:3, 3]]
            rv_deg = [round(float(x), 1) for x in matrix_to_rotvec_deg(T[:3, :3])]
            z_axis = T[:3, 2]
            cos_td = max(-1.0, min(1.0, float(-z_axis[2])))
            pitch_td = round(math.degrees(math.acos(cos_td)), 1)
            g_val = float(grip_openness.get(arm_role, 1.0))
            arms_xml_dict[arm_role] = {
                "position_mm": pos_mm,
                "rotation_vector_deg": rv_deg,
                "pitch_from_top_down_deg": pitch_td,
                "gripper_open_width_mm": round(g_val * 80.0, 1),
                "gripper_state": "open" if g_val >= 0.5 else "closed",
            }

    active_arm = arms_xml_dict.get(role) or next(iter(arms_xml_dict.values()))
    cams_dict: dict[str, Any] = {}
    for cam_key in ("wrist", "external"):
        qv = obs.query_views[cam_key]
        cal = qv.calibration
        T_mm = np.asarray(cal.T_reference_from_camera_optical, dtype=float).copy()
        T_mm[:3, 3] *= 1000.0
        cams_dict[cam_key] = {
            "K_image_px": [[round(float(v), 4) for v in row] for row in cal.K_image_px],
            "T_robot_base_from_camera_optical_mm": [
                [round(float(v), 5) for v in row] for row in T_mm.tolist()
            ],
            "image_size_wh": [int(cal.image_size_wh[0]), int(cal.image_size_wh[1])],
        }

    payload: dict[str, Any] = {
        "observation_id": obs_id,
        "frame": int(frame),
        "task": task_text,
        "active_wrist_role": role,
        "eef_pose_base": {
            "position_mm": active_arm["position_mm"],
            "rotation_vector_deg": active_arm["rotation_vector_deg"],
        },
        "gripper_open_width_mm": active_arm["gripper_open_width_mm"],
        "arms": arms_xml_dict,
        "cameras": cams_dict,
        "previous_execution": prev_execution,
        "wrist_overlay_notice": overlay_notice,
    }
    xml_str = f"<observation>{_dict_to_xml_children(payload)}</observation>"
    ET.fromstring(xml_str)
    return xml_str


def format_execution_feedback_xml(
    before_tcp: np.ndarray,
    after_tcp: np.ndarray,
    cmd_delta_mm: list[float],
    receipt: dict[str, Any],
) -> str:
    dp_mm = ((after_tcp[:3, 3] - before_tcp[:3, 3]) * 1000.0).tolist()
    dR = after_tcp[:3, :3] @ before_tcp[:3, :3].T
    dr_deg = matrix_to_rotvec_deg(dR)
    stop = receipt.get("stop")
    stop_reason = stop.get("reason") if isinstance(stop, dict) else (str(stop) if stop else None)
    reached = bool(receipt.get("reached_target", False))
    substeps = int(receipt.get("substeps_executed", 0))

    fb_dict: dict[str, Any] = {
        "execution": {
            "stage": "move_to",
            "termination": stop_reason or ("path_complete" if reached else "incomplete"),
            "reached_target": reached,
            "substeps_executed": substeps,
            "executed_ticks": substeps * 10,
            "commanded_delta_mm": [round(float(x), 1) for x in cmd_delta_mm],
            "measured_delta_mm": [round(float(x), 1) for x in dp_mm],
            "measured_rotation_delta_deg": [round(float(x), 1) for x in dr_deg],
            "stop_reason": stop_reason,
        }
    }
    xml_str = f"<feedback>{_dict_to_xml_children(fb_dict)}</feedback>"
    ET.fromstring(xml_str)
    return xml_str


def format_action_xml_1204(
    *,
    obs_id: str,
    role: str,
    delta_mm: list[float],
    rot_deg: list[float],
    gripper: str,
    horizon_ticks: int = 20,
) -> str:
    dm_s = " ".join(f"{round(float(x), 1):.1f}" for x in delta_mm)
    rv_s = " ".join(f"{round(float(x), 1):.1f}" for x in rot_deg)
    xml_str = (
        f"<action>"
        f"<stage>move_to</stage>"
        f"<observation_id>{_xml_escape(obs_id)}</observation_id>"
        f"<role>{role}</role>"
        f"<delta_position_mm>{dm_s}</delta_position_mm>"
        f"<delta_rotation_vector_deg>{rv_s}</delta_rotation_vector_deg>"
        f"<gripper_command>{gripper}</gripper_command>"
        f"<horizon_ticks>{int(horizon_ticks)}</horizon_ticks>"
        f"</action>"
    )
    ET.fromstring(xml_str)
    return xml_str


def _top_down_rot_delta_deg(R_cur: np.ndarray) -> np.ndarray:
    z_cur = np.asarray(R_cur[:, 2], dtype=float)
    z_cur = z_cur / max(1e-9, float(np.linalg.norm(z_cur)))
    z_tgt = np.array([0.0, 0.0, -1.0], dtype=float)
    dot = max(-1.0, min(1.0, float(np.dot(z_cur, z_tgt))))
    angle = math.acos(dot)
    if angle < 1e-4:
        return np.zeros(3, dtype=float)
    axis = np.cross(z_cur, z_tgt)
    n = float(np.linalg.norm(axis))
    axis = np.array([1.0, 0.0, 0.0], dtype=float) if n < 1e-6 else (axis / n)
    return axis * math.degrees(angle)


def _clamp_vec(v: np.ndarray, max_norm: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= max_norm or n < 1e-9:
        return v
    return v * (max_norm / n)


def _quat_yaw_deg(q_wxyz: np.ndarray) -> float:
    from robodojo_dual.adapter import quat_wxyz_to_matrix
    R = quat_wxyz_to_matrix(q_wxyz)
    return math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0])))


def _wrap_angle_deg(deg: float, period: float = 90.0) -> float:
    half = period / 2.0
    while deg > half:
        deg -= period
    while deg < -half:
        deg += period
    return deg


def get_obj_pose_and_top_z(env: Any, label: str, fallback_h: float = 0.04) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Returns (pos_xyz_m, rot_wxyz, top_z_m, half_h_m)."""
    lm = env.scene_manager.layout_manager
    pos, rot = lm.get_instance_pose(0, label=label, relative=True)
    pos_np = (pos.detach().cpu().numpy() if hasattr(pos, "detach") else np.asarray(pos, dtype=float)).reshape(3)
    rot_np = (rot.detach().cpu().numpy() if hasattr(rot, "detach") else np.asarray(rot, dtype=float)).reshape(4)
    half_h = fallback_h * 0.5
    try:
        iname = lm.get_instance_name(0, label)
        verts = lm.get_instance_bbox_vertices(iname, 0)
        if verts is not None:
            v_np = np.asarray(verts, dtype=float).reshape(-1, 3)
            est_half = float(np.max(v_np[:, 2]) - np.min(v_np[:, 2])) * 0.5
            if 0.004 <= est_half <= 0.20:
                half_h = est_half
    except Exception:
        pass
    top_z = float(pos_np[2]) + half_h
    return pos_np, rot_np, top_z, half_h


def _make_inst_entry(
    *,
    category: str,
    cat_idx: int,
    label: str,
    bx: float,
    by: float,
    bz: float,
    yaw_deg: float,
    obj_type: str = "rigid",
    mass: float = 0.25,
) -> dict[str, Any]:
    yaw_rad = math.radians(yaw_deg)
    entry: dict[str, Any] = {
        "category": category,
        "category_idx": int(cat_idx),
        "group": None,
        "xlim": [-0.40, 0.40],
        "ylim": [-0.24, 0.04],
        "zlim": None,
        "qpos": [1, 0, 0, 0],
        "rotate_deg": 0,
        "rotate_rand": True,
        "relative_plane": "Table",
        "place_tag": None,
        "margin": 0.01,
        "check_mode": "bbox",
        "need_check_stable": True,
        "label": label,
        "default_pos": [float(bx), float(by), float(bz)],
        "default_ori": [float(math.cos(yaw_rad * 0.5)), 0.0, 0.0, float(math.sin(yaw_rad * 0.5))],
        "scale": [1.0, 1.0, 1.0],
        "physics": {"type": obj_type} if obj_type == "geometry" else {"type": "rigid", "mass": float(mass)},
        "visual": {},
    }
    return entry


def build_diverse_procedural_layout(
    rng: random.Random,
    skill: str,
    force_archetype: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a 100% procedural, eval-disjoint diverse multi-asset scene + scene_meta."""
    side = rng.choice([-1.0, 1.0])
    role = "left" if side < 0 else "right"
    table_mat = rng.choice(SESSION_TABLE_MATERIALS)
    room_theme = rng.choice(SESSION_ROOM_THEMES)
    bg_intensity = int(rng.uniform(550, 1750))

    rigid_map: dict[str, list[dict[str, Any]]] = {}
    geom_map: dict[str, list[dict[str, Any]]] = {
        "camera_stand": [
            {
                "category": "camera_stand",
                "category_idx": 0,
                "group": None,
                "xlim": [0.0, 0.0],
                "ylim": [-0.47, -0.47],
                "zlim": [0.715, 0.715],
                "qpos": [0.707, -0.707, 0.0, 0.0],
                "rotate_deg": 0,
                "rotate_rand": False,
                "relative_plane": "Ground",
                "place_tag": None,
                "margin": 0.01,
                "check_mode": "bbox",
                "need_check_stable": True,
                "label": "camera_stand",
                "default_pos": [0.0, -0.47, 0.765],
                "default_ori": [0.707, -0.707, 0.0, 0.0],
                "scale": [1.0, 1.0, 1.0],
                "physics": {"type": "geometry"},
                "visual": {},
            }
        ]
    }

    def add_obj(kind: str, entry: dict[str, Any]) -> None:
        cat = entry["category"]
        if kind == "Geometry":
            geom_map.setdefault(cat, []).append(entry)
        else:
            rigid_map.setdefault(cat, []).append(entry)

    placed_xy: list[tuple[float, float, float]] = []  # (x, y, radius_m)

    def sample_xy(x_lo: float, x_hi: float, y_lo: float, y_hi: float, rad: float) -> tuple[float, float]:
        for _ in range(250):
            x = rng.uniform(x_lo, x_hi)
            y = rng.uniform(y_lo, y_hi)
            if all(math.hypot(x - px, y - py) >= (rad + prad + 0.035) for px, py, prad in placed_xy):
                placed_xy.append((x, y, rad))
                return x, y
        # Fallback with relaxed clearance
        x = rng.uniform(x_lo, x_hi)
        y = rng.uniform(y_lo, y_hi)
        placed_xy.append((x, y, rad))
        return x, y

    scene_meta: dict[str, Any] = {
        "role": role,
        "table_material": table_mat,
        "room_theme": room_theme,
        "bg_intensity": bg_intensity,
    }

    x_lo, x_hi = (-0.31, -0.10) if side < 0 else (0.10, 0.31)
    opp_lo, opp_hi = (0.12, 0.34) if side < 0 else (-0.34, -0.12)

    if skill == "fm1_fine_place":
        archetypes = ["stack_flat", "into_bowl", "into_cup_mug", "into_pen_holder", "into_box_plate"]
        weights = [0.25, 0.25, 0.18, 0.12, 0.20]
        archetype = force_archetype or rng.choices(archetypes, weights=weights, k=1)[0]
        scene_meta["archetype"] = archetype

        if archetype == "stack_flat":
            cat0, ids0, h0, _, name0 = rng.choice(FLAT_STACK_OBJECTS)
            cid0 = rng.choice(ids0)
            cat1, ids1, h1, _, name1 = rng.choice(FLAT_STACK_OBJECTS)
            cid1 = rng.choice([i for i in ids1 if not (cat1 == cat0 and i == cid0)] or ids1)
            tgt_kind, tgt_tol, tgt_hollow = "Rigid", 18.0, False
            r0, r1 = 0.035, 0.035
        elif archetype == "into_bowl":
            cat0, ids0, h0, _, name0 = rng.choice([g for g in GRASPABLES if g[2] <= 0.070])
            cid0 = rng.choice(ids0)
            tgt_kind, cat1, ids1, h1, tgt_tol, name1, _ = rng.choice(BOWL_TARGETS)
            cid1 = rng.choice(ids1)
            tgt_hollow = True
            r0, r1 = 0.04, 0.095
        elif archetype == "into_cup_mug":
            cat0, ids0, h0, _, name0 = rng.choice(COMPACT_GRASPABLES)
            cid0 = rng.choice(ids0)
            tgt_kind, cat1, ids1, h1, tgt_tol, name1, _ = rng.choice(CUP_MUG_TARGETS)
            cid1 = rng.choice(ids1)
            tgt_hollow = True
            r0, r1 = 0.035, 0.075
        elif archetype == "into_pen_holder":
            cat0, ids0, h0, _, name0 = rng.choice([g for g in COMPACT_GRASPABLES if g[0] in ("block", "cube", "small_cube", "factory_nut")])
            cid0 = rng.choice(ids0)
            tgt_kind, cat1, ids1, h1, tgt_tol, name1, _ = rng.choice(PEN_HOLDER_TARGETS)
            cid1 = rng.choice(ids1)
            tgt_hollow = True
            r0, r1 = 0.035, 0.060
        else:  # into_box_plate
            cat0, ids0, h0, _, name0 = rng.choice([g for g in GRASPABLES if g[2] <= 0.070])
            cid0 = rng.choice(ids0)
            tgt_kind, cat1, ids1, h1, tgt_tol, name1, _ = rng.choice(BOX_PLATE_TARGETS)
            cid1 = rng.choice(ids1)
            tgt_hollow = (cat1 != "plate")
            r0, r1 = 0.04, 0.115

        # Place target slightly further back/center-ish so arm clears cleanly; manipuland in easy grasp spot
        tx, ty = sample_xy(x_lo, x_hi, -0.17, -0.05, r1)
        mx, my = sample_xy(x_lo, x_hi, -0.22, -0.08, r0)
        # Keep manipuland away from target by at least r0+r1+0.04
        add_obj("Rigid", _make_inst_entry(
            category=cat0, cat_idx=cid0, label="manip_0",
            bx=mx, by=my, bz=TABLE_TOP_Z + h0 * 0.5 + 0.004,
            yaw_deg=rng.uniform(-35.0, 35.0), obj_type="rigid", mass=0.22,
        ))
        add_obj(tgt_kind, _make_inst_entry(
            category=cat1, cat_idx=cid1, label="target_0",
            bx=tx, by=ty, bz=TABLE_TOP_Z + (0.002 if tgt_kind == "Geometry" else h1 * 0.5 + 0.004),
            yaw_deg=rng.uniform(-30.0, 30.0),
            obj_type="geometry" if tgt_kind == "Geometry" else "rigid",
            mass=0.80 if tgt_hollow else 0.45,
        ))
        # Add 1-2 realistic distractors on opposite side
        for d_i in range(rng.choice([1, 2])):
            dc, dids, dh = rng.choice(CLUTTER_RIGIDS)
            dx, dy = sample_xy(opp_lo, opp_hi, -0.22, -0.02, 0.065)
            add_obj("Rigid", _make_inst_entry(
                category=dc, cat_idx=rng.choice(dids), label=f"clutter_{d_i}",
                bx=dx, by=dy, bz=TABLE_TOP_Z + dh * 0.5 + 0.004,
                yaw_deg=rng.uniform(-45.0, 45.0), obj_type="rigid", mass=0.35,
            ))

        scene_meta.update({
            "manip_cat": cat0, "manip_id": cid0, "manip_name": name0, "manip_h": h0,
            "target_cat": cat1, "target_id": cid1, "target_name": name1, "target_h": h1,
            "target_kind": tgt_kind, "target_hollow": tgt_hollow, "xy_tol_mm": tgt_tol,
        })

    elif skill == "fm3_regrasp":
        cat0, ids0, h0, _, name0 = rng.choice(GRASPABLES)
        cid0 = rng.choice(ids0)
        mx, my = sample_xy(x_lo, x_hi, -0.20, -0.07, 0.045)
        add_obj("Rigid", _make_inst_entry(
            category=cat0, cat_idx=cid0, label="manip_0",
            bx=mx, by=my, bz=TABLE_TOP_Z + h0 * 0.5 + 0.004,
            yaw_deg=rng.uniform(-35.0, 35.0), obj_type="rigid", mass=0.22,
        ))
        # Add 2 realistic distractors (bowl/mug/box/pen_holder/blocks) well clear of manip_0
        for d_i in range(2):
            dc, dids, dh = rng.choice(CLUTTER_RIGIDS)
            if d_i == 0:
                dx, dy = sample_xy(opp_lo, opp_hi, -0.22, -0.02, 0.08)
            else:
                dx, dy = sample_xy(opp_lo, opp_hi, -0.22, 0.02, 0.08)
            add_obj("Rigid", _make_inst_entry(
                category=dc, cat_idx=rng.choice(dids), label=f"clutter_{d_i}",
                bx=dx, by=dy, bz=TABLE_TOP_Z + dh * 0.5 + 0.004,
                yaw_deg=rng.uniform(-45.0, 45.0), obj_type="rigid", mass=0.35,
            ))
        scene_meta.update({
            "archetype": f"regrasp_{cat0}",
            "manip_cat": cat0, "manip_id": cid0, "manip_name": name0, "manip_h": h0,
        })

    else:  # fm2_ik_escape — cluttered realistic tabletop
        n_clutter = rng.choice([3, 4])
        cats_used = []
        for d_i in range(n_clutter):
            dc, dids, dh = rng.choice(CLUTTER_RIGIDS)
            dx, dy = sample_xy(-0.34, 0.34, -0.21, 0.02, 0.075)
            add_obj("Rigid", _make_inst_entry(
                category=dc, cat_idx=rng.choice(dids), label=f"clutter_{d_i}",
                bx=dx, by=dy, bz=TABLE_TOP_Z + dh * 0.5 + 0.004,
                yaw_deg=rng.uniform(-45.0, 45.0), obj_type="rigid", mass=0.35,
            ))
            cats_used.append(dc)
        scene_meta.update({"archetype": "ik_escape_cluttered", "clutter_cats": cats_used})

    layout = {
        "Rigid": rigid_map,
        "Geometry": geom_map,
        "Room": {
            "default": room_theme,
            "default_pos": [0.0, 0.0, 0.0],
            "default_rot": [1.0, 0.0, 0.0, 0.0],
            "scale": [0.5, 0.5, 0.5],
        },
        "Table": {
            "default": table_mat,
            "scale": [1.4, 1.1, 0.05],
            "default_pos": [0.0, -0.05, 0.74],
            "default_ori": [1.0, 0.0, 0.0, 0.0],
        },
        "Ground": {
            "geometry": "cube",
            "thickness": 0.1,
            "axis": "Z",
            "default_pos": [0.0, 0.0, 0.0],
            "materials": {"type": "mdl", "default": "material_0564", "random": False},
            "physics_material": {
                "static_friction": 1.0,
                "dynamic_friction": 1.0,
                "restitution": 0.0,
                "friction_combine_mode": "multiply",
                "restitution_combine_mode": "multiply",
                "compliant_contact_stiffness": 0.0,
                "compliant_contact_damping": 0.0,
            },
        },
        "Background": {
            "intensity": bg_intensity,
            "category_name": "brown_photostudio_02_4k.hdr",
        },
    }
    return layout, scene_meta


class EpisodeRecorder:
    def __init__(self, adapter: Any, ep_dir: Path, task_text: str, skill: str, seed: int, save_images: bool = True) -> None:
        self.adapter = adapter
        self.ep_dir = ep_dir
        self.save_images = save_images
        if save_images:
            self.ep_dir.mkdir(parents=True, exist_ok=True)
        self.task_text = task_text
        self.skill = skill
        self.seed = seed
        self.turns: list[dict[str, Any]] = []
        self.frame_counter = 0
        self.prev_exec_summary: dict[str, Any] | None = None

    def capture_obs(self, *, active_role: str | None = None) -> tuple[Any, str, str, str]:
        from tcp_overlay import render_tcp_overlay
        if active_role is not None:
            self.adapter.coord.active_role[0] = active_role
        obs = self.adapter.observe()
        overlay, meta = render_tcp_overlay(obs.wrist_rgb, obs.wrist_camera, obs.robot)
        t_idx = len(self.turns)
        ext_name = f"turn_{t_idx:02d}_external.jpg"
        wrist_name = f"turn_{t_idx:02d}_wrist_overlay.jpg"
        if self.save_images:
            obs.external_rgb.convert("RGB").save(self.ep_dir / ext_name, format="JPEG", quality=93)
            overlay.convert("RGB").save(self.ep_dir / wrist_name, format="JPEG", quality=93)
        obs_xml = format_observation_xml(
            obs,
            frame=self.frame_counter,
            task_text=self.task_text,
            overlay_notice=meta.get("notice", "Measured TCP overlay on wrist RGB."),
            prev_execution=self.prev_exec_summary,
        )
        return obs, ext_name, wrist_name, obs_xml

    def step_action(
        self,
        *,
        role: str,
        delta_mm: list[float],
        rot_deg: list[float],
        gripper: str = "hold",
        supervise: bool = True,
        step_tag: str = "",
        visual_cue_hint: str = "",
    ) -> dict[str, Any]:
        dm = [round(float(x), 1) for x in _clamp_vec(np.asarray(delta_mm, dtype=float), 95.0)]
        rv = [round(float(x), 1) for x in _clamp_vec(np.asarray(rot_deg, dtype=float), 29.0)]

        obs, ext_name, wrist_name, obs_xml = self.capture_obs(active_role=role)
        obs_id = obs.robot.observation_id
        before_tcp = np.asarray(obs.state["tcp_poses"][role], dtype=float)

        action = {
            "stage": "move_to",
            "observation_id": obs_id,
            "role": role,
            "delta_mm": dm,
            "rotation_vector_deg": rv,
            "gripper": gripper,
        }
        self.adapter.validate_action(action, obs)
        fb = self.adapter.execute(action)
        receipt = fb["steps"][0]["receipt"]
        self.frame_counter += int(receipt.get("substeps_executed", 0)) * 10

        after_obs = self.adapter.observe()
        after_tcp = np.asarray(after_obs.state["tcp_poses"][role], dtype=float)
        fb_xml = format_execution_feedback_xml(before_tcp, after_tcp, dm, receipt)
        self.prev_exec_summary = {
            "termination": (receipt.get("stop") or {}).get("reason")
            if isinstance(receipt.get("stop"), dict)
            else ("path_complete" if receipt.get("reached_target") else "incomplete"),
            "reached_target": bool(receipt.get("reached_target", False)),
            "substeps_executed": int(receipt.get("substeps_executed", 0)),
        }
        action_xml = format_action_xml_1204(
            obs_id=obs_id,
            role=role,
            delta_mm=dm,
            rot_deg=rv,
            gripper=gripper,
            horizon_ticks=max(10, min(60, int(receipt.get("substeps_executed", 2)) * 8)),
        )
        self.turns.append(
            {
                "turn_index": len(self.turns),
                "supervise": bool(supervise),
                "step_tag": step_tag,
                "visual_cue_hint": visual_cue_hint,
                "external_png": ext_name,
                "wrist_overlay_png": wrist_name,
                "observation_xml": obs_xml,
                "action_xml": action_xml,
                "action": action,
                "feedback_xml": fb_xml,
                "receipt": receipt,
            }
        )
        return receipt


def move_arm_top_down(rec: EpisodeRecorder, role: str, *, supervise: bool = False) -> bool:
    for _ in range(5):
        tcp = rec.adapter.coord.get_current_tcp_poses(0)[role]
        rv = _top_down_rot_delta_deg(tcp[:3, :3])
        if float(np.linalg.norm(rv)) < 3.0:
            return True
        step_rv = _clamp_vec(rv, 28.0).tolist()
        r = rec.step_action(
            role=role, delta_mm=[0.0, 0.0, 0.0], rot_deg=step_rv, gripper="hold",
            supervise=supervise, step_tag="align_top_down",
            visual_cue_hint="Rotate wrist in place toward pure vertical top-down orientation without translating.",
        )
        if not r.get("reached_target"):
            return False
    return True


def move_arm_xy_z(
    rec: EpisodeRecorder,
    role: str,
    target_xyz_m: np.ndarray,
    *,
    max_step_mm: float = 75.0,
    max_dz_down_mm: float = 35.0,
    tol_mm: float = 5.0,
    max_iters: int = 10,
    gripper: str = "hold",
    supervise: bool = False,
    step_tag: str = "move",
    cue: str = "",
) -> bool:
    for _ in range(max_iters):
        tcp = rec.adapter.coord.get_current_tcp_poses(0)[role]
        err_mm = (target_xyz_m - tcp[:3, 3]) * 1000.0
        if float(np.linalg.norm(err_mm)) <= tol_mm:
            return True
        dm = err_mm.copy()
        if dm[2] < -max_dz_down_mm:
            dm[2] = -max_dz_down_mm
        dm = _clamp_vec(dm, max_step_mm)
        r = rec.step_action(
            role=role, delta_mm=dm.tolist(), rot_deg=[0.0, 0.0, 0.0], gripper=gripper,
            supervise=supervise, step_tag=step_tag, visual_cue_hint=cue,
        )
        if not r.get("reached_target"):
            return False
    tcp = rec.adapter.coord.get_current_tcp_poses(0)[role]
    return float(np.linalg.norm((target_xyz_m - tcp[:3, 3]) * 1000.0)) <= max(tol_mm * 2.5, 12.0)


def collect_fm1_episode(env: Any, adapter: Any, ep_dir: Path, seed: int, rng: random.Random, scene_meta: dict[str, Any]) -> dict[str, Any] | None:
    role = scene_meta["role"]
    pos0, rot0, top0, half_h0 = get_obj_pose_and_top_z(env, "manip_0", scene_meta["manip_h"])
    pos1, rot1, top1, half_h1 = get_obj_pose_and_top_z(env, "target_0", scene_meta["target_h"])

    m_name = scene_meta["manip_name"]
    t_name = scene_meta["target_name"]
    hollow = bool(scene_meta["target_hollow"])
    prep = "into" if hollow else "onto"
    task_text = (
        f"Precisely align and place the held {m_name} squarely {prep} the {t_name} using the {role} arm, "
        f"release gently without knocking the {t_name}, and lift clear."
    )
    setup_rec = EpisodeRecorder(adapter, ep_dir / "_setup", task_text, "fm1_fine_place", seed, save_images=False)

    if not move_arm_top_down(setup_rec, role, supervise=False):
        return None
    # Approach above manipuland, align yaw to narrow grasp axis if elongated, descend to mid-height, close, lift
    pre_grasp = np.array([pos0[0], pos0[1], min(0.98, top0 + 0.065)])
    if not move_arm_xy_z(setup_rec, role, pre_grasp, max_step_mm=80.0, tol_mm=6.0, max_iters=10, supervise=False):
        return None
    grasp_z = max(TABLE_TOP_Z + 0.005, min(float(pos0[2]) + 0.006, top0 - 0.014))
    if not move_arm_xy_z(setup_rec, role, np.array([pos0[0], pos0[1], grasp_z]), max_step_mm=35.0, max_dz_down_mm=35.0, tol_mm=5.0, max_iters=6, supervise=False):
        return None
    setup_rec.step_action(role=role, delta_mm=[0.0, 0.0, 0.0], rot_deg=[0.0, 0.0, 0.0], gripper="close", supervise=False)

    safe_lift_z = min(0.99, max(top0 + 0.095, top1 + half_h0 + 0.065))
    if not move_arm_xy_z(setup_rec, role, np.array([pos0[0], pos0[1], safe_lift_z]), max_step_mm=75.0, tol_mm=10.0, max_iters=5, supervise=False):
        return None

    cur_p0, _, _, _ = get_obj_pose_and_top_z(env, "manip_0", scene_meta["manip_h"])
    if float(cur_p0[2]) < pos0[2] + 0.035:
        return None

    # Move to perturbed pre-place above target
    pert_dx = rng.choice([-1.0, 1.0]) * rng.uniform(0.016, 0.034)
    pert_dy = rng.choice([-1.0, 1.0]) * rng.uniform(0.014, 0.030)
    pert_yaw = rng.choice([-1.0, 1.0]) * rng.uniform(14.0, 26.0)
    cur_p1, cur_r1, cur_top1, _ = get_obj_pose_and_top_z(env, "target_0", scene_meta["target_h"])
    pre_place_z = min(0.995, cur_top1 + half_h0 + 0.060)
    pert_xyz = np.array([cur_p1[0] + pert_dx, cur_p1[1] + pert_dy, pre_place_z])
    if not move_arm_xy_z(setup_rec, role, pert_xyz, max_step_mm=75.0, tol_mm=8.0, max_iters=10, supervise=False):
        return None
    r_y = setup_rec.step_action(role=role, delta_mm=[0.0, 0.0, 0.0], rot_deg=[0.0, 0.0, pert_yaw], gripper="hold", supervise=False)
    if not r_y.get("reached_target"):
        return None

    cur_p0, cur_r0, _, _ = get_obj_pose_and_top_z(env, "manip_0", scene_meta["manip_h"])
    if float(cur_p0[2]) < max(pos0[2] + 0.030, cur_top1 - 0.010):
        return None

    # === START SUPERVISED RECORDING ===
    rec = EpisodeRecorder(adapter, ep_dir, task_text, "fm1_fine_place", seed, save_images=True)

    # Step 1: Decoupled pure Z-yaw alignment
    cur_p0, cur_r0, _, _ = get_obj_pose_and_top_z(env, "manip_0", scene_meta["manip_h"])
    cur_p1, cur_r1, cur_top1, _ = get_obj_pose_and_top_z(env, "target_0", scene_meta["target_h"])
    d_yaw = _wrap_angle_deg(_quat_yaw_deg(cur_r1) - _quat_yaw_deg(cur_r0), period=90.0)
    if abs(d_yaw) < 8.0:
        d_yaw = -pert_yaw
    d_yaw = max(-28.0, min(28.0, d_yaw))
    r1 = rec.step_action(
        role=role, delta_mm=[0.0, 0.0, 0.0], rot_deg=[0.0, 0.0, d_yaw], gripper="hold",
        supervise=True, step_tag="fm1_yaw_align",
        visual_cue_hint=f"Rotate wrist yaw in place to align the held {m_name} with the {t_name} before fine XY centering.",
    )
    if not r1.get("reached_target"):
        return None

    # Step 2-3: Fine XY visual servoing (10-22 mm micro-steps)
    for k in range(2):
        cur_p0, _, _, _ = get_obj_pose_and_top_z(env, "manip_0", scene_meta["manip_h"])
        cur_p1, _, cur_top1, _ = get_obj_pose_and_top_z(env, "target_0", scene_meta["target_h"])
        err_xy_mm = (cur_p1[:2] - cur_p0[:2]) * 1000.0
        dist_mm = float(np.linalg.norm(err_xy_mm))
        if dist_mm <= 4.0:
            break
        step_xy = err_xy_mm * (0.60 if k == 0 and dist_mm > 16.0 else 1.0)
        step_xy = _clamp_vec(step_xy, 24.0)
        r_xy = rec.step_action(
            role=role, delta_mm=[float(step_xy[0]), float(step_xy[1]), 0.0], rot_deg=[0.0, 0.0, 0.0],
            gripper="hold", supervise=True, step_tag=f"fm1_xy_servo_{k+1}",
            visual_cue_hint=f"Fine horizontal XY micro-step centering the held {m_name} directly over the {t_name}.",
        )
        if not r_xy.get("reached_target"):
            return None

    # Step 4-5: Gentle controlled descent
    for k in range(3):
        cur_p0, _, _, _ = get_obj_pose_and_top_z(env, "manip_0", scene_meta["manip_h"])
        cur_p1, _, cur_top1, _ = get_obj_pose_and_top_z(env, "target_0", scene_meta["target_h"])
        clearance = 0.008 if hollow else 0.004
        des_obj_z = cur_top1 + half_h0 + clearance
        dz_mm = (des_obj_z - float(cur_p0[2])) * 1000.0
        if dz_mm >= -3.5:
            break
        dx_corr = max(-5.0, min(5.0, float((cur_p1[0] - cur_p0[0]) * 1000.0)))
        dy_corr = max(-5.0, min(5.0, float((cur_p1[1] - cur_p0[1]) * 1000.0)))
        step_dz = max(-28.0, dz_mm)
        r_dn = rec.step_action(
            role=role, delta_mm=[dx_corr, dy_corr, step_dz], rot_deg=[0.0, 0.0, 0.0],
            gripper="hold", supervise=True, step_tag=f"fm1_gentle_descend_{k+1}",
            visual_cue_hint=f"Controlled gentle downward step toward the {t_name} while maintaining XY centering.",
        )
        if not r_dn.get("reached_target"):
            return None

    # Step 6: In-place gentle release
    r_rel = rec.step_action(
        role=role, delta_mm=[0.0, 0.0, 0.0], rot_deg=[0.0, 0.0, 0.0], gripper="open",
        supervise=True, step_tag="fm1_release",
        visual_cue_hint=f"Release the {m_name} cleanly in place with zero lateral motion.",
    )
    if not r_rel.get("reached_target"):
        return None

    # Step 7: Clear vertical lift (bounded cleanly below X5 upper Z ceiling for tall pen holders)
    cur_tcp_z = float(adapter.coord.get_current_tcp_poses(0)[role][2, 3])
    lift_dz = 40.0 if cur_tcp_z > 0.90 else 60.0
    r_lift = rec.step_action(
        role=role, delta_mm=[0.0, 0.0, lift_dz], rot_deg=[0.0, 0.0, 0.0], gripper="open",
        supervise=True, step_tag="fm1_clear_lift",
        visual_cue_hint="Lift straight up vertically after release to clear the placed object cleanly.",
    )
    if not r_lift.get("reached_target"):
        return None

    for _ in range(15):
        env.sim_step(render=False)

    fin_p0, _, _, _ = get_obj_pose_and_top_z(env, "manip_0", scene_meta["manip_h"])
    fin_p1, _, fin_top1, _ = get_obj_pose_and_top_z(env, "target_0", scene_meta["target_h"])
    xy_err_mm = float(np.linalg.norm((fin_p0[:2] - fin_p1[:2]) * 1000.0))
    xy_tol = float(scene_meta["xy_tol_mm"])
    if hollow:
        # Must sit inside container footprint and below rim+half_h (not stuck high on rim or fallen off table)
        z_ok = (TABLE_TOP_Z - 0.010 <= float(fin_p0[2]) <= fin_top1 + half_h0 + 0.025)
    elif scene_meta["target_cat"] == "plate":
        z_ok = (float(fin_p0[2]) >= TABLE_TOP_Z + 0.005)
    else:
        z_ok = (float(fin_p0[2]) >= fin_top1 - 0.005)

    if xy_err_mm > xy_tol or not z_ok:
        return None

    return {
        "episode_id": f"p0_fm1_seed{seed}",
        "skill": "fm1_fine_place",
        "archetype": scene_meta["archetype"],
        "seed": seed,
        "role": role,
        "task_text": task_text,
        "scene_meta": scene_meta,
        "verification": {
            "xy_err_mm": round(xy_err_mm, 2),
            "placed_z_mm": round(float(fin_p0[2]) * 1000.0, 1),
            "target_top_z_mm": round(float(fin_top1) * 1000.0, 1),
            "passed": True,
        },
        "turns": rec.turns,
    }


def collect_fm2_episode(env: Any, adapter: Any, ep_dir: Path, seed: int, rng: random.Random, scene_meta: dict[str, Any]) -> dict[str, Any] | None:
    role = scene_meta["role"]
    sign = -1.0 if role == "left" else 1.0
    task_text = (
        f"Recover the {role} arm from an IK deadlock near the workspace boundary, restore a clean vertical "
        f"top-down pose at safe height, and move cleanly toward the tabletop target."
    )
    setup_rec = EpisodeRecorder(adapter, ep_dir / "_setup", task_text, "fm2_ik_escape", seed, save_images=False)

    if not move_arm_top_down(setup_rec, role, supervise=False):
        return None
    low_edge = np.array([sign * rng.uniform(0.35, 0.43), rng.uniform(-0.08, 0.04), rng.uniform(0.80, 0.84)])
    move_arm_xy_z(setup_rec, role, low_edge, max_step_mm=80.0, tol_mm=18.0, max_iters=6, supervise=False)
    tilt_x = rng.choice([-1.0, 1.0]) * rng.uniform(22.0, 28.0)
    tilt_y = rng.uniform(-14.0, 14.0)
    setup_rec.step_action(role=role, delta_mm=[0.0, 0.0, 0.0], rot_deg=[tilt_x, tilt_y, 0.0], gripper="hold", supervise=False)

    rec = EpisodeRecorder(adapter, ep_dir, task_text, "fm2_ik_escape", seed, save_images=True)
    triggered = False
    for probe_dx, probe_dy, probe_dz, probe_rx, probe_ry in [
        (sign * 95.0, 85.0, -65.0, -28.0, 0.0),
        (sign * 95.0, 90.0, -75.0, 28.0, 18.0),
        (0.0, 95.0, -75.0, -28.0, -18.0),
        (sign * 95.0, -80.0, -75.0, 29.0, 0.0),
        (-sign * 95.0, 90.0, -70.0, -28.0, 18.0),
        (sign * 95.0, 95.0, 0.0, 29.0, 20.0),
    ]:
        r_ik = rec.step_action(
            role=role, delta_mm=[probe_dx, probe_dy, probe_dz], rot_deg=[probe_rx, probe_ry, 0.0],
            gripper="hold", supervise=False, step_tag="fm2_trigger_ik_stop",
        )
        stop_rsn = (r_ik.get("stop") or {}).get("reason") if isinstance(r_ik.get("stop"), dict) else None
        if stop_rsn == "ik_search_no_valid_solution":
            triggered = True
            break
    if not triggered:
        return None
    # Keep only the triggering turn (remove earlier probe frames if any)
    last_t = rec.turns[-1]
    if len(rec.turns) > 1:
        # Rename last turn's saved images to turn_00 so numbering is clean
        old_ext = ep_dir / last_t["external_png"]
        old_wr = ep_dir / last_t["wrist_overlay_png"]
        for old_t in rec.turns[:-1]:
            (ep_dir / old_t["external_png"]).unlink(missing_ok=True)
            (ep_dir / old_t["wrist_overlay_png"]).unlink(missing_ok=True)
        new_ext = ep_dir / "turn_00_external.jpg"
        new_wr = ep_dir / "turn_00_wrist_overlay.jpg"
        if old_ext.exists() and old_ext != new_ext:
            old_ext.replace(new_ext)
        if old_wr.exists() and old_wr != new_wr:
            old_wr.replace(new_wr)
        last_t["turn_index"] = 0
        last_t["external_png"] = "turn_00_external.jpg"
        last_t["wrist_overlay_png"] = "turn_00_wrist_overlay.jpg"
    rec.turns = [last_t]

    r_up = rec.step_action(
        role=role, delta_mm=[0.0, 0.0, 65.0], rot_deg=[0.0, 0.0, 0.0],
        gripper="hold", supervise=True, step_tag="fm2_vertical_retreat",
        visual_cue_hint="Previous coupled move failed IK; execute a pure vertical +65 mm retreat first to exit the low-altitude singularity.",
    )
    if not r_up.get("reached_target"):
        r_up = rec.step_action(
            role=role, delta_mm=[-sign * 45.0, -35.0, 55.0], rot_deg=[0.0, 0.0, 0.0],
            gripper="hold", supervise=True, step_tag="fm2_inward_retreat",
            visual_cue_hint="Pure upward retreat was tight at outer boundary; retreat upward and inward toward workspace center.",
        )
        if not r_up.get("reached_target"):
            return None

    if not move_arm_top_down(rec, role, supervise=True):
        r_in = rec.step_action(
            role=role, delta_mm=[-sign * 50.0, -45.0, 20.0], rot_deg=[0.0, 0.0, 0.0],
            gripper="hold", supervise=True, step_tag="fm2_recenter_for_rot",
            visual_cue_hint="Wrist rotation hit outer reach limit; translate inward toward center first before finishing top-down alignment.",
        )
        if not r_in.get("reached_target") or not move_arm_top_down(rec, role, supervise=True):
            return None

    tcp = adapter.coord.get_current_tcp_poses(0)[role]
    safe_tgt = np.array([sign * 0.21, -0.14, float(tcp[2, 3])])
    err_mm = _clamp_vec((safe_tgt - tcp[:3, 3]) * 1000.0, 60.0)
    r_mv = rec.step_action(
        role=role, delta_mm=[float(err_mm[0]), float(err_mm[1]), 0.0], rot_deg=[0.0, 0.0, 0.0],
        gripper="hold", supervise=True, step_tag="fm2_clean_translate",
        visual_cue_hint="Wrist is now upright at safe height; perform a clean horizontal translation without simultaneous pitch rotation.",
    )
    if not r_mv.get("reached_target"):
        return None

    fin_tcp = adapter.coord.get_current_tcp_poses(0)[role]
    fin_tilt = float(np.linalg.norm(_top_down_rot_delta_deg(fin_tcp[:3, :3])))
    sup_turns = [t for t in rec.turns if t["supervise"]]
    if fin_tilt > 8.0 or len(sup_turns) < 3:
        return None
    return {
        "episode_id": f"p0_fm2_seed{seed}",
        "skill": "fm2_ik_escape",
        "archetype": scene_meta["archetype"],
        "seed": seed,
        "role": role,
        "task_text": task_text,
        "scene_meta": scene_meta,
        "verification": {
            "real_ik_stop_triggered": True,
            "final_tilt_deg": round(fin_tilt, 2),
            "supervised_steps": len(sup_turns),
            "passed": True,
        },
        "turns": rec.turns,
    }


def collect_fm3_episode(env: Any, adapter: Any, ep_dir: Path, seed: int, rng: random.Random, scene_meta: dict[str, Any]) -> dict[str, Any] | None:
    role = scene_meta["role"]
    pos0, _, top0, half_h0 = get_obj_pose_and_top_z(env, "manip_0", scene_meta["manip_h"])
    m_name = scene_meta["manip_name"]
    task_text = (
        f"Verify the {role} gripper grasp on the {m_name}; if the fingers closed empty beside it, reopen, "
        f"re-center precisely over the {m_name}, descend cleanly, close in place, and lift it clear of the table."
    )
    setup_rec = EpisodeRecorder(adapter, ep_dir / "_setup", task_text, "fm3_regrasp", seed, save_images=False)

    if not move_arm_top_down(setup_rec, role, supervise=False):
        return None
    # Deliberate lateral offset (24-36 mm beside object) so fingers close on empty air without kicking the object
    miss_rad = max(0.028, min(0.042, half_h0 * 0.6 + 0.024))
    ang = rng.uniform(0.0, 2.0 * math.pi)
    miss_dx = miss_rad * math.cos(ang)
    miss_dy = miss_rad * math.sin(ang)
    miss_pre = np.array([pos0[0] + miss_dx, pos0[1] + miss_dy, min(0.98, top0 + 0.065)])
    if not move_arm_xy_z(setup_rec, role, miss_pre, max_step_mm=80.0, tol_mm=8.0, max_iters=8, supervise=False):
        return None
    grasp_z = max(TABLE_TOP_Z + 0.008, float(pos0[2]) + min(0.012, half_h0 * 0.25))
    if not move_arm_xy_z(setup_rec, role, np.array([pos0[0] + miss_dx, pos0[1] + miss_dy, grasp_z]), max_step_mm=35.0, max_dz_down_mm=35.0, tol_mm=6.0, max_iters=6, supervise=False):
        return None
    setup_rec.step_action(role=role, delta_mm=[0.0, 0.0, 0.0], rot_deg=[0.0, 0.0, 0.0], gripper="close", supervise=False)
    setup_rec.step_action(role=role, delta_mm=[0.0, 0.0, 28.0], rot_deg=[0.0, 0.0, 0.0], gripper="hold", supervise=False)

    # Verify empty air-grasp!
    cur_p0, _, cur_top0, _ = get_obj_pose_and_top_z(env, "manip_0", scene_meta["manip_h"])
    if float(cur_p0[2]) > float(pos0[2]) + 0.012:
        return None

    # === START SUPERVISED RECORDING FROM EMPTY CLOSED-FINGER STATE ===
    rec = EpisodeRecorder(adapter, ep_dir, task_text, "fm3_regrasp", seed, save_images=True)

    # Step 1: Immediate reopen + vertical lift
    r1 = rec.step_action(
        role=role, delta_mm=[0.0, 0.0, 40.0], rot_deg=[0.0, 0.0, 0.0], gripper="open",
        supervise=True, step_tag="fm3_reopen_lift",
        visual_cue_hint=f"Wrist camera shows closed fingers empty beside the {m_name}; reopen and lift vertically to clear before re-centering.",
    )
    if not r1.get("reached_target"):
        return None

    # Step 2-3: Fine XY re-centering directly over object center
    for k in range(2):
        tcp = adapter.coord.get_current_tcp_poses(0)[role]
        cur_p0, _, cur_top0, _ = get_obj_pose_and_top_z(env, "manip_0", scene_meta["manip_h"])
        err_xy = (cur_p0[:2] - tcp[:2, 3]) * 1000.0
        dist_mm = float(np.linalg.norm(err_xy))
        if dist_mm <= 4.0:
            break
        step_xy = err_xy * (0.65 if k == 0 and dist_mm > 18.0 else 1.0)
        step_xy = _clamp_vec(step_xy, 30.0)
        r_xy = rec.step_action(
            role=role, delta_mm=[float(step_xy[0]), float(step_xy[1]), 0.0], rot_deg=[0.0, 0.0, 0.0],
            gripper="open", supervise=True, step_tag=f"fm3_xy_center_{k+1}",
            visual_cue_hint=f"Fine horizontal centering step aligning open jaws symmetrically above the {m_name}.",
        )
        if not r_xy.get("reached_target"):
            return None

    # Step 4-6: Controlled descent to grasp height
    cur_p0, _, cur_top0, _ = get_obj_pose_and_top_z(env, "manip_0", scene_meta["manip_h"])
    tgt_z = max(TABLE_TOP_Z + 0.005, min(float(cur_p0[2]) + 0.006, cur_top0 - 0.014))
    for k in range(3):
        tcp = adapter.coord.get_current_tcp_poses(0)[role]
        dz_mm = (tgt_z - float(tcp[2, 3])) * 1000.0
        if dz_mm >= -4.0:
            break
        r_dn = rec.step_action(
            role=role, delta_mm=[0.0, 0.0, max(-30.0, dz_mm)], rot_deg=[0.0, 0.0, 0.0],
            gripper="open", supervise=True, step_tag=f"fm3_descend_{k+1}",
            visual_cue_hint=f"Controlled vertical descent keeping open jaws centered around the {m_name}.",
        )
        if not r_dn.get("reached_target"):
            return None

    # Step 7: In-place close
    r_cl = rec.step_action(
        role=role, delta_mm=[0.0, 0.0, 0.0], rot_deg=[0.0, 0.0, 0.0], gripper="close",
        supervise=True, step_tag="fm3_close",
        visual_cue_hint=f"Jaws bracket the {m_name} cleanly; close gripper firmly in place before lifting.",
    )
    if not r_cl.get("reached_target"):
        return None

    # Step 8: Verified +75 mm lift
    r_lf = rec.step_action(
        role=role, delta_mm=[0.0, 0.0, 75.0], rot_deg=[0.0, 0.0, 0.0], gripper="hold",
        supervise=True, step_tag="fm3_verify_lift",
        visual_cue_hint=f"Lift straight up +75 mm to confirm secure grasp on the {m_name}.",
    )
    if not r_lf.get("reached_target"):
        return None

    fin_p0, _, _, _ = get_obj_pose_and_top_z(env, "manip_0", scene_meta["manip_h"])
    lift_gain_mm = float((fin_p0[2] - pos0[2]) * 1000.0)
    if lift_gain_mm < 42.0:
        return None

    return {
        "episode_id": f"p0_fm3_seed{seed}",
        "skill": "fm3_regrasp",
        "archetype": scene_meta["archetype"],
        "seed": seed,
        "role": role,
        "task_text": task_text,
        "scene_meta": scene_meta,
        "verification": {
            "initial_miss_verified": True,
            "lift_gain_mm": round(lift_gain_mm, 1),
            "passed": True,
        },
        "turns": rec.turns,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", choices=["fm1_fine_place", "fm2_ik_escape", "fm3_regrasp"], required=True)
    ap.add_argument("--target_count", type=int, default=100)
    ap.add_argument("--seed_start", type=int, default=610000)
    ap.add_argument("--max_attempts", type=int, default=600)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--force_archetype", default="")
    ap.add_argument("--start_attempt", type=int, default=0)
    ap.add_argument("--session_attempts", type=int, default=9999)
    ap.add_argument("--eta0_dir", default="/tmp/robodojo_dual_multiroom_20261207/eta0_system")
    ap.add_argument("--kit_file", default="/tmp/robodojo_dual_multiroom_20261207/isaaclab.timeshare.kit")
    args = ap.parse_args()

    global SESSION_TABLE_MATERIALS, SESSION_ROOM_THEMES
    _sess_rng = random.Random(args.seed_start * 131 + args.start_attempt * 17 + 7)
    SESSION_TABLE_MATERIALS = _sess_rng.sample(TABLE_MATERIALS, 3)
    SESSION_ROOM_THEMES = _sess_rng.sample(ROOM_THEMES, 4)
    sys.path.insert(0, args.eta0_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    os.chdir("/home/huaizezheng/robodojo-cluster-20261102/src/RoboDojo")
    os.environ["ROBODOJO_RUN_ID"] = f"p0v2_{args.skill}_{args.seed_start}"

    from isaaclab.app import AppLauncher
    app_launcher = AppLauncher(headless=True, enable_cameras=True, device="cpu", experience=args.kit_file)
    simulation_app = app_launcher.app

    for mod_name in ("client_server", "client_server.ws", "client_server.ws.model_client"):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)
    sys.modules["client_server.ws.model_client"].WsModelClient = _NoOpWsModelClient

    from omegaconf import OmegaConf
    from env.global_configs import ENV_CONFIG_PATH
    from env.environment.base_env import BaseEnv
    from env.scene_manager.layout_manager import LayoutManager
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization
    import src.eval_client.eval_env as eval_env_mod
    from sim.envs.robodojo.calibration import configure_sensors, install_camera_contract
    from sim.envs.robodojo.asset_repairs import install as install_asset_repairs
    from sim.envs.robodojo.retired_geometry import install as install_retired_geometry
    from sim.envs.robodojo.gpu_lifecycle import install_preallocated_layout_identity
    from robodojo_dual.adapter import RoboDojoEvalEnvAdapter, SubstepConfig

    eval_env_mod.WsModelClient = _NoOpWsModelClient
    install_camera_contract()
    install_asset_repairs()
    install_retired_geometry()
    install_preallocated_layout_identity(LayoutManager)

    def _cpu_setup_physics(self, sim):
        from omni.physx import acquire_physx_interface
        self.physics_interface = acquire_physx_interface()
        self.physics_interface.overwrite_gpu_setting(0)
        self.physics_context = sim.sim.get_physics_context()
    BaseEnv.setup_physics = _cpu_setup_physics

    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "arx_x5.yml"))
    eval_cfg.update({
        "task_name": "stack_blocks",
        "num_envs": 1,
        "device_id": 0,
        "eval_batch": True,
        "policy_name": f"p0v2_{args.skill}",
        "additional_info": f"p0v2_{args.skill}",
        "seed": 0,
        "physx_monitor_enabled": False,
        "save_video": False,
    })
    if isinstance(eval_cfg.get("observation"), dict):
        eval_cfg["observation"]["save_obs"] = False
    deploy_cfg = {
        "policy_name": f"p0v2_{args.skill}",
        "port": 19999,
        "host": "127.0.0.1",
        "protocol": "ws",
        "policy_server_url": "ws://127.0.0.1:19999",
        "evaluation_id": f"p0v2_{args.skill}_{args.seed_start}",
        "trial_id": f"p0v2_{args.skill}",
        "action_case_id": f"p0v2_{args.skill}_case",
        "repeat_index": None,
    }
    raw_cfg = {
        "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
        "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", eval_cfg["config"]["scene"] + ".yml")),
        "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", eval_cfg["config"]["camera"] + ".yml")),
        "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", eval_cfg["config"]["robot"] + ".yml")),
        "task_env": load_yaml("/home/huaizezheng/robodojo-cluster-20261102/src/RoboDojo/task/RoboDojo/config/stack_blocks.yml"),
        "eval_cfg": eval_cfg,
        "deploy_cfg": deploy_cfg,
    }
    env_cfg = OmegaConf.create(raw_cfg)
    OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", 1, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, _ = process_config(env_cfg, task_name="stack_blocks")
    cfg_dict = configure_sensors(OmegaConf.to_container(env_cfg, resolve=True))
    cfg_dict["sim"]["device"] = "cpu"
    cfg_dict["sim"]["use_fabric"] = False
    env_cfg = OmegaConf.create(cfg_dict)
    OmegaConf.update(env_cfg, "camera.default_frequency", eval_cfg["observation"].get("collect_freq", 0), force_add=True)
    env_cfg.sim.seed = [0]

    run_cwd = out_dir / "sim_cwd"
    run_cwd.mkdir(parents=True, exist_ok=True)
    os.chdir(str(run_cwd))

    env = eval_env_mod.create_eval_env(env_cfg, simulation_app, resume_state=None)
    env._stream_vision = lambda *a, **kw: None
    env.is_episode_end = lambda *a, **kw: False
    def _fast_setup_scene():
        env.scene_manager.apply_saved_poses(env_idx_list=[0])
        for _ in range(3):
            env.render()
        for _i in range(45):
            env.sim_step(render=False)
        env.render()
        env.obs_manager.get_obs(env_idx_list=[0])
    env.setup_scene = _fast_setup_scene
    env.scene_manager.setup_scene = False

    # Resumable state: scan any already-accepted trajectories in out_dir
    collected_records: list[dict[str, Any]] = []
    done_seeds: set[int] = set()
    for ep_json in sorted(out_dir.glob("*/trajectory.json")):
        try:
            d = json.loads(ep_json.read_text())
            done_seeds.add(int(d["seed"]))
            collected_records.append({
                "episode_id": d["episode_id"],
                "seed": int(d["seed"]),
                "archetype": d.get("archetype", ""),
                "turns": len(d["turns"]),
                "verification": d["verification"],
                "dir": ep_json.parent.name,
            })
        except Exception:
            pass

    manifest_path = out_dir / "manifest.json"
    archetype_counts: dict[str, int] = {}
    for rec_item in collected_records:
        a = rec_item.get("archetype", "")
        archetype_counts[a] = archetype_counts.get(a, 0) + 1

    t0 = time.monotonic()
    rejected = 0
    exc_count = 0

    session_done = 0
    for attempt in range(args.start_attempt, args.max_attempts):
        if len(collected_records) >= args.target_count:
            break
        if session_done >= args.session_attempts:
            print(f"[P0v2:{args.skill}] SESSION_CHUNK_DONE collected={len(collected_records)}/{args.target_count} next_attempt={attempt}", flush=True)
            break
        session_done += 1
        seed = args.seed_start + attempt
        if seed in done_seeds:
            continue
        rng = random.Random(seed)
        ep_dir = out_dir / f"{args.skill}_s{seed}"
        try:
            proc_layout, scene_meta = build_diverse_procedural_layout(
                rng, args.skill, force_archetype=(args.force_archetype or None)
            )
            env.seed_manager.get_seed_scene_info = lambda _s, _lay=proc_layout: _lay
            env.scene_manager.setup_scene = False
            env.scene_manager.layout_manager.replay = True
            env.reset(seed=[seed])
            env.success = [True]
            env.end_flag = [False]

            adapter = RoboDojoEvalEnvAdapter(env, env_idx=0, substep_config=SubstepConfig())
            adapter.coord.refresh_observations([0])

            if args.skill == "fm1_fine_place":
                res = collect_fm1_episode(env, adapter, ep_dir, seed, rng, scene_meta)
            elif args.skill == "fm2_ik_escape":
                res = collect_fm2_episode(env, adapter, ep_dir, seed, rng, scene_meta)
            else:
                res = collect_fm3_episode(env, adapter, ep_dir, seed, rng, scene_meta)

            if res is not None:
                (ep_dir / "trajectory.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
                arch = res.get("archetype", "")
                archetype_counts[arch] = archetype_counts.get(arch, 0) + 1
                collected_records.append({
                    "episode_id": res["episode_id"],
                    "seed": seed,
                    "archetype": arch,
                    "turns": len(res["turns"]),
                    "verification": res["verification"],
                    "dir": ep_dir.name,
                })
                done_seeds.add(seed)
                print(
                    f"[P0v2:{args.skill}] ACCEPTED {len(collected_records)}/{args.target_count} "
                    f"(seed={seed}, arch={arch}, mat={scene_meta['table_material']}, turns={len(res['turns'])}, ver={res['verification']})",
                    flush=True,
                )
            else:
                rejected += 1
                shutil.rmtree(ep_dir, ignore_errors=True)
                if rejected <= 15 or rejected % 10 == 0:
                    print(f"[P0v2:{args.skill}] rejected seed={seed} arch={scene_meta.get('archetype')} (rej={rejected})", flush=True)
        except Exception as exc:
            exc_count += 1
            shutil.rmtree(ep_dir, ignore_errors=True)
            print(f"[P0v2:{args.skill}] exc seed={seed}: {type(exc).__name__}: {exc}", flush=True)

        manifest_path.write_text(
            json.dumps(
                {
                    "skill": args.skill,
                    "seed_start": args.seed_start,
                    "collected": len(collected_records),
                    "target": args.target_count,
                    "attempts": attempt + 1,
                    "next_attempt_idx": attempt + 1,
                    "rejected": rejected,
                    "exceptions": exc_count,
                    "elapsed_s": round(time.monotonic() - t0, 1),
                    "archetype_counts": archetype_counts,
                    "episodes": collected_records,
                },
                indent=2,
                ensure_ascii=False,
            )
        )

    print(
        f"[P0v2:{args.skill}] FINISHED collected={len(collected_records)}/{args.target_count} "
        f"(rej={rejected}, exc={exc_count}) in {time.monotonic()-t0:.1f}s | arch={archetype_counts}",
        flush=True,
    )
    os._exit(0)


if __name__ == "__main__":
    main()
