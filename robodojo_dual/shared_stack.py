"""Optional shared-workspace planning from measured start poses and registered depth."""
from __future__ import annotations

import math
import numpy as np
from .stack_geometry import Face, project, tabletop, _get_query_view


SHARED_HINT = """
For stacking, first check reachability and any color order. Each arm can access its own
side and the narrow shared workspace near the middle. Do not reach across the whole table.
Use separate approach_and_grasp then transport_and_place for each object you move.
If the objects are on opposite sides and the bottom block is outside shared reach, move
the bottom block first to ONE clear table site from shared_table_pixels_uv. Name that
transport_and_place subgoal exactly base_move and use the chosen pixel as anchor.
After placing the base, stack the other blocks at this new location in the required order.
Use the same site pixel for all later placement anchors, the runner can remeasure the tower.
If a suitable base is already in shared reach, leave it in place. If one arm can do the whole
task on its side, prefer a stationary base. Do not change any required color ordering.
Assign each grasp and matching placement to the same concrete arm, closest to the initial
object. Before switching arms, the previous arm must lift and move clear of the shared space.
No single arm lock. Give each grasp the center pixel of its own block. Return home is added
automatically. No low-level actions. Keep XML concise.
"""

CLEAR_HINT = """
When block_tool proposes clear_step, first inspect the open, idle hand above the shared
workspace. If appropriate call clear_step on THAT hand and the indicated point_xy_px to
withdraw it before the other hand approaches. It moves a single bounded step. Recheck
the tool and arm on every turn. Otherwise inspect via mark_point.
Example format: {"stage":"clear_step","observation_id":"CURRENT","role":"left","point_xy_px":[u,v]}
"""


def table_sites(obs, start_poses):
    """Find unused tabletop patches within the overlap between the arms."""
    if not all(role in start_poses for role in ("left", "right")):
        return []
    starts = np.array([start_poses[k][:3, 3] for k in ("left", "right")]) * 1000
    middle = starts.mean(axis=0)
    table = tabletop(obs)
    if table is None:
        return []
    view = _get_query_view(obs, "external")
    h, w = view.depth.shape
    v, u = np.mgrid[0:h:3, 0:w:3]
    cloud = project(view, u, v)
    # Sample the overlap, with clearance for the open fingers on both sides.
    candidates = []
    for ahead in (80., 125., 35.):
        desired = middle[:2] + [0., ahead]
        distance = np.linalg.norm(cloud[..., :2] - desired, axis=2)
        ok = (distance < 8.) & (np.abs(cloud[..., 2] - table) < 2.)
        if not ok.any():
            continue
        iy, ix = np.unravel_index(np.argmin(np.where(ok, distance, np.inf)), ok.shape)
        cy, cx = int(v[iy, ix]), int(u[iy, ix])
        # An occluder may project outside the local world-space disk. Check pixels too.
        window = (np.abs(u - cx) <= 22) & (np.abs(v - cy) <= 20)
        if not np.all(np.abs(cloud[window, 2] - table) < 2.):
            continue
        if np.any((distance < 62.) & (cloud[..., 2] > table + 5.)):
            continue
        x, y = cloud[iy, ix, :2]
        candidates.append(Face((round(float(x),1), round(float(y),1)), round(table,1),
                               0., (cx, cy), int(np.count_nonzero(window))))
    return candidates


def chosen_site(sites, pixel, item_size):
    if not pixel or not item_size:
        return None
    selected = [s for s in sites if math.dist(s.uv, pixel) <= 5.]
    if len(selected) != 1:
        return None
    s = selected[0]
    return Face(s.xy, s.z, item_size, s.uv, s.samples)


def clear_target(sg, previous_role, state, support, starts):
    if not support or sg.action_phase != "approach_and_grasp":
        return None
    if {previous_role, sg.assigned_arm} != {"left", "right"}:
        return None
    if not state["gripper_open"][previous_role] or previous_role not in starts:
        return None
    pose = np.asarray(state["tcp_poses"][previous_role])
    xyz = pose[:3, 3] * 1000
    side = -1 if previous_role == "left" else 1
    home_x = starts[previous_role][0,3]*1000
    if side*(xyz[0]-support.xy[0]) >= 183 or side*(home_x-xyz[0]) <= 12:
        return None
    if abs(xyz[1]-support.xy[1]) > 215 or abs(xyz[0]-support.xy[0]) > 260:
        return None
    return dict(stage="clear_step", role=previous_role, point_xy_px=list(support.uv),
                target_tcp_mm=[float(home_x), float(xyz[1]), max(894.,support.z+75.)],
                top_z_mm=support.z, source="withdraw_open_hand")


def is_base_move(sg, allow_summary):
    """A planner can put a named move in the XML id or in the exact subgoal summary."""
    if sg.action_phase != "transport_and_place":
        return False
    return sg.id == "base_move" or (allow_summary and sg.summary.strip().casefold() == "base_move")


def simple_single_arm_plan(plan):
    """Use the shorter, general motion prompt for a single arm and stationary base."""
    moves = [s for s in plan.subgoals if s.action_phase != "return_to_origin"]
    return (
        plan.source == "upper_vlm"
        and [s.action_phase for s in moves] == ["approach_and_grasp", "transport_and_place"]*2
        and len({s.assigned_arm for s in moves}) == 1
        and moves[0].assigned_arm in ("left", "right")
        and not any(is_base_move(s, True) for s in moves)
    )
