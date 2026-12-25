"""Opt-in, kinematics-only grasp screening and bounded visual retries."""
import math
import numpy as np


def top_down_pose(yaw_deg, xyz_mm):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    pose = np.eye(4)
    pose[:3, :3] = [[c, s, 0], [s, -c, 0], [0, 0, -1]]
    pose[:3, 3] = np.asarray(xyz_mm) / 1000.
    return pose


def screen_grasp(benchmark, role, anchor, destination, yaw, symmetry=90):
    """No environment steps. Test endpoints, not swept volumes or dynamic contacts."""
    check = getattr(benchmark, "reachable_prefix", None)
    if not check or role not in ("left", "right") or yaw is None:
        return None, []
    x, y, top = anchor["target_face"]["top_center_mm"]
    z = anchor["recommended_grasp_z_mm"]
    safe = max(top+66., 872.)
    points = [[x,y,safe], [x,y,z], [x,y,z+50.], [x,y,safe]]
    if destination is not None:
        dx, dy, dz = destination
        points.extend([[dx,dy,max(dz+60.,safe)], [dx,dy,dz]])
    trials = []
    for a in (yaw, yaw+symmetry, yaw-symmetry, yaw+180):
        if any(abs((a-t["yaw_deg"]+180)%360-180)<1 for t in trials):
            continue
        turn = anchor.get("turn_deg",0.)
        poses = [top_down_pose(a if k<4 else a+turn,p) for k,p in enumerate(points)]
        prefix = check(role, poses)
        trials.append(dict(yaw_deg=round(a,2), reachable=prefix, total=len(points)))
        if prefix == len(points):
            return round(a,2), trials
    return None, trials


def retry_pick(plan, trigger, decision, state, retries):
    """Only rewind the immediately paired pick after explicit visual failure."""
    if decision.target_verified != "false" or decision.verdict not in ("retry_current","replan"):
        return None
    idx = plan.active_index()
    role = trigger.role
    place = trigger.kind == "placement_check"
    if place:
        if not state["gripper_open"].get(role) or idx == 0:
            return None
        if plan.subgoals[idx].action_phase != "transport_and_place":
            return None
        idx -= 1
    elif trigger.kind != "grasp_check":
        return None
    pick = plan.subgoals[idx]
    if pick.action_phase != "approach_and_grasp" or retries.get(idx,0) >= 2:
        return None
    if (plan.single_arm_lock or pick.assigned_arm) not in (role,"either"):
        return None
    uv = decision.anchor_pixel_uv
    if not uv and decision.anchor_bbox_xyxy:
        a,b,c,d = decision.anchor_bbox_xyxy
        uv = [(a+c)//2,(b+d)//2]
    if not uv and place:
        return None
    if place:
        plan.subgoals[idx+1].status = "pending"
    pick.status = "active"
    if uv:
        pick.anchor_pixel_uv = list(uv)
        pick.anchor_bbox_xyxy = decision.anchor_bbox_xyxy
    retries[idx] = retries.get(idx,0)+1
    return pick
