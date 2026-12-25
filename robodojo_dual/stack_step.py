"""Optional, model-addressed single-step motion primitives for cube manipulation."""
from __future__ import annotations

import math
import numpy as np

from .refinement import bounded


PROMPT = """Use the dual-arm X5 robot to stack the blocks as instructed. Check the active subgoal,
visible colors, tower, current grasp and wrist alignment. For a calibrated block_tool choose a
single action for its target. Return ONLY one JSON object. Include the exact observation_id.
Use {"stage":"pick_step","observation_id":"COPY_CURRENT","role":"right","point_xy_px":[u,v]}
for a pickup, or "place_step" with the same fields for a placement. Choose the assigned left or
right hand and supply the target's external pixel from block_tool, even during occlusion.
Each call advances ONE bounded step only. For pickup this may align, descend, close or lift.
For placement this may transfer, descend, open or withdraw. Reinspect and call again until
the subgoal changes. Do not release above an empty location or pick up a completed layer.
If unsure inspect with {"stage":"mark_point","camera":"external","point_xy_px":[u,v],"observation_id":"COPY_CURRENT"}.
When no calibrated tool is available, use checked moves in world coordinates:
{"stage":"move_to","role":"right","delta_position_mm":[0,0,25],"delta_rotation_vector_deg":[0,0,0],"gripper_command":"hold","observation_id":"COPY_CURRENT"}.
Use hold, close or open. Stay top down, descend at most 35 mm per step and close only in place.
Never call finish. Once all layers are complete and return is unlocked, use move_toward_start
with role, observation_id, max_step_mm=90 and max_rotation_deg=25.
"""


def tool_target(sg, anchor, lock):
    face = (anchor or {}).get("target_face")
    role = lock or sg.assigned_arm
    if not face or role not in ("left", "right"):
        return None
    if sg.action_phase == "approach_and_grasp" and "recommended_grasp_z_mm" in anchor:
        stage = "pick_step"
        height = anchor["recommended_grasp_z_mm"]
    elif sg.action_phase == "transport_and_place" and "recommended_release_z_mm" in anchor:
        stage = "place_step"
        height = anchor["recommended_release_z_mm"]
    else:
        return None
    x, y, top = face["top_center_mm"]
    return dict(stage=stage, role=role, point_xy_px=face["top_pixel"], target_tcp_mm=[x,y,height],
                top_z_mm=top, source=anchor["source"],
                **{k:anchor[k] for k in ("jaw_yaw_deg","clearance_mm","release_yaw_deg","cruise_mm","follow_cruise") if k in anchor},
                **({"square_yaw_deg": anchor["square_yaw_deg"]}
                   if stage == "pick_step" and "square_yaw_deg" in anchor else {}))


def reach_hint(target, starts):
    """Identify distant targets in front of the resting hands, using only current geometry."""
    if not target or target["role"] not in starts:
        return target
    xy = np.asarray(target["target_tcp_mm"][:2])
    start = np.asarray(starts[target["role"]])[:2,3] * 1000
    delta = xy - start
    distance = float(np.linalg.norm(delta))
    if target["stage"] != "pick_step" or distance < 235. or delta[1] < 125.:
        return target
    return dict(target, reach_direction=(delta/distance).round(4).tolist())


def compile_stack_step(action, target, state, holding, limit):
    if not target or action["stage"] != target["stage"] or action["role"] != target["role"]:
        raise ValueError("Use the active block_tool stage and assigned arm.")
    if math.dist(action["pixel"], target["point_xy_px"]) > 15:
        raise ValueError("Inspect the block_tool target pixel and recheck the active object.")
    pick = action["stage"] == "pick_step"
    role = action["role"]
    pose = np.asarray(state["tcp_poses"][role], dtype=float)
    if pose.shape != (4,4) or not np.isfinite(pose).all():
        raise ValueError("Invalid TCP pose")
    xyz = pose[:3,3]*1000
    axis = pose[:3,2]
    angle = math.degrees(math.acos(np.clip(-axis[2],-1.,1.)))
    goal = np.asarray(target["target_tcp_mm"],dtype=float)
    if not np.isfinite(goal).all():
        raise ValueError("Invalid target")
    diff = goal-xyz
    xy = np.linalg.norm(diff[:2])
    opened = state["gripper_open"][role]
    move = np.zeros(3)
    rot = np.zeros(3)
    grip = "hold"
    clearance = max(872.,target["top_z_mm"]+66.)
    clearance = target.get("clearance_mm", clearance)
    long_pick = pick and "reach_direction" in target
    desired = np.array([0., 0., -1.])
    pitch_error = angle
    if long_pick:
        # Approach lower before extending the empty hand to avoid an unreachable high arc.
        clearance = target["top_z_mm"] + 48.
        lean = math.radians(7.)
        desired = np.array([*(np.asarray(target["reach_direction"]) * math.sin(lean)),
                            -math.cos(lean)])
        pitch_error = math.degrees(math.acos(np.clip(axis @ desired, -1., 1.)))
    yaw_error = 0.
    if pick and "square_yaw_deg" in target:
        yaw = math.degrees(math.atan2(pose[1,0], pose[0,0]))
        yaw_error = (target["square_yaw_deg"] - yaw + 45.) % 90. - 45.
    if pick and "jaw_yaw_deg" in target:
        yaw = math.degrees(math.atan2(pose[1,0], pose[0,0]))
        yaw_error = (target["jaw_yaw_deg"]-yaw+180.)%360.-180.
    if not pick and "release_yaw_deg" in target:
        yaw = math.degrees(math.atan2(pose[1,0], pose[0,0]))
        yaw_error = (target["release_yaw_deg"]-yaw+180.)%360.-180.
    if action["stage"] == "clear_step":
        if holding or not opened:
            raise ValueError("Only a visibly open, empty arm may withdraw.")
        if diff[2] > 3.:
            move[2] = min(65., diff[2])
            mode = "withdraw_up"
        else:
            move[:2] = bounded(diff[:2], 65.)
            mode = "withdraw_side"
    elif (pick and holding and not opened) or (not pick and opened):
        if xyz[2] >= clearance+8:
            raise ValueError("Already withdrawn. Inspect grasp and active subgoal.")
        lift_goal = clearance+9.
        if pick and target.get("follow_cruise"):
            lift_goal = min(lift_goal,target["cruise_mm"])
        move[2] = min(78.,max(12.,lift_goal-xyz[2]))
        mode = "lift_checked"
    elif not pick and not holding:
        raise ValueError("No valid grasp. Inspect fingers and regrasp before transfer.")
    elif pick and not opened:
        grip = "open"
        mode = "prepare_empty"
    elif pick and (pitch_error > (3. if long_pick else 5.) or angle > 11.):
        if xyz[2] < clearance-10:
            move[2] = min(70.,clearance-xyz[2])
            mode = "clear"
        else:
            cross = np.cross(axis, desired)
            if np.linalg.norm(cross) < 1e-6:
                raise ValueError("Unknown pitch axis")
            rot = cross*min(29.5,pitch_error)/np.linalg.norm(cross)
            move[:2] = bounded(diff[:2],42.)
            mode = "pitch"
    elif long_pick and 12 < xy < 170 and xyz[2] > clearance+6.:
        move[2] = -min(abs(limit), 32., xyz[2]-clearance)
        mode = "lower_reach"
    elif xy > 12 and xyz[2] < clearance-8:
        move[2] = min(75.,clearance-xyz[2])
        mode = "clear"
    elif not pick and "cruise_mm" in target and xy > 4. and xyz[2] < clearance-3.:
        move[2] = min(62.,clearance-xyz[2])
        mode = "lift_for_transit"
    elif (not pick and target.get("follow_cruise") and xy>4.
          and xyz[2]>target["cruise_mm"]+4.):
        # A low reachable path can become unreachable if we keep the extra
        # lift from the grasp. Settle vertically before translating the load.
        move[2] = -min(abs(limit),32.,xyz[2]-target["cruise_mm"])
        mode = "settle_for_transit"
    elif not pick and abs(yaw_error)>6.:
        if xyz[2]<clearance-8.:
            move[2] = min(56.,clearance-xyz[2])
            mode = "clear_to_turn"
        else:
            rot[2] = np.clip(yaw_error,-22.,22.)
            mode = "turn_load"
    elif pick and abs(yaw_error) > 5. and xyz[2] > target["top_z_mm"] + 38.:
        rot[2] = np.clip(yaw_error, -27., 27.)
        move[:2] = bounded(diff[:2], 36.)
        mode = "align_jaws"
    elif xy > 3.:
        move[:2] = bounded(diff[:2],72. if pick else 42. if "cruise_mm" in target else 58.)
        mode = "align"
    elif abs(diff[2]) > 2.5:
        move[:2] = diff[:2]
        move[2] = np.clip(diff[2],-min(abs(limit),32.),40.)
        mode = "approach"
    else:
        if angle > 12.:
            raise ValueError("Recheck pitch before grasp or release")
        grip = "close" if pick else "open"
        mode = grip
    return dict(stage="move_to", role=role, observation_id=action["observation_id"],
                delta_mm=move.round(3).tolist(), rotation_vector_deg=rot.round(3).tolist(),
                gripper=grip),mode


FOCUSED_PROMPT = """You control a dual-arm RoboDojo robot. Check the instruction, current
subgoal, object colors, wrist and external images, and measured block_tool. Inspect that
the proposed target corresponds to the right object. Choose one checked tool action per turn.
For an available block_tool the allowed stages are pick_step, place_step or mark_point.
Use pick_step repeatedly to align, descend, close, and lift one bounded step at a time.
Use place_step repeatedly to transfer, descend, release, and lift clear, one step per call.
When the target looks wrong use mark_point with camera="external" to inspect a pixel.
Return only a JSON object with fields stage, observation_id, role, point_xy_px.
Formats (replace placeholders and select the matching hand):
{"stage":"pick_step","observation_id":"CURRENT","role":"left","point_xy_px":[u,v]}
{"stage":"place_step","observation_id":"CURRENT","role":"right","point_xy_px":[u,v]}
{"stage":"mark_point","observation_id":"CURRENT","camera":"external","point_xy_px":[u,v]}
Use the key "stage", never "action". Copy the current observation_id, choose left or right,
and select the target external pixel. Do not keep measuring an unchanged point.
Use the previously measured target pixel during occlusion. Always verify alignment.
Only if block_tool is absent, use checked move_to with role, observation_id, delta_position_mm,
delta_rotation_vector_deg and gripper_command (hold, open or close). Stay top-down.
Once home is unlocked use move_toward_start with role, observation_id, max_step_mm=90,
max_rotation_deg=25. Never call finish.
"""


def tool_hint(target):
    if not target:
        return "No calibrated block tool. Inspect and use a checked move_to for this turn."
    return (
        f"Choose {target['stage']} for one step if the target is correct, or mark_point "
        "to inspect. Use stage, role, observation_id and point_xy_px. "
        "Include camera for mark_point. Recheck the target after every step."
    )
