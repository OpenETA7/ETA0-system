"""Task-independent planning contract, refreshed after history compaction."""
import copy
import json
import math
from .feasibility import LIMITS

PLANNING_RULES = '''PIPER WHOLE-TASK POSE CONSTRAINTS (apply to every move, not just grasp):
Command contact_tcp position in millimetres and an ABSOLUTE axis-angle rotation_vector_deg
in the selected arm's own base. Rotation-vector components are neither Euler angles nor
joint angles; never compare them directly with individual joint limits.
Plan position AND orientation together. A visible, depth-valid point or a position inside
workspace bounds does not establish full-pose reachability. Every target must admit a
six-joint solution within the effective joint limits. Prefer solutions away from joint
limits and singularities and continuous with measured joint state. Do not assert a
reachability calculation unless you actually have supporting kinematic evidence.
Use each arm's measured joints, calibrated contact_tcp fixed transform and complete
robot_urdf_model independently. Never mirror a Cartesian pose or reuse the other arm's
reachability conclusion. The same rules apply to observation, pregrasp, descent, lift,
transport, placement, release and retreat. An intermediate waypoint cannot repair an
unreachable endpoint.
For spatial reasoning p_flange = p_tcp - R_base_tcp * offset_flange_to_tcp. The runtime
performs this conversion: output TCP coordinates, NOT flange coordinates, and never
apply the tool offset twice. Changing orientation changes the required flange position;
re-evaluate both together. A depth surface point is not a TCP goal: combine it with the
supplied finger/contact geometry. Preserve the intended object and grasp feature.
Do not automatically preserve the ready-pose orientation during lateral or downward
moves. Choose a task-compatible approach and jaw direction with feasible arm posture.
Do not blindly clamp a rotation component or joint angle. Keep the whole gripper and
carried object clear throughout the path, and both arms mutually clear; endpoint IK
alone does not establish collision-free or firmware-executable motion.
Preserve existing move schema and task ordering. Open/close only while stationary at
fresh measured TCP poses; pose-changing moves use hold. For an inactive arm use its
measured current pose with hold, subject to the existing task's concurrency requirements.
Internal feasibility checks are automatic, not a model tool. If either arm cannot be
verified, neither target is dispatched. Replan from measured state using the diagnostic;
do not treat a requested or rejected pose as reached or repeat an unchanged rejected pose.
These constraints outrank any earlier wording that delegates all reachability checking
to firmware. Firmware and measured arrival remain the final execution authority.
'''


def constraint_packet(context, offsets):
    arms = {}
    for name, state in context.get('arms', {}).items():
        q = state['joint_positions']
        if len(q) != 6 or not all(math.isfinite(v) for v in q):
            raise ValueError('Missing finite six-joint observation for '+name)
        offset = [float(v) for v in offsets[name]]
        if len(offset) != 3 or not all(math.isfinite(v) for v in offset):
            raise ValueError('Invalid calibrated TCP offset for '+name)
        deg = [math.degrees(v) for v in q]
        arms[name] = dict(reference_frame=name+'_base', measured_joint_deg=deg,
            effective_joint_limits_deg=LIMITS,
            measured_joint_limit_margin_deg=[min(v-lo, hi-v) for v,(lo,hi) in zip(deg,LIMITS)],
            measured_tcp=copy.deepcopy(state['eef_pose_base']),
            flange_to_contact_tcp_translation_local_mm=[v*1000 for v in offset])
    if set(arms) != {'left','right'}:
        raise ValueError('Dual-arm planning requires both measured arms')
    return dict(type='current_pose_planning_constraints', observation_id=context['observation_id'],
        rules=PLANNING_RULES, arms=arms,
        limit_provenance='Robot04 device readback 2026-12-02; all six effective joint limits match device limits, including J6 +/-170 deg.',
        kinematic_model='Piper SDK V2 modified DH, offset=1; per-arm URDF and calibrated contact_tcp in current observation.',
        state_notice='Measured margins describe current joints only, not the candidate target. No per-task rejected-pose examples are supplied.')


def with_constraints(messages, context, offsets):
    packet = constraint_packet(context, offsets)
    return [*copy.deepcopy(messages), {'role':'user','content':[
        {'type':'text','text':json.dumps(packet, ensure_ascii=False, allow_nan=False)}]}]
