"""Pre-dispatch pose feasibility; never commands joints or substitutes a target."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .kinematics import check_pose, flange_transform

# Device joint limits verified from both robot04 controllers on 2026-12-02.
LIMITS = [(-150,150),(0,180),(-170,0),(-100,100),(-70,70),(-170,170)]


def assess(xyz, rpy, joints, measured_xyz, measured_quat):
    measured = flange_transform(joints, dh_is_offset=1)
    pe = float(np.linalg.norm(measured[:3,3] - measured_xyz))
    oe = math.degrees((Rotation.from_quat(measured_quat).inv() *
                      Rotation.from_matrix(measured[:3,:3])).magnitude())
    if pe > .002 or oe > 1:
        return dict(status='model_mismatch', position_error_m=pe, orientation_error_deg=oe)
    rng = np.random.default_rng(42)
    limits = np.array(LIMITS)
    lo, hi = np.deg2rad(limits.T)
    results = []
    for seed in [joints] + [rng.uniform(lo, hi) for _ in range(11)]:
        result = check_pose(xyz, rpy, seed, limits_deg=LIMITS)
        if result['solution']:
            return dict(status='verified_pose_solution', solution=result['solution'],
                        path_checked=False, collision_checked=False)
        results.append(result['approximate_candidate'])
    best = min(results, key=lambda c: c['position_error_m']/.001 + c['orientation_error_deg'])
    near = [dict(joint=i+1, candidate_deg=v, limits_deg=list(LIMITS[i]))
            for i,v in enumerate(best['joint_positions_deg'])
            if min(abs(v-LIMITS[i][0]), abs(v-LIMITS[i][1])) < .2]
    return dict(status='pose_not_verified', approximate_candidate=best, limiting_joints=near,
                physical_dispatch=False, instruction='No arm was commanded. Replan position and orientation together; do not repeat this pose. Numerical failure is not proof of global unreachability. Approximate joints are not executable commands.')


def validate_dual(rollout, action):
    from dual_move import normalize
    from piper_execution import flange_pose
    arms = rollout.env._robot.arms
    targets = normalize(action, rollout.context['observation_id'], arms, require_all_arms=True)
    reports = {}
    for name, target in targets.items():
        state = arms[name].get_state()
        q = Rotation.from_rotvec(np.deg2rad(target['goal_rotation_vector_deg'])).as_quat()
        flange = flange_pose(dict(position_m=np.array(target['goal_position_base_mm'])/1000,
                                  quaternion_wxyz=[q[3],*q[:3]]), rollout.tool_offsets[name])
        rpy = Rotation.from_quat(flange['quat_xyzw']).as_euler('xyz', degrees=True)
        pose = state.end_effector_pose
        reports[name] = assess(flange['xyz'], rpy, state.joint_positions,
                               pose['xyz'], pose['quat_xyzw'])
    return reports
