"""Turn a verified, recovered target rejection into native execution feedback.

This module never sends commands or retries a target. Unknown failures escape.
"""
import copy
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from piper_bridge.analytic_ik import enumerate_ik
from piper_bridge.feasibility import LIMITS


def explain_sdk_target(sdk_target):
    """Diagnose the exact quantized flange command, not an approximate candidate."""
    if not isinstance(sdk_target, (list, tuple)) or len(sdk_target) != 6:
        return {'status': 'unavailable', 'reason': 'No exact SDK target recorded'}
    xyz = np.asarray(sdk_target[:3], dtype=float) / 1e6
    rpy = np.asarray(sdk_target[3:], dtype=float) / 1000
    if not np.isfinite(np.r_[xyz, rpy]).all():
        raise ValueError('Non-finite SDK target')
    result = {'sdk_target': list(sdk_target), 'flange_position_mm': (xyz*1000).tolist(),
              'flange_rpy_deg': rpy.tolist(), 'effective_joint_limits_deg': LIMITS,
              'scope': 'Piper DH offset=1 endpoint only; not firmware branch/path acceptance'}
    try:
        branches = enumerate_ik(xyz, Rotation.from_euler('xyz', rpy, degrees=True).as_matrix())
    except ValueError as exc:
        return dict(result, status='indeterminate_singularity', reason=str(exc))
    valid, invalid = [], []
    for b in branches:
        violations = [{'joint': i+1, 'required_deg': v, 'limits_deg': [lo, hi],
                       'excess_deg': max(lo-v, v-hi)}
                      for i, (v, (lo, hi)) in enumerate(zip(b['joints_deg'], LIMITS))
                      if v < lo-1e-6 or v > hi+1e-6]
        if violations:
            invalid.append(dict(branch=b['branch'], violations=violations))
        else:
            valid.append(b)
    result.update(branches_checked=len(branches), valid_branch_count=len(valid),
                  status='model_endpoint_has_solution' if valid else 'no_limit_compliant_model_solution',
                  violated_branches=invalid)
    if valid:
        result['valid_joint_solutions_deg'] = [b['joints_deg'] for b in valid]
        result['interpretation'] = ('Endpoint has a limit-compliant model solution. Controller rejection '
            'does NOT prove no IK solution. Firmware branch selection, path and pose representation '
            'remain unverified. Joint solutions are diagnostic, not action commands.')
    else:
        result['interpretation'] = ('No limit-compliant solution among all enumerated non-singular '
            'branches of this model; change position and orientation together.')
    return result


def recovered_feedback(runtime, action, diagnostic, pre_dispatch, cancelled):
    from piper_execution import ready, tcp_pose

    d = copy.deepcopy(diagnostic)
    arms = runtime.env._robot.arms
    rejected = d.get('arms', {})
    if (d.get('code') != 'PIPER_TARGET_REJECTED' or d.get('physical_dispatch') is not True
            or not rejected or not set(rejected) <= set(arms)):
        raise RuntimeError('Unrecognized target rejection receipt')
    for name, incident in rejected.items():
        recovery = incident.get('recovery', {})
        if recovery.get('success') is not True or recovery.get('power_reset') is not False:
            raise RuntimeError('Target recovery not verified: '+name)
    if cancelled():
        raise RuntimeError('Stop requested after target rejection')
    # The executor has already stopped both arms. Independently verify new, idle,
    # enabled, fault-free feedback before allowing another observation/decision.
    before = {name: ready(arm) for name, arm in arms.items()}
    time.sleep(.06)
    measured = {}
    for name, arm in arms.items():
        state = ready(arm)
        first = before[name]
        q0, q = np.asarray(first.joint_positions), np.asarray(state.joint_positions)
        if q.shape != (6,) or q0.shape != (6,) or not np.isfinite(np.r_[q0, q]).all():
            raise RuntimeError('Invalid post-recovery joint feedback: '+name)
        if (first.metadata.get('motion_status') != 0 or state.metadata.get('motion_status') != 0
                or max(np.abs(q-q0)) > math.radians(.05)):
            raise RuntimeError('Post-recovery standstill not verified: '+name)
        if any(state.metadata['feedback_timestamps'][key] <= first.metadata['feedback_timestamps'][key]
               for key in ('joint', 'end_pose', 'status')):
            raise RuntimeError('Post-recovery feedback did not advance: '+name)
        measured[name] = {'actual_tcp': tcp_pose(state, runtime.tool_offsets[name]),
                         'joint_positions_deg': np.rad2deg(q).tolist(),
                         'status': copy.deepcopy(state.metadata), 'standstill_verified': True}
    if cancelled():
        raise RuntimeError('Stop requested after recovery verification')
    for name, incident in rejected.items():
        dispatch = incident['recovery'].get('status_before', {}).get('last_cartesian_dispatch', {})
        incident['endpoint_diagnostic'] = explain_sdk_target(dispatch.get('sdk_target'))
    return {'error': 'PIPER_TARGET_REJECTED_RECOVERED', 'interrupted': True,
            'action_completed': False, 'physical_dispatch': True, 'recovery_verified': True,
            'failed_action': copy.deepcopy(action), 'rejected_arms': rejected,
            'successful_arms': d.get('successful_arms', {}), 'measured_arms': measured,
            'pre_dispatch_feasibility': copy.deepcopy(pre_dispatch),
            'fresh_observation_required': True, 'automatic_target_retry': False,
            'instruction': ('The action was interrupted after dispatch; do not assume either requested '
                'pose or gripper command completed. Read successful_arms and fresh measured state. '
                'Both arms are now verified stationary and healthy. Use the next fresh three-view '
                'observation and its ID to replan position AND orientation for the rejected arm; '
                'do not resend the unchanged rejected target. Keep a completed arm at its measured '
                'pose with hold. Preserve grasp/placement order and do not open a holding gripper '
                'just because a move failed. An endpoint model solution does not guarantee firmware '
                'acceptance; use the diagnostic without claiming a proven cause.')}
