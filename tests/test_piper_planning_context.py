import copy
import json
import math
import pytest
from piper_bridge.planning_context import with_constraints, constraint_packet
from piper_bridge.feasibility import LIMITS


def sample():
    return {'observation_id':'fresh-1', 'arms':{
        arm: {'joint_positions':[0,.5,-.5,0,.2,0],
              'eef_pose_base':{'position_m':[.2, y,.3], 'quaternion_wxyz':[1,0,0,0]}}
        for arm,y in [('left',.1),('right',-.1)]}}


def test_each_request_contains_current_state_after_compaction():
    context = sample()
    compacted = [{'role':'system','content':'summary only'}]
    saved = copy.deepcopy(compacted)
    offsets = {'left':[0,0,.14], 'right':[0,0,.15]}
    first = with_constraints(compacted, context, offsets)
    packet = json.loads(first[-1]['content'][0]['text'])
    assert packet['arms']['left']['effective_joint_limits_deg'] == [list(x) for x in LIMITS]
    assert packet['arms']['right']['flange_to_contact_tcp_translation_local_mm'] == [0,0,150]
    assert packet['arms']['left']['measured_joint_deg'][1] == pytest.approx(math.degrees(.5))
    context['observation_id'] = 'fresh-2'
    context['arms']['left']['joint_positions'][4] = .3
    second = json.loads(with_constraints(first[:-1], context, offsets)[-1]['content'][0]['text'])
    assert second['observation_id'] == 'fresh-2'
    assert second['arms']['left']['measured_joint_deg'][4] == pytest.approx(math.degrees(.3))
    assert compacted == saved
    assert packet['observation_id'] == 'fresh-1'


def test_context_does_not_inject_old_tasks_or_rejected_targets():
    packet = json.dumps(constraint_packet(sample(), {'left':[0,0,.14],'right':[0,0,.15]}))
    assert 'bone' not in packet
    assert 'sweet potato' not in packet
    assert '-78.07' not in packet


def test_missing_arm_fails_closed():
    context = sample()
    del context['arms']['right']
    with pytest.raises(ValueError, match='both measured arms'):
        constraint_packet(context, {'left':[0,0,.14]})
