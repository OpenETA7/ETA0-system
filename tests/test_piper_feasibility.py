import json
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from piper_bridge.feasibility import assess
from piper_bridge.kinematics import flange_transform

ROWS = json.loads((Path(__file__).parent/'fixtures/robot04-rejected-targets.json').read_text())

@pytest.mark.parametrize('row', ROWS)
def test_recorded_controller_outcomes(row):
    target = row['target']
    q = row['joints']
    measured = flange_transform(q)
    report = assess(target['xyz_m'], target['rpy_deg'], q, measured[:3,3],
                    Rotation.from_matrix(measured[:3,:3]).as_quat())
    if row['status']['arm_status'] == 4:
        assert report['status'] == 'pose_not_verified'
        assert any(j['joint'] == 5 for j in report['limiting_joints'])
        assert not report['physical_dispatch']
    else:
        assert report['status'] == 'verified_pose_solution'
        assert report['solution']['position_error_m'] < .0001


def test_mismatched_kinematics_cannot_validate_motion():
    q = ROWS[0]['joints']
    measured = flange_transform(q, dh_is_offset=0)
    report = assess([.3,0,.3], [180,30,180], q, measured[:3,3],
                    Rotation.from_matrix(measured[:3,:3]).as_quat())
    assert report['status'] == 'model_mismatch'

@pytest.mark.parametrize('j6_deg', [-150, 150])
def test_device_valid_j6_outside_old_conservative_range(j6_deg):
    from piper_bridge.feasibility import LIMITS
    q = np.deg2rad([15, 70, -80, 20, 30, j6_deg])
    measured = flange_transform(q)
    rotation = Rotation.from_matrix(measured[:3,:3])
    report = assess(measured[:3,3], rotation.as_euler('xyz', degrees=True),
                    q, measured[:3,3], rotation.as_quat())
    assert LIMITS[-1] == (-170, 170)
    assert report['status'] == 'verified_pose_solution'
    assert abs(report['solution']['joint_positions_deg'][-1]) > 120
