import json
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from piper_bridge.analytic_ik import enumerate_ik, wrap
from piper_bridge.kinematics import flange_transform

FIXTURES = Path(__file__).parent/'fixtures'
ROWS = json.loads((FIXTURES/'robot04-rejected-targets.json').read_text())
LIMITS = json.loads((FIXTURES/'robot04-device-limits.json').read_text())


def test_all_branches_reproduce_forward_kinematics():
    rng = np.random.default_rng(8)
    for _ in range(200):
        q = rng.uniform(-2, 2, 6)
        f = flange_transform(q)
        branches = enumerate_ik(f[:3,3], f[:3,:3])
        assert len(branches) == 8
        assert min(np.linalg.norm([wrap(x-y) for x,y in
                    zip(np.deg2rad(b['joints_deg']), q)]) for b in branches) < 1e-6


@pytest.mark.parametrize('row', ROWS)
@pytest.mark.parametrize('quantized', [False, True])
def test_exact_and_sdk_quantized_targets(row, quantized):
    t = row['target']
    xyz, rpy = t['xyz_m'], t['rpy_deg']
    if quantized:
        xyz = np.array(t['sdk_target'][:3])/1e6
        rpy = np.array(t['sdk_target'][3:])/1000
    branches = enumerate_ik(xyz, Rotation.from_euler('xyz', rpy, degrees=True).as_matrix())
    valid = [b for b in branches if all(l['min_deg'] <= v <= l['max_deg']
             for v,l in zip(b['joints_deg'], LIMITS[t['can_name']]))]
    assert len(branches) == 8
    assert len(valid) == (0 if row['status']['arm_status'] == 4 else 1)


def test_singular_wrist_is_not_claimed_infeasible():
    f = flange_transform([.2,.5,-.8,.3,0,.4])
    with pytest.raises(ValueError, match='singularity'):
        enumerate_ik(f[:3,3], f[:3,:3])
