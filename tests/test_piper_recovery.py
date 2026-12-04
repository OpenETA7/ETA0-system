import json
from pathlib import Path
import pytest
from robot_adapters.piper_recovery import explain_sdk_target

ROWS = json.loads((Path(__file__).parent/'fixtures/robot04-rejected-targets.json').read_text())

@pytest.mark.parametrize('row', ROWS)
def test_exact_device_commands_report_branch_limit_violations(row):
    result=explain_sdk_target(row['target']['sdk_target'])
    if row['status']['arm_status']==4:
        assert result['status']=='no_limit_compliant_model_solution'
        assert result['valid_branch_count']==0
        assert len(result['violated_branches'])==result['branches_checked']
        assert all(b['violations'] for b in result['violated_branches'])
    else:
        assert result['status']=='model_endpoint_has_solution'
        assert result['valid_branch_count']>0

def test_latest_firmware_rejection_is_not_falsely_claimed_unsolvable():
    result=explain_sdk_target([301402,-336894,152304,-156128,89981,156128])
    assert result['status']=='model_endpoint_has_solution'
    assert result['valid_branch_count']>0
    assert 'does NOT prove no IK solution' in result['interpretation']

def test_missing_command_is_unknown_not_unsolvable():
    assert explain_sdk_target(None)['status']=='unavailable'
