import copy
from types import SimpleNamespace
import numpy as np
import pytest
from robot_adapters.calibration import base_transform


def camera():
    return SimpleNamespace(intrinsics={'camera_serial':'camera1'},extrinsics={
        'type':'T_base_cam','validated':False,'units':'metres','provisional':True,
        'approved_for_use':True,'validation_basis':'explicit_user_acceptance',
        'camera_serial':'camera1','arm_scope':'left','frame':'left_base',
        'T_base_cam':np.eye(4).tolist(),'calibration_source':'accepted-provisional.json'})


def test_accepted_geometry_keeps_validation_provenance():
    c=camera();before=copy.deepcopy(c.extrinsics)
    t,usable,_=base_transform(c,{},'left',None)
    assert usable and np.array_equal(t,np.eye(4))
    assert c.extrinsics==before and not c.extrinsics['validated']


@pytest.mark.parametrize('key,value',[('approved_for_use',False),('provisional',False),
    ('validation_basis','unknown'),('camera_serial','wrong'),('arm_scope','right'),
    ('frame','right_base'),('units','mm'),('image_rotation_deg',180),
    ('T_base_cam',[[0]*4]*4)])
def test_unaccepted_or_mismatched_geometry_rejected(key,value):
    c=camera();c.extrinsics[key]=value
    with pytest.raises(ValueError):base_transform(c,{},'left',None)
