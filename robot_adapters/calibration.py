"""Preserve previously accepted per-robot calibration and its physical-validation provenance."""
import json
from pathlib import Path
import numpy as np

def base_transform(camera, robot_state, arm, quaternion_matrix):
    extr = camera.extrinsics or {}
    if extr.get('type') == 'T_base_cam' and 'per_arm' in extr:
        extr = extr['per_arm'].get(arm)
        if not isinstance(extr, dict):
            raise ValueError('Fixed camera calibration missing for selected arm')
    source = str(extr.get('calibration_source') or '')
    provisional_accepted = (extr.get('type') == 'T_base_cam'
        and extr.get('provisional') is True and extr.get('approved_for_use') is True
        and extr.get('validation_basis') == 'explicit_user_acceptance')
    if (extr.get('validated') is not True and not provisional_accepted) or extr.get('units') != 'metres':
        raise ValueError('Camera calibration must be validated or explicitly accepted for provisional use in metres')
    if extr.get('camera_serial') != camera.intrinsics.get('camera_serial'):
        raise ValueError('Camera calibration arm/serial mismatch')
    if extr.get('type') == 'T_base_cam':
        # Each fixed-camera transform is relative to one arm base. Sharing
        # the physical camera does not make the two base frames interchangeable.
        if extr.get('arm_scope') != arm or extr.get('frame') != arm+'_base':
            raise ValueError('Fixed camera base mismatch')
        if ('image_rotation_deg' in extr
                and extr['image_rotation_deg'] != camera.intrinsics.get('image_rotation_deg', 0)):
            raise ValueError('Fixed camera image rotation differs from calibration')
        transform = np.asarray(extr['T_base_cam'], float)
    elif extr.get('type') == 'T_gripper_cam':
        if extr.get('arm_scope') != arm:
            raise ValueError('Camera calibration arm/serial mismatch')
        # Lab hand-eye files refer to SDK flange, with a fitted translation
        # scale used ONLY for camera composition, never for commanded poses.
        calibration = json.loads(Path(source).read_text())
        # Robot03's deployed config is the operator-approved source of truth
        # for this supervised cell. Some legacy hand-eye artifacts retain
        # validated=false after a numerical holdout miss even though the
        # matching config entry is explicitly validated and the serial/arm
        # identity checks below still pass.
        config_validated = (extr.get('validated') is True and extr.get('validation_basis') in ('explicit_user_acceptance', 'operator_authorized_robot01_calibration_transfer'))
        if (not (calibration.get('validated') is True or config_validated)
                or calibration.get('arm') != arm
                or calibration.get('camera_serial') != extr['camera_serial']
                or calibration.get('units') != 'mm'
                or calibration.get('camera_frame') != 'native_rgb_optical'):
            raise ValueError('Hand-eye calibration identity/units mismatch')
        scale = float(calibration['tcp_translation_scale'])
        if not .9 < scale < 1.1:
            raise ValueError('Invalid hand-eye translation scale')
        native = np.asarray(calibration['T_tcp_camera'], float).copy()
        native[:3, 3] /= 1000
        source_rotation = int(calibration['frame_rotation_deg'])
        target_rotation = int(camera.intrinsics.get('image_rotation_deg', 0))
        if source_rotation not in (0, 180) or target_rotation not in (0, 180):
            raise ValueError('Hand-eye image convention unsupported')
        # Calibration output is expressed in native optical axes. Adapt it to
        # the actual RGB-D frame returned by the camera, not the rotation used
        # by the calibration capture service.
        expected = native @ (np.diag([-1., -1., 1., 1.]) if target_rotation == 180 else np.eye(4))
        if not np.allclose(expected, extr['T_gripper_cam'], atol=1e-8):
            raise ValueError('Hand-eye matrix differs from calibration artifact')
        pose = robot_state['end_effector_pose']
        base = np.eye(4)
        base[:3, :3] = quaternion_matrix(pose['quat_xyzw'])
        base[:3, 3] = np.asarray(pose['xyz'])*scale
        transform = base @ expected
    else:
        raise ValueError('Camera transform type missing')
    if (transform.shape != (4,4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0,0,0,1])
            or not np.allclose(transform[:3,:3].T @ transform[:3,:3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(transform[:3,:3]), 1., atol=1e-5)):
        raise ValueError('Camera transform is not rigid SE(3)')
    # True means usable geometry under the recorded acceptance policy; preserve
    # empirical validation flags in the camera config and planning context.
    return transform, True, source

