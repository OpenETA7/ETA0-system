"""Hardware/geometry facade only. Never constructs or runs a legacy model client."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from piper_bridge.planning_context import PLANNING_RULES


def load_runtime(source, config, output, task, execute, stop_file):
    source = Path(source).resolve()
    from robot_adapters.source import verify_source
    verify_source(source)
    paths = [str(source), str(source/'evaluations/kimi_k3_libero_harness/runner'),
             str(source/'evaluations/kimi_k3_libero_harness/core')]
    previous = list(sys.path)
    for path in paths:
        if path not in sys.path:
            sys.path.append(path)
    try:
        module = importlib.import_module('real_rollout')
    finally:
        # Legacy import prepends paths. Keep native ETA0 modules authoritative.
        sys.path[:] = previous + [p for p in paths if p not in previous]
    if Path(module.__file__).resolve() != source/'evaluations/kimi_k3_libero_harness/runner/real_rollout.py':
        raise RuntimeError('A different Piper runtime was already imported')
    from target_selection import TargetSelection
    from real.registry import register_camera
    from .service_rgbd import ServiceRGBDCamera
    register_camera('service_rgbd', ServiceRGBDCamera)
    from .calibration import base_transform
    module._base_transform = lambda camera, state, arm: base_transform(
        camera, state, arm, module._quat_matrix_xyzw)

    class HardwareRuntime(module.RealK3Rollout):
        def __init__(self):
            # Explicit hardware state, not RealK3Rollout.__init__: that constructor
            # creates a model client and its own history manager.
            self.args = SimpleNamespace(config=str(config), output=str(output), task=task,
                arm='right', dual_arm=True, execute=execute, no_ready_pose=False,
                boundary_entry_clearance_checked=False, collection_context=None,
                stop_file=str(stop_file), scene_camera=None, wrist_camera=None,
                selected_pixel_review=False, max_step_m=None, max_step_deg=None,
                wrist_refinement_threshold_m=.18)
            self.out = Path(output)
            self.out.mkdir(parents=True, exist_ok=False)
            self.obs_dir = self.out/'observations'
            for folder in [self.obs_dir, self.out/'decisions', self.out/'overlays', self.out/'reviews']:
                folder.mkdir()
            self.events = (self.out/'events.jsonl').open('w')
            self.env = None
            self.tool_offset = self.tool_calibration = None
            self.tool_offsets, self.tool_calibrations = {}, {}
            self.provider, self.model = 'hardware_adapter', 'none'
            self.client_cfg = {}
            self.frame = self.calls = self.actions = self.queries = 0
            self.rejections = self.total_rejections = self.astra_review_calls = 0
            self.astra_reviewer = self._current_visual_review = None
            self._wrist_refinement_required = False
            self._wrist_refinement_threshold_m = .18
            self.messages, self.audit = [], []
            self.context, self.last_tracking, self.last_gripper_command = None, None, None
            self.captures, self._initial_arm_poses = {}, {}
            self._transient_execution_feedback = []
            self._placement_active = self._right_release_seen = self.stop_requested = False
            self._returned_arms, self._carried_arms = set(), set()
            self._closed_tcp_z, self._highest_carried_tcp_z = {}, {}
            self._target_selection = TargetSelection()
            self._last_ego_target_base_mm = {}

        def _system(self):
            return PLANNING_RULES

        def run(self):
            raise RuntimeError('Legacy inference loop is disabled; use harness.run')

        def execute(self, action):
            raise RuntimeError('Use the adapter hardware execution method')

        def start(self):
            super().start()
            if not self.context.get('joint_dual_mode'):
                raise ValueError('Piper adapter requires a calibrated dual-arm configuration')

        def observe(self, *args, **kwargs):
            result = super().observe(*args, **kwargs)
            acceptance = {camera.name: {
                key: camera.config.extrinsics.get(key) for key in (
                    'validated', 'validation_basis', 'provisional', 'approved_for_use',
                    'physical_validation_passed', 'independent_validation_passed',
                    'calibration_source')}
                for camera in getattr(self.env, '_cameras', [])}
            self.context['calibration_provenance'] = acceptance
            self.messages[-1]['content'].append({'type':'text','text':json.dumps({
                'calibration_provenance':acceptance,
                'note':'Operator acceptance or transfer is not independent physical validation.'})})
            return result

        def _review_selected_pixel(self, report, feedback):
            return None

        def _get_astra_reviewer(self):
            raise RuntimeError('No hidden model clients in the hardware adapter')

        def close(self):
            try:
                if self.env is not None:
                    self.env.close()
            finally:
                self.events.close()

    return HardwareRuntime()
