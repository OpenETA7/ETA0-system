"""Native ETA0 Benchmark adapter for the robot04 dual-arm RGB-D backend."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from harness import Observation, QueryResult
from piper_bridge.feasibility import validate_dual
from piper_bridge.planning_context import PLANNING_RULES, constraint_packet, with_constraints

ACTION_PROMPT = '''You control two Piper arms. Return exactly one action per decision, as one JSON object or a single XML action.
XML-native checkpoints may use these forms (JSON is also accepted):
Move: <action stage="move" observation_id="CURRENT" coordinate_frame="arm_base"><effector name="left" position_mm="x y z" rotation_vector_deg="rx ry rz" gripper="hold"/><effector name="right" position_mm="x y z" rotation_vector_deg="rx ry rz" gripper="hold"/></action>
BBox: <action stage="bbox" observation_id="CURRENT" arm="left" camera="agentview" target="object and feature" bbox_xyxy_px="x0 y0 x1 y1"/>. Point: <action stage="maker_point" observation_id="CURRENT" arm="left" camera="agentview" point_xy_px="x y"/>. Finish: <action stage="finish" observation_id="CURRENT"/>.
Generation budget: reasoning and final output share a hard limit of 32768 tokens.
Use concise reasoning, normally at most 2048 tokens, and reserve at least 1024 tokens
for the final action JSON. Finish well before the hard limit; do not use the budget
as a target. Do not repeat the task, previous reasoning, or long speculative geometry
calculations. Use measured feedback and the supplied constraints to choose only the
next decision. If evidence is insufficient, make an allowed visual query rather than
speculating or guessing a physical action. Keep all safety and validation requirements.
Return one complete JSON or XML action promptly, with no prose or multiple actions.
Every action contains the current observation_id. Images use visible 512x512 pixels,
origin top-left; do not rotate/mirror pixels using calibration metadata.
Select an object with {"stage":"bbox","observation_id":"CURRENT","arm":"left",
"camera":"agentview","target":"object and grasp feature","bbox_xyxy_px":[x1,y1,x2,y2]}.
Then measure a point inside that box using {"stage":"maker_point","observation_id":"CURRENT",
"arm":"left","camera":"agentview","point_xy_px":[x,y]}. Cameras are agentview,
left_wrist and right_wrist. Wrist queries must match the arm. Each query uses its own
calibrated depth; invalid depth is not a measured surface. Read returned geometry.
Use bbox then maker_point for each assigned grasp object before approaching it;
use fresh wrist images and valid depth for contact alignment when available.
Move both arms with {"stage":"move","observation_id":"CURRENT","coordinate_frame":"arm_base",
"effectors":{"left":{"position_mm":[x,y,z],"rotation_vector_deg":[x,y,z],"gripper":"hold"},
"right":{"position_mm":[x,y,z],"rotation_vector_deg":[x,y,z],"gripper":"hold"}}}.
Gripper values are hold/open/close. Include both arms; hold an inactive arm at its
measured pose. Both poses are checked before dispatch. Follow the user's concurrency
and placement order. No automatic task-specific release or retreat is performed.
Finish using {"stage":"finish","observation_id":"CURRENT"}. Finish is a claim,
not verified hardware success; use fresh visual evidence and measured feedback.
''' + PLANNING_RULES


class PiperAdapter:
    QUERY_NOTICE = ''
    QUERY_STAGES = {'bbox', 'maker_point'}

    def __init__(self, *, source=None, config=None, output=None, task='', execute=False,
                 stop_file=None, runtime=None):
        self.instruction = task
        self.meta = {'backend':'piper'}
        self.stop_file = Path(stop_file) if stop_file else Path(output)/'STOP'
        if runtime is None:
            from .piper_runtime import load_runtime
            runtime = load_runtime(source, config, output, task, execute, self.stop_file)
        self.runtime = runtime
        self.started = self.closed = False
        self.observation = None
        self.validated = None
        self.feasibility = None
        self.corrected_selections = {}
        self.completion = {'status':'pending','success':None,'source':'physical_evidence_unconfirmed'}
        self.success_status = 'unconfirmed'
        self.action_prompt = ACTION_PROMPT

    def success(self):
        return False  # No native success oracle exists on this physical backend.

    def should_stop(self):
        return self.stop_file.exists()

    def observe(self):
        r = self.runtime
        if not self.started:
            if self.should_stop():
                raise RuntimeError('Stop requested before hardware initialization')
            r.start()
            self.started = True
        else:
            r.frame += 1
            r.observe()
        views = {k:Image.open(r.captures[k]['rgb_path']).convert('RGB')
                 for k in ('agentview','left_wrist','right_wrist')}
        constraints = constraint_packet(r.context, r.tool_offsets)
        self.observation = Observation(views['agentview'], views['left_wrist'], None,
            SimpleNamespace(observation_id=r.context['observation_id'], reference_frame='arm_base'),
            copy.deepcopy(r.context), additional_rgb={'right_wrist':views['right_wrist']},
            policy_content=copy.deepcopy(r.messages[-1]['content']), planning_constraints=constraints)
        self.validated = None
        return self.observation

    def write_observation(self, observation, folder, instruction):
        observation.external_rgb.save(folder/'external.png')
        observation.wrist_rgb.save(folder/'wrist_raw.png')
        for name, im in observation.additional_rgb.items():
            im.save(folder/(name+'.png'))
        context = dict(observation.state, task=instruction)
        return context, {'role':'user','content':copy.deepcopy(observation.policy_content)}

    def prepare_messages(self, messages):
        return with_constraints(messages, self.runtime.context, self.runtime.tool_offsets)

    def query(self, action, observation):
        if self.should_stop():
            raise RuntimeError('Stop requested before query')
        if action.get('observation_id') != observation.robot.observation_id:
            raise ValueError('stale observation')
        key = (action.get('observation_id'), action.get('arm'), action.get('camera'))
        if key in self.corrected_selections:
            raise ValueError('Supervisor already corrected this target; use the supplied overlay and measurement')
        r = self.runtime
        r.calls += 1
        before = len(r.messages)
        r._handle_target_selection(action)
        if (os.environ.get('ETA0_SELECTION_REVIEW') == '1'
                and action['stage'] == 'maker_point' and 'selections' not in action):
            from selection_supervision import wait_review
            receipt = wait_review(r.out, r.frame, r.calls,
                                  observation.robot.observation_id, str(self.stop_file))
            r.log('selection_supervisor_review', **receipt)
        parts = [part for message in r.messages[before:] for part in message['content']]
        return QueryResult(content=parts, feedback={'stage':action['stage'],
                           'observation_id':observation.robot.observation_id,'physical_dispatch':False})

    def apply_corrections(self, verdict, observation):
        """Apply upper pixels through the same calibrated tools; never issue motion."""
        from piper_supervision import validate_corrections
        corrections = validate_corrections(verdict, observation)
        if not verdict.get('trace_id'):
            raise ValueError('A persisted trace_id is required for direct corrections')
        if self.runtime.context['observation_id'] != observation.robot.observation_id:
            raise ValueError('Correction observation no longer current')
        r = self.runtime
        selection_before = copy.deepcopy(r._target_selection)
        anchors_before = copy.deepcopy(r._last_ego_target_base_mm)
        locks_before = dict(self.corrected_selections)
        parts, receipts = [], []
        try:
            # Ego corrections replace an erroneous anchor before wrist projection checks.
            for c in sorted(corrections, key=lambda x:x['camera'] != 'agentview'):
                common = {k:c[k] for k in ('observation_id','arm','camera')}
                key = (c['observation_id'],c['arm'],c['camera'])
                self.corrected_selections.pop(key, None)
                box = self.query(dict(common,stage='bbox',target=c['target'],
                                      bbox_xyxy_px=c['bbox_xyxy_px']),observation)
                point = self.query(dict(common,stage='maker_point',point_xy_px=c['point_xy_px']),observation)
                measured = r._target_selection.points_by_view.get((c['arm'],c['camera']))
                if not measured or measured.get('measurement',{}).get('geometry_valid') is not True:
                    raise ValueError('Corrected pixel has no valid calibrated depth; motion remains blocked')
                parts.extend(box.content + point.content)
                receipts.append(dict(selection=c, measurement=copy.deepcopy(measured),
                                     target_identity_verified=False))
                self.corrected_selections[key] = verdict['trace_id']
        except Exception:
            r._target_selection = selection_before
            r._last_ego_target_base_mm = anchors_before
            self.corrected_selections = locks_before
            raise
        receipt = dict(trace_id=verdict['trace_id'], observation_id=observation.robot.observation_id,
            status='applied', source='upper_visual_correction', physical_dispatch=False,
            selections=receipts, task_success_verified=False)
        parts.insert(0,{'type':'text','text':json.dumps({'applied_supervisor_correction':receipt})})
        self.validated = None
        r.log('supervisor_correction_applied', **receipt)
        return QueryResult(content=parts,feedback=receipt)

    def validate_action(self, action, observation):
        self.validated = None
        if self.should_stop():
            raise RuntimeError('Stop requested before validation')
        if action.get('stage') != 'move':
            raise ValueError('Piper supports move, bbox, maker_point and finish')
        if action.get('observation_id') != self.runtime.context['observation_id']:
            raise ValueError('stale observation')
        from dual_move import normalize, validate_stationary_gripper_commands
        normalize(action, observation.robot.observation_id, self.runtime.env._robot.arms, require_all_arms=True)
        validate_stationary_gripper_commands(action, self.runtime.context)
        reports = validate_dual(self.runtime, action)
        self.feasibility = copy.deepcopy(reports)
        self.runtime.log('cartesian_feasibility', reports=reports, physical_dispatch=False)
        if any(r['status'] != 'verified_pose_solution' for r in reports.values()):
            raise ValueError(json.dumps({'code':'PIPER_CARTESIAN_FEASIBILITY','arms':reports,
                                        'physical_dispatch':False}))
        self.validated = copy.deepcopy(action)

    def execute(self, action):
        if self.should_stop():
            raise RuntimeError('Stop requested before dispatch')
        if self.validated != action:
            raise RuntimeError('Action not validated or changed since validation')
        self.validated = None
        r = self.runtime
        if not r.args.execute:
            return {'execution_mode':'dry_run','physical_dispatch':False}
        from piper_coordinated import execute_move
        from piper_execution import TargetRejectedDuringMotion
        try:
            result = execute_move(action, r.context, r.env._robot.arms, r.tool_offsets,
                                  log=r.log, cancelled=self.should_stop)
        except TargetRejectedDuringMotion as exc:
            from .piper_recovery import recovered_feedback
            result = recovered_feedback(r, action, exc.diagnostics, self.feasibility,
                                        self.should_stop)
            r.log('target_rejection_feedback', **result)
            # Native harness records the interrupted dispatch, obtains a fresh
            # observation, then asks the policy again. No target is replayed.
            return result
        r.actions += 1
        return dict(result, physical_dispatch=True)

    def close(self):
        if not self.closed:
            self.closed = True
            self.runtime.close()
