"""Native adapter integration tests; no legacy policy loop or physical SDK."""
import json
import sys
import time
from types import SimpleNamespace

from PIL import Image
import pytest
from harness import run
from piper_run import run_native_request
from robot_adapters.piper import PiperAdapter


class TargetRejectedDuringMotion(RuntimeError):
    def __init__(self, diagnostic):
        self.diagnostics = diagnostic


def reply(action):
    return {'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':json.dumps(action)}}]}


class Runtime:
    def __init__(self, path):
        self.path=path
        self.frame=self.calls=self.actions=0
        self.starts=self.closes=0
        self.args=SimpleNamespace(execute=True)
        self.tool_offsets={'left':[0,0,.14],'right':[0,0,.15]}
        self.env=SimpleNamespace(_robot=SimpleNamespace(arms={'left':object(),'right':object()}))
        self.messages=[]
        self.logs=[]
    def start(self):
        self.starts+=1
        self.observe()
    def observe(self):
        self.context={'observation_id':f'o{self.frame}', 'joint_dual_mode':True,
            'arms':{a:{'joint_positions':[0,.5,-.5,0,.2,0],
                       'eef_pose_base':{'position_m':[.2,0,.3],'quaternion_wxyz':[1,0,0,0]}}
                    for a in ('left','right')}}
        self.captures={}
        for view in ('agentview','left_wrist','right_wrist'):
            p=self.path/(view+'.png');Image.new('RGB',(8,8)).save(p)
            self.captures[view]={'rgb_path':str(p)}
        self.messages.append({'role':'user','content':[{'type':'text','text':json.dumps(self.context)}]})
    def _handle_target_selection(self,action):
        self.messages.append({'role':'user','content':[{'type':'text','text':'calibrated query receipt'}]})
    def log(self,event,**kw):
        self.logs.append((event,kw))
    def close(self):
        self.closes+=1


@pytest.fixture
def adapter(tmp_path,monkeypatch):
    runtime=Runtime(tmp_path)
    monkeypatch.setitem(sys.modules,'dual_move',SimpleNamespace(
        normalize=lambda *a,**kw:None,validate_stationary_gripper_commands=lambda *a:None))
    monkeypatch.setattr('robot_adapters.piper.validate_dual',lambda *a:{
        arm:{'status':'verified_pose_solution'} for arm in ('left','right')})
    monkeypatch.setitem(sys.modules,'piper_coordinated',SimpleNamespace(
        execute_move=lambda *a,**kw:{'arms':{'left':{},'right':{}}}))
    monkeypatch.setitem(sys.modules,'piper_execution',SimpleNamespace(
        TargetRejectedDuringMotion=TargetRejectedDuringMotion))
    return PiperAdapter(task='move objects',output=tmp_path/'hardware',runtime=runtime,
                        stop_file=tmp_path/'STOP')


def test_native_request_continues_same_adapter_after_budget(adapter,tmp_path):
    observed=[];upper_frames=[]
    def upper(messages,**kwargs):
        upper_frames.append(messages[-1]['content'])
        return reply({'instruction':'Move objects using current measured poses.'})
    def factory(budget,number):
        def policy(messages):
            packet=json.loads(messages[-1]['content'][0]['text'])
            observed.append(packet['observation_id'])
            return reply({'stage':'move' if number==1 else 'finish',
                          'observation_id':packet['observation_id']})
        return policy
    result=run_native_request(adapter,factory,task='move objects',output=tmp_path/'request',
                              max_calls=1,max_actions=2,max_attempts=2,chat=upper,rewrite=True)
    assert result['reason']=='model_finish'
    assert len(result['attempts'])==2
    assert result['attempts'][0]['reason']=='call_budget'
    assert adapter.runtime.starts==1
    assert observed==['o0','o1']
    assert len(upper_frames)==2
    assert all(sum(p['type']=='image_url' for p in parts)==3 for parts in upper_frames)
    assert result['success'] is False
    assert adapter.runtime.actions==1
    adapter.close();adapter.close()
    assert adapter.runtime.closes==1


def test_invalid_pose_never_dispatches_either_arm(adapter,tmp_path,monkeypatch):
    monkeypatch.setattr('robot_adapters.piper.validate_dual',lambda *a:{
        'left':{'status':'pose_not_verified'},'right':{'status':'verified_pose_solution'}})
    calls=[]
    monkeypatch.setattr(sys.modules['piper_coordinated'],'execute_move',lambda *a,**kw:calls.append(a))
    result=run(adapter,lambda m:reply({'stage':'move','observation_id':'o0'}),
        instruction='move objects',action_prompt=adapter.action_prompt,output_dir=tmp_path/'invalid',
        max_calls=1,observation_writer=adapter.write_observation,query_backend=adapter)
    assert result['rejections']==1 and result['actions']==0
    assert calls==[]


def test_physical_failure_is_not_retried_as_validation(adapter,tmp_path,monkeypatch):
    def fail(*a,**kw):
        raise RuntimeError('controller failure after dispatch')
    monkeypatch.setattr(sys.modules['piper_coordinated'],'execute_move',fail)
    with pytest.raises(RuntimeError,match='after dispatch'):
        run_native_request(adapter,lambda b,n:lambda m:reply({'stage':'move','observation_id':'o0'}),
            task='move objects',output=tmp_path/'failed',max_attempts=2)
    assert adapter.runtime.starts==1 and adapter.runtime.frame==0


def test_query_receipt_uses_native_loop_without_motion(adapter,tmp_path):
    actions=iter([{'stage':'bbox','observation_id':'o0'}, {'stage':'finish','observation_id':'o0'}])
    result=run(adapter,lambda m:reply(next(actions)),instruction='move objects',
        action_prompt=adapter.action_prompt,output_dir=tmp_path/'query',
        observation_writer=adapter.write_observation,query_backend=adapter)
    assert result['queries']==1 and result['actions']==0 and result['success'] is False
    assert json.loads((tmp_path/'query/observation-000/query-01.json').read_text())[0]['text']=='calibrated query receipt'


def test_stop_before_start_does_not_initialize_hardware(adapter):
    adapter.stop_file.touch()
    with pytest.raises(RuntimeError,match='before hardware'):
        adapter.observe()
    assert adapter.runtime.starts==0


def recovery_fixture(adapter, monkeypatch, *, bad=None):
    def ready(arm):
        if bad == 'stale':
            raise RuntimeError('Piper feedback is stale')
        stamp = 1 if bad == 'frozen' else time.time()
        return SimpleNamespace(joint_positions=[0,.5,-.5,0,.2,0], metadata={
            'motion_status': 1 if bad == 'moving' else 0,
            'feedback_timestamps':dict.fromkeys(('joint','end_pose','status'), stamp)})
    monkeypatch.setattr(sys.modules['piper_execution'], 'ready', ready, raising=False)
    monkeypatch.setattr(sys.modules['piper_execution'], 'tcp_pose',
        lambda s,o: {'position_m':[.2,0,.3],'quaternion_wxyz':[1,0,0,0]}, raising=False)
    return {'code':'PIPER_TARGET_REJECTED','physical_dispatch':True,
        'arms':{'left':{'recovery':{'success':bad != 'failed_recovery','power_reset':False,
            'status_before':{'last_cartesian_dispatch':{
                'sdk_target':[301402,-336894,152304,-156128,89981,156128]}}}}},
        'successful_arms':{'right':{'stationary_hold_skipped':True,'gripper':'hold'}}}


def test_recovered_rejection_reaches_policy_with_fresh_observation(adapter,tmp_path,monkeypatch):
    diagnostic = recovery_fixture(adapter,monkeypatch)
    commands=[]; observations=[]
    def execute(action,*a,**kw):
        commands.append(action)
        if len(commands)==1:
            raise TargetRejectedDuringMotion(diagnostic)
        return {'left':{'gripper':'hold'},'right':{'gripper':'hold'}}
    monkeypatch.setattr(sys.modules['piper_coordinated'],'execute_move',execute)
    def factory(budget,number):
        assert number == 1  # recovered within the same native attempt
        def policy(messages):
            packet=json.loads(messages[-1]['content'][0]['text'])
            observations.append(packet['observation_id'])
            if len(observations)==2:
                receipts=[json.loads(p['text']) for m in messages for p in m['content']
                          if isinstance(p,dict) and p.get('type')=='text'
                          and p['text'].startswith('{"execution":')]
                feedback=receipts[-1]['execution']
                assert feedback['physical_dispatch'] and not feedback['action_completed']
                assert feedback['successful_arms']==diagnostic['successful_arms']
                assert feedback['rejected_arms']['left']['endpoint_diagnostic']['status']=='model_endpoint_has_solution'
                assert feedback['measured_arms']['left']['standstill_verified']
                assert packet['observation_id']=='o1'
            return reply({'stage':'finish' if len(observations)==3 else 'move',
                          'observation_id':packet['observation_id']})
        return policy
    result=run_native_request(adapter,factory,task='move objects',output=tmp_path/'recovered',
                             max_calls=3,max_actions=3,max_attempts=2)
    assert result['reason']=='model_finish'
    assert observations==['o0','o1','o2'] and len(commands)==2
    assert adapter.runtime.actions==1  # one completed, one interrupted dispatch
    assert adapter.runtime.starts==1


@pytest.mark.parametrize('bad',['stale','frozen','moving','failed_recovery','cancelled'])
def test_unverified_recovery_never_continues(adapter,tmp_path,monkeypatch,bad):
    diagnostic=recovery_fixture(adapter,monkeypatch,bad=bad)
    commands=[]
    def execute(*a,**kw):
        commands.append(a)
        if bad=='cancelled':adapter.stop_file.touch()
        raise TargetRejectedDuringMotion(diagnostic)
    monkeypatch.setattr(sys.modules['piper_coordinated'],'execute_move',execute)
    with pytest.raises(RuntimeError):
        run_native_request(adapter,lambda b,n:lambda m:reply({'stage':'move','observation_id':'o0'}),
            task='move objects',output=tmp_path/('failed-'+bad),max_attempts=2)
    assert len(commands)==1 and adapter.runtime.frame==0
