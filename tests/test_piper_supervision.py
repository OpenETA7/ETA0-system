import json
import time

import pytest
from eta0_run import ChatEndpoint
from executor_led import EpisodeBudget
from piper_run import EXECUTOR_MODEL, UPPER_MODEL, XML_EXECUTOR_MODEL, validate_model_roles
from piper_supervision import PeriodicSupervisor, review_records
from test_harness import Robot, invoke, response


@pytest.mark.parametrize('lower,upper', [('deepseek-v4.1-flash-1017', UPPER_MODEL),
                                        (EXECUTOR_MODEL, 'gpt-6-astra')])
def test_wrong_roles_rejected(lower, upper):
    with pytest.raises(ValueError):
        validate_model_roles({'model': lower}, {'model': upper})


def test_xml_native_executor_checkpoint_is_an_approved_lower_model():
    validate_model_roles({'model':XML_EXECUTOR_MODEL})


def test_response_identity_enforced(monkeypatch):
    client = ChatEndpoint('http://localhost/v1', EXECUTOR_MODEL, None,
                          time.monotonic()+10, allowed_models=[EXECUTOR_MODEL])
    monkeypatch.setattr(client, 'post', lambda *args: {'model':UPPER_MODEL})
    with pytest.raises(ValueError, match='allowlist'):
        client.chat([])


def test_review_after_five_outcomes_before_sixth_request(tmp_path):
    robot = Robot(target=20)
    observed = []
    def review(turn, events, observation):
        observed.append(turn)
        assert robot.steps == turn
        assert sum(e['event']=='execution' for e in events) == 5
        assert observation.state['steps'] == turn
        return {'decision':'correct','feedback':'Check the sleeve before another grasp.'}
    def policy(messages):
        if robot.steps == 5:
            assert 'Check the sleeve' in json.dumps(messages)
        return response(oid=f'frame-{robot.steps}')
    result=invoke(tmp_path,robot,policy,max_calls=10,periodic_review=review,review_every=5)
    assert observed == [5,10]
    assert result['calls']==10 and result['periodic_review_calls']==2


def test_supervisor_stop_prevents_next_action(tmp_path):
    robot=Robot(target=20)
    result=invoke(tmp_path,robot,lambda m:response(oid=f'frame-{robot.steps}'),
                  periodic_review=lambda *args: {'decision':'stop','feedback':'Observed collision.'},
                  review_every=5)
    assert result['reason']=='supervisor_stop' and robot.steps==5


def test_incomplete_review_stops_before_next_motion(tmp_path):
    robot=Robot(target=20)
    budget=EpisodeBudget(100,10)
    reviewer=PeriodicSupervisor(lambda *a,**kw:response(finish='length'),budget,'test')
    with pytest.raises(RuntimeError,match='incomplete'):
        invoke(tmp_path,robot,lambda m:response(oid=f'frame-{robot.steps}'),
               periodic_review=reviewer,review_every=5)
    assert robot.steps==5


def test_incomplete_supervision_retries_compact_without_replaying_partial_reply(tmp_path):
    budget=EpisodeBudget(100,20)
    calls=[]
    incomplete={'choices':[{'finish_reason':'length','message':{
        'content':'partial verdict secret','reasoning_content':'partial reasoning secret'}}]}
    verdict={'decision':'continue','feedback':'Continue cautiously.','corrections':[]}
    complete={'model':UPPER_MODEL,'choices':[{'finish_reason':'stop','message':{
        'content':json.dumps(verdict)}}]}
    def chat(messages,**kwargs):
        calls.append((messages,kwargs))
        return incomplete if len(calls)==1 else complete
    reviewer=PeriodicSupervisor(chat,budget,'test',trace_dir=tmp_path/'trace')
    obs=Robot().observe()
    result=reviewer(5,[],obs)
    assert result['decision']=='continue' and len(calls)==2
    assert calls[0][1]['max_tokens']==8192
    assert calls[1][1]['max_tokens']==2048
    assert calls[1][1]['chat_template_kwargs']=={'enable_thinking':False}
    retry=json.dumps(calls[1][0])
    assert 'partial verdict secret' not in retry and 'partial reasoning secret' not in retry
    assert (tmp_path/'trace/turn-0005/response-attempt-02.json').exists()


def test_upper_receives_records_without_unfinished_reasoning():
    r=response(finish='length')
    r['choices'][0]['message']['reasoning_content']='unfinished secret reasoning'
    records=review_records([{'event':'response','response':r}])
    assert records[0]['finish_reason']=='length'
    assert 'unfinished secret reasoning' not in json.dumps(records)


def test_supervisor_returns_direct_pixel_correction_for_current_observation():
    from harness import Observation
    from PIL import Image
    from types import SimpleNamespace
    from piper_supervision import validate_corrections
    obs=Observation(Image.new('RGB',(512,512)),Image.new('RGB',(512,512)),None,
        SimpleNamespace(observation_id='current',reference_frame='arm_base'),{},
        additional_rgb={'right_wrist':Image.new('RGB',(512,512))})
    correction={'observation_id':'current','arm':'left','camera':'agentview',
        'target':'round drawer knob','bbox_xyxy_px':[150,250,190,290],
        'point_xy_px':[170,270],'evidence':'circular protrusion centered on upper drawer front'}
    assert validate_corrections({'decision':'correct','corrections':[correction]},obs)==[correction]
    for changes in ({'observation_id':'stale'}, {'point_xy_px':[200,270]},
                    {'camera':'right_wrist'}):
        bad=dict(correction,**changes)
        with pytest.raises(ValueError):validate_corrections({'decision':'correct','corrections':[bad]},obs)


def test_correction_trace_keeps_views_and_links_followup(tmp_path):
    from correction_trace import CorrectionTrace
    from harness import Observation
    from PIL import Image
    from types import SimpleNamespace
    trace=CorrectionTrace(tmp_path/'corrections')
    obs=Observation(Image.new('RGB',(4,4)),Image.new('RGB',(4,4)),None,
        SimpleNamespace(observation_id='frame-1'),{'joint_state':'measured'},
        additional_rgb={'right_wrist':Image.new('RGB',(4,4))})
    tid=trace.begin(5,obs,[{'role':'system','content':'review'}],[], 'task')
    trace.response({'model':'deepseek-v4.1-flash-1017'})
    trace.record_event({'event':'correction_applied','physical_dispatch':False})
    trace.finish({'reason':'action_budget'})
    folder=tmp_path/'corrections/turn-0005'
    data=json.loads((folder/'input.json').read_text())
    assert tid==data['trace_id'] and data['previous_trace'] is None
    assert set(data['images'])=={'agentview','left_wrist','right_wrist'}
    assert json.loads((folder/'response.json').read_text())['model']=='deepseek-v4.1-flash-1017'
    assert 'unverified_candidate' in (folder/'followup.jsonl').read_text()


def test_applied_correction_is_injected_and_must_be_acknowledged(tmp_path):
    from harness import QueryResult
    class CorrectableRobot(Robot):
        pass
    r=CorrectableRobot(target=20)
    r.apply_corrections=lambda verdict,obs:QueryResult(content=[{'type':'text','text':'measured XYZ 10 20 30'}],
        feedback={'status':'applied','physical_dispatch':False})
    def review(turn,events,obs):
        return {'decision':'correct','feedback':'Use corrected measurement',
                'trace_id':'attempt-01/turn-0005','corrections':[{'observation_id':'frame-5'}]}
    def policy(messages):
        if r.steps==5:
            assert '10 20 30' in json.dumps(messages)
            return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({
                'stage':'move','observation_id':'frame-5',
                'correction_ids':['attempt-01/turn-0005']})}}]}
        return response(oid=f'frame-{r.steps}')
    result=invoke(tmp_path,r,policy,max_calls=6,periodic_review=review,review_every=5)
    assert result['actions']==6


def test_missing_correction_ack_is_rejected_before_motion(tmp_path):
    from harness import QueryResult
    class CorrectableRobot(Robot):
        pass
    r=CorrectableRobot(target=20)
    r.apply_corrections=lambda verdict,obs:QueryResult(content=[{'type':'text','text':'measurement'}],
        feedback={'status':'applied','physical_dispatch':False})
    def review(turn,events,obs):return {'decision':'correct','feedback':'Use it','trace_id':'trace-1','corrections':[{'observation_id':'frame-5'}]}
    result=invoke(tmp_path,r,lambda m:response(oid=f'frame-{r.steps}'),max_calls=6,
                  periodic_review=review,review_every=5)
    assert result['actions']==5 and result['rejections']==1 and r.steps==5
