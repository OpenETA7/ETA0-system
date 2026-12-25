import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from robodojo_dual import transfer as t
from robodojo_dual.stack_step import compile_stack_step
from robodojo_dual.supervisor import EpisodePlan, Subgoal


def scene():
    poses = {k: t.top_down_pose(0., [x,0,872]) for k,x in [('left',-220),('right',220)]}
    obs = NS(state=dict(tcp_poses=poses,gripper_open=dict(left=True,right=True)))
    pick = dict(target_face=dict(top_center_mm=[-190,0,810]),recommended_grasp_z_mm=786,
                clearance_mm=872,axis_deg=0,offset_mm=[50,0])
    drop = dict(target_face=dict(top_center_mm=[200,0,846]),recommended_release_z_mm=874)
    return obs,pick,drop


def test_opposite_arm_and_lock():
    obs,p,d = scene()
    def check(role,poses):
        return len(poses) if role=='right' else len(poses)-1
    args = NS(reachable_prefix=check),obs,{},t.geo.BOX,764,p,d,'left'
    probes=[]
    route=t.choose_route(*args,False,probes)
    assert route.first.role=='right' and not route.recipient
    assert t.choose_route(*args,True,[]) is None
    json.dumps(probes)


def test_relay_requires_both_legs(monkeypatch):
    obs,p,d=scene()
    def check(role,poses):
        return sum(1 for pose in poses if (1 if role=='left' else -1)*pose[0,3]<.1)
    site=t.Face((0.,0.),764.,0.,(320,280),200)
    monkeypatch.setattr(t,'vacant_sites',lambda *args:[site])
    monkeypatch.setattr(t.geo,'reproject',lambda *args:[320,280])
    obs.external_rgb=NS(size=(640,480))
    args=NS(reachable_prefix=check),obs,{},t.geo.BOX,764,p,d,'left',False,[]
    route=t.choose_route(*args)
    assert route.first.role=='left' and route.recipient.role=='right'
    plan=EpisodePlan([Subgoal('pick','','','left'),Subgoal('put','','','left','transport_and_place')])
    plan.single_arm_lock='left'
    with pytest.raises(ValueError):
        t.assign_route(plan,route)
    plan.single_arm_lock=None
    t.assign_route(plan,route)
    assert [s.assigned_arm for s in plan.subgoals]==['left','left','right','right']
    assert plan.advance().id=='relay_put_pick'
    assert plan.advance().id=='relay_get_pick'
    assert plan.advance().id=='put'
    obs.state['gripper_open']['right']=False
    assert t.choose_route(*args) is None


def test_compensate_and_recheck():
    obs,p,d=scene()
    a,b=t.Leg('left',0,904,0).bind(p,d)
    adjusted=t.compensate(b,a,dict(offset_mm=[51.5,2.8],rim_above_tcp_mm=-17.3,tilt_deg=24.8))
    assert adjusted['target_face']['top_center_mm']==[201.5,2.8,846]
    assert adjusted['recommended_release_z_mm']==916.3
    assert adjusted['clearance_mm']>=930.
    assert b['target_face']['top_center_mm']==[200,0,846]
    assert t.check_drop(NS(reachable_prefix=lambda role,poses:len(poses)),obs,'left',a,adjusted)==4


def test_lift_precedes_transfer():
    obs,p,d=scene()
    obs.state['gripper_open']['left']=False
    target=dict(stage='place_step',role='left',point_xy_px=[25,26],target_tcp_mm=[180,0,830],
                clearance_mm=921.,cruise_mm=921.,top_z_mm=810)
    act=dict(stage='place_step',role='left',observation_id='1',pixel=[25,26])
    move,_=compile_stack_step(act,target,obs.state,True,35)
    assert move['delta_mm']==[0.,0.,49.] and move['gripper']=='hold'
    obs.state['tcp_poses']['left'][2,3]=.921
    move,_=compile_stack_step(act,target,obs.state,True,35)
    assert np.linalg.norm(move['delta_mm'])==42.
    with pytest.raises(ValueError):
        compile_stack_step(act,target,obs.state,False,35)


def test_measured_rim_handles_tilt_and_occlusion(monkeypatch):
    obs, item, _ = scene()
    # A ring tilted by 25 degrees, touching the left hand on its high side.
    item["offset_mm"]=[-54.,0.]
    angle=np.deg2rad(25.)
    y,x=np.mgrid[-80:81,-80:81]
    surface=np.stack([-169+x*np.cos(angle),y,856-x*np.sin(angle)],axis=-1)
    color=np.zeros_like(surface,dtype=np.uint8)
    color[x*x+y*y<=60**2]=200
    obs.external_rgb=color
    monkeypatch.setattr(t.geo,"reproject",lambda *args:[80,80])
    monkeypatch.setattr(t.geo,"window",lambda *args:(surface,x+80,y+80))
    result=t.held_rim(obs,"left",item,764.)
    assert result["tilt_deg"]==pytest.approx(25,abs=.5)
    assert result["offset_mm"]==pytest.approx([-51.,0.],abs=1.)
    assert result["rim_above_tcp_mm"]==pytest.approx(-16.,abs=1.)
    color[y<45]=0
    assert t.held_rim(obs,"left",item,764.) is None


def test_alternate_row_rechecks_complete_route():
    obs,p,d=scene()
    d['landing_options']=[([200,-35,846],[111,222])]
    def near_only(role,poses):
        return len(poses) if poses[-1][1,3]<-.03 else len(poses)-2
    probes=[]
    leg=t.feasible_leg(near_only,obs.state,'left',p,d,t.geo.BOX,probes)
    assert probes[-1]['stage']=='alternate_row'
    _,placed=leg.bind(p,d)
    assert placed['target_face']['top_pixel']==[111,222]
    assert t.point(placed,True).tolist()==[200.,-35.,874.]
    probes=[]
    assert t.feasible_leg(lambda *a:0,obs.state,'left',p,d,t.geo.BOX,probes) is None
    assert all(a['stage']=='direct' for a in probes)


def test_upright_bottle_applies_screened_approach():
    obs,p,d=scene()
    p.update(upright=True,clearance_mm=1050.,recommended_grasp_z_mm=955.)
    p['target_face']['top_center_mm'][2]=1002.
    def reach(role,poses):
        return len(poses) if poses[0][2,3]<1.04 and abs(poses[0][0,0])<.1 else 0
    leg=t.feasible_leg(reach,obs.state,'left',p,d,t.geo.BIN,[])
    pick,_=leg.bind(p,d)
    assert pick['clearance_mm']==1029.
    assert abs(pick['jaw_yaw_deg'])==90.


def test_retry_once_after_reaching_cruise_height():
    from robodojo_dual.controller import DualSystemRunner
    obs,p,d=scene()
    sg=Subgoal('place','','','left','transport_and_place')
    _,d=t.Leg('left',0,925,0).bind(p,d)
    d['source']='opening_rgbd'
    d['target_face']['top_pixel']=[200,150]
    calls=[]
    def measure(obs,sg,role,original):
        calls.append(original)
        return dict(original,recommended_release_z_mm=894.)
    runner=NS(plan=EpisodePlan([sg]),transfer=True,transfer_clear=None,
              transfer_drops={'place':d},pending_rim='place',shared_stack=False,
              grounded_anchor=d,config=NS(low_reach_approach=False),_measured_drop=measure)
    obs.state['gripper_open']['left']=False
    assert DualSystemRunner._block_target(runner,obs)['target_tcp_mm'][2]==874.
    assert not calls
    obs.state['tcp_poses']['left'][2,3]=.924
    for _ in range(2):
        assert DualSystemRunner._block_target(runner,obs)['target_tcp_mm'][2]==894.
    assert calls==[d]


@pytest.mark.parametrize("side",[-1,1])
def test_near_arc_preserves_both_centers_and_arm(side,monkeypatch):
    obs,p,d=scene()
    obs.external_rgb=NS(size=(640,480))
    monkeypatch.setattr(t.geo,"reproject",lambda obs,point:[302,211])
    p.update(offset_mm=[side*60,0])
    options=list(t.alternate_rim_grasps(obs,p,d))
    assert len(options)==3
    for pick,drop in options:
        assert pick['offset_mm'][1]<0 and side*pick['offset_mm'][0]>0
        assert np.linalg.norm(pick['offset_mm'])==pytest.approx(60.,abs=.1)
        for original,shifted,placing in [(p,pick,False),(d,drop,True)]:
            np.testing.assert_allclose(t.point(shifted,placing)[:2]-pick['offset_mm'],
                                       t.point(original,placing)[:2]-p['offset_mm'],atol=.1)
        assert np.sign(pick["axis_deg"])==-side
    assert d["target_face"]["top_center_mm"]==[200,0,846]


def test_reacquire_after_verified_miss_waits_for_open_hand():
    from robodojo_dual.controller import DualSystemRunner
    obs,p,_=scene()
    p.update(source='rim_rgbd')
    p['target_face']['top_pixel']=[200,210]
    obs.state['gripper_open']['left']=False
    calls=[]
    def ground(obs,sg):
        calls.append(sg.id)
        runner.grounded_anchor=p
    runner=NS(plan=EpisodePlan([Subgoal('pick','','','left')]),transfer=True,
              recheck_after_open=('pick','left'),pending_rim=None,transfer_clear=None,
              shared_stack=False,config=NS(low_reach_approach=False),_ground_stack=ground,
              _log_event=lambda *args,**kwargs:None)
    assert DualSystemRunner._block_target(runner,obs) is None
    assert not calls
    obs.state['gripper_open']['left']=True
    for _ in range(2):
        assert DualSystemRunner._block_target(runner,obs)['stage']=='pick_step'
    assert calls==['pick']


def test_bin_history_keeps_correct_release_without_leaking_across_hands_or_items():
    obs,_,_=scene()
    sg=Subgoal('bin','','','left','transport_and_place')
    obs.external_rgb=np.array([1])
    obs.state['gripper_open']['left']=False
    h=t.BinReleaseHistory()
    dest=(np.array([-210.,0.]),764.,21)
    h.observe(sg,'left',dest,obs,np.array([2]),True)
    obs.external_rgb[0]=3
    obs.state['tcp_poses']['left'][0,3]=-.35
    h.observe(sg,'left',dest,obs,np.array([4]),True)
    obs.external_rgb[0]=5
    obs.state['gripper_open']['left']=True
    h.observe(sg,'left',dest,obs,np.array([6]),False)
    assert h.take(sg,'right') is None
    assert [int(im[0]) for _,im in h.take(sg,'left')]==[1,3,4]
    assert h.take(sg,'left') is None
    obs.state['gripper_open']['left']=False
    h.observe(sg,'left',dest,obs,np.array([7]),True)
    sg.id='relay_put_2'
    h.observe(sg,'left',dest,obs,np.array([8]),True)
    assert h.take(sg,'left') is None


def test_held_load_tracks_ik_height_before_unreachable_high_traverse():
    obs,p,d=scene()
    obs.state["gripper_open"]["left"]=False
    tcp=obs.state["tcp_poses"]["left"]
    target=dict(stage='pick_step',role='left',point_xy_px=[294,219],target_tcp_mm=[-53,-78,790.5],
                clearance_mm=872.,cruise_mm=841.5,top_z_mm=816.6,follow_cruise=True)
    act=dict(stage='pick_step',role='left',observation_id='1',pixel=[294,219])
    tcp[:3,3]=[-.053,-.078,.792]
    move,mode=compile_stack_step(act,target,obs.state,True,40)
    assert mode=="lift_checked" and move['delta_mm']==[0.,0.,49.5]
    target.update(stage='place_step',target_tcp_mm=[-577.5,-55.4,816.5],clearance_mm=841.5)
    act['stage']='place_step'
    tcp[2,3]=.868
    move,mode=compile_stack_step(act,target,obs.state,True,40)
    assert mode=="settle_for_transit" and move["delta_mm"]==[0.,0.,-26.5]
    assert move["gripper"]=="hold"
    tcp[2,3]=.8415
    move,mode=compile_stack_step(act,target,obs.state,True,40)
    assert mode=="align" and move["delta_mm"][2]==0.


def test_rotated_empty_box_excludes_nearby_loose_object():
    y,x=np.mgrid[-220:101:2,-120:121:2]
    z=np.full(x.shape,767.)
    z[(abs(x)<=98)&(abs(y)<=86)&((abs(x)>=94)|(abs(y)>=82))]=865.
    z[y<-135]=835.
    theta=np.deg2rad(-12)
    axes=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    cloud=np.dstack([np.stack([x,y],axis=-1)@axes.T,z])
    fitted,lo,hi=t.fit_box_rim(cloud,867.,764.)
    np.testing.assert_allclose(fitted,axes,atol=.02)
    np.testing.assert_allclose(hi-lo,[196.,172.],atol=3.)
    cloud[(abs(x)<25)&(abs(y)<20),2]=805.
    assert t.fit_box_rim(cloud,867.,764.) is None


def test_follow_cruise_only_for_low_body_transfers():
    _,pick,drop=scene()
    for source,height,expected in [('body_rgbd',841.5,True),('body_rgbd',923.,False),
                                    ('rim_rgbd',841.5,False)]:
        a,b=t.Leg('left',0,height,0).bind(dict(pick,source=source),drop)
        assert a.get("follow_cruise",False)==b.get("follow_cruise",False)==expected


def test_large_sag_requires_two_consistent_frames_and_full_ik(monkeypatch):
    from robodojo_dual.controller import DualSystemRunner
    first=dict(offset_mm=[60.2,.7],rim_above_tcp_mm=-45.,tilt_deg=42.2)
    second=dict(offset_mm=[61.7,1.9],rim_above_tcp_mm=-43.4,tilt_deg=40.)
    assert t.consistent_sag(first,second)
    assert not t.consistent_sag(first,dict(second,offset_mm=[38.,1.]))
    assert not t.consistent_sag(first,dict(second,tilt_deg=22.))
    obs,item,drop=scene()
    item.update(offset_mm=[71.5,0],jaw_yaw_deg=-180.)
    drop.update(recommended_release_z_mm=875.8,cruise_mm=944.8,clearance_mm=944.8)
    runner=NS(container_task=t.geo.BOWL,container_item=item,stack_table=764.,
              pending_sag=None,benchmark=NS(),_log_event=lambda *a,**kw:None)
    frames=iter((first,second,second))
    monkeypatch.setattr(t,'held_rim',lambda *args:next(frames))
    monkeypatch.setattr(t.geo,'reproject',lambda *args:[330,241])
    calls=[]
    def screen(*args):
        calls.append(args[-1]["cruise_mm"])
        return 4 if len(calls)==2 else 1
    monkeypatch.setattr(t,'check_drop',screen)
    def run():
        return DualSystemRunner._measured_drop(runner,obs,NS(id="place"),"right",drop)
    assert run() is drop and not calls
    adjusted=run()
    assert adjusted['recommended_release_z_mm']==944.2
    assert calls==[958.2,949.2]
    assert run() is drop


@pytest.mark.parametrize("task,required",[
    ("fold_clothes",True),("play_stacking_toy",True),("pour_by_language",True),
    ("solve_equation",True),("pour_liquid_into_cup",False),("insert_key",False)])
def test_public_return_prompt_matches_task(task,required):
    from robodojo_dual.protocol import lower_system_prompt
    prompt=lower_system_prompt(f"{task}--arm3_event_dual_reset--s1",lower_protocol="json")
    assert ("RETURN-TO-ORIGIN REQUIREMENT:" in prompt)==required


def test_branch_discontinuity_is_not_wrapped():
    from robodojo_dual.adapter import continuous_ik_step
    q = [-.002, 1.932, 1.865, -1.37, -.019, 3.071]
    assert not continuous_ik_step(q, [3.164, -5.274, -2.611, 1.911, -6.27, -.003])
    assert not continuous_ik_step(q, q[:5]+[q[-1]-2*np.pi])
    assert continuous_ik_step(q, np.array(q)+.18)
    assert not continuous_ik_step(q, q[:5])
    assert not continuous_ik_step(q, q[:5]+[np.nan])


@pytest.mark.parametrize("guard,index,chain", [(True,0,True),(True,1,True),(True,1,False),(False,1,True)])
def test_branch_switch_never_partially_dispatches(monkeypatch,guard,index,chain):
    from robodojo_dual import adapter as ad
    c=object.__new__(ad.MultiRoomRoboDojoCoordinator)
    c.cfg=ad.SubstepConfig(guard_ik_continuity=guard,chain_ik_seed=chain)
    c.active_role={}
    pose=np.eye(4)
    pose[2,3]=.9
    c.get_current_tcp_poses=lambda i: {"left":pose}
    c.get_current_joints=lambda i: {"left":[0.]*6,"right":[0.]*6}
    c.gripper_val={0:{"left":0.,"right":1.}}
    c.tcp_to_link=lambda t:t
    c.arm_keys={"left":"l","right":"r"}
    c.grip_keys={"left":"lg","right":"rg"}
    c.env=None
    c.target_robots={"left":None}
    values=iter([.1]*index+[6.29]*10)
    monkeypatch.setattr(ad,"_solve_ik_with_seed",lambda *a,**kw:dict(status="Success",joint_value=[next(values)]+[0.]*5))
    steps,err=c._compile_room_substeps(0,dict(stage="move_to",role="left",delta_mm=[42.,0.,0.],
                                          rotation_vector_deg=[0.]*3,gripper="open"))
    if guard:
        assert not steps and err=="ik_discontinuous_solution"
        assert c.gripper_val[0]["left"]==0.
    else:
        assert steps and err is None and steps[-1]["lg"]==[1.]


def test_branch_switch_recovery():
    from robodojo_dual.refinement import NoProgress
    failed={"steps":[{"receipt":{"stop":{"reason":"ik_discontinuous_solution"},"substeps_executed":0}}]}
    detector=NoProgress()
    assert not detector.record(failed)
    assert detector.record(failed)


@pytest.mark.parametrize("guard,prefix", [(True, 1), (False, 2)])
def test_transfer_route_checks_chained_seed_without_moving(monkeypatch, guard, prefix):
    from robodojo_dual import adapter as ad
    start = [.1] * 6
    first = [.3] * 6
    # Both waypoints are finite. The second switches branch relative to the
    # first accepted solution, even though it is closer to the initial pose.
    proposed = iter([first, [-2.9] * 6])
    seeds = []

    def solve(env, **kwargs):
        seeds.append(kwargs["seed_qpos"])
        return {"status": "Success", "joint_value": next(proposed)}

    monkeypatch.setattr(ad, "_solve_ik_with_seed", solve)
    coord = NS(env=None, target_robots={"right": None},
               get_current_joints=lambda i: {"right": start}, tcp_to_link=lambda t: t,
               cfg=ad.SubstepConfig(guard_ik_continuity=guard))
    harness = NS(coord=coord, env_idx=0)
    assert ad.RoboDojoEvalEnvAdapter.reachable_prefix(harness, "right", [np.eye(4)] * 2) == prefix
    assert seeds == [start, first]
