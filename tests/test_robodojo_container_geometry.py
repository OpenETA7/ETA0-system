from types import SimpleNamespace as NS
import numpy as np
from PIL import Image
import pytest
from robodojo_dual import container_geometry as g


def scene(depth):
    cal = NS(T_reference_from_camera_optical=np.diag([1.,-1.,-1.,1.]),
             K_image_px=[[500.,0.,160.],[0.,500.,120.],[0.,0.,1.]],
             observation_id="obs",image_size_wh=(320,240),reference_frame="world")
    cal.T_reference_from_camera_optical[2,3]=1.264
    rgb=Image.new("RGB",cal.image_size_wh)
    return NS(external_rgb=rgb,robot=NS(observation_id="obs"),
              query_views={"external":NS(calibration=cal,image=rgb,depth=depth)})


def test_opening_plane_is_not_bin_floor():
    d=np.full((240,320),.50)
    d[70:170,12:119]=.85
    obs=scene(d)
    a=g.opening(obs,[65,120],764.,g.BIN)
    assert np.allclose(a[0],[-95,0])
    assert g.opening(obs,[210,110],764.,g.BIN) is None


def test_missing_depth_cannot_create_targets():
    obs=scene(np.full((240,320),np.nan))
    sg=NS(anchor_pixel_uv=[100,120],anchor_bbox_xyxy=None)
    for task in g.TASKS:
        assert g.opening(obs,sg.anchor_pixel_uv,764.,task) is None
        assert g.pickup(obs,sg,task,764.,"left") is None
    with pytest.raises(ValueError):
        g.ring(obs,[-10,12],764.)


def test_bowl_rim_offset_carried_through_placement():
    depth=np.full((240,320),.5)
    y,x=np.mgrid[:240,:320]
    for center in [85,235]:
        depth[np.abs(np.hypot(x-center,y-120)-49)<3]=.45
    obs=scene(depth)
    pick=g.pickup(obs,NS(anchor_pixel_uv=[85,120]),g.BOWL,764.,"left")
    assert pick["offset_mm"][0] < -34
    dest=g.opening(obs,[235,120],764.,g.BOWL)
    drop=g.place(obs,g.BOWL,dest,pick,764.)
    x,y,z=drop["target_face"]["top_center_mm"]
    assert np.allclose([x,y],dest[0]+pick["offset_mm"],atol=.15)
    assert drop["recommended_release_z_mm"]>z
    shown=g.annotated(obs,{"target_tcp_mm":[x,y,z],"jaw_yaw_deg":0})
    assert shown.getbbox() and not obs.external_rgb.getbbox()


def test_item_axis_is_transverse_and_wrist_occlusion_filtered():
    d=np.full((240,320),.5)
    d[100:140,65:245]=.445
    d[137:200,140:210]=.29
    sg=NS(anchor_pixel_uv=[155,120],anchor_bbox_xyxy=[65,100,238,180])
    a=g.pickup(scene(d),sg,g.BIN,764.,"right")
    assert abs(abs(a["axis_deg"])-90)<3.
    assert a["recommended_grasp_z_mm"]<800


def test_pack_end_direction_and_guarded_turn():
    from robodojo_dual.stack_step import compile_stack_step
    from robodojo_dual.grasp import top_down_pose
    obs = scene(np.full((240,320),.5))
    a = {"axis_deg":90.,"target_face":{"top_center_mm":[0.,0.,764.]}}
    assert g.packing_turn(obs,"LEFT_END=[110,120]",a)==0.
    assert abs(g.packing_turn(obs,"LEFT_END=[210,120]",a))==180.
    assert g.packing_turn(obs,"LEFT_END=[160,120]",a) is None
    target=dict(stage="place_step",role="right",point_xy_px=[160,120],target_tcp_mm=[0,0,875],
                top_z_mm=850.,clearance_mm=920.,release_yaw_deg=90.)
    action=dict(stage="place_step",role="right",observation_id="obs",pixel=[160,120])
    def motion(z):
        state={"tcp_poses":{"right":top_down_pose(0,[0,0,z])},"gripper_open":{"right":False}}
        return compile_stack_step(action,target,state,True,40)
    assert motion(875)[1]=="clear_to_turn"
    move,mode=motion(925)
    assert mode=="turn_load" and move["gripper"]=="hold" and move["rotation_vector_deg"]==[0,0,22]
