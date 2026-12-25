from types import SimpleNamespace as NS

import numpy as np
from PIL import Image

from robodojo_dual.stack_geometry import tabletop, support_at, compare_release


def scene(layers=1, x=80, obscure=False):
    # A synthetic top-down optical camera with a calibrated 1.5 m origin.
    z = np.full((120,160), 0.750)
    z[51:70, x-9:x+10] = 0.750 + layers*.035
    if obscure:
        z[50:74,x-15:x+15] = np.nan
    cal = NS(image_size_wh=(160,120), reference_frame="world", observation_id="o",
             K_image_px=[[400,0,80],[0,400,60],[0,0,1]],
             T_reference_from_camera_optical=[[1,0,0,0],[0,-1,0,0],[0,0,-1,1.5],[0,0,0,1]])
    return NS(robot=NS(observation_id="o"), query_views={"external":NS(
        image=Image.new("RGB",(160,120)),depth=1.5-z,calibration=cal)})


def test_support_and_lateral_offset():
    initial = scene()
    t = tabletop(initial)
    assert t == 750
    base = support_at(initial,(81,62),t)
    assert base.z == 785 and base.xy == (0.,0.)
    aligned = compare_release(scene(2), base, t)
    assert aligned["height_gain_mm"] == 35 and aligned["lateral_offset_mm"] < 1
    offset = compare_release(scene(2,x=89),base,t)
    assert 14 < offset["lateral_offset_mm"] < 17
    assert compare_release(initial,base,t) is None
    assert compare_release(scene(2,obscure=True),base,t) is None
    assert support_at(initial,(15,15),t) is None


def test_stack_pick_and_release_heights_differ():
    from robodojo_dual.stack_geometry import stack_anchor
    obs = scene()
    t = tabletop(obs)
    base = support_at(obs,(80,60),t)
    pickup = stack_anchor(base,t,"approach_and_grasp",None)
    place = stack_anchor(base,t,"transport_and_place",base.side)
    assert t+15 < pickup["recommended_grasp_z_mm"] < base.z
    assert "recommended_grasp_z_mm" not in place
    assert place["recommended_release_z_mm"] > base.z+base.side/2
    assert stack_anchor(base,t,"transport_and_place",None) is None


def test_remember_only_occluded_surface_not_empty_table():
    from robodojo_dual.stack_geometry import previous_support, resolve_face, top_from_comparison
    initial=scene()
    t=tabletop(initial)
    base=resolve_face(initial,(80,60),t)
    assert previous_support(scene(0),base,t) is None
    assert previous_support(scene(1),base,t) is None
    assert previous_support(scene(1,obscure=True),base,t) is None
    assert previous_support(scene(4),base,t)==base
    top=top_from_comparison(compare_release(scene(2),base,t))
    assert top.z==820 and top.xy==(0.,0.)


def test_wrist_can_recover_an_occluded_top_and_project_to_fixed_camera():
    from robodojo_dual.stack_geometry import wrist_release

    initial = scene()
    base = support_at(initial, (80, 60), tabletop(initial))
    obs = scene(2, obscure=True)
    assert wrist_release(obs, base, 35) is None
    obs.query_views["wrist"] = scene(2).query_views["external"]
    obs.query_views["external"].calibration.K_image_px[0][2] = 68
    m = wrist_release(obs, base, 35)
    assert m["source"] == "wrist_depth" and m["new_top"]["top_pixel"] == [68, 60]
    assert m["height_gain_mm"] == 35 and m["lateral_offset_mm"] < 1


def test_wrist_ignores_table_wrong_height_and_displaced_blocks():
    from robodojo_dual.stack_geometry import wrist_release

    initial = scene()
    base = support_at(initial, (80, 60), tabletop(initial))
    for view in (scene(0), scene(1), scene(2, obscure=True), scene(2, x=98), scene(3)):
        initial.query_views["wrist"] = view.query_views["external"]
        assert wrist_release(initial, base, 35) is None


def test_square_axis_uses_shape_modulo_90_and_rejects_undersampled_or_round_points():
    from robodojo_dual.stack_geometry import square_axis
    u, v = np.mgrid[-17:18:2,-17:18:2]
    for angle in [-41, 0, 22, 39, 103]:
        a = np.deg2rad(angle)
        co, si = np.cos(a), np.sin(a)
        points = np.stack([u.ravel(), v.ravel()], axis=1) @ np.array([[co,si],[-si,co]])
        measured = square_axis(points + [150., -200.])
        assert abs((measured-angle+45) % 90 - 45) <= 2.
    assert square_axis(points[:10]) is None
    a = np.linspace(0, 2*np.pi, 300)
    assert square_axis(np.stack([17*np.sin(a), 17*np.cos(a)], axis=1)) is None
