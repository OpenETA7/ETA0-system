"""Reachability checks for the robot's own kinematics, without simulation steps."""
from __future__ import annotations
from dataclasses import dataclass, replace
import math
import numpy as np

from . import container_geometry as geo
from .grasp import top_down_pose
from .shared_stack import table_sites
from .stack_geometry import Face, project, _get_query_view


def point(anchor, placing=False):
    key = "recommended_release_z_mm" if placing else "recommended_grasp_z_mm"
    return np.array([*anchor["target_face"]["top_center_mm"][:2],anchor[key]],float)


def preferred_yaw(pose, axis):
    pose = np.asarray(pose)
    a, j = pose[:3,2], pose[:3,0]
    x,y = j[:2]+a[:2]*j[2]/max(1e-6,1-a[2])
    current = math.degrees(math.atan2(y,x))
    return current+(axis-current+90)%180-90


@dataclass(frozen=True)
class Leg:
    role: str
    yaw: float
    cruise: float
    turn: float
    landing: tuple | None = None
    approach: float | None = None

    def bind(self, pick, place):
        a = dict(pick, jaw_yaw_deg=self.yaw, cruise_mm=self.cruise)
        b = dict(place, clearance_mm=self.cruise, cruise_mm=self.cruise)
        if self.approach is not None:
            a["clearance_mm"] = self.approach
        if pick.get("source")=="body_rgbd" and self.cruise < a["clearance_mm"]+9.:
            a["follow_cruise"] = b["follow_cruise"] = True
        if self.landing is not None:
            center,uv = self.landing
            b["target_face"] = dict(place["target_face"],top_center_mm=list(center),top_pixel=list(uv))
        if self.turn:
            b["release_yaw_deg"] = self.yaw+self.turn
        return a,b


@dataclass(frozen=True)
class Route:
    first: Leg
    recipient: Leg | None = None
    site: Face | None = None


def path_poses(pick, drop, leg):
    """Approach, grasp, lift, traverse and place, including a mid-transit check."""
    src = point(pick)
    dst = point(drop,True)
    pre = leg.approach or pick["clearance_mm"]
    mid = (src[:2]+dst[:2])/2
    above = [*src[:2],leg.cruise]
    poses = [top_down_pose(leg.yaw, p) for p in
             ([*src[:2],pre],src,[*src[:2],src[2]+48.],above)]
    if leg.turn:
        poses.append(top_down_pose(leg.yaw+leg.turn/2.,above))
        poses.append(top_down_pose(leg.yaw+leg.turn,above))
    poses.extend(top_down_pose(leg.yaw+leg.turn,p)
                 for p in ([*mid,leg.cruise],[*dst[:2],leg.cruise],dst))
    return poses


def feasible_leg(check, state, role, pick, drop, task, probes, *, staging=False):
    yaw = preferred_yaw(state["tcp_poses"][role], pick["axis_deg"])
    turn = 0. if staging else pick.get("turn_deg",0.)
    src = point(pick)
    dst = point(drop,True)
    minimum = max(src[2]+51., dst[2]+(47. if task==geo.BOWL else 18.),
                  drop["target_face"]["top_center_mm"][2]+38.)
    if staging:
        minimum = max(minimum, 867.)
    # A lower checked transit can avoid the upper workspace boundary.
    upright = task==geo.BIN and pick.get("upright",False)
    tried=[]
    for h in (minimum+22.,minimum):
        angles=(yaw,yaw+180.,yaw+90.,yaw-90.) if upright else (yaw,yaw+180.)
        for angle in angles:
            pre = pick["clearance_mm"]
            if upright and h==minimum:
                pre = round(pick["target_face"]["top_center_mm"][2]+27.,1)
            leg = Leg(role,round(angle,2),round(float(h),1),turn,approach=pre)
            poses = path_poses(pick,drop,leg)
            prefix = check(role,poses)
            tried.append((prefix,len(poses),leg))
            probes.append(dict(approach_mm=pre,role=role,stage="relay" if staging else "direct",
                               yaw_deg=leg.yaw, cruise_mm=leg.cruise,
                               reachable=prefix,total=len(poses)))
            if prefix==len(poses):
                return leg
    # Only change the release row if the pick, lifting and the midpoint
    # already succeeded. Recheck the entire chain, including the new midpoint.
    if task==geo.BOX and not staging:
        for center,uv in drop.get("landing_options",()):
            shifted=dict(drop,target_face=dict(drop["target_face"],top_center_mm=center))
            for reached,total,leg in reversed(tried):
                if reached<total-2:
                    continue
                poses=path_poses(pick,shifted,leg)
                prefix=check(role,poses)
                probes.append(dict(role=role,stage="alternate_row",yaw_deg=leg.yaw,
                                   cruise_mm=leg.cruise,reachable=prefix,total=len(poses),center=center))
                if prefix==len(poses):
                    return replace(leg,landing=(tuple(center),tuple(uv)))
    return None


def fit_box_rim(cloud, rim_height, table):
    """Fit the upper wall band in the box frame, excluding lower loose items."""
    walls=cloud[(cloud[...,2]>rim_height-20.) & (cloud[...,2]<rim_height+2.)]
    if len(walls)<200:
        return None

    def rectangle(angle):
        c,s=math.cos(angle),math.sin(angle)
        axes=np.array([[c,-s],[s,c]])
        lo,hi=np.percentile(walls[:,:2]@axes,[1,99],axis=0)
        return np.prod(hi-lo),axes,lo,hi

    _,axes,lo,hi=min((rectangle(math.radians(i)) for i in range(-40,41)),key=lambda a:a[0])
    w,h=hi-lo
    if not (145.<w<275. and 115.<h<230.):
        return None
    local=cloud[...,:2]@axes
    interior=cloud[np.all((local>lo+14.) & (local<hi-14.),axis=2)]
    if (len(interior)<700 or np.sum(interior[:,2]>table+10.)>20
            or np.median(abs(interior[:,2]-table))>9.):
        return None
    return axes,lo,hi


def box_landings(obs,pick,drop,table):
    """Offer nearer rows only inside an empty box, preserving the packing axis."""
    x,y,z = drop["target_face"]["top_center_mm"]
    cloud,_,_ = geo.window(obs,drop["target_face"]["top_pixel"],106)
    rectangle=fit_box_rim(cloud,z,table)
    if rectangle is None:
        return []
    axes,lo,hi=rectangle
    x0,y0=np.array([x,y])@axes
    mid=(lo+hi)/2
    radius=pick.get("footprint_radius_mm",108.)
    if abs(x0-mid[0])>25. or min(mid[0]-lo[0],hi[0]-mid[0])<=radius+12.:
        return []
    # The grasp is turned to the world X axis. Allow for the rotated box
    # when checking the forward extent of the payload.
    margin=max(40.,pick.get("half_width_mm",38.)+12.+abs(axes[0,1])*radius)
    options=[]
    for row in (max(lo[1]+margin,y0-33.),lo[1]+margin):
        if row>=y0-10. or row>hi[1]-margin:
            continue
        xy=axes@np.array([mid[0],row])
        if any(np.linalg.norm(xy-c[:2])<10. for c,_ in options):
            continue
        center=[*xy.round(1).tolist(),z]
        uv=geo.reproject(obs,center)
        if all(0<=a<b for a,b in zip(uv,obs.external_rgb.size)):
            options.append((center,uv))
    return options


def stage_anchors(obs, site, pick, table):
    """Stage a compact, flat object for regrasp. Never park it in a receptacle."""
    z = pick["target_face"]["top_center_mm"][2]
    grip = pick["recommended_grasp_z_mm"]
    if not 8 < z-table < 108:
        return None
    put = geo.make_anchor(obs,site.xy,table,grip+5.,site.samples,True,geo.BOX)
    get = geo.make_anchor(obs,site.xy,z,grip,site.samples,False,geo.BOX,[0.,0.],pick["axis_deg"])
    if not put or not get:
        return None
    if "turn_deg" in pick:
        get["turn_deg"] = pick["turn_deg"]
    put["source"]="shared_table_release"
    return put,get


def vacant_sites(obs,starts,table,radius):
    view = _get_query_view(obs,"external")
    v,u = np.mgrid[0:view.depth.shape[0]:3,0:view.depth.shape[1]:3]
    xyz = project(view,u,v)
    candidates = table_sites(obs,starts)
    middle = np.mean([np.asarray(starts[k])[:2,3]*1000 for k in ("left","right")],axis=0)
    for forward in (-75.,-105.,-125.,165.,210.):
        desired = middle+[0.,forward]
        d = np.linalg.norm(xyz[...,:2]-desired,axis=2)
        flat = np.abs(xyz[...,2]-table)<2.
        if not (flat & (d<7.)).any():
            continue
        i,j = np.unravel_index(np.argmin(np.where(flat,d,np.inf)),d.shape)
        center = tuple(np.round(xyz[i,j,:2],1).tolist())
        local = np.linalg.norm(xyz[...,:2]-center,axis=2)<radius
        # Demand continuous visible tabletop coverage in every sector of the landing disk.
        delta = xyz[...,:2][flat & local]-center
        outer = delta[np.linalg.norm(delta,axis=1)>.82*radius]
        sectors = np.histogram(np.arctan2(outer[:,1],outer[:,0]),bins=16,range=(-np.pi,np.pi))[0]
        if np.min(sectors)<3:
            continue
        candidates.append(Face(center,table,0.,(int(u[i,j]),int(v[i,j])),len(delta)))
    for site in candidates:
        near = np.linalg.norm(xyz[...,:2]-site.xy,axis=2)<radius
        if near.sum()<100 or np.any(xyz[...,2][near]>table+7.):
            continue
        yield site


def choose_route(benchmark,obs,starts,task,table,pick,drop,role,locked,probes):
    check = getattr(benchmark,"reachable_prefix",None)
    if not check or drop is None or role not in ("left","right"):
        return None
    other = "left" if role=="right" else "right"
    arms = (role,) if locked or task==geo.BOWL else (role,other)
    for arm in arms:
        if not obs.state["gripper_open"].get(arm):
            continue
        leg = feasible_leg(check,obs.state,arm,pick,drop,task,probes)
        if leg:
            return Route(leg)
    if len(arms)<2 or not all(obs.state["gripper_open"].get(a) for a in arms):
        return None
    # Relay via the table so the two grippers never need to touch.
    if not 8 < pick["target_face"]["top_center_mm"][2]-table < 108:
        return None
    for site in vacant_sites(obs,starts,table,max(96.,pick.get("footprint_radius_mm",108.)+16.)):
        if np.linalg.norm(point(pick)[:2]-site.xy)<90.:
            continue
        pair = stage_anchors(obs,site,pick,table)
        if not pair:
            continue
        put,get = pair
        for donor,receiver in ((role,other),(other,role)):
            first = feasible_leg(check,obs.state,donor,pick,put,task,probes,staging=True)
            if first:
                second = feasible_leg(check,obs.state,receiver,get,drop,task,probes)
                if second:
                    return Route(first,second,site)
    return None


def assign_route(plan,route):
    """Insert only the two extra model-addressed subgoals required for a relay."""
    idx = plan.active_index()
    pick,drop = plan.subgoals[idx:idx+2]
    if pick.action_phase!="approach_and_grasp" or drop.action_phase!="transport_and_place":
        raise ValueError("Expected a paired grasp and placement")
    if plan.single_arm_lock and (route.recipient or plan.single_arm_lock!=route.first.role):
        raise ValueError("Single-arm lock forbids this route")
    pick.assigned_arm=drop.assigned_arm=route.first.role
    if not route.recipient:
        return None
    uv=list(route.site.uv)
    stage=replace(drop,id="relay_put_"+pick.id,anchor_pixel_uv=uv,anchor_bbox_xyxy=None,
                  summary=f"Set the held item on the empty shared tabletop at {uv} for regrasp.",
                  target_cue=f"Temporary resting place {uv}. Verify release and stability on the table.",
                  forbidden_actions="Keep the item clear of both arms and containers.",status="pending")
    receive=replace(pick,id="relay_get_"+pick.id,anchor_pixel_uv=uv,anchor_bbox_xyxy=None,
                    assigned_arm=route.recipient.role,status="pending",
                    summary=f"Regrasp the staged item at {uv} after the donor hand clears.",
                    target_cue=f"Same object on the shared tabletop at {uv}.")
    drop.assigned_arm=route.recipient.role
    plan.subgoals[idx+1:idx+1]=[stage,receive]
    return stage,receive


def held_rim(obs, role, item, table):
    """Estimate the offset of a lifted bowl from the TCP using the unoccluded outer arc."""
    tcp = np.asarray(obs.state["tcp_poses"][role])[:3,3]*1000
    offset = np.asarray(item["offset_mm"])
    expected_radius = np.linalg.norm(offset)+6.
    if not 38 < expected_radius < 85 or tcp[2] < table+60.:
        return None
    predicted = tcp[:2]-offset
    uv = geo.reproject(obs,[*predicted,tcp[2]+14.])
    cloud,u,v = geo.window(obs,uv,82)
    delta = cloud[...,:2]-predicted
    distance = np.linalg.norm(delta,axis=2)
    # Keep the visible lip, excluding the gripper and the table. A sagging
    # bowl projects to an ellipse, so estimate the plane before fitting its circle.
    rgb = np.asarray(obs.external_rgb)[v,u,:3].astype(float)
    mask = ((cloud[...,2]>max(table+12.,tcp[2]-110.)) &
            (cloud[...,2]<tcp[2]+42.) & (rgb.min(axis=2)>90) &
            (np.ptp(rgb,axis=2)<85))
    inside = np.zeros_like(mask)
    inside[1:-1,1:-1] = mask[1:-1,:-2]&mask[1:-1,2:]&mask[:-2,1:-1]&mask[2:,1:-1]
    edge = cloud[mask & ~inside & (abs(distance-expected_radius)<33.) &
                 (delta @ offset < .68*expected_radius**2)]
    if len(edge)<54:
        return None
    good = edge
    for _ in range(4):
        origin = good.mean(axis=0)
        _,_,axes = np.linalg.svd(good-origin,full_matrices=False)
        if abs(axes[2,2])<.72:
            return None
        xy = (good-origin) @ axes[:2].T
        fit = np.linalg.lstsq(np.c_[2*xy,np.ones(len(xy))],(xy**2).sum(axis=1),rcond=None)[0]
        center = origin+fit[:2] @ axes[:2]
        projected = (edge-center) @ axes.T
        radius = np.linalg.norm(projected[:,:2],axis=1)
        residual = np.hypot(radius-expected_radius,projected[:,2])
        good = edge[residual<max(4.,np.percentile(residual,72))]
        if len(good)<36:
            return None
    arcs = (good-center) @ axes[:2].T
    sectors = len(np.unique(np.floor(np.arctan2(arcs[:,1],arcs[:,0])*16/np.pi)))
    # A steeply hanging rim may sag more than 39 mm. Require a well
    # supported plane passing through the grasp and a second observation.
    sag = float(tcp[2]-center[2])
    if sag>=39.:
        if (sectors<21 or np.median(residual)>2.8 or
                abs(np.linalg.norm(center-tcp)-expected_radius)>9. or
                abs((tcp-center)@axes[2])>13. or
                sag>expected_radius*math.sqrt(max(0.,1.-axes[2,2]**2))+3.):
            return None
    if (sectors<13 or np.median(residual)>5. or np.linalg.norm(center[:2]-predicted)>23.
            or not -51.<center[2]-tcp[2]<32. or abs(np.linalg.norm(center-tcp)-expected_radius)>19.):
        return None
    return dict(offset_mm=np.round(tcp[:2]-center[:2],1).tolist(),
                rim_above_tcp_mm=round(float(center[2]-tcp[2]),1),
                tilt_deg=round(math.degrees(math.acos(min(1.,abs(axes[2,2])))),1),
                sectors=sectors)


def consistent_sag(previous, current):
    """Require a stable TCP-relative offset before a large height correction."""
    return bool(previous and current and
                abs(previous["tilt_deg"]-current["tilt_deg"])<=6. and
                abs(previous["rim_above_tcp_mm"]-current["rim_above_tcp_mm"])<=6. and
                math.dist(previous["offset_mm"],current["offset_mm"])<=6.)


def compensate(drop, item, measurement):
    """Keep grasp-to-center displacement and allow for rim tilt at release."""
    corrected = dict(drop)
    center = np.array(drop["target_face"]["top_center_mm"],dtype=float)
    center[:2] += np.asarray(measurement["offset_mm"])-item["offset_mm"]
    corrected["target_face"] = dict(drop["target_face"],top_center_mm=center.round(1).tolist())
    slack = min(11.,math.sin(math.radians(measurement["tilt_deg"]))*55.)
    z = drop["recommended_release_z_mm"]+14.-measurement["rim_above_tcp_mm"]+slack
    corrected["recommended_release_z_mm"] = round(float(z),1)
    cruise = max(drop["cruise_mm"],corrected["recommended_release_z_mm"]+14.)
    corrected.update(cruise_mm=cruise,clearance_mm=cruise)
    return corrected


def check_drop(benchmark,obs,role,item,drop):
    src = np.asarray(obs.state["tcp_poses"][role])[:2,3]*1000.
    dst = point(drop,True)
    poses = [top_down_pose(item["jaw_yaw_deg"],[*xy,drop["cruise_mm"]])
             for xy in (src,(src+dst[:2])/2,dst[:2])]
    poses.append(top_down_pose(item["jaw_yaw_deg"],dst))
    return benchmark.reachable_prefix(role,poses)


def alternate_rim_grasps(obs, pick, drop):
    """Move both TCP goals to the near arc while keeping both bowl centers fixed."""
    offset = np.asarray(pick["offset_mm"],float)
    radius = np.linalg.norm(offset)
    if not 32.<radius<79. or abs(offset[1])>1.:
        return
    side = math.copysign(1.,offset[0])
    for degrees in (35.,60.,85.):
        angle = -side*degrees
        radians = math.radians(angle)
        new = side*radius*np.array([math.cos(radians),math.sin(radians)])
        def shifted(anchor):
            face = anchor["target_face"]
            xyz = np.array(face["top_center_mm"],float)
            xyz[:2] += new-offset
            uv = geo.reproject(obs,xyz)
            if not all(0<=a<b for a,b in zip(uv,obs.external_rgb.size)):
                return None
            return dict(anchor,target_face=dict(face,top_center_mm=xyz.round(1).tolist(),top_pixel=uv))
        a,b = shifted(pick),shifted(drop)
        if a and b:
            a.update(offset_mm=new.round(1).tolist(),axis_deg=angle)
            yield a,b


class BinReleaseHistory:
    """Keep visual evidence before a bottle disappears below the lip of the bin."""
    def __init__(self):
        self.key = None
        self.nearest = None
        self.release = None

    def observe(self, sg, role, dest, obs, wrist, holding):
        key=(sg.id,role)
        if key!=self.key:
            self.key,self.nearest,self.release=key,None,None
        if (not holding or sg.action_phase!="transport_and_place"
                or sg.id.startswith("relay_put_") or role not in ("left","right")
                or obs.state["gripper_open"][role]):
            return
        self.release=(obs.external_rgb.copy(),wrist.copy())
        if dest is not None:
            xy=np.asarray(obs.state["tcp_poses"][role])[:2,3]*1000.
            error=float(np.linalg.norm(xy-dest[0]))
            if error<125. and (self.nearest is None or error<self.nearest[0]):
                self.nearest=(error,self.release[0])

    def take(self,sg,role):
        if self.key!=(sg.id,role) or self.release is None:
            return None
        result=[]
        if self.nearest and self.nearest[1] is not self.release[0]:
            result.append(("Earlier external view near the estimated bin opening",self.nearest[1]))
        result.extend(zip(("External view before release","Wrist view before release"),self.release))
        self.key,self.nearest,self.release=None,None,None
        return result
