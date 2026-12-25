"""Registered camera measurements for rim grasps, open receptacles and loose items."""
import math
import numpy as np
from PIL import ImageDraw

from .stack_geometry import _get_query_view, project, components

BOWL = "stack_bowls"
BIN = "put_bottles_into_dustbin"
BOX = "pack_objects_into_box"
TASKS = (BOWL, BIN, BOX)


def window(obs, uv, radius):
    view = _get_query_view(obs, "external")
    h,w = view.depth.shape
    x,y = uv
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("Anchor outside camera")
    v,u = np.mgrid[max(0,y-radius):min(h,y+radius+1),max(0,x-radius):min(w,x+radius+1)]
    return project(view,u,v),u,v


def reproject(obs, xyz):
    cal = _get_query_view(obs, "external").calibration
    t = np.linalg.inv(np.asarray(cal.T_reference_from_camera_optical))
    pt = t @ np.r_[np.asarray(xyz)/1000.,1.]
    uv = np.asarray(cal.K_image_px) @ pt[:3]
    if uv[2] <= 0 or not np.isfinite(uv).all():
        raise ValueError("Unprojectable point")
    return np.rint(uv[:2]/uv[2]).astype(int).tolist()


def annotated(obs, target):
    image = obs.external_rgb.copy()
    draw = ImageDraw.Draw(image)
    x,y = reproject(obs, target["target_tcp_mm"])
    draw.ellipse((x-6,y-6,x+6,y+6),outline="cyan",width=2)
    if "jaw_yaw_deg" in target:
        a = math.radians(target["jaw_yaw_deg"])
        vec = 24*np.array([math.cos(a),math.sin(a),0.])
        for sign in (-1,1):
            px,py = reproject(obs, target["target_tcp_mm"]+sign*vec)
            draw.line((x,y,px,py), fill="yellow",width=2)
    return image


def ring(obs, uv, table):
    pts,u,v = window(obs,uv,65)
    z = pts[...,2]
    rings = []
    for i,j in components((z>table+22)&(z<table+113)):
        q = pts[i,j]
        top = np.percentile(q[:,2],98)
        rim = q[q[:,2]>top-5.,:2]
        if len(rim)<45:
            continue
        xy = np.percentile(rim,[1,99],axis=0).mean(axis=0)
        radius = np.linalg.norm(rim-xy,axis=1)
        r = np.median(radius)
        if not 39 < r < 83 or np.percentile(abs(radius-r),85)>7:
            continue
        dist = math.dist(uv,reproject(obs,[*xy,top]))
        if dist < 24:
            rings.append((dist,xy,r,top,len(rim)))
    return min(rings,key=lambda a:a[0])[1:] if rings else None


def item_cloud(obs, sg, table, bottle):
    x,y = sg.anchor_pixel_uv
    points,u,v = window(obs,(x,y),75)
    z = points[...,2]
    mask = (z>table+5.) & (z<table+(300. if bottle else 110.))
    # Split a foreground wrist that touches a lying bottle in the image.
    central = z[(np.hypot(u-x,v-y)<5) & mask]
    if bottle and central.size and np.median(central)<table+105:
        mask &= z<table+115
    if sg.anchor_bbox_xyxy:
        a,b,c,d = sg.anchor_bbox_xyxy
        mask &= (u>=a-2)&(u<=c+2)&(v>=b-2)&(v<=d+2)
    choices = []
    for i,j in components(mask):
        near = np.hypot(u[i,j]-x,v[i,j]-y).min()
        if near<=8 and len(i)>=85:
            choices.append((near,points[i,j]))
    if not choices:
        return None
    return min(choices,key=lambda t:t[0])[1]


def loose_item(obs, sg, table, bottle):
    ps = item_cloud(obs, sg, table, bottle)
    if ps is None:
        return None
    top = np.percentile(ps[:,2],98)
    height = top-table
    upright = bottle and height>118
    if upright:
        # The highest part can be a loop. Center on the visible neck/body instead.
        band = ps[(ps[:,2]>top-82.)&(ps[:,2]<top-32.),:2]
        if len(band)<70:
            return None
        lo,hi = np.percentile(band,[2,98],axis=0)
        if np.max(hi-lo)>94:
            return None
        xy = (lo+hi)/2
        z,yaw = top-47.,0.
    else:
        cov = np.cov(ps[:,:2].T)
        direction = np.linalg.eigh(cov)[1][:,1]
        across = np.array([-direction[1],direction[0]])
        length = ps[:,:2]@direction
        middle = np.percentile(length,[3,97]).mean()
        side = ps[np.abs(length-middle)<14.,:2]@across
        if len(side)<20 or np.ptp(side)>93. or np.ptp(length)>270.:
            return None
        xy = middle*direction + np.percentile(side,[4,96]).mean()*across
        z = max(table+13.,table+.5*height)
        yaw = math.degrees(math.atan2(across[1],across[0]))
    return xy, top, z, yaw, int(len(ps)), [0.,0.]


def pickup(obs, sg, task, table, role):
    if not sg.anchor_pixel_uv or table is None:
        return None
    if task == BOWL:
        circle = ring(obs,sg.anchor_pixel_uv,table)
        if not circle:
            return None
        center,r,top,n = circle
        offset = [(1 if role=="right" else -1)*(r-6.),0.]
        xy,z,yaw = center+offset,top-14.,0.
    else:
        item = loose_item(obs,sg,table,task==BIN)
        if item is None:
            return None
        xy,top,z,yaw,n,offset = item
    anchor = make_anchor(obs,xy,top,z,n,False,task,offset,yaw)
    if anchor and task in (BOX,BIN):
        cloud = item_cloud(obs,sg,table,task==BIN)
        if cloud is not None:
            if task==BOX:
                angle=math.radians(yaw)
                axis=np.array([math.cos(angle),math.sin(angle)])
                anchor["half_width_mm"]=round(float(np.percentile(abs((cloud[:,:2]-xy)@axis),99)),1)
            anchor["footprint_radius_mm"] = round(float(np.percentile(
                np.linalg.norm(cloud[:,:2]-xy,axis=1),99)),1)
    if task==BOX and anchor:
        turn = packing_turn(obs, getattr(sg,"target_cue",""),anchor)
        if turn is not None:
            anchor["turn_deg"] = turn
    return anchor


def opening(obs, uv, table, task):
    if task==BOWL:
        circle = ring(obs,uv,table)
        if circle:
            xy,r,top,n = circle
            return xy,top,n
        return None
    pts,u,v = window(obs,uv,74)
    z = pts[...,2]
    if task==BIN:
        # Ray intersected with the opening plane. Depth on the dark interior hits
        # the back wall far beyond the intended drop point.
        below = z < table-50.
        if below.sum()<400 or np.count_nonzero(below & (np.hypot(u-uv[0],v-uv[1])<10))<80:
            return None
        view = _get_query_view(obs,"external")
        eye = np.asarray(view.calibration.T_reference_from_camera_optical)[:3,3]*1000.
        ray = np.nanmedian(pts[below & (np.hypot(u-uv[0],v-uv[1])<6)],axis=0)-eye
        if not np.isfinite(ray).all() or ray[2]>=-10.:
            return None
        xy = eye[:2]+ray[:2]*(table-eye[2])/ray[2]
        return xy,table,int(below.sum())
    # Estimate box center from the two parallel walls and the visible interior.
    walls = pts[(z>table+64)&(z<table+106)]
    if len(walls)<100:
        return None
    lo,hi = np.percentile(walls[:,:2],[3,97],axis=0)
    if not (110 < hi[0]-lo[0]<330 and 85<hi[1]-lo[1]<250):
        return None
    center = (lo+hi)/2
    # Preserve the indicated packing row, but keep clearance from the long walls.
    rim = np.percentile(walls[:,2],95)
    eye = np.asarray(_get_query_view(obs,"external").calibration.T_reference_from_camera_optical)[:3,3]*1000.
    ray = pts[(u==uv[0]) & (v==uv[1])][0]-eye
    if np.isfinite(ray).all() and ray[2]<-10.:
        y = eye[1]+ray[1]*(rim-eye[2])/ray[2]
        center[1] = np.clip(y,lo[1]+38.,hi[1]-38.)
    return center,rim,len(walls)


def place(obs, task, dest, item, table):
    if dest is None or item is None:
        return None
    xy,top,n = dest
    pickup_height = item["recommended_grasp_z_mm"]-table
    if task==BOWL:
        xy = xy+np.asarray(item["offset_mm"])
        z = top+pickup_height+6.
    elif task==BIN:
        z = top+pickup_height+26.
    else:
        z = top+pickup_height+9.
    anchor = make_anchor(obs,xy,top,z,n,True,task)
    if anchor and task==BOX and "turn_deg" in item and "jaw_yaw_deg" in item:
        anchor["release_yaw_deg"] = item["jaw_yaw_deg"]+item["turn_deg"]
    return anchor


def make_anchor(obs, xy, top, z, n, placing, task, offset=None, yaw=None):
    xyz = np.round([*xy,top],1).tolist()
    pixel = reproject(obs,xyz)
    if not all(0<=a<b for a,b in zip(pixel,obs.external_rgb.size)):
        return None
    key = "recommended_release_z_mm" if placing else "recommended_grasp_z_mm"
    anchor = {"target_face":{"top_center_mm":xyz,"top_pixel":pixel,"pixels":int(n)},
              key:round(float(z),1),"camera":"external",
              "source":("opening" if placing else "rim" if task==BOWL else "body")+"_rgbd",
              "clearance_mm":round(float(max(872.,top+48.,z+24.)),1)}
    if not placing:
        anchor.update(offset_mm=np.round(offset,1).tolist(),axis_deg=round(float(yaw),1))
    return anchor


def packing_turn(obs, cue, anchor):
    """Use the planner's visible leading end to disambiguate the two PCA directions."""
    import re
    match = re.search(r"LEFT_END\s*=\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]",cue)
    if not match:
        return None
    uv = list(map(int,match.groups()))
    if any(x>=n for x,n in zip(uv,obs.external_rgb.size)):
        return None
    axis = math.radians(anchor["axis_deg"]-90.)
    direction = np.array([math.cos(axis),math.sin(axis),0.])
    center = np.array(anchor["target_face"]["top_center_mm"])
    ends = [reproject(obs,center+sign*direction*50.) for sign in (1,-1)]
    distances = [math.dist(px,uv) for px in ends]
    if min(distances)>50 or abs(distances[0]-distances[1])<8:
        return None
    if distances[0]>distances[1]:
        axis += math.pi
    return round((-math.degrees(axis))%360.-180.,1)
