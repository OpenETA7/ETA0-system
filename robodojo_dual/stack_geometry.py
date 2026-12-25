"""Estimate horizontal block faces and displacement from registered RGB-D only."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from robodojo_dual.primitives import _get_query_view, _project_pixels_to_world_m


@dataclass(frozen=True)
class Face:
    xy: tuple[float, float]
    z: float
    side: float
    uv: tuple[int, int]
    samples: int

    def measurement(self):
        return {"top_center_mm": [*self.xy, self.z], "side_estimate_mm": self.side,
                "top_pixel": list(self.uv), "pixels": self.samples}


def components(mask):
    """Small 8-connected regions of a horizontal slice, in local coordinates."""
    pool = set(zip(*np.nonzero(mask)))
    while pool:
        queue = [pool.pop()]
        for i, j in queue:
            for dy, dx in ((0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)):
                other = i+dy, j+dx
                if other in pool:
                    pool.remove(other)
                    queue.append(other)
        if len(queue) >= 35:
            yield np.asarray(queue).T


def project(view, u, v):
    z = view.depth[v, u]
    valid = np.isfinite(z) & (z > 0)
    points = np.full((*z.shape, 3), np.nan)
    if valid.any():
        points[valid] = _project_pixels_to_world_m(view.calibration, u[valid], v[valid], z[valid])*1000
    return points


def tabletop(obs):
    view = _get_query_view(obs, "external")
    h, w = view.depth.shape
    v, u = np.mgrid[h//4:3*h//4:5, w//6:5*w//6:5]
    heights = project(view, u, v)[..., 2]
    heights = heights[np.isfinite(heights)]
    if len(heights) < 100:
        return None
    z, counts = np.unique(np.rint(heights), return_counts=True)
    mode = z[counts.argmax()]
    if counts.max() < 0.15*len(heights):
        return None
    return float(np.median(heights[np.abs(heights-mode)<1.5]))


def faces(obs, pixel, table, radius=34):
    """Reject narrow side walls, isolated depth returns, and large background planes."""
    view = _get_query_view(obs, "external")
    h, w = view.depth.shape
    x, y = pixel
    if not (0 <= x < w and 0 <= y < h) or table is None:
        return []
    v, u = np.mgrid[max(0,y-radius):min(y+radius+1,h), max(0,x-radius):min(x+radius+1,w)]
    points = project(view, u, v)
    zs = points[..., 2]
    keep = (zs > table+12) & (zs < table+165)
    peaks, sizes = np.unique(np.rint(zs[keep]), return_counts=True)
    used = []
    found = []
    for k in np.argsort(-sizes):
        if sizes[k] < 20:
            break
        level = peaks[k]
        if any(abs(z-level) < 3 for z in used):
            continue
        used.append(level)
        for i,j in components(np.abs(zs-level) < 1.8):
            ps = points[i,j]
            if np.std(ps[:,2]) > 1.1:
                continue
            center = np.median(ps, axis=0)
            # Eigenvalues of a uniform square are side^2 / 12.
            axes = np.sqrt(np.maximum(0., 12*np.linalg.eigvalsh(np.cov(ps[:,:2].T))))
            if axes[0] < 14 or axes[1] > 70 or axes[0] < 0.63*axes[1]:
                continue
            uv = int(np.median(u[i,j])), int(np.median(v[i,j]))
            found.append(Face(tuple(float(a) for a in center[:2].round(1)),
                              round(float(center[2]),1), round(float(axes.mean()),1), uv,len(i)))
    return sorted(found,key=lambda f:(math.dist(f.uv, pixel), -f.samples))


def support_at(obs, pixel, table):
    options = faces(obs,pixel,table)
    if not options or math.dist(options[0].uv,pixel) > 14:
        return None
    if len(options)>1 and math.dist(options[1].uv,pixel) < math.dist(options[0].uv,pixel)+4:
        return None
    return options[0]


def compare_release(obs, support, table):
    """Provide measurements to a visual verifier. Make no completion decision."""
    if support is None:
        return None
    options = faces(obs, support.uv, table, radius=43)
    candidates = [f for f in options if 13 < f.z-support.z < 70
                  and math.dist(f.xy,support.xy) <= support.side
                  and 0.6 < f.side/support.side < 1.5]
    if len(candidates) != 1:
        return None
    top = candidates[0]
    return {"support_before":support.measurement(), "new_top":top.measurement(),
            "height_gain_mm":round(top.z-support.z,1),
            "lateral_offset_mm":round(math.dist(top.xy,support.xy),1),
            "note":"RGB-D estimate. Verify color order, support and stability visually. "
                   "Vertical pixel offset is expected due to perspective."}


def stack_anchor(face, table, phase, item_size):
    """Separate pickup height from support height when transporting a cube."""
    placing = phase == "transport_and_place"
    if placing and item_size is None:
        return None
    center = [*face.xy, round(face.z + 57., 1)]
    anchor = {"source": "external_depth_top_face", "camera": "external",
              "target_face": face.measurement(), "recommended_pregrasp_xyz_mm": center}
    if placing:
        anchor.update(recommended_release_z_mm=round(face.z + item_size*.5 + 3.,1),
                      support_z_mm=face.z, guidance="Hold until centered above the top face. "
                      "Open only just above support, then lift vertically clear.")
    else:
        anchor["recommended_grasp_z_mm"] = round(max(table+16.,face.z-face.side*.47),1)
    return anchor


def previous_support(obs, face, table):
    """Use remembered geometry only when a higher surface obscures the previous top."""
    if face is None or table is None:
        return None
    view = _get_query_view(obs, "external")
    x,y = face.uv
    w,h = view.image.size
    if not (5 <= x < w-5 and 5 <= y < h-5):
        return None
    v,u = np.mgrid[y-5:y+6,x-5:x+6]
    heights = project(view,u,v)[...,2]
    if np.mean(heights > face.z+17.) > .45:
        return face
    return None


def top_from_comparison(comparison):
    data = comparison["new_top"]
    x,y,z=data["top_center_mm"]
    return Face((x,y), z, data["side_estimate_mm"], tuple(data["top_pixel"]), data["pixels"])


def resolve_face(obs, pixel, table):
    """Avoid confusing the near rim of a cube with a second adjacent cube."""
    options = faces(obs,pixel,table)
    unique = []
    for face in sorted(options,key=lambda f:-f.z):
        if any(abs(f.z-face.z)<4.5 and math.dist(f.xy,face.xy)<.45*min(f.side,face.side)
               for f in unique):
            continue
        unique.append(face)
    unique.sort(key=lambda f:math.dist(f.uv,pixel))
    if not unique or math.dist(unique[0].uv,pixel)>14:
        return None
    if len(unique)>1 and math.dist(unique[1].uv,pixel)-math.dist(unique[0].uv,pixel)<4:
        return None
    return unique[0]


def wrist_release(obs, support, item_size):
    """Measure a near-horizontal top just above the chosen support after withdrawing."""
    if support is None or not item_size or "wrist" not in getattr(obs, "query_views", {}):
        return None
    wrist = _get_query_view(obs, "wrist")
    h, w = wrist.depth.shape
    stride = max(1, w // 160)
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    points = project(wrist, u, v)
    delta = points - np.array([*support.xy, support.z])
    inside = np.linalg.norm(delta[..., :2], axis=-1) < 1.18 * item_size
    possible = inside & (np.abs(delta[..., 2] - item_size) < 0.24 * item_size)
    if np.count_nonzero(possible) < 55:
        return None
    level = np.median(points[possible, 2])
    flat = possible & (np.abs(points[..., 2] - level) < 1.3)
    regions = sorted(components(flat), key=lambda ij: ij.shape[1], reverse=True)
    if not regions or regions[0].shape[1] < max(55, 0.78 * np.count_nonzero(possible)):
        return None
    ys, xs = regions[0]
    cloud = points[ys, xs]
    axes = np.sqrt(np.maximum(0., 12 * np.linalg.eigvalsh(np.cov(cloud[:, :2].T))))
    if axes[0] < .76 * item_size or axes[1] > 1.29 * item_size:
        return None
    center = np.median(cloud, axis=0)
    offset = math.dist(center[:2], support.xy)
    if offset > 0.56 * item_size:
        return None
    # Convert wrist points to pixels in the fixed external camera.
    cal = _get_query_view(obs, "external").calibration
    local = np.linalg.solve(cal.T_reference_from_camera_optical, [*(center / 1000), 1.])
    if local[2] <= 0:
        return None
    point = np.asarray(cal.K_image_px) @ local[:3]
    px, py = np.rint(point[:2] / point[2]).astype(int)
    w, h = cal.image_size_wh
    if not (0 <= px < w and 0 <= py < h):
        return None
    face = Face(tuple(center[:2].round(1).tolist()), round(float(center[2]), 1),
                round(float(axes.mean()), 1), (int(px), int(py)), len(ys))
    return {"support_before": support.measurement(), "new_top": face.measurement(),
            "height_gain_mm": round(face.z - support.z, 1),
            "lateral_offset_mm": round(offset, 1), "source": "wrist_depth",
            "note": "Wrist depth estimate, pixel projected to external view. Verify color order, support and stability visually."}


def square_axis(points):
    """Fit the smallest enclosing square, modulo 90 degrees, to a top-face cloud."""
    if len(points) < 65 or not np.isfinite(points).all():
        return None
    xy = points[:, :2] - np.median(points[:, :2], axis=0)
    theta = np.arange(-45, 45, dtype=float)
    co, si = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
    x, y = xy.T
    # Robust extents in two perpendicular directions.
    def width(projections):
        a, b = np.percentile(projections, [1., 99.], axis=0)
        return b - a
    w = width(np.outer(x,co)+np.outer(y,si))
    h = width(np.outer(y,co)-np.outer(x,si))
    span = np.maximum(w,h)
    best = int(span.argmin())
    if (min(w[best], h[best]) < .82*span[best] or not 21 < span[best] < 51
            or span.max() < 1.14*span[best]):
        return None
    return float(theta[best])


def measured_square_axis(obs, face):
    view = _get_query_view(obs, "external")
    x, y = face.uv
    h, w = view.depth.shape
    v, u = np.mgrid[max(0,y-22):min(h,y+23), max(0,x-22):min(w,x+23)]
    points = project(view, u, v)
    for i, j in components(np.abs(points[..., 2]-face.z) < 1.8):
        ps = points[i, j]
        if math.dist(np.median(ps[:, :2], axis=0), face.xy) < 3.:
            return square_axis(ps)
    return None
