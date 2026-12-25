"""Model-invoked, one-step tactile approach using public RGB-D and TCP only."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .adapter import matrix_to_rotvec_deg
from .primitives import _get_query_view, _project_pixels_to_world_m
from .refinement import bounded

FOCUSED_PROMPT = """You control a RoboDojo X5 robot using a button tool. Inspect the actual external image, the wrist image, the measured arm poses and the press ledger. Check the button order and number of presses against the cards. Choose exactly one step of a press on the assigned button, or inspect a different pixel if the target is uncertain. A step can align, close empty jaws, descend, press or lift as required by measured geometry. A step does not complete a group. Recheck the ledger every turn.
Return one JSON object with keys stage, observation_id, role, point_xy_px. The only allowed stage values are "press_step" (execute a single checked physical step) and "mark_point" (inspect, include camera="external"). The role is left or right. Use the initial external pixel for a known button even when the arm partially hides it. Copy observation_id exactly. If the return gate is unlocked, use move_toward_start with observation_id, role, max_step_mm=90 and max_rotation_deg=25 to finish returning both arms. Never call finish. The environment evaluates completion after every action.
"""

PLAN_HINT = """
For pushbuttons, read the numbers from the cards and determine the ordered groups of
presses from the instruction. Use one insert_or_press subgoal per group (including
each confirmation button), in order. In EACH subgoal include <repeat_count>N</repeat_count>
with the exact positive integer count for this group alone, <anchor_pixel_uv>u v</anchor_pixel_uv>
at the center of its button cap, and a concrete assigned_arm. Use the nearest arm,
keeping each arm on its own side. Use either arm for a central button. No arm lock.
The runner appends the return subgoal. Do not infer counts from button colors.
"""

LOWER_HINT = """
For a button target with a press ledger, use the additional JSON action
{"stage":"press_step","role":"left","point_xy_px":[u,v],"observation_id":"COPY_CURRENT"}
using the CURRENT assigned arm and the target's external pixel in the initial view.
Each call executes ONE measured motion only (align, close empty jaws, approach,
press or lift). Inspect the fresh pose, target and counter before every new call.
Continue calling press_step on the same target until the directive switches groups.
Use this action even for the first approach and for release. Never open to release a
button, grasp a card, repeat a completed group or skip a confirmation. If the press
ledger is absent, use the ordinary action schemas.
"""


@dataclass
class Button:
    role: str
    pixel: tuple[int, int]
    surface: tuple[float, float, float]
    repeats: int
    cycles: int = 0
    down: bool = False
    settle: bool = False
    settling_steps: int = 0

    def directive(self):
        return {
            "initial_external_pixel": list(self.pixel),
            "cap_center_world_mm": list(self.surface),
            "requested": self.repeats, "measured_cycles": self.cycles,
            "phase": "lift" if self.down else "approach_and_press",
            "action": "press_step", "role": self.role,
        }

    def compile(self, request, state, max_downward_mm):
        if request["role"] != self.role or math.dist(self.pixel, request["pixel"]) > 12:
            raise ValueError("Use the assigned arm and initial cap pixel from the press ledger.")
        if self.cycles >= self.repeats:
            raise ValueError("Press group finished")
        pose = np.asarray(state["tcp_poses"][self.role], dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Missing finite TCP pose")
        tcp = pose[:3, 3] * 1000
        error = np.asarray(self.surface) - tcp
        axis = pose[:3, 2]
        pitch = math.degrees(math.acos(np.clip(-axis[2], -1, 1)))
        opened = state["gripper_open"][self.role]
        lateral = np.linalg.norm(error[:2])
        action = dict(stage="move_to", role=self.role, observation_id=request["observation_id"],
                      gripper="hold", rotation_vector_deg=[0., 0., 0.])
        delta = np.zeros(3)
        gap = -error[2]
        if self.down:
            if self.settle:
                # Slow straight lift. Hold at clearance for the visible spring to recover.
                # One policy call, up to four checked knots. No subsequent press is queued.
                if gap >= 22:
                    heights = [0., 0., 0., 0.]
                    mode = "settle"
                else:
                    travel = min(90., (84. if self.cycles+1 == self.repeats else 53.) - gap)
                    heights = [travel/2, travel, travel, travel]
                    mode = "lift"
                rotation = matrix_to_rotvec_deg(pose[:3,:3]).tolist()
                return dict(stage="motion_traj", role=self.role,
                            observation_id=request["observation_id"],
                            waypoints=[dict(xyz_mm=(tcp+[0,0,dz]).round(3).tolist(),
                                            rotation_vector_deg=rotation, gripper="hold")
                                       for dz in heights]), mode
            # Clear the button between strokes. Clear the workspace before switching.
            delta[2] = max(5., (82. if self.cycles+1 == self.repeats else 33.) - gap)
            mode = "lift"
        elif gap < 45 and (pitch > 6 or lateral > 8 or opened):
            delta[2] = 60 - gap
            mode = "clear"
        elif pitch > 4 and gap > 45:
            rot = np.cross(axis, [0., 0., -1.])
            if np.linalg.norm(rot) < 1e-6:
                raise ValueError("Unknown pitch correction axis")
            action["rotation_vector_deg"] = (rot * min(29.5, pitch) / np.linalg.norm(rot)).round(3).tolist()
            delta[:2] = bounded(error[:2], 45.)
            mode = "align_pitch"
        elif opened:
            action["gripper"] = "close"
            mode = "close_empty"
        elif lateral > 6:
            delta[:2] = bounded(error[:2], 85.)
            mode = "center"
        else:
            # X5 fingertips extend about 12.6 mm past TCP. Aim ~10 mm into
            # the compliant cap, never below the initial visible surface.
            delta[2] = max(2.5 - gap, -min(34., abs(max_downward_mm)))
            if gap > 25:
                delta[:2] = error[:2]
            mode = "stroke" if gap + delta[2] < 7 else "approach"
        action["delta_mm"] = bounded(delta, 95.).round(3).tolist()
        return action, mode

    def depression(self, obs):
        """Estimate cap travel from visible near-horizontal points around its initial center."""
        view = _get_query_view(obs, "external")
        u, v = self.pixel
        h, w = view.depth.shape
        ys, xs = np.mgrid[max(v-17,0):min(v+18,h), max(u-17,0):min(u+18,w)]
        zs = view.depth[ys, xs]
        valid = (zs > 0) & np.isfinite(zs)
        if valid.sum() < 35:
            return None
        points = _project_pixels_to_world_m(view.calibration, xs[valid], ys[valid], zs[valid])*1000
        x, y, z = self.surface
        on_cap = ((np.hypot(points[:, 0]-x, points[:, 1]-y) < 24.)
                  & (points[:, 2] > z-16.) & (points[:, 2] <= z+3.))
        travel = z - points[on_cap, 2]
        if len(travel) < 35:
            return None
        depth = np.median(travel)
        # Fall back to inferred fingertip clearance on noisy or occluded readings.
        if np.mean(np.abs(travel-depth) < 1.8) < 0.60:
            return None
        return round(float(depth), 2)

    def observe(self, state, feedback, depression_mm=None):
        """Estimate contact and release. Never declare benchmark success."""
        steps = feedback.get("steps") or []
        if not any((s.get("receipt") or {}).get("substeps_executed", 0) > 0 for s in steps):
            return None
        pose = np.asarray(state["tcp_poses"][self.role])
        x, y, z = pose[:3, 3] * 1000
        cx, cy, surface_z = self.surface
        if not self.down:
            evidence = -4 <= z-surface_z <= 6 and pose[2, 2] < -0.99
            if depression_mm is not None:
                evidence = depression_mm >= 6 and -10 <= z-surface_z <= 14
            if (not state["gripper_open"][self.role] and math.hypot(x-cx, y-cy) <= 14
                    and evidence):
                self.down = True
                return "estimated_contact"
        elif z-surface_z >= 22:
            if self.settle:
                self.settling_steps += 1
                if depression_mm is None and self.settling_steps < 2:
                    return None
                if depression_mm is not None and depression_mm > 0.35:
                    return None
            elif depression_mm is not None and depression_mm > 2.:
                return None
            self.settling_steps = 0
            self.down = False
            self.cycles += 1
            return "estimated_release"
        return None


def ground_buttons(plan, obs):
    """Freeze static anchors before either arm occludes them. Decline uncertain plans."""
    view = _get_query_view(obs, "external")
    buttons = {}
    for i, sg in enumerate(plan.subgoals):
        if sg.action_phase == "return_to_origin":
            if i != len(plan.subgoals)-1:
                raise ValueError("Return must be last")
            break
        if (sg.action_phase != "insert_or_press" or sg.assigned_arm not in ("left", "right")
                or not sg.anchor_pixel_uv or not 1 <= sg.repeat_count <= 20):
            raise ValueError("Missing button anchor, count or arm")
        u, v = sg.anchor_pixel_uv
        h, w = view.depth.shape
        if not (10 <= u < w-10 and 10 <= v < h-10):
            raise ValueError("Button outside image")
        ys, xs = np.mgrid[v-9:v+10, u-9:u+10]
        zs = view.depth[ys, xs]
        valid = (zs > 0) & np.isfinite(zs)
        if valid.sum() < 150:
            raise ValueError("Sparse cap depth")
        points = _project_pixels_to_world_m(view.calibration, xs[valid], ys[valid], zs[valid])*1000
        top = np.quantile(points[:, 2], .75)
        flat = points[np.abs(points[:, 2] - top) < 3.]
        if len(flat) < 130 or not np.isfinite(flat).all():
            raise ValueError("No reliable horizontal contact patch")
        center = tuple(float(x) for x in np.median(flat, axis=0).round(2))
        buttons[i] = Button(sg.assigned_arm, (u, v), center, sg.repeat_count)
    return buttons
