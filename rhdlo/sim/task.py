"""Routing task: peg board, target hose shape, start distribution and success test.

A task file (``configs/tasks/G*.json``) declares the pegs, the target centerline, the
hose length and radius, whether the first capsule is clamped, an optional directed
self-crossing, and how fresh starting shapes are drawn. ``RoutingTask`` derives the
simulated hose (physical capsule count and spacing) and builds the cost/success
evaluator shared by planning and scoring.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from rhdlo.routing.contract import CapturedShapeContract
from rhdlo.routing.task_geometry import at_arc, rest_centers, self_crossing_geometry, starting_centers

TABLE_Z = .75


def material_resample(values, count):
    """Interpolate corresponding material stations, preserving the end stations."""
    a = np.asarray(values)
    if a.shape[-2] == count:
        return a.copy()
    x = np.linspace(0, a.shape[-2]-1, count)
    lo = np.floor(x).astype(int)
    hi = np.minimum(lo+1, a.shape[-2]-1)
    w = x-lo
    return (a[..., lo, :]*(1-w[:, None])+a[..., hi, :]*w[:, None]).astype(a.dtype)


class RoutingTask:
    def __init__(self, spec, path=None):
        self.spec = spec
        self.path = Path(path) if path else None
        self.id = spec['task_id']
        self.name = spec.get('name', self.id)
        self.pegs = np.array([[p[k] for k in ('x', 'y', 'radius', 'height')] for p in spec['pegs']])
        self.radius = spec['radius_m']
        self.length = spec['length_m']
        self.n = int(np.ceil(self.length/spec.get('physical_spacing_max_m', .03)))
        self.spacing = self.length/self.n
        self.floor = TABLE_Z+self.radius+.002
        self.fixed_first = bool(spec.get('fixed_first_capsule', True))
        self.self_crossing = spec.get('self_crossing')

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()), path)

    def rest_centerline(self):
        return rest_centers(self.spec)

    def seeded_centerline(self, seed):
        return starting_centers(self.spec, seed)

    def target_at(self, arcs):
        return at_arc(self.spec['target_line'], arcs)

    def evaluator(self):
        return TaskEvaluator(self)


class TaskEvaluator:
    """Routing cost and success test on centerlines at the task's physical stations.

    cost = (mean center error + 0.35 max error + 0.25 terminal error + 2 mean directed
    peg-crossing gap + 0.04 near-goal winding error [+ self-crossing shortfall]) / 0.04 m.
    """

    def __init__(self, task):
        self.task = task
        count = int(np.ceil(task.length/.03))
        self.physical_spacing = task.length/count
        self.count = count
        self.target = task.target_at((np.arange(count)+.5)/count)
        self.contract = CapturedShapeContract(self.target, task.spec['pegs'])
        self.end_targets = task.target_at(np.arange(count+1)/count)
        self.check_self_contact = bool(task.self_crossing)

    def __call__(self, points, terminal=True):
        a = points.detach().cpu().numpy()
        g = self.contract.geometry(a)
        cost = (g['mean']+self.contract.extra_cost(a))/.04
        valid = self.contract.valid(a)
        if self.task.self_crossing:
            crossing = self_crossing_geometry(a, self.task.self_crossing)
            cost += crossing['extra_cost_m']/.04
            valid &= crossing['valid']
        return (torch.as_tensor(cost, dtype=points.dtype, device=points.device),
                torch.as_tensor(valid, dtype=points.dtype, device=points.device))

    def numpy(self, points):
        c, s = self(torch.as_tensor(np.asarray(points)[None], dtype=torch.float32))
        return float(c[0]), float(s[0])

    def valid_physical(self, ends):
        """Actual capsule-axis endpoints within 20 mm, free tip(s) within 15 mm."""
        errors = np.linalg.norm(np.asarray(ends)-np.stack([self.end_targets[:-1], self.end_targets[1:]], axis=1), axis=-1)
        return bool(np.isfinite(errors).all() and errors.max() <= .020 and errors[-1, 1] <= .015
                    and (self.task.fixed_first or errors[0, 0] <= .015))

    def guidance(self, points):
        report = self.contract.geometry(points)
        bad = np.flatnonzero(~report['sides'][0])
        count = self.count
        if len(bad):
            landmark = self.contract.landmarks[bad[0]]
            j = int(round(landmark['arc']*(count-1)))
            peg = self.task.spec['pegs'][landmark['peg_id']]
            return dict(kind='wrap', cable_arc=j/(count-1), cable_xy=points[j, :2],
                        target_xy=self.target[j, :2], peg_xy=[peg['x'], peg['y']], radius=peg['radius'])
        errors = np.linalg.norm(points-self.target, axis=-1)
        j = int(np.argmax(errors[1:]))+1
        remaining = float(np.linalg.norm(points[j, :2]-self.target[j, :2]))
        return dict(kind='reach', cable_arc=j/(count-1), cable_xy=points[j, :2], target_xy=self.target[j, :2],
                    waypoint_max_m=float(np.clip(remaining/2, .002, .09)))
