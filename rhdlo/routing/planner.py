"""Learned-dynamics MPPI routing planner.

``LearnedDynamics`` wraps a frozen R-HDLO checkpoint: it infers the hose's 16-D
mechanics code z from completed interactions (encoder, then 80 Adam steps on z with
the network frozen) and rolls candidate action sequences forward. ``plan_action``
runs MPPI over grasp-and-move action sequences and returns the first action to
execute. Everything that depends on the board (pegs, hose radius, clamp, target)
comes from a :class:`rhdlo.sim.task.RoutingTask`.

An action is 20 numbers: two grasp fractions along the hose, then three incremental
xyz waypoints per hand divided by ``DELTA_SCALE`` (0.12 m).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from rhdlo.data import DELTA_SCALE, action_vector
from rhdlo.io import PegField, build_context, build_model_input, denorm_pos, load_checkpoint
from rhdlo.latent_refinement import refine_latents
from rhdlo.routing.mppi import (IneffectiveGrasps, SuccessObjective, bounded_proposal_project, feasible_batch,
                                grasp_bounds, shape_proposals, weighted_grasp_mode)
from rhdlo.routing.objective import GuidedObjective
from rhdlo.routing.stages import RouteStages, StageObjective, refinement_cap
from rhdlo.routing.task_geometry import self_crossing_geometry
from rhdlo.routing.topology import TopologyProposer
from rhdlo.sim.constraints import project_waypoint_pair
from rhdlo.sim.geometry import (crossing_window_pairs, minimum_peg_clearance, minimum_self_clearance,
                                peg_clearance_ok, self_clearance_ok, self_clearance_split)
from rhdlo.sim.task import TABLE_Z, material_resample

OBSERVATION_NODES = 28


# --------------------------------------------------------------------------- actions
def feasible(action, centerline, task, grasp_ends=False):
    """Project one action onto the hard constraints, or return None if it cannot satisfy them.

    Constraints: discrete grasp stations at least 4 apart (never the clamped capsule),
    table/height limits, gripper separation within the hose length between the grasps
    (and from the clamp), at most 9 cm per waypoint, and no gripper sweep through a peg.
    """
    a = np.array(action, dtype=np.float32, copy=True)
    last = len(centerline)-1
    lo, hi = grasp_bounds(last+1, task.fixed_first, grasp_ends)
    nodes = np.clip(np.rint(a[:2]*last).astype(int), lo, hi)
    if abs(nodes[0]-nodes[1]) < 4:
        return None
    d = a[2:].reshape(2, 3, 3)*DELTA_SCALE
    # Project continuous waypoints into common height and arc-length constraints.
    for hand, node in enumerate(nodes):
        z = centerline[node, 2]
        for w in range(3):
            dz = np.clip(z+d[hand, w, 2], task.floor, 1.0)-z
            d[hand, w, 2] = dz
            z += dz
    d[0], d[1] = project_waypoint_pair(centerline, *nodes, d[0], d[1])
    if task.fixed_first:
        cumulative = d.cumsum(axis=1)
        arcs = np.r_[0, np.linalg.norm(np.diff(centerline, axis=0), axis=-1).cumsum()]
        for _ in range(12):
            for hand, node in enumerate(nodes):
                offset = centerline[node]+cumulative[hand]-centerline[0]
                distance = np.linalg.norm(offset, axis=-1)
                cumulative[hand] = (centerline[0]+offset*np.minimum(1., arcs[node]/np.maximum(distance, 1e-12))[:, None]
                                    - centerline[node])
            d = np.diff(np.concatenate([np.zeros((2, 1, 3)), cumulative], axis=1), axis=1)
            d[0], d[1] = project_waypoint_pair(centerline, *nodes, d[0], d[1])
            cumulative = d.cumsum(axis=1)
        if any((np.linalg.norm(centerline[node]+cumulative[hand]-centerline[0], axis=-1) > arcs[node]+1e-6).any()
               for hand, node in enumerate(nodes)):
            return None
    heights = centerline[nodes, 2, None]+d[:, :, 2].cumsum(axis=1)
    if heights.min() < task.floor-1e-6 or heights.max() > 1.+1e-6:
        return None
    if np.linalg.norm(d, axis=-1).max() > .09+1e-6:
        return None
    for hand, node in enumerate(nodes):
        start = centerline[node].copy()
        for waypoint in d[hand]:
            trace = start+np.linspace(0, 1, 16)[:, None]*waypoint
            for x, y, r, h in task.pegs:
                bad = (np.linalg.norm(trace[:, :2]-[x, y], axis=-1) < r+task.radius-.0005) & (trace[:, 2] < TABLE_Z+h+task.radius)
                if bad.any():
                    return None
            start += waypoint
    a[:2] = nodes/last
    a[2:] = d.reshape(-1)/DELTA_SCALE
    return a


def probe_action(index, count, pre, task):
    """The six prescribed calibration probes (lateral, longitudinal and lift motions per hand).

    If the default grasp pair is infeasible on the observed shape, deterministic
    alternate interior pairs are tried at half and quarter amplitude.
    """
    d = np.zeros((2, 3, 3))
    if count != 6:
        raise ValueError('Six declared probes are used')
    hand = index % 2
    if index < 2:
        d[hand, 0, 0] = .012*(-1 if hand else 1)
    elif index < 4:
        d[hand, 0, 1] = .012*(-1 if hand else 1)
    else:
        d[hand, 0, 2] = .015
        d[hand, 2, 2] = -.015
    direct = feasible(action_vector(5/27, 22/27, *d), pre, task)
    if direct is not None:
        return direct
    for scale in (.5, .25):
        for pair in ((8/27, 24/27), (12/27, 25/27), (3/27, 20/27), (1/27, 26/27)):
            candidate = feasible(action_vector(*pair, *(d*scale)), pre, task)
            if candidate is not None:
                return candidate
    return None


# --------------------------------------------------------------------------- learned model
class LearnedDynamics:
    """Frozen R-HDLO predictor with online inference of the mechanics code z.

    ``context`` is (pre, post, actions) of completed interactions at the task's physical
    stations; they are resampled to the model's 28 observation stations. After every
    valid executed action the interaction is appended (at most ``max_context`` most
    recent kept) and z is refit from the encoder estimate.
    """
    shared_checkpoints = {}
    shared_refinement = {}

    def __init__(self, checkpoint, context, task, *, refinement, zero_action_anchor=True, chunk_size=128):
        self.model, self.stats, self.cfg = (self.shared_checkpoints[checkpoint] if checkpoint in self.shared_checkpoints
                                            else load_checkpoint(checkpoint))
        self.device = self.cfg['device']
        self.refinement_batch = self.shared_refinement.get(checkpoint)
        self.task = task
        pegs = task.pegs
        self.field = PegField(pegs[:, :2], pegs[:, 2], pegs[:, 3], TABLE_Z)
        self.refinement = refinement
        self.zero_action_anchor = zero_action_anchor
        self.chunk_size = chunk_size
        self.context = tuple(material_resample(a, OBSERVATION_NODES) if i < 2 else np.array(a, copy=True)
                             for i, a in enumerate(context))
        self.adaptations = []
        self.model.eval().requires_grad_(False)
        self._fit()

    def _fit(self):
        context = self.context
        b = build_context(context, stats=self.stats, device=self.device)
        with torch.no_grad():
            self.z, _ = self.model.encoder(b['ctx_pre'], b['ctx_post'], b['ctx_action'])
        pre, post, actions = context
        b = build_model_input(pre, actions, self.field, stats=self.stats, device=self.device, targets=post,
                              obstacle_mode=bool(self.model.dynamics.obst_points))
        initial = self.z.detach().clone()
        # Fit the same anchored, clamped predictor the planner rolls out; keep each
        # world's best regularized iterate.
        options = dict(steps=self.refinement['steps'], lr=self.refinement['lr'],
                       anchor_weight=self.refinement['anchor_weight'],
                       zero_action_anchor=self.zero_action_anchor, fixed_first_node=bool(self.task.fixed_first),
                       retain_best=True)
        if self.refinement_batch:
            self.z, info = self.refinement_batch.fit(b, initial, **options)
        else:
            self.z, info = refine_latents(self.model.dynamics, b, initial, **options)
        info.update(initial_z=initial.cpu().tolist(), refined_z=self.z.cpu().tolist(), context_interactions=len(pre))
        self.adaptations.append(info)

    def observe(self, pre, action, post, execution):
        if not execution['valid'] or execution['grasp_error_max_m'] > self.refinement['tracking_error_limit_m']:
            return dict(used=False, reason='Invalid state or grasp tracking')
        action = np.asarray(execution.get('executed_action', action))
        if not all(np.isfinite(a).all() for a in (pre, action, post)):
            return dict(used=False, reason='Nonfinite observation')
        limit = self.refinement['max_context']
        self.context = tuple(np.concatenate([history, np.asarray(new)[None]], axis=0)[-limit:]
                             for history, new in zip(self.context, (material_resample(pre, OBSERVATION_NODES),
                                                                     material_resample(post, OBSERVATION_NODES), action)))
        tick = time.time()
        self._fit()
        return dict(used=True, seconds=time.time()-tick, **self.adaptations[-1])

    def set_observation(self, centerline):
        self.observation = np.array(centerline, copy=True)

    def rollout(self, actions):
        """Predicted centerlines (K, H, N, 3) for K action sequences of length H."""
        if len(actions) > self.chunk_size:
            return np.concatenate([self.rollout(actions[i:i+self.chunk_size])
                                   for i in range(0, len(actions), self.chunk_size)])
        cur = np.repeat(self.observation[None], len(actions), axis=0)
        states = []
        with torch.no_grad():
            for h in range(actions.shape[1]):
                sampled = material_resample(cur, OBSERVATION_NODES)
                b = build_model_input(sampled, actions[:, h], self.field, stats=self.stats, device=self.device,
                                      obstacle_mode=bool(self.model.dynamics.obst_points))
                pred = self.model.dynamics(b['pre'], b['action'], b['pegs'], self.z.expand(len(cur), -1),
                                           b['peg_mask'], b['node_mask'])
                predicted = denorm_pos(pred.cpu().numpy(), self.stats)
                if self.zero_action_anchor:
                    # x + f(x, a, z) - f(x, hold with the same grasps, z)
                    null = b['action'].clone()
                    null[:, 2:] = 0.
                    pred0 = self.model.dynamics(b['pre'], null, b['pegs'], self.z.expand(len(cur), -1),
                                                b['peg_mask'], b['node_mask'])
                    predicted = sampled+predicted-denorm_pos(pred0.cpu().numpy(), self.stats)
                if cur.shape[1] == OBSERVATION_NODES:
                    cur = predicted
                else:
                    cur = cur+material_resample(predicted-sampled, cur.shape[1])
                if self.task.fixed_first:
                    cur[:, 0] = self.observation[0]
                states.append(cur)
        return np.stack(states, axis=1)


# --------------------------------------------------------------------------- objective
CROSSING_CONTACT = dict(hard_m=.005, soft_from_m=.001, weight=2., require_over_above=True, window_floor_m=0.)


def crossing_contact_terms(pred, options, task, *, self_contact_hard_m, self_contact_weight=0.):
    """Windowed forecast self-contact: (valid[K], extra cost[H,K]).

    Pairs between the two declared crossing branches may overlap by up to
    ``max(hard_m, window_floor_m)`` provided the declared over branch is on top wherever
    they overlap by more than ``soft_from_m``. Overlap beyond ``soft_from_m`` costs
    ``weight*(overlap-soft_from_m)/.04`` per horizon step. Other nonadjacent pairs keep
    the ordinary tolerance.
    """
    unknown = set(options)-set(CROSSING_CONTACT)
    if unknown:
        raise ValueError(f'Unknown crossing-contact settings: {sorted(unknown)}')
    o = dict(CROSSING_CONTACT, **options)
    spec = task.self_crossing
    if not spec:
        raise ValueError('Crossing contact requires a declared self-crossing')
    other, window, above = self_clearance_split(pred, task.radius, crossing_window_pairs(pred.shape[-2], spec), spec)
    valid = (other >= -self_contact_hard_m).all(axis=1)
    valid &= (window >= -max(o['hard_m'], o['window_floor_m'])).all(axis=1)
    if o['require_over_above']:
        valid &= (above | (window >= -o['soft_from_m'])).all(axis=1)
    extra = o['weight']*np.maximum(-window.T-o['soft_from_m'], 0)/.04
    if self_contact_weight:
        extra = extra+self_contact_weight*np.maximum(-other.T-.001, 0)/.04
    return valid, extra


def prediction_objective(pred, evaluator, task, *, discount=1., terminal_weight=0., self_contact_hard_m=.001,
                         self_contact_weight=0., peg_contact_hard_m=.001, crossing_contact=None):
    """Cost of predicted rollouts (K, H, N, 3); invalid forecasts cost 1e6."""
    costs = []
    for h in range(pred.shape[1]):
        c, _ = evaluator(torch.as_tensor(pred[:, h], dtype=torch.float32), terminal=h == pred.shape[1]-1)
        costs.append(c.numpy())
    valid = (np.isfinite(pred).all(axis=(1, 2, 3))
             & (np.abs(pred).max(axis=(1, 2, 3)) < 2)
             & (pred[..., 2].min(axis=(1, 2)) >= .748)
             & (np.linalg.norm(np.diff(pred, axis=2), axis=-1).max(axis=(1, 2)) < 1.3*evaluator.physical_spacing))
    valid &= peg_clearance_ok(pred, task.pegs, task.radius, peg_contact_hard_m).all(axis=1)
    if evaluator.check_self_contact and crossing_contact is not None:
        okay, extra = crossing_contact_terms(pred, crossing_contact, task, self_contact_hard_m=self_contact_hard_m,
                                             self_contact_weight=self_contact_weight)
        valid &= okay
        costs = np.asarray(costs)+extra
    elif evaluator.check_self_contact:
        if self_contact_weight:
            clearance = minimum_self_clearance(pred, task.radius)
            valid &= (clearance >= -self_contact_hard_m).all(axis=1)
            costs = np.asarray(costs)+self_contact_weight*np.maximum(-clearance.T-.001, 0)/.04
        else:
            valid &= self_clearance_ok(pred, task.radius, self_contact_hard_m).all(axis=1)
    if not 0 < discount <= 1 or terminal_weight < 0:
        raise ValueError('Invalid horizon cost weights')
    if discount == 1. and terminal_weight == 0.:
        combined = np.mean(costs, axis=0)
    else:
        weights = discount**np.arange(len(costs))
        weights[-1] += terminal_weight
        combined = np.average(costs, axis=0, weights=weights)
    return np.where(valid, combined, 1e6), valid, pred


def observation_relative_objective(horizon_objective, current, evaluator, task):
    """Forecast contact tolerances relative to the observed overlap (returns a copy).

    An observed centerline can already overlap a peg or another strand by more than the
    1 mm forecast tolerance, which would reject every candidate including holding still.
    Predictions may keep the observed overlap but not deepen it by more than 1 mm.
    """
    horizon_objective = dict(horizon_objective)
    peg_now = float(minimum_peg_clearance(current[None], task.pegs, task.radius)[0])
    horizon_objective['peg_contact_hard_m'] = float(np.clip(-peg_now+.001, .001, .015))
    if evaluator.check_self_contact:
        self_now = float(minimum_self_clearance(current[None], task.radius)[0])
        horizon_objective['self_contact_hard_m'] = max(horizon_objective.get('self_contact_hard_m', .001),
                                                       float(np.clip(-self_now+.001, .001, .015)))
        if horizon_objective.get('crossing_contact') is not None:
            spec = task.self_crossing
            _, window_now, above_now = self_clearance_split(current[None], task.radius,
                                                            crossing_window_pairs(len(current), spec), spec)
            contact = dict(horizon_objective['crossing_contact'],
                           window_floor_m=float(np.clip(-float(window_now[0])+.001, .001, .015)))
            soft = contact.get('soft_from_m', CROSSING_CONTACT['soft_from_m'])
            if contact.get('require_over_above', True) and not above_now[0] and window_now[0] < -soft:
                # The observation itself rests reversed in contact; requiring the declared
                # order would reject every forecast, including the hold.
                contact['require_over_above'] = False
            horizon_objective['crossing_contact'] = contact
    return horizon_objective


def settled_success(info, evaluator):
    """Success: all five settled observations pass the shape contract and capsule endpoints."""
    observations = info.get('settled_centerlines', [])
    values = [evaluator.numpy(np.asarray(state)) for state in observations]
    good = len(values) == 5 and all(sat >= 1 for _, sat in values)
    ends = info.get('settled_physical_endpoints', [])
    good = good and len(ends) == 5 and all(evaluator.valid_physical(e) for e in ends)
    return good, values


# --------------------------------------------------------------------------- MPPI
def plan_action(backend, current, evaluator, rng, config, task, progress=None):
    """One MPPI replan from the observed centerline; returns (first action, diagnostics).

    Each iteration draws K candidate sequences (shape-transport proposals, local
    perturbations of the importance mean and elites, optional topology rows and an
    exact hold), rolls them out with the learned model and reweights. The weighted
    mean, best sample and hold are verified before the first action is returned; the
    rest of the chosen sequence warm-starts the next replan.
    """
    grasp_ends = bool(config.get('grasp_ends', False))
    backend.set_observation(current)
    horizon_policy = config['endpoint_finishing_horizon']
    # Endpoint finishing: plan with H=1 once the peg contract (and, when required, the
    # declared self-crossing) is observed valid; return to H=2 when it is lost.
    geometry = evaluator.contract.geometry(current)
    crossing_ok = True
    crossing_gate = None
    if horizon_policy.get('require_self_crossing'):
        crossing = self_crossing_geometry(current, task.self_crossing)
        crossing_ok = bool(crossing['valid'][0])
        crossing_gate = dict(required=True, crossing_valid=crossing_ok, crossing_present=bool(crossing['present'][0]),
                             vertical_separation_m=float(crossing['vertical_separation_m'][0]))
    if evaluator.contract.valid(current)[0] and crossing_ok:
        backend.endpoint_finishing = True
    elif not geometry['sides'][0].all() or (geometry['winding'][0] != 0).any() or not crossing_ok:
        backend.endpoint_finishing = False
    horizon = horizon_policy['finishing' if getattr(backend, 'endpoint_finishing', False) else 'routing']
    k = config['samples']
    evaluator = SuccessObjective(evaluator, free_first=not task.fixed_first, **config['planning_objective'])
    stage_info = None
    if config.get('peg_subgoals'):
        if not hasattr(backend, 'route_stages'):
            backend.route_stages = RouteStages(evaluator.contract)
        stage_info = backend.route_stages.observe(current)
        if stage_info['active'] != stage_info['previous']:
            backend.warm_start = None
        evaluator = StageObjective(evaluator, backend.route_stages, **config['peg_subgoals'])
    if config.get('geometric_guidance'):
        evaluator = GuidedObjective(evaluator, self_crossing=task.self_crossing, **config['geometric_guidance'])
    topology = None
    if config.get('topology_proposals'):
        # Protected over-under/loop rows; the phase is a function of the observation.
        if not hasattr(backend, 'topology'):
            backend.topology = TopologyProposer(evaluator.contract, task.self_crossing, task.pegs, task.radius, task.floor,
                                                task.fixed_first, grasp_ends, **config['topology_proposals'])
        topology = backend.topology.observe(current, stage_info)
        changed = topology['phase'] != getattr(backend, 'topology_phase', None)
        if changed:
            backend.warm_start = None
        backend.topology_phase = topology['phase']
        topology.update(previous_phase_changed=bool(changed), iterations=[])
    mean, best = getattr(backend, 'warm_start', None), None
    best_cost = float('inf')
    attempts_total = 0
    valid_total = 0
    if mean is not None and len(mean) != horizon:
        null = mean[-1:].copy()
        null[:, 2:] = 0.
        mean = np.concatenate([mean[:horizon], np.repeat(null, max(0, horizon-len(mean)), axis=0)])
    ends = dict(grasp_ends=True) if grasp_ends else {}
    project = lambda actions, cable: feasible_batch(actions, cable, task.pegs, task.radius, task.floor, task.fixed_first,
                                                    **ends, **config.get('feasibility_options', {}))
    cap = None
    if config.get('geometry_refinement_cap'):
        # Shorten already-correct near-goal motions to 6/15 mm (fine/medium), else 9 cm.
        cap = refinement_cap(current, evaluator, free_first=not task.fixed_first, self_crossing=task.self_crossing,
                             **config['geometry_refinement_cap'])
        physical_project = project
        project = lambda actions, cable: bounded_proposal_project(actions, cable, physical_project, cap)
    horizon_objective = dict(config.get('horizon_objective', {}))
    horizon_objective = observation_relative_objective(horizon_objective, current, evaluator, task)
    remaining = np.linalg.norm(current-evaluator.target, axis=-1).max()
    motion_sigma = float(np.clip(remaining*.08, .0005, .007))/DELTA_SCALE
    local_fraction = config.get('local_fraction', .5)
    local_sigma = config.get('local_sigma', .20)
    elite_count = int(config.get('elite_count', 0))
    if not 0 <= local_fraction < 1 or local_sigma <= 0 or elite_count < 0 or k < 2:
        raise ValueError('Invalid MPPI settings')
    proposal_options = dict(adaptive_corrections=True,
                            structured_transports=bool(config.get('structured_transports', False)))
    if grasp_ends:
        proposal_options.update(grasp_ends=True, fixed_first=bool(task.fixed_first))
    previous = None
    blocker = None
    if config.get('ineffective_grasps'):
        if not hasattr(backend, 'ineffective'):
            backend.ineffective = IneffectiveGrasps(**config['ineffective_grasps'])
        blocker = backend.ineffective
    quotas = {}
    topology_rows = topology_previous = best_family = None
    if topology is not None:
        nominal = backend.topology.nominal_quota(k)
        if int(round(k*local_fraction))+nominal+1 > k:
            raise ValueError('Topology quota overlaps the local-refinement rows or the hold candidate')
        quotas = backend.topology.quotas(k, topology['phase'])
        topology.update(quota=int(sum(quotas.values())), quotas=quotas)
    for iteration in range(config['iterations']):
        if progress:
            progress(dict(stage='proposing', iteration=iteration+1))
        candidates, attempts = shape_proposals(rng, current, evaluator, k, horizon, project, **proposal_options)
        attempts_total += attempts
        if mean is not None:
            # Perturb the importance mean and the preceding iteration's elites; each
            # center keeps its own grasp stations.
            centers = [mean]
            if elite_count and previous is not None:
                order = np.argsort(previous[1])[:elite_count]
                centers += [previous[0][i] for i in order if previous[1][i] < 1e6]
            if topology_previous is not None and backend.topology.family_elites:
                rows_, scores_ = topology_previous
                order = np.argsort(scores_)[:backend.topology.family_elites]
                centers += [rows_[i] for i in order if scores_[i] < 1e6]
            count = int(round(k*local_fraction))
            base = np.stack([centers[i % len(centers)] for i in range(count)])
            noise = rng.normal(0, local_sigma, base.shape)
            noise[:, :, 2:] *= motion_sigma/.20
            noise[:, :, :2] = 0.
            local, okay = project(base+noise, current)
            rows = np.flatnonzero(okay.all(axis=1))
            candidates[rows] = local[rows]
        if quotas:
            # Fresh protected rows in [K-1-Q, K-1), before the hold at K-1.
            total = sum(quotas.values())
            rows_, families_, shortfall_, counts_ = backend.topology.proposals(current, quotas, horizon, rng, project)
            start = k-1-total
            candidates[start:start+len(rows_)] = rows_
            topology_rows = (start, families_)
            topology['iterations'].append(dict(rows=[int(start), int(start+len(rows_))], shortfall=shortfall_,
                                               valid_rows=counts_))
        # An exact (projected) hold candidate in every iteration.
        hold = candidates[-1:].copy()
        hold[..., 2:] = 0.
        held, okay = project(hold, current)
        if okay.all():
            candidates[-1] = held[0]
        if progress:
            progress(dict(stage='predicting', iteration=iteration+1, candidates=k))
        objective, valid, _ = prediction_objective(backend.rollout(candidates), evaluator, task, **horizon_objective)
        if blocker is not None:
            barred = blocker.mask(candidates[:, 0], len(current))
            if (valid & ~barred).any():
                valid = valid & ~barred
                objective = np.where(valid, objective, 1e6)
        valid_total += int(valid.sum())
        if not valid.any():
            continue
        previous = (candidates, objective)
        j = int(np.argmin(objective))
        family = None
        if topology_rows is not None:
            start, families_ = topology_rows
            stop = start+len(families_)
            family = str(families_[j-start]) if start <= j < stop else None
            topology['iterations'][-1].update(winner_family=family, winner_index=j)
            topology_previous = (candidates[start:stop], objective[start:stop]) if stop > start else None
        if objective[j] < best_cost:
            best, best_cost = candidates[j].copy(), float(objective[j])
            best_family = family
        # Importance-weighted mean within the best sample's grasp mode.
        raw, _ = weighted_grasp_mode(candidates, objective, len(current), config['temperature'])
        seq = [feasible(a, current, task, grasp_ends) for a in raw]
        mean = np.stack(seq) if all(a is not None for a in seq) else best.copy()
    if best is None:
        raise RuntimeError('No valid forward-model rollout')
    # Verify the weighted mean, best sample and hold.
    null = best.copy()
    null[:, 2:] = 0.
    projected, okay = project(null[None], current)
    null = projected[0] if okay.all() else best.copy()
    checks = np.stack([mean, best, null])
    check_feasible = np.ones(len(checks), bool)
    if cap is not None or config.get('feasibility_options'):
        checks, okay = project(checks, current)
        check_feasible = okay.all(axis=1)
    if progress:
        progress(dict(stage='verifying_final_choices', candidates=3))
    objective, valid, pred = prediction_objective(backend.rollout(checks), evaluator, task, **horizon_objective)
    valid &= check_feasible
    if blocker is not None:
        barred = blocker.mask(checks[:, 0], len(current))
        if (valid & ~barred).any():
            valid &= ~barred
    objective = np.where(valid, objective, 1e6)
    if not valid.any():
        raise RuntimeError('Final candidate verification failed')
    selected = int(np.argmin(objective))
    backend.warm_start = np.concatenate([checks[selected, 1:], null[-1:]], axis=0)
    return checks[selected, 0], dict(
        proposal_attempts=attempts_total, planning_horizon=horizon, planning_samples=k,
        endpoint_finishing=bool(getattr(backend, 'endpoint_finishing', False)),
        **({'crossing_gate': crossing_gate} if crossing_gate is not None else {}),
        **({'topology': dict(topology, best_family=best_family,
                             selected_from_topology=bool(selected == 1 and best_family is not None))}
           if topology is not None else {}),
        valid_candidates=valid_total, selected_mean=selected == 0,
        selected_null=bool(selected == 2 and np.abs(checks[selected, :, 2:]).max() < 1e-9),
        selected_sequence=checks[selected].tolist(), predicted_states=pred[selected].tolist(),
        verified_plan_cost=float(objective[selected]), proposal_cap_m=cap, route_stage=stage_info,
        horizon_objective=horizon_objective,
        guidance_components=(dict(observed=evaluator.report(current), predicted_first=evaluator.report(pred[selected, 0]),
                                  predicted_last=evaluator.report(pred[selected, -1]))
                             if config.get('geometric_guidance') else None),
        predicted_first_state=pred[selected, 0])
