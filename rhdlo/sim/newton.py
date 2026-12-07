"""Newton AVBD hose execution with virtual bimanual grasps.

The hose is a rod of rigid capsules (Newton ``add_rod``) on a table with cylindrical
pegs. An action grasps two capsules and drives each along three incremental waypoints
(32/60 s per leg); the grasps then release and the hose settles for 4 s. Five settled
observations 0.2 s apart in the final second are recorded for the success test.
Several independent hoses (worlds) are simulated in one batched model.
"""
from __future__ import annotations

from concurrent.futures import Future
import queue
import threading
import time

import numpy as np
import warp as wp
import newton
from newton.solvers import SolverVBD

from rhdlo.data import DELTA_SCALE

# Post-release bound: 0.2 s at <=0.25 m/s and <=25 rad/s. Kinematic grasps can press
# capsules into pegs or stretch joints; bounding speeds briefly after release lets that
# violation relax instead of launching the hose.
RELEASE_LIMIT = dict(linear_mps=.25, angular_radps=25., frames=12)
UNBOUNDED = 1.e9
LEG_FRAMES = 32           # 32/60 s per waypoint leg
SETTLE_FRAMES = 240       # 4 s released settle


@wp.kernel
def drive_bodies(q: wp.array(dtype=wp.transform), qd: wp.array(dtype=wp.spatial_vector),
                 mask: wp.array(dtype=wp.int32), start: wp.array(dtype=wp.vec3),
                 delta: wp.array(dtype=wp.vec3), tick: wp.array(dtype=wp.int32), steps: int, after: int):
    i = wp.tid()
    if mask[i] > 0:
        alpha = wp.min(float(tick[0]+after)/float(steps), 1.0)
        q[i] = wp.transform(start[i]+alpha*delta[i], wp.transform_get_rotation(q[i]))
        qd[i] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def bound_body_velocity(qd: wp.array(dtype=wp.spatial_vector), limit: wp.array(dtype=float)):
    i = wp.tid()
    v = wp.vec3(qd[i][0], qd[i][1], qd[i][2])
    w = wp.vec3(qd[i][3], qd[i][4], qd[i][5])
    sv = wp.length(v)
    sw = wp.length(w)
    if sv > limit[0]:
        v = v*(limit[0]/sv)
    if sw > limit[1]:
        w = w*(limit[1]/sw)
    qd[i] = wp.spatial_vector(v[0], v[1], v[2], w[0], w[1], w[2])


@wp.kernel
def advance(tick: wp.array(dtype=wp.int32)):
    tick[0] += 1


def endpoints(centers):
    """Capsule joint positions: shared midpoints, extrapolated half a spacing at both tips."""
    c = np.asarray(centers)
    return np.concatenate([c[:1]-(c[1:2]-c[:1])/2, (c[:-1]+c[1:])/2, c[-1:]+(c[-1:]-c[-2:-1])/2])


def capsule_ends(poses, spacing):
    """Both actual capsule-axis ends, using measured xyzw orientations."""
    q = np.asarray(poses)
    v = np.zeros_like(q[..., :3])
    v[..., 2] = spacing/2
    xyz = q[..., 3:6]
    w = q[..., 6:7]
    offset = v+2*np.cross(xyz, np.cross(xyz, v)+w*v)
    return np.stack([q[..., :3]-offset, q[..., :3]+offset], axis=-2)


def execution_integrity(state, initial):
    state = np.asarray(state)
    points = state[:, :3]
    lengths = np.linalg.norm(np.diff(np.asarray(initial), axis=0), axis=-1)
    ratio = float((np.linalg.norm(np.diff(points, axis=0), axis=-1)/lengths).max())
    return bool(np.isfinite(state).all() and np.abs(points).max() < 2 and
                points[:, 2].min() >= .748 and ratio < 1.3), ratio


class AVBDRod:
    """Batched Newton AVBD rods, one per world, sharing the task's pegs."""

    def __init__(self, initial, pegs, materials, *, radius, fixed_first, iterations, substeps,
                 release_limit=None, density=800.):
        self.K = len(materials)
        self.N = len(initial)
        self.initial = np.asarray(initial)
        self.release_limit = dict(release_limit) if release_limit else None
        if not isinstance(substeps, int) or substeps < 2 or substeps % 2:
            raise ValueError('Frame capture requires an even positive number of substeps')
        self.radius = radius
        self.dt = 1/(60*substeps)
        self.substeps = substeps
        self.fixed_first = bool(fixed_first)
        self.drive_steps = round((LEG_FRAMES/60)/self.dt)
        builder = newton.ModelBuilder(gravity=-9.81)
        SolverVBD.register_custom_attributes(builder, dahl_defaults_enabled=False)
        self.groups = []
        for k, material in enumerate(materials):
            cfg = newton.ModelBuilder.ShapeConfig(density=density, ke=1e5, kd=1., mu=material['friction'],
                                                  margin=0., gap=.005)
            builder.begin_world(label=f'candidate{k}')
            pts = [wp.vec3(*p) for p in endpoints(initial)]
            quats = newton.utils.create_parallel_transport_cable_quaternions(pts)
            ids, _ = builder.add_rod(pts, quaternions=quats, radius=radius, cfg=cfg,
                                     stretch_stiffness=2e5, stretch_damping=1., bend_stiffness=material['bend'],
                                     bend_damping=material['damping'], body_frame_origin='com', label=f'cable{k}')
            self.groups.append(np.asarray(ids)[:, None])
            builder.add_ground_plane(height=.75, cfg=cfg, label=f'table{k}')
            for j, (x, y, r, h) in enumerate(pegs):
                builder.add_shape_cylinder(body=-1, xform=wp.transform(wp.vec3(x, y, .75+h/2), wp.quat_identity()),
                                           radius=r, half_height=h/2, cfg=cfg, label=f'peg{k}_{j}')
            builder.end_world()
        builder.color()
        self.model = builder.finalize()
        self.model.soft_contact_ke = 1e5
        self.model.soft_contact_kd = 1.
        self.model.soft_contact_mu = .8
        self.solver = SolverVBD(self.model, iterations=iterations, particle_enable_self_contact=False,
                                particle_self_contact_radius=.25*radius, particle_self_contact_margin=.5*radius,
                                particle_enable_tile_solve=False, rigid_contact_hard=False,
                                rigid_body_particle_contact_buffer_size=512)
        self.s0 = self.model.state()
        self.s1 = self.model.state()
        self.control = self.model.control()
        self.pipeline = newton.CollisionPipeline(self.model, broad_phase='explicit', soft_contact_margin=.01,
                                                 deterministic=True)
        self.contacts = self.pipeline.contacts()
        self.rest = self.s0.body_q.numpy().copy()
        self.size = len(self.rest)
        device = self.model.device
        self.mask = wp.zeros(self.size, dtype=wp.int32, device=device)
        self.origin = wp.zeros(self.size, dtype=wp.vec3, device=device)
        self.delta = wp.zeros(self.size, dtype=wp.vec3, device=device)
        self.tick = wp.zeros(1, dtype=wp.int32, device=device)
        self.velocity_bound = wp.array([UNBOUNDED, UNBOUNDED], dtype=float, device=device)
        self.original_flags = self.model.body_flags.numpy().copy()
        self.graph = None
        # Compile once before capture, then restore the declared initial observation.
        self._frame()
        if device.is_cuda:
            with wp.ScopedCapture(device=device) as capture:
                self._frame()
            self.graph = capture.graph
        self.set_observation(initial)

    def _frame(self):
        device = self.model.device
        for _ in range(self.substeps):
            wp.launch(drive_bodies, self.size, [self.s0.body_q, self.s0.body_qd, self.mask, self.origin, self.delta,
                                                self.tick, self.drive_steps, 0], device=device)
            self.s0.clear_forces()
            self.model.collide(self.s0, self.contacts, collision_pipeline=self.pipeline)
            self.solver.step(self.s0, self.s1, self.control, self.contacts, self.dt)
            if self.release_limit:
                wp.launch(bound_body_velocity, self.size, [self.s1.body_qd, self.velocity_bound], device=device)
            wp.launch(drive_bodies, self.size, [self.s1.body_q, self.s1.body_qd, self.mask, self.origin, self.delta,
                                                self.tick, self.drive_steps, 1], device=device)
            wp.launch(advance, 1, [self.tick], device=device)
            self.s0, self.s1 = self.s1, self.s0

    def frames(self, count):
        for _ in range(count):
            if self.graph is None:
                self._frame()
            else:
                wp.capture_launch(self.graph)

    def centers(self):
        values = self.s0.body_q.numpy()[..., :3]
        return np.stack([values[g].mean(1) for g in self.groups])

    def set_observation(self, centerline):
        """Place every rod on a centerline (one shared or one per world), at rest."""
        c = np.asarray(centerline)
        q = self.rest.copy()
        if c.ndim == 2:
            centers = np.broadcast_to(c, (self.K, self.N, 3))
        elif c.shape == (self.K, self.N, 3):
            centers = c
        else:
            raise ValueError(f'Expected one centerline or {self.K} independent centerlines, got {c.shape}')
        for groups, current in zip(self.groups, centers):
            pts = [wp.vec3(*p) for p in endpoints(current)]
            quat = np.asarray(newton.utils.create_parallel_transport_cable_quaternions(pts))
            q[groups[:, 0], :3] = current
            q[groups[:, 0], 3:] = quat
            if self.fixed_first:
                q[groups[0, 0]] = self.rest[groups[0, 0]]
        for state in (self.s0, self.s1):
            state.body_q.assign(q)
            state.body_qd.zero_()
        self.pin(None)
        self.solver.reset(self.s0, flags=0)

    def pin(self, indices):
        """Make the clamped first capsule and the grasped capsules (if any) kinematic."""
        mask = np.zeros(self.size, np.int32)
        if self.fixed_first:
            for group in self.groups:
                mask[group[0].ravel()] = 1
        if indices is not None:
            for k, pair in enumerate(indices):
                mask[self.groups[k][pair].ravel()] = 1
        self.mask.assign(mask)
        if self.fixed_first:
            self.origin.assign(self.s0.body_q.numpy()[..., :3])
            self.delta.zero_()
            self.tick.zero_()
        flags = self.original_flags.copy()
        flags[mask > 0] |= int(newton.BodyFlags.KINEMATIC)
        self.model.body_flags.assign(flags)
        self.solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

    def execute(self, actions):
        """Drive both grasps through three legs, release, settle; record settled observations."""
        actions = np.asarray(actions)
        # The planner's feasibility projection already applied the task's grasp bounds.
        indices = np.clip(np.rint(actions[:, :2]*(self.N-1)).astype(int), 1 if self.fixed_first else 0, self.N-1)
        paths = actions[:, 2:].reshape(self.K, 2, 3, 3)*DELTA_SCALE
        self.pin(indices)
        tracking = []
        for waypoint in range(3):
            start = self.s0.body_q.numpy()[..., :3].copy()
            self.origin.assign(start)
            delta = np.zeros((self.size, 3), np.float32)
            for k, pair in enumerate(indices):
                for hand, node in enumerate(pair):
                    delta[self.groups[k][node]] = paths[k, hand, waypoint]
            self.delta.assign(delta)
            self.tick.zero_()
            self.frames(LEG_FRAMES)
            reached = self.s0.body_q.numpy()[..., :3]
            tracking.append([max(float(np.linalg.norm(reached[self.groups[k][node]]-start[self.groups[k][node]]
                                                      - paths[k, hand, waypoint], axis=-1).max())
                                 for hand, node in enumerate(pair)) for k, pair in enumerate(indices)])
        self.last_tracking_m = np.max(tracking, axis=0)
        self.pin(None)
        bounded = 0
        if self.release_limit:
            bounded = int(self.release_limit['frames'])
            self.velocity_bound.assign([self.release_limit['linear_mps'], self.release_limit['angular_radps']])
            self.frames(bounded)
            self.velocity_bound.assign([UNBOUNDED, UNBOUNDED])
        self.frames(SETTLE_FRAMES-60-bounded)
        observations, poses = [], []
        for _ in range(5):
            self.frames(12)
            observations.append(self.centers())
            q = self.s0.body_q.numpy()
            poses.append(np.stack([q[g[:, 0]] for g in self.groups]))
        self.last_settled_observations = np.stack(observations, axis=1)
        self.last_settled_body_poses = np.stack(poses, axis=1)
        return self.centers()


class NewtonExecution:
    """Executes committed actions for a batch of hoses and reports full rigid-body states.

    A state is (N, 13): capsule position, xyzw orientation, linear and angular velocity.
    """

    def __init__(self, task, materials, *, iterations=64, substeps=64, release_limit=RELEASE_LIMIT):
        self.task = task
        self.initial = task.rest_centerline()
        self.rod = AVBDRod(self.initial, task.pegs, materials, radius=task.radius, fixed_first=task.fixed_first,
                           iterations=iterations, substeps=substeps, release_limit=release_limit)
        self.K = len(materials)

    def snapshot(self):
        r = self.rod
        q = r.s0.body_q.numpy()
        qd = r.s0.body_qd.numpy()
        return np.stack([np.concatenate([q[g[:, 0]], qd[g[:, 0]]], axis=-1) for g in r.groups])

    def restore(self, states):
        r = self.rod
        states = np.asarray(states)
        if states.shape != (self.K, len(self.initial), 13):
            raise ValueError('Incomplete Newton rigid-body state')
        q = r.rest.copy()
        qd = np.zeros((r.size, 6), np.float32)
        for state, g in zip(states, r.groups):
            q[g[:, 0]] = state[:, :7]
            qd[g[:, 0]] = state[:, 7:]
        r.pin(None)
        for target in (r.s0, r.s1):
            target.body_q.assign(q)
            target.body_qd.assign(qd)
        r.pin(None)
        # Reset solver caches at the settled interaction boundary; the measured body
        # positions, orientations and velocities are retained.
        r.solver.reset(r.s0, flags=0)

    def initialize(self, seeds):
        """Fresh analytical starting shapes from the task's seeded distribution, settled 4 s."""
        self.rod.set_observation(np.stack([self.task.seeded_centerline(s) for s in seeds]))
        self.rod.frames(240)
        return self.snapshot()

    def execute(self, states, actions):
        self.restore(states)
        self.rod.execute(actions)
        final = self.snapshot()
        infos = []
        for i, state in enumerate(final):
            valid, ratio = execution_integrity(state, self.initial)
            info = dict(valid=bool(valid), grasp_error_max_m=float(self.rod.last_tracking_m[i]),
                        settled_centerlines=self.rod.last_settled_observations[i].tolist(),
                        maximum_edge_length_ratio=ratio, elapsed_simulation_s=5.6,
                        simulator='Newton AVBD', executed_action=np.asarray(actions[i]).tolist(),
                        settled_physical_endpoints=capsule_ends(self.rod.last_settled_body_poses[i],
                                                                self.task.spacing).tolist())
            if self.task.fixed_first:
                drift = float(np.abs(final[i, 0]-np.asarray(states)[i, 0]).max())
                info['clamp_state_max_drift'] = drift
                info['valid'] = info['valid'] and drift < 1e-6
            infos.append(info)
        return final, infos


class BatchedExecution:
    """Lets independent trial threads share one batched simulator.

    Each trial calls ``proxy(slot).execute``; once every active trial has submitted an
    action, all are simulated together. Unused slots replay a still reference state.
    """

    def __init__(self, backend, reference):
        self.backend = backend
        self.slots = backend.K
        self.reference = np.array(reference, copy=True)
        self.requests = queue.Queue()
        self.calls = 0
        self.seconds = 0.
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def proxy(self, slot):
        if not 0 <= slot < self.slots:
            raise ValueError('Invalid execution batch slot')
        return ExecutionProxy(self, slot)

    def close(self):
        self.requests.put(None)
        self.thread.join()

    def retire(self, slot):
        """A finished trial no longer participates in the next batch barrier."""
        self.requests.put(('retire', slot))

    def _serve(self):
        with wp.ScopedDevice(self.backend.rod.model.device):
            active = set(range(self.slots))
            pending = {}
            while True:
                request = self.requests.get()
                if request is None:
                    for item in pending.values():
                        item[3].set_exception(RuntimeError('Execution batch closed before all trials arrived'))
                    return
                if request[0] == 'retire':
                    active.discard(request[1])
                else:
                    slot = request[0]
                    if slot not in active or slot in pending:
                        request[3].set_exception(ValueError('Inactive or duplicate execution slot'))
                        continue
                    pending[slot] = request
                if pending and set(pending) == active:
                    self._compute([pending[slot] for slot in sorted(pending)])
                    pending = {}

    def _compute(self, requests):
        try:
            states = np.broadcast_to(self.reference, (self.slots, *self.reference.shape)).copy()
            actions = np.zeros((self.slots, 20), np.float32)
            actions[:, 0] = 5/27
            actions[:, 1] = 22/27
            for slot, state, action, _future in requests:
                states[slot] = state
                actions[slot] = action
            tick = time.monotonic()
            final, infos = self.backend.execute(states, actions)
            self.calls += 1
            self.seconds += time.monotonic()-tick
            for slot, _state, _action, future in requests:
                future.set_result((final[slot].copy(), infos[slot]))
        except BaseException as exc:
            for _slot, _state, _action, future in requests:
                if not future.done():
                    future.set_exception(exc)


class ExecutionProxy:
    def __init__(self, owner, slot):
        self.owner = owner
        self.slot = slot

    def execute(self, state, action):
        future = Future()
        self.owner.requests.put((self.slot, np.array(state, copy=True), np.array(action, copy=True), future))
        return future.result()


class SimulatedHose:
    """One trial's hose: its current full state and the execution backend that advances it."""

    def __init__(self, state, initial, backend):
        self.state = np.array(state, copy=True)
        self.initial = np.array(initial, copy=True)
        self.backend = backend

    def centers(self):
        return self.state[:len(self.initial), :3].copy()

    def snapshot(self):
        return self.state.copy()

    def execute(self, action):
        if isinstance(self.backend, NewtonExecution):
            states, infos = self.backend.execute(self.state[None], np.asarray(action)[None])
            self.state, info = states[0], infos[0]
        else:
            self.state, info = self.backend.execute(self.state, action)
        return self.centers(), info
