"""Dataset for the R-HDLO hose dynamics model.

An episode is one collected npz shard: T cycles x K independent worlds of
transitions. A training item is one transition

    C_t (N,3 resampled), a_t (ACTION_DIM,), C_{t+1} (N,3)   [+ params (P,) for aux supervision]

plus n_ctx CONTEXT transitions drawn from the same cable for the mechanics
property encoder. At deployment the context is a short set of completed
interactions with the cable; in simulation it is other recorded interactions
with the same cable.

Action vector a_t = [s_1, s_2, d_1 (3x3), d_2 (3x3)]: two grasp points as arc
fractions (node-count independent), sorted so s_1 <= s_2, and per gripper three
3D waypoint displacements in meters divided by DELTA_SCALE (see ``action_vector``).
Different action primitives unify on this layout: the (W, 2|3) waypoint deltas
are padded/truncated to N_WAYPOINTS with zero deltas, and planar 2D drags are
lifted to 3D with dz=0.

Variable-resolution centerlines: with n_points="auto" each episode is resampled
to a node count proportional to its cable length (long coiled cables keep their
detail; short pigtails stay compact) and items carry a ``node_mask``; use
``collate_pad`` as the DataLoader collate_fn to pad mixed-N batches.

Pegs are 5-feature obstacle tokens [x, y, z (normalized position), radius, height]
where radius/height are in the SAME normalized length units as positions, so the net
can do real surface geometry: with randomized obstacle fields the model must see
each peg's size, not just a point. Shards may have per-world peg layouts (pegs_k,
peg_mask_k); context transitions are then drawn from the same world.
"""
from __future__ import annotations

import dataclasses
import glob
import hashlib
import zipfile
import json
import os
import tempfile

import numpy as np
import torch
from torch.utils.data import Dataset

from .geometry import resample_centerline
# Normalization and peg featurization live in rhdlo.io (the data->model contract
# shared with evaluation and planning). They are re-exported here so
# `from rhdlo.data import MAX_PEGS` works.
from .io import (DEFAULT_PEG_HEIGHT, DEFAULT_PEG_RADIUS, DEFAULT_TABLE_Z,  # noqa: F401
                 MAX_PEGS, OBST_K, OBST_FEATS, PEG_FEATS, PegField, denorm_pos,
                 norm_pos, norm_pvec, obstacle_points,
                 peg_features)
from .schema import (CONTINUITY_TOL, SCHEMA_VERSION, Segment,  # noqa: F401
                     read_segments)

# Which action the model is conditioned on. The key `deltas` does not mean the same
# thing in every shard: simulation shards store the commanded waypoints under it,
# while real-rig shards store the achieved gripper motion under `deltas` and the
# command under `deltas_cmd`. The command is what a planner has at plan time, so
# "commanded" is the default.
#   "commanded" -- prefer deltas_cmd/deltas_a_cmd/seg_m_cmd/seg_a_cmd when the shard has them
#   "achieved"  -- always read deltas/deltas_a (what the cable actually received)
#   "raw"       -- whatever is stored under `deltas`
ACTION_CHANNELS = ("commanded", "achieved", "raw")
ACTION_CHANNEL_DEFAULT = "commanded"

# Physical-parameter vector layout (auxiliary property supervision and z_mode="params").
# `fixed_end` is a boundary condition rather than a material one: -1 pins the cable's
# first node where it was laid, +1 its last, 0 leaves it free. Like the stiffnesses, it
# changes how the cable responds to a pull and is invisible in any single state.
PARAM_KEYS = ["cable_radius", "cable_length", "cable_density", "bend_stiffness",
              "bend_damping", "stretch_stiffness", "cable_mu", "fixed_end"]
LOG_PARAMS = {"cable_radius", "cable_density", "bend_stiffness", "stretch_stiffness"}
FE_IDX = PARAM_KEYS.index("fixed_end")
N_WAYPOINTS = 3
# s_1, s_2, gripper-1 3x(dx,dy,dz), gripper-2 3x(dx,dy,dz) = 20.
#
# Two symmetric grippers. The action holds only what a controller decides: where each
# gripper takes hold, and where each one goes. Three waypoints per gripper express a
# leg as pick / carry / set-down rather than a straight slide. A static gripper is a
# zero displacement.
#
# The two grippers are interchangeable, so the same physical action has two
# encodings. `action_vector` canonicalizes them by arc position (s_1 <= s_2), which
# removes a symmetry the network would otherwise have to learn and makes an action's
# encoding unique.
ACTION_DIM = 2 + 2 * 3 * N_WAYPOINTS
DELTA_SCALE = 0.12          # drag waypoint magnitude scale [m]
SLACK_SCALE = 0.05
# Named offsets into that layout. Consumers should slice through these rather than by
# hand, so a layout change cannot leave a stale slice behind.
A_S_1, A_S_2 = 0, 1                                         # grasp arc fractions
A_WP_1 = slice(2, 2 + 3 * N_WAYPOINTS)                      # gripper 1 waypoint deltas
A_WP_2 = slice(2 + 3 * N_WAYPOINTS, 2 + 6 * N_WAYPOINTS)    # gripper 2 waypoint deltas
# start offset of every geometric (xy-rotatable) waypoint, both arms. Anything not
# listed here is a frame-independent scalar and must NOT be rotated.
A_WP_OFFSETS = tuple(range(2, 2 + 6 * N_WAYPOINTS, 3))


# ---------------------------------------------------------------------------
# Action sampling: waypoint directions on the upper hemisphere
# ---------------------------------------------------------------------------
# A cable is routed by being lifted over a fixture and set down beside it, which a
# planar action space cannot express. The direction of each arm's motion is therefore
# drawn on the upper half-sphere and the magnitude separately, for both arms. The data
# collector and the planner share this one sampler and these constants, so they
# sample the same action space.
ELEV_MAX = float(np.pi / 2)     # straight up
# The second gripper's share of the step budget, and how often it holds still.
ANCHOR_STEP_FRAC = 0.6
P_ANCHOR_STILL = 0.30
P_FLAT = 0.30                   # keep flat table drags / peg wraps first-class
P_ARCH = 0.25                   # up -> across -> down: lift over a fixture, set down
MAG_JITTER = (0.75, 1.25)       # per-waypoint magnitude spread about the drawn one
AZ_JITTER = 0.12                # [rad] per-waypoint heading wander, so drags can curve
# Close the elevation loop. The elevation draw below is one-sided (the non-arch branch
# clips to [0, elev_max]) and only the arch branch descends, so most sampled actions end
# with the hose above where it started; the grippers release and it falls, a motion
# that is not a function of the model's inputs.
#
# Closing the loop absorbs the accumulated rise into the later waypoints so a manoeuvre
# ends at the height it started. Only the elevation angle changes; per-waypoint
# magnitudes are untouched, so the action-space cap and the magnitude distribution are
# unchanged. Off by default; a collector that enables it records meta["close_elevation"].
CLOSE_ELEVATION = False


def close_elevation_loop(elev, mag):
    """Return elevations whose net rise sum(mag*sin(elev)) is ~0, magnitudes preserved.

    Walks backwards absorbing the residual rise, so an early lift is paid back by the
    later waypoints rather than by flattening the whole path: 'over the fixture and down
    the other side' survives, 'up and let go' does not."""
    s = np.sin(np.asarray(elev, np.float64))
    m = np.asarray(mag, np.float64).reshape(-1)
    if s.size == 0:
        return np.asarray(elev, np.float64)
    rise = float((m * s).sum())
    for i in range(s.size - 1, -1, -1):
        if abs(rise) < 1e-9:
            break
        # how far this waypoint's sine can move before it is a full vertical move
        delta = float(np.clip(-rise / max(m[i], 1e-9), -1.0 - s[i], 1.0 - s[i]))
        s[i] += delta
        rise += m[i] * delta
    return np.arcsin(np.clip(s, -1.0, 1.0))


def hemisphere_deltas(rng, n_wp, lo, hi, *, heading=None, p_still=0.0, p_flat=P_FLAT,
                      p_arch=P_ARCH, elev_max=ELEV_MAX, close_elevation=None):
    """One arm's (n_wp, 3) waypoint displacements in metres: a DIRECTION on the upper
    half-sphere and a MAGNITUDE, per waypoint.

    This is half of the action space -- the other half is which cable point each
    gripper takes -- and it is drawn the same way for both grippers.

    elevation  area-uniform on the hemisphere (sin(elev) ~ U), not uniform in the
               angle: equal density per unit of hemisphere surface, so the shallow
               lifts that most routing moves need are not starved by the crowding
               near the pole. ``p_flat`` of the draws are pinned exactly planar, so a
               table drag stays a common outcome rather than a measure-zero one.
    magnitude  drawn once in [lo, hi] and jittered per waypoint, so a single move is
               one manoeuvre executed at varying speed rather than three unrelated
               hops -- while still not being three identical steps.
    arch       with probability ``p_arch``, the elevation profile is up / across /
               DOWN instead of constant. This is the only place a negative dz is
               drawn, and it is drawn as a deliberate profile rather than as a
               lower-hemisphere direction: lifting a cable over a post and setting it
               down on the far side is one motion, and sampling its descent
               independently would almost never produce it.

    ``heading`` optionally fixes the planar direction (a scripted mode has already
    decided WHERE to drag); the elevation is then layered onto that heading rather
    than replacing it. ``p_still`` is the probability the arm holds its position --
    "one hand pins while the other works" as a sampled outcome, not a hard-coded rule.
    """
    n_wp = int(n_wp)
    d = np.zeros((n_wp, 3), np.float32)
    if n_wp <= 0 or rng.random() < float(p_still):
        return d
    lo, hi = float(lo), float(hi)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= 0.0 or lo < 0.0 or lo > hi:
        raise ValueError(f"hemisphere_deltas needs 0 <= lo <= hi with hi > 0, got {lo}, {hi}")
    if heading is None:
        th = float(rng.uniform(0.0, 2.0 * np.pi))
        h = np.array([np.cos(th), np.sin(th)], np.float64)
    else:
        h = np.asarray(heading, np.float64).reshape(2)
        nh = float(np.linalg.norm(h))
        if nh < 1e-12:
            th = float(rng.uniform(0.0, 2.0 * np.pi))
            h = np.array([np.cos(th), np.sin(th)], np.float64)
        else:
            h = h / nh
    mag = np.clip(float(rng.uniform(lo, hi)) * rng.uniform(*MAG_JITTER, n_wp), lo, hi)
    elev_max = float(np.clip(elev_max, 0.0, ELEV_MAX))
    if n_wp >= 3 and rng.random() < float(p_arch):
        elev = np.zeros(n_wp)
        elev[0] = rng.uniform(0.45, 1.0) * elev_max                  # clear the fixture
        elev[1:-1] = rng.uniform(-0.15, 0.25, n_wp - 2) * elev_max   # carry across
        elev[-1] = -rng.uniform(0.35, 0.90) * elev_max               # set it down
    else:
        e = 0.0 if rng.random() < float(p_flat) else float(np.arcsin(rng.uniform(0.0, 1.0)))
        elev = np.clip(min(e, elev_max) * rng.uniform(0.8, 1.2, n_wp), 0.0, elev_max)
    if (CLOSE_ELEVATION if close_elevation is None else bool(close_elevation)):
        elev = close_elevation_loop(elev, mag)
    az = rng.normal(0.0, AZ_JITTER, n_wp)
    ca, sa = np.cos(az), np.sin(az)
    hx = ca * h[0] - sa * h[1]
    hy = sa * h[0] + ca * h[1]
    ce, se = np.cos(elev), np.sin(elev)
    d[:, 0] = mag * ce * hx
    d[:, 1] = mag * ce * hy
    d[:, 2] = mag * se
    return d


# Two tiers of transition rejection, because they answer different questions.
#
#   INTEGRITY -- the simulator produced a state that is not a physical state at all:
#     non-finite, run away to km scale, or sunk through the table. These are never data
#     under any policy; keeping them poisons the normalization stats and the targets.
#
#   BEHAVIOURAL -- the physics is fine but the outcome is unwanted: the grasp slipped,
#     the cable moved a long way, the arc length changed. Under a physical pinch these
#     cuts matter, since a slipped grasp records an action that never happened. Under a
#     welded or virtual grasp the node cannot slip, so `grasp_failed` is all-False by
#     construction and the motion cuts would only delete the largest motions. Off by
#     default for those engines (see filter_policy).
MAX_MOVE = 0.25            # [m] mean per-node displacement upper bound
STRETCH_TOL = 0.35         # max |Δ arc-length| / arc-length
TABLE_PENETRATION_TOL = 0.005  # [m] tolerate small contact-solver surface compliance
# Default commanded displacement per waypoint above which the simulator is no longer
# repeatable. Enforced at load so a dataset that mixes capped and uncapped shards is
# uniformly learnable.
MAX_WAYPOINT = 0.045
# Uncommanded motion. The cuts above bound what was commanded; this one bounds the
# outcome against that command. Under a virtual/welded grasp the grasped node follows its
# commanded path exactly, so the cable's mean node displacement is normally a fraction of
# it. A row whose cable moved several times the whole path its hands were driven along
# did not get that motion from the action (for example an unfinished settle), and is
# the same class of rejection as a NaN: the outcome is not a function of the input.
# Raising the ratio keeps more rows from a noisy engine; lowering it too far starts
# removing healthy transitions.
UNCOMMANDED_MOTION_RATIO = 2.0
# Absolute allowance added to the ratio, so a deliberately still action (hemisphere_deltas'
# p_still) is judged against a tolerance rather than a ratio against zero.
UNCOMMANDED_MOTION_FLOOR = 0.01   # [m]
FILTER_POLICIES = ("strict", "integrity", "auto")
# engines whose grasp cannot slip -> "auto" resolves to integrity-only for these
NO_SLIP_SIMS = ("virtual", "weld")
# n_points="auto": one node per ~4.5 cm of cable, clamped -- long coiled cables get
# proportionally more nodes instead of being aliased down to a fixed count; items then
# carry a node_mask and DataLoader(collate_fn=collate_pad) pads mixed-N batches.
AUTO_NODE_SPACING, AUTO_N_MIN, AUTO_N_MAX = 0.045, 16, 96


def auto_n_points(length_m: float) -> int:
    return int(np.clip(round(float(length_m) / AUTO_NODE_SPACING),
                       AUTO_N_MIN, AUTO_N_MAX))


def pvec_for(ep, k: int) -> np.ndarray:
    """The material vector for world ``k``: per-world when the shard carries params_k,
    otherwise the shard-wide one. Callers should use this rather than the episode-level
    vector, which for per-world shards is an average over different cables."""
    pk = getattr(ep, "pvec_k", None)
    return ep.pvec if pk is None else pk[int(k)]


# Parameter conventions across engines. PARAM_KEYS follow Newton's parameterization, and
# a key only means the same thing across engines if every collector writes it in Newton's
# units. The PhysX (Isaac) collector writes some keys in native units:
#     cable_mu           same quantity, different units: Newton's cable_mu is a
#                        penalty-contact coefficient on a 100x scale of the Coulomb value
#     bend_damping       a different quantity (joint damping)
#     stretch_stiffness  a different quantity (stretch is carried by rigid joints)
# Only cable_mu has a verified mapping and is converted here; the other two are not the
# same physical parameter and must not be compared across engines.
#
# This matters for z_mode="params", which feeds pvec in as a model input: on unconverted
# labels the normalized value would encode which engine produced the shard rather than
# the friction. Applied at Episode build time, so the index cache stores canonical values.
PARAM_CONVENTION = {"isaac": {"cable_mu": 100.0}}


def canonical_params(params: dict, engine: str) -> dict:
    """Engine-native params -> Newton's convention for the keys with a verified mapping."""
    conv = PARAM_CONVENTION.get(str(engine))
    if not conv:
        return params
    out = dict(params)
    for key, scale in conv.items():
        if key in out:
            out[key] = float(out[key]) * scale
    return out


def param_vector(params: dict) -> np.ndarray:
    # tolerant of missing keys: cross-engine episodes may omit some params, and the
    # learned z is trained end-to-end, so these labels are not required by the loss.
    return np.array([np.log(params.get(k, 1.0)) if k in LOG_PARAMS else params.get(k, 0.0)
                     for k in PARAM_KEYS], np.float32)


def engine_family(meta: dict) -> tuple[str, str]:
    """(raw sim tag, coarse engine FAMILY) for one shard's metadata.

    Module-level rather than inline in ``Episode.__init__`` because the index cache
    rebuilds an Episode from stored metadata and must classify it through exactly this
    code, so a cached engine label always matches a freshly scanned one.
    """
    # Some backends write only meta.engine, others only meta.sim.
    # Keep a useful raw tag while normalizing the family from both fields.
    sim = str(meta.get("sim") or meta.get("engine") or "newton")
    if meta.get("engine_family") == "newton_tet":
        # Batched Newton VBD tet-FEM shards declare this family explicitly; older
        # 'newton_tetfem' shards keep their 'fem' label.
        return sim, "newton_tet"
    # Coarse engine family, for the leave-one-simulator-out split. The raw tags are
    # inconsistent ("xpbd", "genesis_sap_virtual", Newton shards with no sim key),
    # so they cannot be compared directly.
    engine_tag = str(meta.get("engine", ""))
    tags = f"{sim} {engine_tag}".lower().replace("_", "-")
    if "isaac" in tags:
        engine = "isaac"
    elif "xpbd" in tags:
        engine = "xpbd"
    elif ("fem" in tags or "genesis-ipc" in tags or "genesis-sap" in tags
          or "genesis-newton" in tags):
        engine = "fem"
    elif "genesis" in tags:
        # Rigid Genesis rope is not FEM and is a distinct leave-one-engine-out family.
        engine = "genesis"
    else:
        engine = "newton"
    return sim, engine


def resolve_max_waypoint(meta: dict, max_waypoint, path: str) -> float:
    """The action-support ceiling this shard is loaded under (see Episode.__init__)."""
    declared_waypoint = float(meta.get("action_max_waypoint_m", MAX_WAYPOINT))
    if not np.isfinite(declared_waypoint) or declared_waypoint <= 0.0:
        raise ValueError(f"invalid action_max_waypoint_m={declared_waypoint!r}")
    if max_waypoint is None:
        return declared_waypoint
    requested = float(max_waypoint)
    if not np.isfinite(requested) or requested <= 0.0:
        raise ValueError(f"max_waypoint must be finite and positive, got {max_waypoint!r}")
    # Declared shards have an enforced collector contract. A common lower cap is
    # safe; widening it is not. Only undeclared shards may be widened by an
    # explicit, corpus-specific override.
    if "action_max_waypoint_m" in meta and requested > declared_waypoint + 1e-9:
        raise ValueError(
            f"max_waypoint={requested:g} widens declared shard support "
            f"{declared_waypoint:g} in {os.path.basename(path)}")
    return requested


def resolve_filter_policy(meta: dict, sim: str, filter_policy: str) -> tuple[bool, str]:
    """(no_slip, resolved filter policy) -- "auto" resolves by grasp abstraction."""
    no_slip = bool(meta.get("grasp_weld") or meta.get("virtual_grasp")) or \
        any(s in sim for s in NO_SLIP_SIMS)
    resolved = (("integrity" if no_slip else "strict")
                if filter_policy == "auto" else filter_policy)
    return no_slip, resolved


def mechanics_fingerprint(params: dict, meta: dict, engine: str) -> str:
    """Stable identity for the transition law, excluding scene/fixture variables.

    A campaign seed alone is not a physical identity: reusing it after changing contact,
    solver, effective XPBD coefficients, grasp abstraction, or backend can produce a
    different system with the same ``material_id``.  Factorial grouping and cross-file z
    context therefore use this fingerprint in addition to the human-readable ID.
    """
    payload = dict(
        params=params,
        engine=engine,
        sim=meta.get("sim"),
        backend=meta.get("engine"),
        contact=meta.get("contact", {}),
        solver=meta.get("solver", {}),
        effective=meta.get("effective", {}),
        grasp=meta.get("grasp"),
        virtual_grasp=bool(meta.get("virtual_grasp", False)),
        collector_contract=meta.get("collector_contract", "legacy"),
    )
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def material_group_key(episode) -> tuple | None:
    """Cross-corpus identity for one declared physical transition law.

    Dense episode indices are local to a loader and must never coordinate replay/fan
    splits.  A trustworthy key needs both the campaign-namespaced material identifier
    and the mechanics fingerprint; shards without ``material_id`` return None.
    """
    material_id = episode.meta.get("material_id")
    if material_id is None:
        return None
    return ("material", json.dumps(material_id, sort_keys=True, separators=(",", ":")),
            episode.mechanics_fingerprint)


def _pad_waypoints(deltas) -> np.ndarray:
    """(W, 2|3) -> (N_WAYPOINTS, 3). Planar deltas lift to 3D with dz=0; the waypoint
    axis pads/truncates so engines with different numbers of waypoints unify."""
    d = np.asarray(deltas, np.float32)
    if d.ndim == 1:
        d = d.reshape(1, -1)
    if d.shape[-1] == 2:                                    # planar -> 3D
        d = np.concatenate([d, np.zeros((*d.shape[:-1], 1), np.float32)], axis=-1)
    W = d.shape[0]
    if W < N_WAYPOINTS:
        d = np.concatenate([d, np.zeros((N_WAYPOINTS - W, 3), np.float32)], axis=0)
    elif W > N_WAYPOINTS:
        d = d[:N_WAYPOINTS]
    return d


def action_vector(s_1, s_2, deltas_1, deltas_2=None) -> np.ndarray:
    """(two grasp arc fractions, two (W, 2|3) waypoint delta sets [m]) -> (ACTION_DIM,).

    Both grippers are movers. A gripper that holds still is a zero displacement, not a
    separate mode, so the same encoding covers one hand pinning while the other works
    and both hands moving.

    Canonical order: the two grippers are interchangeable, so (s_1, d_1, s_2, d_2) and
    (s_2, d_2, s_1, d_1) are the same physical action. They are sorted by arc position
    so the action has one encoding and the network need not learn the permutation
    symmetry.

    deltas_2=None means "not recorded" (single-arm shards, whose second grasp was
    static) and encodes as zeros.
    """
    d1 = _pad_waypoints(deltas_1)
    d2 = (np.zeros((N_WAYPOINTS, 3), np.float32) if deltas_2 is None
          else _pad_waypoints(deltas_2))
    a, b = float(s_1), float(s_2)
    if b < a:                                   # canonicalize: lower arc fraction first
        a, b, d1, d2 = b, a, d2, d1
    return np.concatenate([[a, b],
                           d1.reshape(-1) / DELTA_SCALE,
                           d2.reshape(-1) / DELTA_SCALE]).astype(np.float32)


class Episode:
    """One collected npz: transitions of one cable (fixed physical params).

    n_points may be an int (fixed resampling) or "auto" (length-proportional
    node count, see auto_n_points).

    Schema v1 and v2 load through this one path (see rhdlo/schema.py). A v1 shard --
    one cable in one scene -- is resolved into a single implicit task segment, so
    downstream code reads ``segment_at(t, k)`` regardless of the version and
    ``schema_version`` records which was seen."""

    def __init__(self, path: str, n_points, filter_policy="auto", max_waypoint=None,
                 cut_uncommanded=True, action_channel=None, driven_keep=None):
        """cut_uncommanded=False disables the uncommanded-motion check, and ONLY the
        counterfactual-fan loader may ask for that. A fan's replicate group re-executes
        one action to measure the outcome variation the action did not cause; those rows
        are uncommanded motion by construction, and that variation is the measured
        quantity. Cutting them would hide how noisy the fan is."""
        assert filter_policy in FILTER_POLICIES, filter_policy
        z = np.load(path, allow_pickle=False)
        self.path = path
        self.params = json.loads(str(z["params_json"]))
        meta = json.loads(str(z["meta_json"])) if "meta_json" in z else {}
        self.meta = meta
        self.sim, self.engine = engine_family(meta)
        # before the fingerprint, so material identity is computed on canonical values
        self.params = canonical_params(self.params, self.engine)
        self.mechanics_fingerprint = mechanics_fingerprint(self.params, meta, self.engine)
        # Per-world materials. When each world of the shard is its own cable, the material
        # is a (K, len(PARAM_KEYS)) array rather than the single params_json dict. Columns
        # are PARAM_KEYS in order and hold raw values; param_vector's log transform is
        # applied here, once.
        self.pvec_k = None
        if "params_k" in z.files:
            pk = np.asarray(z["params_k"], np.float64)
            if pk.ndim == 2 and pk.shape[1] == len(PARAM_KEYS):
                self.pvec_k = np.stack([
                    param_vector(canonical_params(
                        {k: float(v) for k, v in zip(PARAM_KEYS, row)}, self.engine))
                    for row in pk]).astype(np.float32)
        self.table_z = float(meta.get("table_z", 0.75))  # peg base height in world frame
        if n_points == "auto":
            n_points = auto_n_points(self.params.get("cable_length", 1.0))
        self.n_points = int(n_points)
        n = int(z["n_nodes"])
        # read once: `z["pre"]` decompresses the largest member of the shard on every
        # lookup (see the note on seg_m/deltas below).
        raw_pre, raw_post = z["pre"], z["post"]
        T, K = raw_pre.shape[:2]
        self.T, self.K = T, K
        # --- segments (schema v2) or one implicit task segment (v1) --------------
        # The peg layout lives on the SEGMENT, not the episode, because a v2 episode
        # re-lays the cable into a fresh obstacle field between segments. Never read
        # obstacles off the Episode; go through segment_at(t, k) / PegField.
        (self.schema_version, self.segments,
         self.segment_id, self.segment_kind) = read_segments(
             z, T, K, self.table_z, meta.get("obstacles") or None)
        if self.schema_version < SCHEMA_VERSION:
            # a v1 header still describes its single scene; lift it onto the implicit
            # segment so scene-provenance diagnostics (does z encode the SCENE rather
            # than the cable?) work on v1 data too
            s0 = self.segments[0]
            s0.shape_kind = meta.get("shape_kind") or meta.get("scheduled_shape_kind")
            xy = meta.get("initial_pose_xy")
            s0.table_xy = tuple(xy) if xy else None
            s0.yaw_deg = meta.get("initial_pose_yaw_deg")
            s0.mirror = bool(meta.get("initial_pose_mirror", False))
        self.peg_arrangement = meta.get("peg_arrangement")
        self.is_explore = self.segment_kind == "explore"                  # (T,K) bool
        self.per_env_pegs = any(s.per_env_pegs for s in self.segments.values())
        self.pre = resample_centerline(raw_pre, self.n_points)  # (T, K, N, 3)
        self.post = resample_centerline(raw_post, self.n_points)
        # --- driven-phase states (optional) ------------------------------------------
        # `post` is the settled state: the endpoint of a macro-action that already
        # contains both releases and the settle. Some shards also record intermediate
        # states from inside the action, while the grippers are still shut and the
        # grasped nodes track their grippers; these are more determined by (pre, action)
        # than `post` is. They are exposed by tag so the regression target can be chosen
        # (see ``target``). Shards without them simply have no driven dict.
        #
        # A shard may carry tens of such phases (in-leg path and settle trajectory), and
        # every kept phase is resampled eagerly into the episode cache. `driven_keep`
        # restricts loading to the tags a run needs, bounding memory; None keeps every tag.
        self.driven = {}
        if "driven" in z.files and "driven_tags" in z.files:
            tags = [str(t) for t in z["driven_tags"]]
            keep = None if driven_keep is None else set(driven_keep)
            d = z["driven"] if keep is None or any(t in keep for t in tags) else None
            for s, tag in enumerate(tags):
                if keep is not None and tag not in keep:
                    continue
                self.driven[tag] = resample_centerline(d[:, :, s], self.n_points)
            self.driven_all_tags = tuple(tags)
        else:
            self.driven_all_tags = ()
        self.driven_tags = tuple(self.driven)
        # exclude exploded worlds (blow-ups run away to km-scale positions and,
        # because worlds are independent, stay exploded for the rest of the episode) --
        # they poison both the normalization stats and the training targets
        valid = np.ones((T, K), bool)
        for a in (raw_pre, raw_post):
            valid &= np.isfinite(a).all(axis=(2, 3)) & (np.abs(a).max(axis=(2, 3)) < 2.0)
            valid &= a[..., 2].min(axis=2) >= (self.table_z - TABLE_PENETRATION_TOL)
        if "exploded" in z.files:
            valid &= ~z["exploded"]
        not_exploded = ~z["exploded"] if "exploded" in z else np.ones((T, K), bool)
        # Unlearnable-action check, integrity tier rather than behavioural. Past a few cm
        # of commanded displacement per waypoint the simulator stops being repeatable:
        # replaying one action diverges, so the recorded post is not a function of the
        # recorded action and no model can fit it. This is the same class of rejection as
        # a NaN, which is why it sits here and not behind filter_policy.
        # Shards declare the action support enforced by their collector; undeclared
        # shards fall back to the conservative MAX_WAYPOINT ceiling, which a caller may
        # override explicitly for a validated corpus (see resolve_max_waypoint).
        self.max_waypoint = resolve_max_waypoint(meta, max_waypoint, path)
        wp_ok = np.ones((T, K), bool)
        for key in ("deltas", "deltas_a"):
            if key in z.files:
                norms = np.linalg.norm(np.asarray(z[key], np.float64), axis=-1)
                # Deltas may be stored as one waypoint (T,K,2|3) or as (T,K,W,2|3).
                # Both are accepted by _pad_waypoints and use the same support check.
                m = norms if norms.ndim == 2 else norms.reshape(T, K, -1).max(axis=2)
                wp_ok &= (m <= self.max_waypoint + 1e-7)
        self.n_action_support_cut = int((valid & not_exploded & ~wp_ok).sum())
        # Mean node displacement, needed by both the uncommanded-motion check below and
        # the behavioural cuts further down.
        move = np.linalg.norm(self.post - self.pre, axis=3).mean(axis=2)      # (T,K) [m]
        # UNCOMMANDED-MOTION check (see UNCOMMANDED_MOTION_RATIO). Integrity tier, not
        # behavioural: this is not "the motion was large", it is "the motion was not
        # caused by the action", which no filter_policy should be able to switch back on.
        # The denominator is the LARGER of the two hands' total commanded path, which is
        # the conservative choice -- a bigger denominator cuts fewer rows.
        cmd_path = np.zeros((T, K), np.float64)
        for key in ("deltas", "deltas_a"):
            if key in z.files:
                norms = np.linalg.norm(np.asarray(z[key], np.float64), axis=-1)
                tot = norms if norms.ndim == 2 else norms.reshape(T, K, -1).sum(axis=2)
                cmd_path = np.maximum(cmd_path, tot)
        cmd_ok = np.ones((T, K), bool) if not cut_uncommanded else (
            move <= UNCOMMANDED_MOTION_RATIO * cmd_path + UNCOMMANDED_MOTION_FLOOR)
        self.n_uncommanded_cut = int((valid & not_exploded & wp_ok & ~cmd_ok).sum())
        integrity = valid & not_exploded & wp_ok & cmd_ok                     # (T,K)
        # Behavioural cuts. Under a physical pinch these remove label noise: a slipped
        # grasp records an action the cable never received, and a very large fling
        # dominates the squared error. Under a welded/virtual grasp nothing slips, and the motion
        # cuts would delete precisely the large motions worth learning -- so resolve
        # "auto" by engine and keep everything the simulator did not break. Note this is
        # a bound on motion SIZE; motion the action cannot account for is already gone,
        # cut at the integrity tier above where no policy can re-admit it.
        lpre = np.linalg.norm(np.diff(self.pre, axis=2), axis=3).sum(axis=2)
        lpost = np.linalg.norm(np.diff(self.post, axis=2), axis=3).sum(axis=2)
        stretch = np.abs(lpost - lpre) / (lpre + 1e-6)
        self.no_slip, self.filter_policy = resolve_filter_policy(
            meta, self.sim, filter_policy)
        grasp_failed = z["grasp_failed"]
        if self.filter_policy == "integrity":
            self.ok = integrity
        else:
            self.ok = (~grasp_failed) & integrity & \
                (move < MAX_MOVE) & (stretch < STRETCH_TOL)
        # what the behavioural tier would have cost, for describe_schema()
        self.n_integrity_only = int(integrity.sum())
        self.n_behavioural_cut = int(integrity.sum() - (
            integrity & (~grasp_failed) & (move < MAX_MOVE)
            & (stretch < STRETCH_TOL)).sum())
        # Second arm's waypoints. Absent in single-arm shards, where the second grasp was
        # static by construction, so encoding them as zeros is physically exact.
        da = z["deltas_a"] if "deltas_a" in z.files else None
        self.dual_arm = da is not None
        self.actions = np.zeros((T, K, ACTION_DIM), np.float32)
        # Read each member once. `z[key]` on an npz is not a cached attribute lookup: it
        # seeks into the zip and decompresses the whole member every time, so it must not
        # be indexed inside the (t, k) loop.
        chan = ACTION_CHANNEL_DEFAULT if action_channel is None else str(action_channel)
        if chan not in ACTION_CHANNELS:
            raise ValueError(f"action_channel {chan!r} not in {ACTION_CHANNELS}")
        _cmd = (chan == "commanded" and "deltas_cmd" in z.files)
        if _cmd:
            seg_m = z["seg_m_cmd"] if "seg_m_cmd" in z.files else z["seg_m"]
            seg_a = z["seg_a_cmd"] if "seg_a_cmd" in z.files else z["seg_a"]
            deltas = z["deltas_cmd"]
            da = z["deltas_a_cmd"] if "deltas_a_cmd" in z.files else da
        else:
            seg_m, seg_a, deltas = z["seg_m"], z["seg_a"], z["deltas"]
        # what was ACTUALLY read, so a caller never has to guess: "commanded" only when the
        # shard carried a separate command, else the single channel it does carry.
        self.action_channel = ("commanded" if _cmd
                               else ("achieved" if chan == "achieved" else "raw"))
        self.has_command_channel = bool("deltas_cmd" in z.files)
        for t in range(T):
            for k in range(K):
                # Collectors may also store per-arm roles and a scripted slack value;
                # these are not part of the action vector.
                self.actions[t, k] = action_vector(
                    seg_m[t, k] / (n - 1), seg_a[t, k] / (n - 1),
                    deltas[t, k],
                    deltas_2=(da[t, k] if da is not None else None))
        # The episode-level vector stays defined for the normalisation stats and the
        # fan-donor comparison; per-world lookups go through pvec_for(k).
        self.pvec = (param_vector(self.params) if self.pvec_k is None
                     else self.pvec_k.mean(0).astype(np.float32))

    @classmethod
    def load(cls, path, n_points, filter_policy="auto", max_waypoint=None,
             cut_uncommanded=True, cache=None, action_channel=None, driven_keep=None):
        """Episode(...) with the shard index cache in front of it.

        Direct construction bypasses the cache; loaders that build many episodes go
        through here. ``cache`` overrides the RHDLO_INDEX_CACHE default for one call.
        """
        use_cache = index_cache_enabled() if cache is None else bool(cache)
        key = None
        stat = None
        if use_cache:
            try:
                stat = os.stat(path)
                key = _shard_cache_key(path, stat, n_points, filter_policy,
                                       max_waypoint, cut_uncommanded,
                                       action_channel, driven_keep)
            except OSError:
                key = None
        if key is not None:
            ep = _cache_read(cls, key, path, n_points, filter_policy, max_waypoint)
            if ep is not None:
                return ep
        ep = cls(path, n_points, filter_policy=filter_policy,
                 max_waypoint=max_waypoint, cut_uncommanded=cut_uncommanded,
                 action_channel=action_channel, driven_keep=driven_keep)
        if key is not None:
            _cache_write(ep, key, stat)
        return ep

    def target(self, tag="post"):
        """The (T,K,N,3) state this episode should be regressed onto.

        "post" is the settled state after the action (the default target); any tag in
        ``driven_tags`` selects a state from inside the action instead."""
        if tag == "post":
            return self.post
        if tag == "pre":
            return self.pre
        if tag not in self.driven:
            raise KeyError(f"{os.path.basename(self.path)} has no driven state {tag!r}; "
                           f"available: {('post', 'pre') + self.driven_tags}")
        return self.driven[tag]

    def segment_at(self, t, k):
        """The Segment covering cycle t of world k (see rhdlo/schema.py)."""
        return self.segments[int(self.segment_id[t, k])]

    def segment_break(self, t, k) -> bool:
        """True if cycle t of world k starts a NEW scene, so nothing before it may be
        chained onto it.

        v2 answers from the recorded segment id. v1 has no id, so it falls back to the
        state-continuity test (post[t-1] != pre[t]), which cannot tell a deliberate
        re-pose from a solver artifact and misses a re-lay that lands the cable near
        where it was."""
        if t <= 0:
            return True
        if self.schema_version >= SCHEMA_VERSION:
            return int(self.segment_id[t, k]) != int(self.segment_id[t - 1, k])
        gap = np.linalg.norm(self.post[t - 1, k] - self.pre[t, k], axis=1).max()
        return bool(gap >= CONTINUITY_TOL)


# ---------------------------------------------------------------------------
# SHARD INDEX CACHE
# ---------------------------------------------------------------------------
# Building a dataset means constructing an Episode per shard, and an Episode is not a
# cheap handle: it decompresses the shard and arc-length-resamples every recorded state
# in it, and training builds the index for both the train and the val split. This cache
# stores what that scan produced, per shard, so a relaunch over the same files reads it
# back instead.
#
# What is cached is the shard, not the index. The entry is one prepared Episode -- the
# resampled states, the action vectors, the validity mask, the resolved segments. It is
# deliberately not the (episode, t, k) index, nor the train/val split,
# nor the normalization statistics: those are computed downstream by the same unchanged
# code from these same episodes on every launch, so no split parameter (split mode,
# val_frac, seed, val side, holdout_pegs/holdout_stiff, hold_engine, ctx_policy,
# material_split, use_obst, obs_model, target/source retarget) can ever be stale with
# respect to a cached entry -- none of them is an input to what is stored. The cache key
# is therefore exactly the arguments Episode.__init__ actually consumes, plus the file
# identity, plus the source code that does the deriving.
#
# On by default. A stale index is worse than a slow one, so the key is deliberately
# over-strict: it is invalidated by a byte of difference in rhdlo/data.py, rhdlo/schema.py
# or rhdlo/geometry.py, by any change in a shard's size or mtime_ns, and by every loader
# argument that reaches Episode. Anything it cannot verify -- an unreadable entry, a
# key mismatch, a missing field, an unwritable cache directory, a source file it cannot
# hash -- falls back to the full scan silently. Set RHDLO_INDEX_CACHE=0 to switch it off.
#
# Disk: entries are uncompressed and are never garbage-collected -- an invalidated one is
# simply never read again. The whole cache directory is regenerable and may be deleted
# at any time; the next run does one cold build.
INDEX_CACHE_VERSION = 1
# Bumped by hand only when the on-disk layout changes; the source fingerprint below
# already invalidates entries whenever the code that fills them changes.

_FALSE_ENV = ("0", "false", "no", "off", "")


def index_cache_enabled() -> bool:
    """RHDLO_INDEX_CACHE=0 disables the on-disk episode index cache."""
    return os.environ.get("RHDLO_INDEX_CACHE", "1").strip().lower() not in _FALSE_ENV


def index_cache_dir() -> str:
    """Where entries live: $XDG_CACHE_HOME/rhdlo/index_cache (~/.cache by default);
    RHDLO_INDEX_CACHE_DIR overrides."""
    env = os.environ.get("RHDLO_INDEX_CACHE_DIR")
    if env:
        return env
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "rhdlo", "index_cache")


_CODE_FP = None


def _code_fingerprint():
    """sha256 over the full source of every module that derives a cached Episode.

    Hashing whole files rather than an enumerated list of functions is the conservative
    choice on purpose: an enumeration is a list somebody has to remember to extend, and
    the failure mode of forgetting is a cache that keeps serving payloads built by code
    that no longer exists. A docstring edit costing one rebuild is the cheaper mistake.
    Returns None if the sources cannot be read, which disables the cache.
    """
    global _CODE_FP
    if _CODE_FP is None:
        try:
            from . import geometry as _geometry, schema as _schema
            h = hashlib.sha256()
            for mod in (__file__, _geometry.__file__, _schema.__file__):
                with open(mod, "rb") as fh:
                    h.update(fh.read())
            _CODE_FP = h.hexdigest()
        except Exception:
            _CODE_FP = False
    return _CODE_FP or None


def _shard_cache_key(path, stat, n_points, filter_policy, max_waypoint, cut_uncommanded,
                     action_channel=None, driven_keep=None):
    """The identity an entry must match exactly, or it is not used.

    size + mtime_ns is what makes a half-written shard safe: a collector still writing
    a shard changes both, so an entry built from a truncated read can never be mistaken
    for one built from the finished file.
    """
    code_fp = _code_fingerprint()
    if code_fp is None:
        return None
    payload = dict(
        v=INDEX_CACHE_VERSION,
        code=code_fp,
        path=os.path.abspath(path),
        size=int(stat.st_size),
        mtime_ns=int(stat.st_mtime_ns),
        # every argument Episode.__init__ consumes
        n_points=("auto" if n_points == "auto" else int(n_points)),
        filter_policy=str(filter_policy),
        max_waypoint=(None if max_waypoint is None else float(max_waypoint)),
        cut_uncommanded=bool(cut_uncommanded),
        # a cached episode whose driven dict was FILTERED must never be served to a caller
        # that wants a phase the filter dropped: the entry would load, `target()` would
        # raise KeyError on a tag the shard really has, and the failure would look like a
        # corpus problem rather than a cache hit. Sorted so the key is order-independent.
        driven_keep=(None if driven_keep is None else sorted(str(t) for t in driven_keep)),
        # a cached index built from the achieved channel must never be served to a caller
        # asking for the command, even when the source file and every other arg match
        action_channel=str(ACTION_CHANNEL_DEFAULT if action_channel is None
                           else action_channel),
    )
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _segment_to_json(seg):
    """One Segment -> JSON-safe dict, field by field.

    Field by field rather than via schema.segment_record: a v1 shard's implicit segment
    is modified by Episode.__init__ after it is read, so only the resolved dataclass
    state is faithful. float32 -> float -> float32 is exact.
    """
    pegs_k = None
    if seg.pegs_k is not None:
        pegs_k = {str(k): [np.asarray(a, np.float32).tolist() for a in v]
                  for k, v in seg.pegs_k.items()}
    return dict(segment_id=int(seg.segment_id), kind=str(seg.kind),
                table_z=float(seg.table_z), shape_kind=seg.shape_kind,
                table_xy=(None if seg.table_xy is None else list(seg.table_xy)),
                yaw_deg=(None if seg.yaw_deg is None else float(seg.yaw_deg)),
                mirror=bool(seg.mirror),
                pegs=np.asarray(seg.pegs, np.float32).tolist(),
                peg_radii=np.asarray(seg.peg_radii, np.float32).tolist(),
                peg_heights=np.asarray(seg.peg_heights, np.float32).tolist(),
                pegs_k=pegs_k, obstacles=seg.obstacles)


def _segment_from_json(d):
    pegs_k = None
    if d["pegs_k"] is not None:
        pegs_k = {int(k): (np.asarray(v[0], np.float32).reshape(-1, 2),
                           np.asarray(v[1], np.float32).reshape(-1),
                           np.asarray(v[2], np.float32).reshape(-1))
                  for k, v in d["pegs_k"].items()}
    return Segment(segment_id=int(d["segment_id"]), kind=str(d["kind"]),
                   table_z=float(d["table_z"]), shape_kind=d["shape_kind"],
                   table_xy=(None if d["table_xy"] is None else tuple(d["table_xy"])),
                   yaw_deg=(None if d["yaw_deg"] is None else float(d["yaw_deg"])),
                   mirror=bool(d["mirror"]),
                   pegs=np.asarray(d["pegs"], np.float32).reshape(-1, 2),
                   peg_radii=np.asarray(d["peg_radii"], np.float32).reshape(-1),
                   peg_heights=np.asarray(d["peg_heights"], np.float32).reshape(-1),
                   pegs_k=pegs_k, obstacles=d["obstacles"])


_SEGMENT_FIELDS = tuple(f.name for f in dataclasses.fields(Segment))


def _cache_path(key):
    return os.path.join(index_cache_dir(), key[:2], key + ".npz")


def _cache_load(key):
    """The raw stored payload for ``key``, or None. Swallows everything: a cache read
    that is not perfectly understood is a miss, never an error and never a partial
    Episode."""
    try:
        with np.load(_cache_path(key), allow_pickle=False) as z:
            head = json.loads(str(z["header"]))
            # The key is recomputed from the live file and the live source, so a match
            # already means every keyed input agrees; re-checking it against the stored
            # copy additionally rules out a misplaced or colliding entry.
            if head.get("key") != key or int(head.get("v", -1)) != INDEX_CACHE_VERSION:
                return None
            if tuple(head.get("segment_fields", ())) != _SEGMENT_FIELDS:
                return None       # rhdlo.schema.Segment grew or lost a field
            if head.get("action_channel") not in (*ACTION_CHANNELS, "raw") or not isinstance(
                    head.get("has_command_channel"), bool):
                return None
            out = {k: z[k] for k in ("pre", "post", "actions", "ok",
                                     "segment_id", "segment_kind")}
            tags = [str(t) for t in head["driven_tags"]]
            out["driven"] = {tag: z[f"driven_{i}"] for i, tag in enumerate(tags)}
        T, K = int(out["pre"].shape[0]), int(out["pre"].shape[1])
        if out["pre"].ndim != 4 or out["pre"].shape != out["post"].shape:
            return None
        if out["ok"].shape != (T, K) or out["ok"].dtype != np.bool_:
            return None
        if out["segment_id"].shape != (T, K) or out["segment_kind"].shape != (T, K):
            return None
        if out["actions"].shape != (T, K, ACTION_DIM):
            return None
        if any(d.shape != out["pre"].shape for d in out["driven"].values()):
            return None
        segments = {}
        for rec in head["segments"]:
            seg = _segment_from_json(rec)
            segments[seg.segment_id] = seg
        if not set(out["segment_id"].reshape(-1).tolist()) <= set(segments):
            return None
        out["segments"] = segments
        out["head"] = head
        return out
    except Exception:
        return None


def _cache_read(ep_cls, key, path, n_points, filter_policy, max_waypoint):
    """A cached Episode, or None if there is no usable entry.

    Raises nothing of its own, but the derivations below run outside the swallowing
    read, because ``resolve_max_waypoint`` refusing a widening override is the caller's
    error and must fail the run rather than degrade into a cold load."""
    blob = _cache_load(key)
    if blob is None:
        return None
    head = blob["head"]
    ep = ep_cls.__new__(ep_cls)
    ep.path = path
    ep.params = head["params"]
    meta = head["meta"]
    ep.meta = meta
    # Everything here is derived, through the same functions __init__ uses, from the
    # cached metadata rather than read back as a stored answer, so it always follows
    # the current rules. The entry only supplies the expensive arrays.
    ep.sim, ep.engine = engine_family(meta)
    ep.mechanics_fingerprint = mechanics_fingerprint(ep.params, meta, ep.engine)
    ep.table_z = float(meta.get("table_z", 0.75))
    ep.max_waypoint = resolve_max_waypoint(meta, max_waypoint, path)
    ep.no_slip, ep.filter_policy = resolve_filter_policy(meta, ep.sim, filter_policy)
    ep.schema_version = int(head["schema_version"])
    ep.segments = blob["segments"]
    ep.pre, ep.post = blob["pre"], blob["post"]
    ep.actions, ep.ok = blob["actions"], blob["ok"]
    ep.segment_id, ep.segment_kind = blob["segment_id"], blob["segment_kind"]
    ep.T, ep.K = int(ep.pre.shape[0]), int(ep.pre.shape[1])
    ep.n_points = int(ep.pre.shape[2])
    ep.driven = blob["driven"]
    ep.driven_tags = tuple(ep.driven)
    ep.driven_all_tags = tuple(head.get("driven_all_tags", ep.driven_tags))
    ep.peg_arrangement = meta.get("peg_arrangement")
    ep.is_explore = ep.segment_kind == "explore"
    ep.per_env_pegs = any(s.per_env_pegs for s in ep.segments.values())
    ep.n_action_support_cut = int(head["n_action_support_cut"])
    ep.n_uncommanded_cut = int(head["n_uncommanded_cut"])
    ep.n_integrity_only = int(head["n_integrity_only"])
    ep.n_behavioural_cut = int(head["n_behavioural_cut"])
    ep.dual_arm = bool(head["dual_arm"])
    ep.action_channel = str(head["action_channel"])
    ep.has_command_channel = bool(head["has_command_channel"])
    pk = head.get("params_k")
    ep.pvec_k = None if pk is None else np.asarray(pk, np.float32)
    ep.pvec = (param_vector(ep.params) if ep.pvec_k is None
               else ep.pvec_k.mean(0).astype(np.float32))
    return ep


def _cache_write(ep, key, stat):
    """Store one prepared Episode. Best effort: a failure just means no cache."""
    try:
        # Re-stat: the shard may have been mid-write when it was read (collectors run
        # while training loads). If it moved under us, what we just built describes a
        # file that no longer exists at that identity, so it must not be stored.
        now = os.stat(ep.path)
        if now.st_size != stat.st_size or now.st_mtime_ns != stat.st_mtime_ns:
            return False
        f = _cache_path(key)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        tags = list(ep.driven_tags)
        head = dict(v=INDEX_CACHE_VERSION, key=key, params=ep.params, meta=ep.meta,
                    params_k=(None if getattr(ep, "pvec_k", None) is None
                              else np.asarray(ep.pvec_k, np.float32).tolist()),
                    schema_version=int(ep.schema_version),
                    segments=[_segment_to_json(s) for s in ep.segments.values()],
                    segment_fields=list(_SEGMENT_FIELDS), driven_tags=tags,
                    # the tags the shard held, which differs from `tags` when driven_keep
                    # filtered the dict; stored so a cached episode matches a fresh one.
                    driven_all_tags=list(getattr(ep, "driven_all_tags", ()) or tags),
                    n_action_support_cut=int(ep.n_action_support_cut),
                    n_uncommanded_cut=int(ep.n_uncommanded_cut),
                    n_integrity_only=int(ep.n_integrity_only),
                    n_behavioural_cut=int(ep.n_behavioural_cut),
                    dual_arm=bool(ep.dual_arm), action_channel=ep.action_channel,
                    has_command_channel=bool(ep.has_command_channel))
        arrays = dict(pre=ep.pre, post=ep.post, actions=ep.actions, ok=ep.ok,
                      segment_id=ep.segment_id, segment_kind=ep.segment_kind,
                      header=np.array(json.dumps(head, allow_nan=False)))
        for i, tag in enumerate(tags):
            arrays[f"driven_{i}"] = ep.driven[tag]
        # atomic: a concurrent writer of the same entry, or a killed run, must never
        # leave a half-written file where a reader can find it. np.savez is
        # uncompressed on purpose -- decompression is the cost being avoided.
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(f), suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(fh, **arrays)
            os.replace(tmp, f)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return True
    except Exception:
        return False


def _assert_cylinder_only(field, path):
    """Refuse to describe a general obstacle field with the parametric peg features.

    ``peg_features`` encodes each obstacle as (x, y, radius, height) -- an upright
    cylinder. A box, a tilted post or a low mound has no such description, so a model
    built with ``obst_points=False`` would silently be shown either nothing or a wrong
    cylinder where the cable actually collided with something else. Failing here makes
    the mismatch a configuration error instead of a quiet corruption of the input.
    """
    specs = getattr(field, "obstacles", None)
    if not specs:
        return
    odd = sorted({str(s.get("kind", "cylinder")) for s in specs
                  if str(s.get("kind", "cylinder")) != "cylinder"
                  or abs(float(s.get("pitch", 0.0))) > 1.0e-6})
    if odd:
        raise ValueError(
            f"{path}: shard declares non-cylindrical obstacles {odd}, which the "
            f"parametric peg features cannot represent. Build the model with "
            f"obst_points=True so obstacles enter as oriented surface points.")


def apply_engine_budget(index, engines, budget, seed=20260911):
    """Subsample a TRAINING index to ``budget`` items split EQUALLY across the engines
    present -> (index, {engine: n_kept}).

    Comparing a multi-engine model with single-engine ones is confounded by data volume
    when the multi-engine model simply sees more transitions. Holding the total fixed
    and taking an equal share from each engine separates the effect of engine diversity
    from that of data volume.

    One fixed permutation per engine with a prefix taken, so a larger budget is a strict
    superset of a smaller one; the per-engine seed is a stable CRC, never Python's
    salted hash(). The caller applies this to training only, so validation rows stay
    the same across budgets.

    Raises rather than under-filling when an engine cannot supply its equal share."""
    import zlib
    budget = int(budget)
    by = {}
    for i, eng in enumerate(engines):
        by.setdefault(str(eng), []).append(i)
    if not by:
        return list(index), {}
    per = budget // len(by)
    if per <= 0:
        raise ValueError(f"engine_budget={budget} is smaller than the {len(by)} engines "
                         f"present ({sorted(by)}); each needs at least one item")
    short = {e: len(ix) for e, ix in by.items() if len(ix) < per}
    if short:
        raise ValueError(
            f"engine_budget={budget} asks {per} training items from each of {sorted(by)}, "
            f"but {short} cannot supply that. A matched-data comparison needs every "
            f"engine to contribute an EQUAL share; lower the budget to at most "
            f"{min(len(ix) for ix in by.values()) * len(by)} for this engine set.")
    keep = []
    for eng in sorted(by):
        ix = by[eng]
        rng = np.random.default_rng(seed + zlib.crc32(eng.encode()))
        keep.extend(ix[j] for j in rng.permutation(len(ix))[:per])
    keep.sort()
    return [index[i] for i in keep], {e: per for e in by}


def budget_causal_worlds(index, prefixes, engines, worlds, queries, seed=20260913):
    """Match query AND calibration exposure using fixed-size world blocks.

    Each retained world contributes the same earlier calibration prefix and the
    same number of later targets. No extra worlds donate context. Select worlds
    without looking at prediction errors and refuse incomplete engine shares.
    """
    import zlib
    if worlds <= 0 or queries <= 0:
        raise ValueError("World and query budgets must be positive")
    grouped = {}
    for e, t, w in index:
        grouped.setdefault((e, w), []).append((e, t, w))
    by_engine = {}
    for key, rows in grouped.items():
        if len(rows) >= queries and key in prefixes:
            by_engine.setdefault(engines[key[0]], []).append(key)
    present = {engines[e] for e, _, _ in index}
    if not present or worlds % len(present):
        raise ValueError("World budget must divide equally among training engines")
    share = worlds // len(present)
    selected = []
    for engine in sorted(present):
        keys = sorted(by_engine.get(engine, []))
        if len(keys) < share:
            raise ValueError(f"{engine}: {len(keys)} eligible worlds cannot supply {share}")
        rng = np.random.default_rng(seed + zlib.crc32(engine.encode()))
        selected.extend(keys[i] for i in rng.permutation(len(keys))[:share])
    kept = sorted(r for key in selected for r in sorted(grouped[key])[:queries])
    context = {key: prefixes[key] for key in selected}
    return kept, context


class TransitionDataset(Dataset):
    """Flattened (episode, t, k) transitions with per-item episode context.

    split: "episode" holds out whole cables (the generalization axis of interest);
    "world" holds out worlds within episodes (for tiny smoke datasets)."""

    def __init__(self, paths, n_points=24, n_ctx=8, split="episode", val=False,
                 val_frac=0.2, stats=None, seed=0, include_failed=False, schema_min=1,
                 ctx_policy="cross_segment", filter_policy="auto", target="post",
                 source="pre", hold_engine=None, use_obst=False,
                 holdout_pegs=0, holdout_stiff=None, max_waypoint=None,
                 require_cross_scene_context=False, material_split=None,
                 strict_manifest=False, obs_model=None, cache=None, episode_split=None,
                 max_worlds=0, path_tags=None, engine_budget=0,
                 causal_world_budget=0, queries_per_world=8, load_driven=True):
        if isinstance(paths, str):
            paths = sorted(glob.glob(paths))
        if not paths:
            raise FileNotFoundError("no episode npz files matched")
        # Trajectory supervision. `path_tags` names the recorded phases, in temporal
        # order, that each item carries alongside `post` as a (S, N, 3) `path` stack,
        # so the whole cable path can be supervised rather than only its endpoint.
        #
        # The tag list is fixed for the run rather than read per shard, for two reasons.
        # collate_pad stacks the phase axis (it pads only the node axis), so a ragged S
        # across items would raise inside the DataLoader; and a per-shard vocabulary
        # would change what the auxiliary loss means between shards. A shard missing any
        # requested tag is therefore an error at load, not a skipped item.
        self.path_tags = tuple(path_tags) if path_tags else ()
        self.n_phase_integrity_cut = 0      # transitions cut by (b) below; 0 when unused
        # Only the phases this run actually trains on are resampled and cached
        # (see Episode's `driven_keep`).
        driven_keep = None
        if not load_driven:
            if self.path_tags or source != 'pre' or target != 'post':
                raise ValueError('load_driven=False only supports settled endpoint prediction')
            driven_keep = set()
        if self.path_tags:
            # "pre"/"post" are their own arrays on the Episode, not driven phases, so
            # they never belong in the keep set (Episode.target short-circuits on them).
            driven_keep = (set(self.path_tags) | {target, source}) - {"pre", "post"}
        # A corpus may be generated concurrently with training, so by default a shard
        # that vanishes or is only partially written between globbing and loading is
        # skipped. With ``strict_manifest`` every listed shard must load (in order), so
        # a recorded manifest really describes the data used; otherwise loading fails.
        self.strict_manifest = bool(strict_manifest)
        self.manifest_paths = tuple(os.path.abspath(p) for p in paths)
        episodes, skipped = [], []
        for p in paths:
            try:
                episodes.append(Episode.load(p, n_points, filter_policy=filter_policy,
                                             max_waypoint=max_waypoint, cache=cache,
                                             driven_keep=driven_keep))
            except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile) as e:
                skipped.append((p, f"{type(e).__name__}: {e}"))
        self.rejected_manifest_paths = tuple(skipped)
        if skipped and self.strict_manifest:
            path, reason = skipped[0]
            raise ValueError(
                f"strict replay manifest rejected {len(skipped)}/{len(paths)} shard(s); "
                f"first {os.path.abspath(path)}: {reason}")
        if skipped:
            print(f"[data] skipped {len(skipped)} unreadable episode files "
                  f"(e.g. {os.path.basename(skipped[0][0])}: {skipped[0][1]}) -- the "
                  f"corpus is being written while training reads it", flush=True)
        if not episodes:
            raise FileNotFoundError("no readable episode npz files")
        loaded_before_schema = tuple(os.path.abspath(ep.path) for ep in episodes)
        if self.strict_manifest and loaded_before_schema != self.manifest_paths:
            raise AssertionError(
                "strict replay manifest did not load the exact ordered path set")
        self.filter_policy = filter_policy
        # Retarget onto a driven-phase state. Done after Episode.__init__, so the
        # validity mask stays computed from the settled `post` and the transition set is
        # identical whatever the target is.
        self.target_tag, self.source_tag = target, source
        # Optional observation model (or None): maps each simulated state to what the
        # deployment perception system would report. Applied in world metres inside
        # __getitem__, before normalization, so the network reads the observable it will
        # be given at deployment rather than the simulator's exact nodes.
        self.obs_model = obs_model
        # emitting surface points costs a nearest-neighbour search per item, so it is
        # opt-in: only the point-cloud model pays for it
        self.use_obst = bool(use_obst)
        # Held-out conditions. Splitting by episode tests another cable in the same kind
        # of scene; these two put a whole region of the condition space (denser boards,
        # stiffer hoses) in val and nowhere in train, so validation measures
        # extrapolation rather than interpolation.
        #   holdout_pegs=N   -> train on scenes with < N fixtures, validate on >= N
        #   holdout_stiff=(lo,hi) -> train INSIDE the band, validate OUTSIDE it
        self.holdout_pegs = int(holdout_pegs or 0)
        self.holdout_stiff = holdout_stiff
        self.hold_engine = hold_engine
        self.require_cross_scene_context = bool(require_cross_scene_context)
        if (self.holdout_pegs or self.holdout_stiff) and split != "episode":
            raise ValueError("condition holdouts compose only with split='episode'; "
                             "combining them with world/engine split mislabels the result")
        if target != "post" or source != "pre":
            for ep in episodes:
                # order matters: read both out of the episode before writing either,
                # or a source of "post" would be read after post had been overwritten
                new_post = ep.target(target)
                new_pre = ep.target(source)
                ep.post, ep.pre = new_post, new_pre
        if self.path_tags:
            # (a) Fail at load, not mid-epoch. Episode.target raises KeyError for a tag
            # the shard lacks, which without this check would surface from inside a
            # DataLoader worker part-way through the first epoch.
            for ep in episodes:
                missing = [t for t in self.path_tags
                           if t not in ("pre", "post") and t not in ep.driven]
                if missing:
                    raise KeyError(
                        f"{os.path.basename(ep.path)} lacks phase(s) {missing} required "
                        f"by path_tags={list(self.path_tags)}; it carries "
                        f"{('post', 'pre') + ep.driven_all_tags}. Shards recorded without "
                        "--path-stride/--settle-samples hold only the historical seven "
                        "driven phases and cannot supervise a trajectory.")
            # (b) Integrity for the phases. `ok` is computed from pre/post alone (the
            # finite/|x|<2 m/above-table checks, the action-support cut and the
            # uncommanded-motion cut all read raw_pre/raw_post). A transition whose
            # endpoints are clean can still pass through a blown-up intermediate, which
            # would otherwise enter the auxiliary loss as a target.
            #
            # Masked per phase, not cut from the index, so a run with path_tags trains
            # and validates on the same row set (and normalization stats) as an
            # endpoint-only run. Only the broken phase stops carrying loss; the endpoint
            # supervision of such a row is unaffected.
            #
            # This writes to the (possibly cached) Episode, which is safe because it is
            # derived from the phases themselves rather than accumulated: the shard cache
            # key includes driven_keep, so every dataset sharing an entry requests the
            # same phases and derives the same mask.
            self.n_phase_integrity_cut = 0
            for ep in episodes:
                okp = np.ones(ep.ok.shape + (len(self.path_tags),), bool)
                for si, t in enumerate(self.path_tags):
                    a = ep.target(t)
                    good = (np.isfinite(a).all(axis=(2, 3))
                            & (np.abs(a).max(axis=(2, 3)) < 2.0)
                            & (a[..., 2].min(axis=2)
                               >= (ep.table_z - TABLE_PENETRATION_TOL)))
                    okp[:, :, si] = good
                ep.phase_ok = okp
                self.n_phase_integrity_cut += int((ep.ok[..., None] & ~okp).sum())
        # schema_min=2 drops v1 shards, which describe one cable in one scene and so
        # cannot provide cross-scene context. They stay usable at the default schema_min=1.
        self.n_dropped_v1 = 0
        if schema_min > 1:
            keep = [ep for ep in episodes if ep.schema_version >= schema_min]
            self.n_dropped_v1 = len(episodes) - len(keep)
            if not keep:
                raise FileNotFoundError(
                    f"schema_min={schema_min} but all {len(episodes)} shards are v1; "
                    "regenerate under schema v2 or lower schema_min")
            episodes = keep
        self.episodes = episodes
        self.loaded_manifest_paths = tuple(os.path.abspath(ep.path) for ep in episodes)
        self.schema_min = schema_min
        # "cross_segment" (default) draws context from a different scene, preferring the
        # peg-free exploration segments, as at deployment. "any" allows same-scene context.
        self.ctx_policy = ctx_policy
        self.n_ctx = n_ctx
        rng = np.random.default_rng(seed)
        self.index = []                       # (ep, t, k)
        # A factorial corpus deliberately records one physical material in several
        # scenes. Those files are one generalization unit: putting scene A in train and
        # scene B in validation would leak the held-out material through z context.
        # Files without a material_id are split per file.
        material_keys = []
        material_group_ids, material_id_to_group = [], {}
        for e, ep in enumerate(self.episodes):
            key = material_group_key(ep)
            if key is None:
                key = ("episode", os.path.realpath(ep.path))
            material_keys.append(key)
            if key not in material_id_to_group:
                material_id_to_group[key] = len(material_id_to_group)
            material_group_ids.append(material_id_to_group[key])
        self.material_group_ids = tuple(material_group_ids)
        self.material_keys = tuple(material_group_key(ep) for ep in self.episodes)
        split_override = dict(material_split or {})
        invalid_sides = {side for side in split_override.values()
                         if side not in ("train", "val")}
        if invalid_sides:
            raise ValueError(f"material_split values must be train/val: {invalid_sides}")
        episode_in_val = {}
        if split == "episode" and len(self.episodes) > 1 and not (
                self.holdout_pegs or self.holdout_stiff):
            groups = {}
            for e, key in enumerate(material_keys):
                groups.setdefault(key, []).append(e)
            grouped = list(groups.values())
            if all(key is None for key in self.material_keys):
                # No declared materials: the last val_frac of the files go to validation.
                target_n = max(1, int(round(val_frac * len(self.episodes))))
                val_eps = set(range(len(self.episodes) - target_n, len(self.episodes)))
            else:
                # With declared materials, stratify material groups by engine (files
                # without a material_id form one stratum and keep the suffix split).
                # A global suffix would make a manifest ordered by engine validate
                # almost entirely on the last engine, and appending files would move
                # existing validation files into training.
                strata = {}
                for group in grouped:
                    first = group[0]
                    key = self.material_keys[first]
                    stratum = ("declared", self.episodes[first].engine) \
                        if key is not None else ("legacy", "legacy")
                    strata.setdefault(stratum, []).append(group)
                val_eps = set()
                for _stratum, stratum_groups in strata.items():
                    n_total = sum(map(len, stratum_groups))
                    target_n = val_frac * n_total
                    forced_val, forced_train, unknown = [], [], []
                    for group in stratum_groups:
                        key = self.material_keys[group[0]]
                        side = split_override.get(key) if key is not None else None
                        if side == "val":
                            forced_val.append(group)
                        elif side == "train":
                            forced_train.append(group)
                        else:
                            unknown.append(group)
                    for group in forced_val:
                        val_eps.update(group)
                    need = target_n - sum(map(len, forced_val))
                    if need <= 0.0 or not unknown:
                        ng = 0
                    elif need >= sum(map(len, unknown)):
                        ng = len(unknown)
                    else:
                        counts = np.concatenate([
                            [0], np.cumsum([len(g) for g in unknown[::-1]])])
                        choices = np.arange(len(unknown) + 1, dtype=np.int64)
                        # With no inherited assignments, retain at least one group on
                        # each side for an ordinary 0<frac<1 declared split.
                        if (not forced_val and not forced_train and len(unknown) > 1
                                and 0.0 < val_frac < 1.0):
                            choices = choices[1:-1]
                        ng = int(choices[np.argmin(np.abs(counts[choices] - need))])
                    if ng:
                        for group in unknown[len(unknown) - ng:]:
                            val_eps.update(group)
            episode_in_val = {e: e in val_eps for e in range(len(self.episodes))}
        # An explicit per-file partition fixes every file's side, including files
        # without a material_id, so appending shards cannot move existing validation
        # files into training through the positional suffix split.
        if episode_split is not None:
            if split != "episode" or self.holdout_pegs or self.holdout_stiff:
                raise ValueError("episode_split requires an episode split without condition holdouts")
            assignments = {os.path.realpath(p): side for p, side in episode_split.items()}
            loaded = {os.path.realpath(ep.path) for ep in self.episodes}
            if set(assignments) != loaded or set(assignments.values()) - {"train", "val"}:
                raise ValueError("episode_split must assign every loaded path exactly once to train/val")
            group_sides = {}
            for e, ep in enumerate(self.episodes):
                side = assignments[os.path.realpath(ep.path)]
                key = material_keys[e]
                if key in group_sides and group_sides[key] != side:
                    raise ValueError("episode_split puts scenes of the same material on both sides")
                inherited = split_override.get(key)
                if inherited is not None and inherited != side:
                    raise ValueError("episode_split conflicts with the parent material partition")
                group_sides[key] = side
                episode_in_val[e] = side == "val"
        if split == "engine":
            if not hold_engine:
                raise ValueError("split='engine' needs hold_engine=<xpbd|newton|fem>")
            have = sorted({ep.engine for ep in self.episodes})
            if hold_engine not in have:
                raise ValueError(f"hold_engine={hold_engine!r} not present; have {have}")
            if len(have) < 2:
                raise ValueError(f"leave-one-simulator-out needs >=2 engines; have {have}")
        # Stable engine -> integer id over the engines actually loaded (both split sides),
        # so the mapping does not shift between the train and val dataset of one run.
        # Emitted per item as `engine_id` only so a training objective can act on
        # provenance (e.g. discourage z from encoding the simulator rather than the
        # material); the dynamics net and the encoder never receive it.
        self.engine_ids = {e: i for i, e in
                           enumerate(sorted({ep.engine for ep in self.episodes}))}
        self.selected_episode_ids = set()
        for e, ep in enumerate(self.episodes):
            if self.holdout_pegs:
                # A v2 file may start with a peg-free exploration segment and later
                # contain dense task boards, and fixtures may vary by world, so the
                # split is decided per transition on its own fixture field.
                selected = []
                for k in range(ep.K):
                    for t in range(ep.T):
                        in_val = len(PegField.from_episode(ep, t, k)) >= self.holdout_pegs
                        if in_val == val and (include_failed or ep.ok[t, k]):
                            selected.append((e, t, k))
                if selected:
                    self.selected_episode_ids.add(e)
                    self.index.extend(selected)
                continue
            if self.holdout_stiff:
                # Condition-space holdout: the whole region sits in val and never in
                # train, so validation measures extrapolation to unseen materials.
                bs = float(ep.params.get("bend_stiffness", np.nan))
                lo, hi = self.holdout_stiff
                in_val = not (lo <= bs <= hi) if np.isfinite(bs) else False
                if in_val != val:
                    continue
                sel_k = range(ep.K)
            elif split == "engine":
                # The held-out engine is the whole validation set and never appears in
                # training, which tests transfer to an unseen simulator. An episode split
                # mixes all engines into both halves.
                if (ep.engine == hold_engine) != val:
                    continue
                sel_k = range(ep.K)
            elif split == "episode" and (len(self.episodes) > 1 or episode_split is not None):
                is_val = episode_in_val[e]
                if is_val != val:
                    continue
                sel_k = range(ep.K)
            else:                             # world split within each episode
                # A one-world smoke shard cannot be divided: keep its sole world in
                # training (unless val_frac >= 1). Held-out evaluation needs either
                # >=2 worlds or an episode split.
                n_val = (int(val_frac >= 1.0) if ep.K < 2 else
                         min(ep.K - 1, max(1, int(round(val_frac * ep.K)))))
                perm = np.random.default_rng(1234).permutation(ep.K)
                sel_k = (perm[-n_val:] if n_val else []) if val else (
                    perm[:-n_val] if n_val else perm)
            # Scene-diversity cap. When each world is its own cable, peg layout and
            # initial lay, capping the worlds caps the number of distinct scenes. Subsets
            # are nested (one fixed permutation, take a prefix), so a larger cap is a
            # superset of a smaller one, and the cap applies to training only so
            # validation rows stay the same.
            if max_worlds and not val:
                order = np.random.default_rng(20260909).permutation(ep.K)
                keep = set(order[:int(max_worlds)].tolist())
                sel_k = [k for k in sel_k if int(k) in keep]
            self.selected_episode_ids.add(e)
            for k in sel_k:
                for t in range(ep.T):
                    if include_failed or ep.ok[t, k]:
                        self.index.append((e, t, k))
        # Matched data budget (see apply_engine_budget). Only when this dataset is the
        # one being trained on: a RolloutDataset passes 0 here and budgets its windows,
        # because thinning the transitions underneath it would punch holes in the
        # consecutive runs a K-step window needs.
        self.engine_budget_kept = {}
        # The split-filtered index, captured before the volume cap thins it. The context
        # pool below is built from this, not from the budgeted index.
        #
        # Restricting context to this side of the split is a correctness requirement (a
        # context post-state is a label). The engine budget is not a split: it caps how
        # many transitions the model is trained to predict. Letting it also thin the
        # context pool would starve the encoder, unevenly across engines: when a shard's
        # transitions are spread over many worlds, thinning leaves most worlds with a
        # single row, the pool empties once the target is excluded, and draw_context
        # falls back to the target itself.
        pre_budget_index = list(self.index)
        self.causal_prefixes = {}
        if self.ctx_policy == "causal_prefix":
            # Match deployment: observe a fixed prefix of completed interactions in
            # this world, embargo the next interaction, then predict later outcomes.
            # Remove calibration labels before the query budget so every engine still
            # gets the declared number of prediction targets.
            count = int(max(self.n_ctx) if isinstance(self.n_ctx, (tuple, list)) else self.n_ctx)
            if count < 1:
                raise ValueError("causal_prefix requires at least one context interaction")
            worlds = {}
            for e, t, k in pre_budget_index:
                worlds.setdefault((e, k), []).append((t, k))
            queries = set()
            for (e, k), rows in worlds.items():
                rows = sorted(rows)
                if len(rows) < count + 2:
                    continue
                self.causal_prefixes[e, k] = rows[:count]
                queries.update((e, t, w) for t, w in rows[count + 1:])
            self.index = [ref for ref in self.index if ref in queries]
        if engine_budget and not val:
            self.index, self.engine_budget_kept = apply_engine_budget(
                self.index, [self.episodes[e].engine for (e, _t, _k) in self.index],
                engine_budget)
        if causal_world_budget and not val:
            if self.ctx_policy != "causal_prefix" or engine_budget:
                raise ValueError("Causal world budgeting requires causal_prefix and no engine_budget")
            self.index, self.causal_prefixes = budget_causal_worlds(
                self.index, self.causal_prefixes, [ep.engine for ep in self.episodes],
                causal_world_budget, queries_per_world)
            pre_budget_index = list(self.index) + [
                (e, t, w) for (e, _), rows in self.causal_prefixes.items() for t, w in rows]
            self.selected_episode_ids = {e for e, _, _ in pre_budget_index}
        self.selected_material_keys = frozenset(
            self.material_keys[e] for e in self.selected_episode_ids
            if self.material_keys[e] is not None)
        # Context post-states are labels too. Restrict them to this dataset side of the
        # split; otherwise a world/condition holdout can consume the very held-out outcome
        # it claims the model never saw.
        self.selected_refs = set(pre_budget_index)
        self.ctx_pool = []
        for e, ep in enumerate(self.episodes):
            if ep.per_env_pegs:
                pools = {}
                for k in range(ep.K):
                    pool = [(t, k) for t in range(ep.T)
                            if (e, t, k) in self.selected_refs and ep.ok[t, k]]
                    pools[k] = pool
                self.ctx_pool.append(pools)
            else:
                pool = [(t, k) for t in range(ep.T) for k in range(ep.K)
                        if (e, t, k) in self.selected_refs and ep.ok[t, k]]
                self.ctx_pool.append(pool)
        # Optional cross-FILE context for factorial data. A repeated material_id means
        # these episodes are the same cable mechanics instantiated in different scenes.
        # Donors stay on this dataset side of the split, must name a different scene,
        # and must agree on resolution and physical parameters. Corpora without
        # material/scene ids get empty pools and use the within-episode path below.
        self.material_ctx_pool = [[] for _ in self.episodes]
        for e, ep in enumerate(self.episodes):
            mid, scene = ep.meta.get("material_id"), ep.meta.get("scene_id")
            if e not in self.selected_episode_ids or mid is None or scene is None:
                continue
            all_refs, explore_refs = [], []
            for d, donor in enumerate(self.episodes):
                if (d == e or d not in self.selected_episode_ids
                        or donor.meta.get("material_id") != mid
                        or donor.mechanics_fingerprint != ep.mechanics_fingerprint
                        or donor.meta.get("scene_id") in (None, scene)
                        or donor.n_points != ep.n_points
                        or not np.allclose(donor.pvec, ep.pvec, atol=1e-6, rtol=0.0)):
                    continue
                usable = [(d, t, k) for t in range(donor.T) for k in range(donor.K)
                          if (d, t, k) in self.selected_refs and donor.ok[t, k]]
                all_refs.extend(usable)
                explore_refs.extend(r for r in usable
                                    if bool(donor.is_explore[r[1], r[2]]))
            # Exploration is a real preference, not merely a sort before uniform sampling.
            self.material_ctx_pool[e] = explore_refs if explore_refs else all_refs
        self.missing_cross_scene_episodes = tuple(
            e for e, ep in enumerate(self.episodes)
            if (e in self.selected_episode_ids and ep.meta.get("material_id") is not None
                and ep.meta.get("scene_id") is not None and not self.material_ctx_pool[e]))
        if self.require_cross_scene_context and self.missing_cross_scene_episodes:
            e = self.missing_cross_scene_episodes[0]
            raise ValueError(
                f"factorial context required, but {len(self.missing_cross_scene_episodes)} "
                f"selected episode(s) have no same-mechanics different-scene donor; first: "
                f"{os.path.basename(self.episodes[e].path)}")
        self.stats = stats if stats is not None else self._compute_stats()
        self._rng = rng

    # ---- schema reporting (which shard versions and filters were seen) ----------
    @property
    def schema_counts(self) -> dict:
        c = {}
        for ep in self.episodes:
            c[ep.schema_version] = c.get(ep.schema_version, 0) + 1
        return c

    def describe_schema(self) -> str:
        c = self.schema_counts
        parts = [f"v{v}: {n} cable{'s' if n != 1 else ''}" for v, n in sorted(c.items())]
        n_seg = sum(len(ep.segments) for ep in self.episodes)
        n_ex = sum(1 for ep in self.episodes for s in ep.segments.values() if s.is_explore)
        out = f"schema {', '.join(parts)}; {n_seg} segments ({n_ex} exploration)"
        if self.n_dropped_v1:
            out += f"; dropped {self.n_dropped_v1} v1 cable(s) for schema_min={self.schema_min}"
        pol = {}
        for ep in self.episodes:
            pol[ep.filter_policy] = pol.get(ep.filter_policy, 0) + 1
        cut = sum(ep.n_behavioural_cut for ep in self.episodes if
                  ep.filter_policy == "strict")
        kept = sum(ep.n_behavioural_cut for ep in self.episodes if
                  ep.filter_policy == "integrity")
        out += "; filter " + ", ".join(f"{k}: {n}" for k, n in sorted(pol.items()))
        out += f" (behavioural cuts removed {cut}, kept {kept})"
        support_cut = sum(ep.n_action_support_cut for ep in self.episodes)
        if support_cut:
            out += f"; action-support cuts {support_cut}"
        uncmd = sum(getattr(ep, "n_uncommanded_cut", 0) for ep in self.episodes)
        if uncmd:
            out += f"; uncommanded-motion cuts {uncmd}"
        return out

    def _compute_stats(self):
        # pos_std from centroid-centered node positions (cable-extent scale), not raw
        # workspace spread: the model is translation-invariant, and different engines
        # place their workspace at different origins, so a raw-position std would rescale
        # their cables inconsistently. Centered std is engine/frame-agnostic.
        # Statistics are computed from this dataset's resolved index only, so held-out
        # rows never contribute (validation reuses the training stats).
        masks = {e: np.zeros((ep.T, ep.K), bool) for e, ep in enumerate(self.episodes)}
        for e, t, k in self.index:
            masks[e][t, k] = True
        used = [e for e, m in masks.items() if m.any()]
        if not used:
            raise ValueError("cannot compute normalization stats from an empty split")
        states = [self.episodes[e].pre[masks[e]] for e in used]
        pres = np.concatenate([x.reshape(-1, 3) for x in states])
        cent = np.concatenate([(x - x.mean(1, keepdims=True)).reshape(-1, 3)
                               for x in states])
        # Per-world materials enter the stats per world, not as their episode mean: the
        # mean of many per-world materials is nearly identical from shard to shard, so
        # stacking episode means would give a near-zero spread and leave the per-world
        # vectors effectively unnormalized.
        pv = np.concatenate([
            (self.episodes[e].pvec_k if getattr(self.episodes[e], "pvec_k", None) is not None
             else self.episodes[e].pvec[None, :])
            for e in used], axis=0)
        pstd = pv.std(0)
        return dict(pos_mean=pres.mean(0), pos_std=float(cent.std() + 1e-6),
                    pvec_mean=pv.mean(0), pvec_std=np.where(pstd < 1e-6, 1.0, pstd),
                    **self.action_support_stats())

    def action_support_stats(self):
        """Waypoint support of the rows selected on this side of the split.

        Available independently of normalization: fine-tuning from a parent checkpoint
        inherits the parent's position/property statistics, so ``_compute_stats`` is not
        called, but the resulting checkpoint must still record the action support of the
        rows it was trained on.
        """
        if not self.index:
            raise ValueError("cannot compute action support from an empty split")
        avec = np.stack([self.episodes[e].actions[t, k] for e, t, k in self.index])
        wp = np.concatenate([avec[:, A_WP_1].reshape(-1, N_WAYPOINTS, 3),
                             avec[:, A_WP_2].reshape(-1, N_WAYPOINTS, 3)], axis=1)
        wpn = np.linalg.norm(wp * DELTA_SCALE, axis=-1).reshape(-1)
        nz = wpn[wpn > 1e-6]
        out = dict(action_waypoint_max_m=np.float32(wpn.max(initial=0.0)),
                   action_waypoint_p99_m=np.float32(np.quantile(wpn, 0.99)),
                   action_waypoint_p05_nonzero_m=np.float32(
                       np.quantile(nz, 0.05) if len(nz) else 0.0))
        # A mixed-engine model may have seen larger actions from one engine than from
        # another. Record per-engine supports so a planner for one engine does not
        # inherit the global maximum.
        by_engine = {}
        for row, (e, _t, _k) in zip(avec, self.index):
            wp_e = np.concatenate([row[A_WP_1].reshape(N_WAYPOINTS, 3),
                                   row[A_WP_2].reshape(N_WAYPOINTS, 3)], axis=0)
            m = float(np.linalg.norm(wp_e * DELTA_SCALE, axis=-1).max(initial=0.0))
            eng = self.episodes[e].engine
            by_engine[eng] = max(by_engine.get(eng, 0.0), m)
        out.update({f"action_waypoint_max_{eng}_m": np.float32(value)
                    for eng, value in by_engine.items()})
        return out

    # normalization / peg featurization delegate to rhdlo.io so the dataset and every
    # eval/planner consumer share one implementation.
    def norm_pos(self, x):
        return norm_pos(x, self.stats)

    def denorm_pos(self, x):
        return denorm_pos(x, self.stats)

    def norm_pvec(self, p):
        return norm_pvec(p, self.stats)

    def peg_item(self, ep, t, k):
        """(MAX_PEGS, PEG_FEATS) peg node features + (MAX_PEGS,) mask for cycle t of
        world k. Resolved through the cycle's segment, so obstacles follow a v2
        episode's re-lays; shared, per-world and peg-free layouts all work."""
        field = PegField.from_episode(ep, t, k)
        if not self.use_obst:
            # Only when these features are the ones the model will consume. Every item
            # carries both representations; when the net was built with obst_points the
            # parametric slot is unused, and a general obstacle field there is not an
            # error.
            _assert_cylinder_only(field, ep.path)
        return peg_features(field, self.stats)

    def obst_item(self, ep, t, k):
        """(OBST_K, OBST_FEATS) obstacle SURFACE POINTS + (OBST_K,) mask.

        The optional shape-agnostic alternative to peg_item: oriented points sampled
        off obstacle surfaces, nearest to the cable first. Needed for obstacles that are
        not upright cylinders (boxes, spheres, tilted posts, non-flat ground)."""
        return obstacle_points(PegField.from_episode(ep, t, k),
                               ep.pre[t, k], self.stats)

    def ctx_list(self, e, k):
        """Usable (t, k) context transitions for episode e / world k. Per-world peg
        layouts restrict the pool to the same world; otherwise it spans all worlds of
        the cable."""
        return self.ctx_pool[e][k] if self.episodes[e].per_env_pegs else self.ctx_pool[e]

    def sample_n_ctx(self, rng) -> int:
        """How many context interactions this item gets.

        ``n_ctx`` may be an int (fixed) or a (lo, hi) range sampled per item. A range
        matches deployment, where only a few interactions may be available: an encoder
        trained at a fixed large count is off-distribution when queried with a small
        one. Sampling trains the deep-set pooling to behave at low counts."""
        if isinstance(self.n_ctx, (tuple, list)):
            lo, hi = int(self.n_ctx[0]), int(self.n_ctx[1])
            return int(rng.integers(lo, hi + 1))
        return int(self.n_ctx)

    def context_candidates(self, e, k, exclude, target_seg):
        """Rank the context pool by how well it matches the deployment condition.

        At deployment the robot interacts with the cable in clear space and the cable is
        then re-laid onto the task board, so context and target come from different
        scenes, and the exploration scene is peg-free. Same-scene context lets z encode
        the scene rather than the material.

        Preference order, each falling back to the next when empty:
          1. exploration segments other than the target's   (the deployment condition)
          2. any other segment                              (still cross-scene)
          3. same segment                                   (v1 shards have only this)
        Returns (pool, tier) so the item can record which condition it got."""
        ep = self.episodes[e]
        if self.ctx_policy == "causal_prefix":
            pool = self.causal_prefixes.get((e, k), [])
            start = min((t for t, _ in exclude), default=ep.T)
            return [tk for tk in pool if tk not in exclude and tk[0] < start], "causal_prefix"
        pool_all = [tk for tk in self.ctx_list(e, k) if tk not in exclude]
        if not pool_all:
            return [], "leaked"
        if self.ctx_policy != "cross_segment" or ep.schema_version < SCHEMA_VERSION:
            return pool_all, ("any" if self.ctx_policy != "cross_segment" else "same")
        other = [tk for tk in pool_all if int(ep.segment_id[tk]) != target_seg]
        explore = [tk for tk in other if bool(ep.is_explore[tk])]
        if explore:
            return explore, "explore"
        if other:
            return other, "cross"
        return pool_all, "same"

    def draw_context(self, e, k, exclude, rng):
        """Draw n_ctx context transitions of cable ``e``, excluding every transition the
        item is scored on (``exclude``).

        The exclusion is the whole predicted window, not just its first step: a rollout
        item predicts K transitions from one inferred z, so the context must not contain
        any of those K. Returns
        ``(pairs, leaked)``; ``leaked`` is True only in the degenerate case where the
        cable has no usable transition outside the window, and the item carries the flag
        so evaluation can separate those.

        -> (list of (t, k) pairs, leaked flag)"""
        target_seg = int(self.episodes[e].segment_id[next(iter(exclude))]) if exclude else -1
        pool, tier = self.context_candidates(e, k, exclude, target_seg)
        leaked = not pool
        if leaked:
            if self.ctx_policy == "causal_prefix":
                raise ValueError("No earlier calibration prefix; refusing target-context fallback")
            pool = self.ctx_list(e, k)          # degenerate: nothing outside the window
        c = self.sample_n_ctx(rng)
        sel = rng.choice(len(pool), size=c, replace=len(pool) < c)
        return [pool[j] for j in sel], leaked

    def draw_context_refs(self, e, k, exclude, rng):
        """Draw context as explicit ``(episode,t,world)`` references.

        For a factorial corpus this is the deployment-matched path: infer material z
        from another scene/file carrying the same material_id. ``draw_context`` returns
        local ``(t,world)`` pairs only.
        """
        external = self.material_ctx_pool[e] if self.ctx_policy == "cross_segment" else []
        if external:
            c = self.sample_n_ctx(rng)
            sel = rng.choice(len(external), size=c, replace=len(external) < c)
            return [external[int(j)] for j in sel], False, "material_cross_scene"
        local, leaked = self.draw_context(e, k, exclude, rng)
        missing_factorial = e in self.missing_cross_scene_episodes
        return [(e, a, b) for a, b in local], (leaked or missing_factorial), "local"

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        e, t, k = self.index[i]
        ep = self.episodes[e]
        refs, leaked, _ctx_source = self.draw_context_refs(e, k, {(t, k)}, self._rng)
        ctx_pre = np.stack([self.episodes[d].pre[a, b] for d, a, b in refs])
        ctx_post = np.stack([self.episodes[d].post[a, b] for d, a, b in refs])
        ctx_act = np.stack([self.episodes[d].actions[a, b] for d, a, b in refs])
        pre_w, post_w = ep.pre[t, k], ep.post[t, k]
        # (S, N, 3) intermediate states in the same world frame and the same normalization
        # as pre/post -- one stack per item, temporally ordered as path_tags names them.
        path_w = (np.stack([ep.target(g)[t, k] for g in self.path_tags])
                  if self.path_tags else None)
        if self.obs_model is not None:
            if path_w is None:
                pre_w, post_w, ctx_pre, ctx_post = self.obs_model.observe(
                    self._rng, pre=pre_w, post=post_w, ctx_pre=ctx_pre,
                    ctx_post=ctx_post, table_z=ep.table_z,
                    cable_radius=float(ep.params.get("cable_radius", 0.0)))
            else:
                pre_w, post_w, ctx_pre, ctx_post, path_w = self.obs_model.observe(
                    self._rng, pre=pre_w, post=post_w, ctx_pre=ctx_pre,
                    ctx_post=ctx_post, table_z=ep.table_z,
                    cable_radius=float(ep.params.get("cable_radius", 0.0)),
                    path=path_w)
        pegs_pad, peg_mask = self.peg_item(ep, t, k)
        obst_pad, obst_mask = (self.obst_item(ep, t, k) if self.use_obst
                               else (np.zeros((OBST_K, OBST_FEATS), np.float32),
                                     np.zeros(OBST_K, np.float32)))
        sid = int(ep.segment_id[t, k])
        # fraction of the context drawn from a different scene than the target. At
        # deployment that fraction is 1 (explore in clear space, then re-lay onto the
        # task board), so evaluation can report the two conditions separately.
        ctx_cross = float(np.mean([
            (d != e or int(self.episodes[d].segment_id[a, b]) != sid)
            for d, a, b in refs]))
        ctx_cross_file = float(np.mean([d != e for d, _a, _b in refs]))
        item = dict(
            pre=torch.from_numpy(self.norm_pos(pre_w)),
            post=torch.from_numpy(self.norm_pos(post_w)),
            node_mask=torch.ones(ep.n_points),
            action=torch.from_numpy(ep.actions[t, k]),
            pegs=torch.from_numpy(pegs_pad),
            peg_mask=torch.from_numpy(peg_mask),
            obst=torch.from_numpy(obst_pad),
            obst_mask=torch.from_numpy(obst_mask),
            ctx_pre=torch.from_numpy(self.norm_pos(ctx_pre)),
            ctx_post=torch.from_numpy(self.norm_pos(ctx_post)),
            ctx_action=torch.from_numpy(ctx_act),
            ctx_mask=torch.ones(len(refs)),               # variable context count
            ep_id=torch.tensor(self.material_group_ids[e], dtype=torch.long),
            engine_id=torch.tensor(self.engine_ids[self.episodes[e].engine],
                                   dtype=torch.long),
            ctx_leak=torch.tensor(float(leaked)),         # 1 = context had to reuse the target
            segment_id=torch.tensor(sid, dtype=torch.long),
            ctx_cross_segment=torch.tensor(ctx_cross),
            ctx_cross_file=torch.tensor(ctx_cross_file),
            ctx_missing_cross_scene=torch.tensor(
                float(e in self.missing_cross_scene_episodes)),
            schema_version=torch.tensor(ep.schema_version, dtype=torch.long),
            pvec=torch.from_numpy(self.norm_pvec(pvec_for(ep, k)).astype(np.float32)),
            # raw fixed_end alongside the normalised pvec: -1 first node welded, 0 free,
            # +1 last. A deployment-time anchor pin needs the unscaled value, and the
            # normalised copy inside pvec cannot be inverted without the stats.
            fixed_end=torch.tensor(float(pvec_for(ep, k)[FE_IDX]), dtype=torch.float32))
        if path_w is not None:
            # (S,) 0/1: which supervised phases of this transition are usable. Phases
            # that failed the integrity check carry no loss; the row itself stays in the
            # index (see TransitionDataset.__init__).
            item["path_valid"] = torch.from_numpy(
                getattr(ep, "phase_ok", np.ones((1, 1, len(self.path_tags)), bool))
                [t, k].astype(np.float32))
            # normalized with the same (pos_mean, pos_std) as pre/post -- delta_scale and
            # kin_scale are expressed in those units.
            item["path"] = torch.from_numpy(self.norm_pos(path_w))
        return item


class RolloutDataset(Dataset):
    """K-step consecutive rollouts of one (episode, world) for multi-step training.

    Worlds persist across collection cycles (post[t] ~ pre[t+1]), so a run of K
    consecutive usable transitions is a real trajectory: start at pre[t0], apply
    actions[t0..t0+K-1], compare to post[t0..t0+K-1]. Reuses a TransitionDataset for
    episode loading, normalization stats, context pool and the same train/val split.

    Item: pre0 (N,3), actions (K,A), posts (K,N,3), pegs (MAX_PEGS,5)+mask,
    optional oriented surface points ``obst`` + mask, node_mask (N,), and one context
    set (ctx_pre/post/action) for the per-cable latent z (inferred ONCE). Variable-N:
    use collate_pad as the DataLoader collate_fn."""

    def __init__(self, paths, n_points=24, n_ctx=4, K=3, split="episode", val=False,
                 val_frac=0.2, stats=None, seed=0, schema_min=1, ctx_policy="cross_segment",
                 filter_policy="auto", target="post", source="pre", hold_engine=None,
                 max_waypoint=None, require_cross_scene_context=False,
                 material_split=None, use_obst=False, strict_manifest=False,
                 obs_model=None, cache=None, episode_split=None, engine_budget=0):
        # A multi-step rollout chains post[t] onto pre[t+1], which is only a real
        # trajectory for settled states. A driven-phase target sits inside the action --
        # the cable is still held, and the next cycle starts from the settled state, not
        # from it -- so chaining one would train the model on a transition that never
        # happened. Single-step only.
        if target != "post" or source != "pre":
            raise ValueError(f"source={source!r}/target={target!r} is a mid-action pair "
                             f"and cannot be chained; use --rollout-steps 1")
        self.base = TransitionDataset(paths, n_points=n_points, n_ctx=n_ctx, split=split,
                                      val=val, val_frac=val_frac, stats=stats, seed=seed,
                                      schema_min=schema_min, ctx_policy=ctx_policy,
                                      filter_policy=filter_policy, target=target,
                                      source=source, hold_engine=hold_engine,
                                      use_obst=use_obst,
                                      max_waypoint=max_waypoint,
                                      require_cross_scene_context=require_cross_scene_context,
                                      material_split=material_split,
                                      strict_manifest=strict_manifest,
                                      obs_model=obs_model, cache=cache,
                                      episode_split=episode_split)
        self.K, self.n_ctx = K, n_ctx
        eps = self.base.episodes
        eks = sorted({(e, k) for (e, t, k) in self.base.index})
        self.index = []
        for (e, k) in eks:
            ep = eps[e]
            for t0 in range(ep.T - K + 1):
                # a rollout is only a real trajectory within one segment: a re-lay
                # between cycles teleports the cable, so chaining across it trains the
                # model to predict a scene change it was never shown. Cut on the
                # recorded segment_id (v2), falling back to state continuity for v1.
                if (all(ep.ok[t0 + j, k] for j in range(K))
                        and not any(ep.segment_break(t0 + j, k) for j in range(1, K))):
                    self.index.append((e, k, t0))
        if not self.index:
            raise ValueError(
                f"requested rollout horizon K={K}, but the selected split contains no "
                "integrity-valid continuous window of that length; lower --rollout-steps "
                "or collect longer segments. Refusing to silently train K=1.")
        # matched data budget over windows, training only (see apply_engine_budget)
        self.engine_budget_kept = {}
        if engine_budget and not val:
            self.index, self.engine_budget_kept = apply_engine_budget(
                self.index, [eps[e].engine for (e, _k, _t0) in self.index],
                engine_budget)
        self._rng = np.random.default_rng(seed + 7)

    @property
    def stats(self):
        return self.base.stats

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        e, k, t0 = self.index[i]
        b = self.base
        ep = b.episodes[e]
        K = self.K
        # exclude the entire predicted window from the context draw: z is inferred once
        # for the whole rollout, so a context transition taken from inside the window
        # would be a label the rollout is scored against (see draw_context).
        used = {(t0 + j, k) for j in range(K)}
        refs, leaked, _ctx_source = b.draw_context_refs(e, k, used, self._rng)
        ctx_pre = np.stack([b.episodes[d].pre[a, bb] for d, a, bb in refs])
        ctx_post = np.stack([b.episodes[d].post[a, bb] for d, a, bb in refs])
        ctx_act = np.stack([b.episodes[d].actions[a, bb] for d, a, bb in refs])
        # the window lies within one segment (enforced above), so the scene at t0 holds
        # for every step of the rollout
        pegs_pad, peg_mask = b.peg_item(ep, t0, k)
        obst_pad, obst_mask = (b.obst_item(ep, t0, k) if b.use_obst
                               else (np.zeros((OBST_K, OBST_FEATS), np.float32),
                                     np.zeros(OBST_K, np.float32)))
        sid = int(ep.segment_id[t0, k])
        # One observation draw for the whole window, not one per step: a rollout is a
        # single episode of perception, so the observation model's choice (applied or
        # not) must not alternate inside one chained trajectory.
        pre0_w = ep.pre[t0, k]
        posts_w = np.stack([ep.post[t0 + j, k] for j in range(K)])
        if b.obs_model is not None:
            om, r = b.obs_model, self._rng
            if om.active and r.random() < om.prob:
                tz, cr = ep.table_z, float(ep.params.get("cable_radius", 0.0))
                pre0_w = om.jitter(r, om.project(pre0_w, tz, cr))
                posts_w = om.project(posts_w, tz, cr)
                ctx_pre = om.jitter(r, om.project(ctx_pre, tz, cr))
                ctx_post = om.jitter(r, om.project(ctx_post, tz, cr))
        ctx_cross = float(np.mean([
            (d != e or int(b.episodes[d].segment_id[a, bb]) != sid)
            for d, a, bb in refs]))
        ctx_cross_file = float(np.mean([d != e for d, _a, _bb in refs]))
        return dict(
            pre0=torch.from_numpy(b.norm_pos(pre0_w)),
            actions=torch.from_numpy(np.stack([ep.actions[t0 + j, k] for j in range(K)])),
            posts=torch.from_numpy(b.norm_pos(posts_w)),
            pegs=torch.from_numpy(pegs_pad),
            peg_mask=torch.from_numpy(peg_mask),
            obst=torch.from_numpy(obst_pad),
            obst_mask=torch.from_numpy(obst_mask),
            node_mask=torch.ones(ep.n_points),
            ctx_pre=torch.from_numpy(b.norm_pos(ctx_pre)),
            ctx_post=torch.from_numpy(b.norm_pos(ctx_post)),
            ctx_action=torch.from_numpy(ctx_act),
            ctx_mask=torch.ones(len(refs)),               # variable context count
            ep_id=torch.tensor(b.material_group_ids[e], dtype=torch.long),
            engine_id=torch.tensor(b.engine_ids[b.episodes[e].engine], dtype=torch.long),
            ctx_leak=torch.tensor(float(leaked)),      # 1 = context had to reuse the window
            segment_id=torch.tensor(sid, dtype=torch.long),
            ctx_cross_segment=torch.tensor(ctx_cross),
            ctx_cross_file=torch.tensor(ctx_cross_file),
            ctx_missing_cross_scene=torch.tensor(
                float(e in b.missing_cross_scene_episodes)),
            schema_version=torch.tensor(ep.schema_version, dtype=torch.long),
            pvec=torch.from_numpy(b.norm_pvec(pvec_for(ep, k)).astype(np.float32)),
            fixed_end=torch.tensor(float(pvec_for(ep, k)[FE_IDX]), dtype=torch.float32))


def collate_pad(items):
    """Collate items with mixed node counts N *and* mixed context counts C.

    Two independent ragged axes: the node axis (variable cable resolution, n_points=
    "auto") and the context axis (n_ctx sampled per item). Both are padded to the
    batch maximum and covered by a 0/1 mask -- ``node_mask`` and ``ctx_mask`` -- so
    padding neither enters a pooled latent nor a loss denominator. Handles single-step
    (pre/post) and rollout (pre0/posts) batches; uniform batches reduce to a plain
    stack."""
    node_key = "pre" if "pre" in items[0] else "pre0"
    n_max = max(it[node_key].shape[0] for it in items)
    c_max = max(it["ctx_pre"].shape[0] for it in items) if "ctx_pre" in items[0] else 0

    def pad_to(x, dim, size):
        n = x.shape[dim]
        if n == size:
            return x
        shape = list(x.shape); shape[dim] = size - n
        return torch.cat([x, torch.zeros(*shape, dtype=x.dtype)], dim=dim)

    out = {}
    for key in items[0]:
        if key in ("pre", "post", "pre0", "node_mask"):
            out[key] = torch.stack([pad_to(it[key], 0, n_max) for it in items])
        elif key in ("posts", "path"):
            # (K|S, N, 3): the node axis is ragged, the step/phase axis is not. `path`
            # is fixed-width by construction (TransitionDataset takes one tag list for
            # the whole run), so stacking it here is safe.
            out[key] = torch.stack([pad_to(it[key], 1, n_max) for it in items])
        elif key in ("ctx_pre", "ctx_post"):            # (C, N, 3): both axes ragged
            out[key] = torch.stack([pad_to(pad_to(it[key], 1, n_max), 0, c_max)
                                    for it in items])
        elif key in ("ctx_action", "ctx_mask"):         # (C, A) / (C,)
            out[key] = torch.stack([pad_to(it[key], 0, c_max) for it in items])
        else:
            out[key] = torch.stack([it[key] for it in items])
    return out


