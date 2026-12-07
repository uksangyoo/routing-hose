"""The data->model contract for the R-HDLO cable dynamics pipeline.

Every consumer of a trained checkpoint (training, evaluation, planning) builds
model input through this module, so the representation is defined in one place.
Two entry points:

    load_checkpoint(path)                        -> (model, stats, cfg)
    build_model_input(centerlines, actions, pegs, ...) -> dict of model-ready tensors

plus the primitives they are built from (``norm_pos``, ``peg_features``, ``PegField``)
which ``rhdlo.data`` also uses, so there is exactly one implementation of each.

Frames and units
----------------
Positions enter in WORLD METERS and leave normalized: ``(x - pos_mean) / pos_std``
with a single scalar ``pos_std`` (isotropic xyz) computed from centroid-centered node
positions -- cable-extent scale, not workspace spread. Peg radius/height are divided
by the same ``pos_std`` so they are normalized LENGTHS in the same units as positions
and the net can do real surface geometry.

Note this module deliberately does not import ``rhdlo.model`` at module scope
(``rhdlo.data`` imports these primitives, and ``rhdlo.model`` imports ``rhdlo.data``);
``load_checkpoint`` imports it lazily.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch

# Domain-randomized episodes have different peg counts, so every peg set is padded to
# MAX_PEGS with a 0/1 mask and the model ignores masked peg nodes.
MAX_PEGS = 18
PEG_FEATS = 5           # [x, y, z] normalized position + radius + height (normalized lengths)
DEFAULT_PEG_RADIUS = 0.013      # [m] fallback when a shard/scene records no per-peg geometry
DEFAULT_PEG_HEIGHT = 0.06       # [m]
DEFAULT_TABLE_Z = 0.75          # [m] simulated tabletop height in world frame


# ---------------------------------------------------------------------------
# normalization primitives (the ONLY implementation -- rhdlo.data uses these too)
# ---------------------------------------------------------------------------
def norm_pos(x, stats):
    """World meters -> normalized model coordinates. Always float32: checkpoint stats
    round-trip through numpy as 0-d float64 arrays, which would otherwise promote the
    result to double and break the downstream matmuls."""
    return ((np.asarray(x, np.float32) - stats["pos_mean"]) / stats["pos_std"]).astype(np.float32)


def denorm_pos(x, stats):
    """Normalized model coordinates -> world meters."""
    return np.asarray(x, np.float32) * float(stats["pos_std"]) + np.asarray(stats["pos_mean"])


def norm_pvec(p, stats):
    return ((np.asarray(p, np.float32) - stats["pvec_mean"]) / stats["pvec_std"]).astype(np.float32)


def pos_std(stats) -> float:
    """The normalized-length -> meters conversion factor (metrics are reported in cm)."""
    return float(stats["pos_std"])


# ---------------------------------------------------------------------------
# obstacles
# ---------------------------------------------------------------------------
@dataclass
class PegField:
    """A set of table obstacles in WORLD METERS, engine-agnostic.

    xy (P,2), radii (P,), heights (P,), and the tabletop height the pegs stand on.
    This is the one place a peg becomes model input; construct it from an episode
    (``from_episode``) or from a live planner scene (``from_scene``)."""

    xy: np.ndarray
    radii: np.ndarray
    heights: np.ndarray
    table_z: float = DEFAULT_TABLE_Z
    # General obstacle specs. When present these replace the cylinder interpretation
    # of xy/radii/heights for surface sampling, which is how boxes, spheres, tilted
    # posts and non-flat ground reach the model. The parametric arrays stay populated
    # for the parametric peg features and for shards without obstacle specs.
    obstacles: list | None = None

    def __post_init__(self):
        self.xy = np.asarray(self.xy, np.float32).reshape(-1, 2)
        P = len(self.xy)
        self.radii = _broadcast(self.radii, P, DEFAULT_PEG_RADIUS)
        self.heights = _broadcast(self.heights, P, DEFAULT_PEG_HEIGHT)
        self.table_z = float(self.table_z)

    def __len__(self):
        return len(self.xy)

    @staticmethod
    def empty(table_z: float = DEFAULT_TABLE_Z) -> "PegField":
        return PegField(np.zeros((0, 2), np.float32), None, None, table_z)

    @staticmethod
    def from_episode(ep, t: int, k: int = 0) -> "PegField":
        """Obstacles in force at cycle ``t`` of world ``k`` of a ``rhdlo.data.Episode``.

        Resolved through the cycle's SEGMENT, which is why ``t`` is required: under
        schema v2 an episode re-lays the cable into a fresh obstacle field between
        segments, so obstacles are not a property of the episode. This handles every
        layout uniformly -- shared, per-world, peg-free
        (exploration segments) -- and v1 shards, which resolve to one task segment."""
        seg = ep.segment_at(t, k)
        xy, r, h = seg.peg_arrays(k)
        return PegField(xy[:MAX_PEGS], r[:MAX_PEGS], h[:MAX_PEGS], seg.table_z,
                        obstacles=getattr(seg, "obstacles", None) or None)

    @staticmethod
    def from_scene(scene, table_z: float | None = None) -> "PegField":
        """Obstacles of a live planner/sim scene (anything exposing ``task_pegs`` and,
        optionally, ``peg_radii`` / ``peg_heights`` / ``table_z``)."""
        return PegField(np.asarray(getattr(scene, "task_pegs", []), np.float32).reshape(-1, 2),
                        getattr(scene, "peg_radii", None),
                        getattr(scene, "peg_heights", None),
                        getattr(scene, "table_z", DEFAULT_TABLE_Z)
                        if table_z is None else table_z,
                        obstacles=getattr(scene, "obstacle_specs", None) or None)


def _broadcast(v, P, default):
    if v is None:
        return np.full(P, default, np.float32)
    v = np.asarray(v, np.float32).reshape(-1)
    if v.size == 1:
        return np.full(P, float(v[0]), np.float32)
    if len(v) < P:                       # tolerate short geometry arrays
        return np.concatenate([v, np.full(P - len(v), default, np.float32)])
    return v[:P]


def peg_features(field: PegField, stats):
    """PegField (world meters) -> ((MAX_PEGS, PEG_FEATS) float32, (MAX_PEGS,) 0/1 mask).

    Features = [x, y, z (normalized position), radius, height] where radius and height
    are in the SAME normalized length units as the positions, so the network computes
    genuine surface geometry (clearance = centre distance - radius, peg top = peg z +
    height) instead of having to infer obstacle size from position alone."""
    P = min(len(field), MAX_PEGS)
    feat = np.zeros((MAX_PEGS, PEG_FEATS), np.float32)
    mask = np.zeros(MAX_PEGS, np.float32)
    if P > 0:
        xyz = np.concatenate([field.xy[:P],
                              np.full((P, 1), field.table_z, np.float32)], axis=1)
        feat[:P, :3] = norm_pos(xyz, stats)
        s = pos_std(stats)
        feat[:P, 3] = field.radii[:P] / s
        feat[:P, 4] = field.heights[:P] / s
        mask[:P] = 1.0
    return feat, mask


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------
def load_checkpoint(path: str, device: str | None = None):
    """-> (model in eval mode, stats dict, cfg dict).

    cfg carries everything needed to rebuild the input pipeline: ``n_points`` (an int
    or the string "auto", so do not int()-cast it), ``n_ctx``, ``param_keys``, ``dz``,
    ``z_mode``, ``arch``."""
    from .model import MINDModel                       # lazy: model imports data imports io

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=device, weights_only=False)
    # Two checkpoint families: rhdlo.context_path.ContextPathModel, whose cfg has a
    # "mode" key ({mode, d, n_layers, dz, dropout, radius}), and MINDModel. Dispatch on
    # that key. Both classes expose .encoder and .dynamics, which is the interface the
    # planner and the evaluation code use.
    if "mode" in ck["cfg"]:
        from .context_path import ContextPathModel       # lazy, same reason as MINDModel
        model = ContextPathModel(**ck["cfg"]).to(device)
    else:
        model = MINDModel(**ck["cfg"]).to(device)
    # strict=False so checkpoints that predate optional submodules (param_embed, FiLM,
    # the MLP parameter reference) still load, with a warning about what is left at init.
    # A checkpoint trained with fewer PARAM_KEYS has a narrower property head and
    # params-oracle embedding; strict=False does not tolerate a shape mismatch. The
    # property head is a diagnostic decoder that inference never calls, so exactly
    # those tensors are dropped and every other shape mismatch raises.
    own = model.state_dict()
    resized = sorted(k for k, v in ck["model"].items()
                     if k in own and own[k].shape != v.shape)
    stale = [k for k in resized
             if not (k.startswith("encoder.aux_head") or k.startswith("param_embed"))]
    if stale:
        raise RuntimeError(f"{os.path.basename(path)}: weight shapes differ outside the "
                           f"property head: {stale[:8]}")
    if resized:
        print(f"[io] {os.path.basename(path)}: property head left at INIT "
              f"({len(resized)} tensor(s)) -- this checkpoint identified fewer "
              f"properties than the current PARAM_KEYS. Dynamics and encoder load "
              f"exactly; nothing inference uses is affected.", flush=True)
    res = model.load_state_dict({k: v for k, v in ck["model"].items()
                                 if k not in resized}, strict=False)
    if [k for k in list(res.missing_keys) + list(res.unexpected_keys)
            if k not in resized]:
        print(f"[io] WARNING loading {os.path.basename(path)}: "
              f"{len(res.missing_keys)} weight(s) left at INIT "
              f"({sorted({k.split('.')[0] for k in res.missing_keys})}), "
              f"{len(res.unexpected_keys)} ignored "
              f"({sorted({k.split('.')[0] for k in res.unexpected_keys})}). "
              "This checkpoint predates the current model config.", flush=True)
    model.eval()
    stats = {k: np.asarray(v) for k, v in ck["stats"].items()}
    n_points = ck.get("n_points", 24)
    if not (isinstance(n_points, str) and n_points == "auto"):
        n_points = int(n_points)                       # numpy scalars / str digits
    # n_ctx may be an int or a (lo, hi) range sampled per item during training;
    # n_ctx_eval is the deterministic scalar a single-shot consumer should use.
    n_ctx = ck.get("n_ctx", 8)
    n_ctx = tuple(int(v) for v in n_ctx) if isinstance(n_ctx, (tuple, list)) else int(n_ctx)
    cfg = dict(ck["cfg"])
    cfg.update(n_points=n_points, n_ctx=n_ctx,
               n_ctx_eval=(max(n_ctx) if isinstance(n_ctx, tuple) else n_ctx),
               param_keys=list(ck.get("param_keys", [])), device=device,
               select_metric=str(ck.get("select_metric", "val_rmse_cm")))
    return model, stats, cfg


# ---------------------------------------------------------------------------
# model input
# ---------------------------------------------------------------------------
def _t(x, device, dtype=torch.float32):
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def _batched(x, ndim):
    """Add a leading batch axis if ``x`` is a single unbatched item."""
    x = np.asarray(x, np.float32)
    return x[None] if x.ndim == ndim else x


def build_context(context, *, stats, device="cpu", batch=None, normalized=False):
    """(ctx_pre, ctx_post, ctx_action) -> the three encoder tensors.

    Arrays may be (C,N,3)/(C,A) for a single cable or (B,C,N,3)/(B,C,A). A batch-1
    context is broadcast to ``batch`` items, since the context describes the CABLE and
    is shared by everything scored against it."""
    npos = (lambda x: np.asarray(x, np.float32)) if normalized else (lambda x: norm_pos(x, stats))
    cp, cq, ca = (_batched(context[0], 3), _batched(context[1], 3), _batched(context[2], 2))
    if cq.shape != cp.shape:
        raise ValueError(f"ctx_post {tuple(cq.shape)} != ctx_pre {tuple(cp.shape)}")
    if ca.shape[:2] != cp.shape[:2]:
        raise ValueError(f"ctx_action {tuple(ca.shape)} does not match ctx_pre "
                         f"(B,C)={tuple(cp.shape[:2])}")
    if batch is not None and cp.shape[0] != batch:
        if cp.shape[0] != 1:
            raise ValueError(f"context batch {cp.shape[0]} matches neither {batch} nor 1")
        cp, cq, ca = (np.repeat(x, batch, axis=0) for x in (cp, cq, ca))
    return dict(ctx_pre=_t(npos(cp), device), ctx_post=_t(npos(cq), device),
                ctx_action=_t(ca, device),
                ctx_mask=_t(np.ones(cp.shape[:2], np.float32), device))


def build_model_input(centerlines, actions, pegs, *, stats, device="cpu",
                      context=None, pvec=None, n_valid=None, targets=None,
                      normalized=False, obstacle_mode=False):
    """Assemble every tensor a MINDModel forward needs. The ONE place this happens.

    centerlines : (B,N,3) or (N,3) current cable state, WORLD METERS unless
                  ``normalized=True``. Rows beyond ``n_valid`` are padding.
    actions     : (B,A) or (A,) already in the rhdlo.data.action_vector layout.
    pegs        : a PegField (shared by the whole batch), a list of B PegFields (one per
                  item), or None for a peg-free scene.
    context     : optional (ctx_pre, ctx_post, ctx_action) for the mechanics encoder;
                  ctx_pre/post are (B,C,N,3) or (C,N,3) world meters, ctx_action (B,C,A).
    pvec        : optional (B,P) or (P,) RAW parameter vector for z_mode="params"
                  (normalized here with the checkpoint's stats).
    n_valid     : optional (B,) count of non-padding nodes per item -> node_mask.
    targets     : optional next centerlines, same shape/units as ``centerlines``,
                  returned as "post" for loss/metric code.
    obstacle_mode : emit oriented surface points [xyz, outward normal] in the standard
                    ``pegs`` tensor slot. Set from ``model.dynamics.obst_points``; the
                    default emits parametric-cylinder peg features.

    Returns a dict of tensors on ``device`` with the keys the model reads:
    pre, action, pegs, peg_mask, node_mask [, post, ctx_pre, ctx_post, ctx_action, pvec].
    """
    npos = (lambda x: np.asarray(x, np.float32)) if normalized else (lambda x: norm_pos(x, stats))
    pre = _batched(centerlines, 2)
    act = _batched(actions, 1)
    B, N = pre.shape[0], pre.shape[1]
    if pre.shape[-1] != 3:
        raise ValueError(f"centerlines must be (B,N,3); got {tuple(pre.shape)}")
    if act.shape[0] != B:
        raise ValueError(f"actions batch {act.shape[0]} != centerlines batch {B}")

    fields = ([pegs if pegs is not None else PegField.empty()] * B
              if isinstance(pegs, PegField) or pegs is None else list(pegs))
    if len(fields) != B:
        raise ValueError(f"got {len(fields)} PegFields for a batch of {B}")
    if obstacle_mode:
        # Nearest-surface selection is state-dependent and needs WORLD metres even when
        # the caller already supplied normalized centerlines.
        pre_world = denorm_pos(pre, stats) if normalized else pre
        if B > 1 and all(field is fields[0] for field in fields):
            built = obstacle_points_batch(fields[0], pre_world, stats)
        else:
            built = [obstacle_points(field, pre_world[i], stats)
                     for i, field in enumerate(fields)]
    else:
        built = [peg_features(field, stats) for field in fields]
    pegs_a = np.stack([b[0] for b in built])
    mask_a = np.stack([b[1] for b in built])

    if n_valid is None:
        node_mask = np.ones((B, N), np.float32)
    else:
        nv = np.asarray(n_valid).reshape(-1)
        if len(nv) != B:
            raise ValueError(f"n_valid has {len(nv)} entries for a batch of {B}")
        node_mask = (np.arange(N)[None] < nv[:, None]).astype(np.float32)

    out = dict(pre=_t(npos(pre), device), action=_t(act, device),
               pegs=_t(pegs_a, device), peg_mask=_t(mask_a, device),
               node_mask=_t(node_mask, device))
    if targets is not None:
        out["post"] = _t(npos(_batched(targets, 2)), device)
    if context is not None:
        # a batch-1 context broadcasts: one cable's interaction history is shared by
        # every item scored against it (e.g. candidate actions or rollout steps).
        out.update(build_context(context, stats=stats, device=device, batch=B,
                                 normalized=normalized))
    if pvec is not None:
        pv = _batched(pvec, 1)
        out["pvec"] = _t(pv if normalized else norm_pvec(pv, stats), device)
    return out


def infer_z(model, batch):
    """The checkpoint's conditioning mode applied to a built batch -> (z, aux).

    Threads ``node_mask`` into the encoder so padded nodes cannot leak into the
    pooled latent."""
    if model.z_mode == "params":
        if "pvec" not in batch:
            raise ValueError("z_mode='params' needs a 'pvec' entry (pass pvec= to "
                             "build_model_input)")
        return model.infer_z(batch)
    if model.z_mode == "none":
        return model.infer_z(batch)
    if "ctx_pre" not in batch:
        raise ValueError("z_mode='learned' needs context (pass context= to "
                         "build_model_input)")
    return model.encoder(batch["ctx_pre"], batch["ctx_post"], batch["ctx_action"],
                         batch.get("node_mask"), batch.get("ctx_mask"))


# ---------------------------------------------------------------------------
# obstacle SURFACE POINTS -- shape-agnostic contact geometry
# ---------------------------------------------------------------------------
# One [x, y, z, radius, height] token describes a cylinder, which is exact only for
# fixtures built from upright cylinders. An oriented point cloud generalizes this: any
# shape samples down to surface points with outward normals, and the network reads
# local geometry (where the surface is, which way it faces) rather than a shape prior.
#
# Only points near the cable can matter, so the K nearest to the current centerline
# are kept. That bounds the cost independently of the fixture count and spends the
# budget where contact is being resolved.
OBST_K = 48             # surface points kept per sample (nearest to the cable)
OBST_FEATS = 6          # position (3, normalized) + outward unit normal (3)


def cylinder_surface_points(xy, radius, height, table_z, n_ang=12, n_h=3):
    """One upright cylinder -> (M,3) surface points + (M,3) outward normals, world metres.

    Lateral surface only: a cable on a tabletop contacts the side of a peg, and the top
    cap only matters when it is draped over the fixture, which the top ring approximates.
    """
    a = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False, dtype=np.float32)
    zs = table_z + height * np.linspace(0.15, 1.0, n_h, dtype=np.float32)
    ca, sa = np.cos(a), np.sin(a)
    pts, nrm = [], []
    for z in zs:
        pts.append(np.stack([xy[0] + radius * ca, xy[1] + radius * sa,
                             np.full(n_ang, z, np.float32)], axis=1))
        nrm.append(np.stack([ca, sa, np.zeros(n_ang, np.float32)], axis=1))
    return np.concatenate(pts, 0).astype(np.float32), np.concatenate(nrm, 0).astype(np.float32)


def _obstacle_rotation(yaw: float, pitch: float) -> np.ndarray:
    """R = Rz(yaw) @ Ry(pitch): the local +Z axis leans by ``pitch``, then swings by ``yaw``."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], np.float64)
    return rz @ ry


def _local_cylinder(radius, height, n_ang, n_h, capped):
    """Lateral surface (+ end caps for a capsule/box-like solid) about the local origin."""
    a = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    zs = np.linspace(-height / 2.0, height / 2.0, max(int(n_h), 2))
    pts, nrm = [], []
    for z in zs:
        pts.append(np.stack([radius * ca, radius * sa, np.full(n_ang, z)], 1))
        nrm.append(np.stack([ca, sa, np.zeros(n_ang)], 1))
    if capped:
        for sign in (-1.0, 1.0):
            # Hemispherical end cap: a capsule's rounded end is where a cable slips off.
            phi = np.linspace(0.15, 0.85, 2) * (np.pi / 2.0)
            for ph in phi:
                r, dz = radius * np.cos(ph), radius * np.sin(ph) * sign
                pts.append(np.stack([r * ca, r * sa,
                                     np.full(n_ang, sign * height / 2.0 + dz)], 1))
                n = np.stack([np.cos(ph) * ca, np.cos(ph) * sa,
                              np.full(n_ang, np.sin(ph) * sign)], 1)
                nrm.append(n)
    return np.concatenate(pts, 0), np.concatenate(nrm, 0)


def _local_box(hx, hy, hz, n_side=3):
    """Points on all six faces, normals along the face axis."""
    u = np.linspace(-1.0, 1.0, max(int(n_side), 2))
    gu, gv = np.meshgrid(u, u, indexing="ij")
    gu, gv = gu.reshape(-1), gv.reshape(-1)
    pts, nrm = [], []
    for axis, half in enumerate((hx, hy, hz)):
        for sign in (-1.0, 1.0):
            q = np.zeros((gu.size, 3))
            other = [i for i in range(3) if i != axis]
            q[:, axis] = sign * half
            q[:, other[0]] = gu * (hx, hy, hz)[other[0]]
            q[:, other[1]] = gv * (hx, hy, hz)[other[1]]
            n = np.zeros((gu.size, 3)); n[:, axis] = sign
            pts.append(q); nrm.append(n)
    return np.concatenate(pts, 0), np.concatenate(nrm, 0)


def _local_sphere(radius, n=42):
    """Fibonacci sphere: near-uniform coverage without pole clustering."""
    i = np.arange(int(n)) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / int(n))
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    d = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi),
                  np.cos(phi)], 1)
    return d * radius, d


def obstacle_surface_points(spec: dict, table_z: float, n_ang=12, n_h=3):
    """One obstacle spec dict -> world surface points + outward normals.

    This is the single place a shape becomes model input. The GNN only ever sees
    (position, outward normal) pairs, so a new obstacle kind is added here and nowhere
    else -- the feature contract, the checkpoint and the planner are unaffected.
    Points below the tabletop are dropped: a buried mound only presents its cap.
    """
    kind = str(spec.get("kind", "cylinder"))
    if kind == "box":
        local, nrm = _local_box(float(spec["hx"]), float(spec["hy"]), float(spec["hz"]))
    elif kind == "sphere":
        local, nrm = _local_sphere(float(spec["radius"]))
    elif kind in ("cylinder", "capsule"):
        local, nrm = _local_cylinder(float(spec["radius"]), float(spec["height"]),
                                     n_ang, max(int(n_h), 2), kind == "capsule")
    else:
        raise ValueError(f"unknown obstacle kind {kind!r}")
    rot = _obstacle_rotation(float(spec.get("yaw", 0.0)), float(spec.get("pitch", 0.0)))
    pts = local @ rot.T
    nrm = nrm @ rot.T
    pts += np.array([float(spec["x"]), float(spec["y"]),
                     table_z + float(spec["z"])], np.float64)
    keep = pts[:, 2] >= table_z - 1.0e-6
    return (pts[keep].astype(np.float32), nrm[keep].astype(np.float32))


def field_surface_points(field: "PegField", n_ang=12, n_h=3):
    """Whole obstacle field -> (M,3) points + (M,3) normals in WORLD METRES.

    Uses the general obstacle specs when the field has them, otherwise samples each
    recorded cylinder. Another fixture type can extend this sampler with its surface
    points and normals without changing the GNN feature contract."""
    specs = getattr(field, "obstacles", None)
    if specs:
        # General path: boxes, spheres, capsules and tilted posts, plus the low wide
        # features that make the ground non-flat. Pegs appear here as upright cylinders,
        # so this is a superset of the parametric peg layout.
        P, N = [], []
        for spec in specs:
            p, n = obstacle_surface_points(spec, field.table_z, n_ang, n_h)
            if len(p):
                P.append(p); N.append(n)
        if not P:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
        return np.concatenate(P, 0), np.concatenate(N, 0)
    if len(field) == 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    P, N = [], []
    for i in range(len(field)):
        p, n = cylinder_surface_points(field.xy[i], float(field.radii[i]),
                                       float(field.heights[i]), field.table_z, n_ang, n_h)
        P.append(p); N.append(n)
    return np.concatenate(P, 0), np.concatenate(N, 0)


def obstacle_points(field: "PegField", cable_xyz, stats, k: int = OBST_K,
                    n_ang=12, n_h=3):
    """((K, OBST_FEATS) float32, (K,) 0/1 mask) -- the k surface points nearest the cable.

    ``cable_xyz`` is the current centerline in WORLD METRES; positions come back
    normalized like every other position, and normals are unit vectors (already
    scale-free, so they are not divided by pos_std)."""
    feat = np.zeros((k, OBST_FEATS), np.float32)
    mask = np.zeros(k, np.float32)
    pts, nrm = field_surface_points(field, n_ang, n_h)
    if len(pts) == 0:
        return feat, mask
    c = np.asarray(cable_xyz, np.float32).reshape(-1, 3)
    d = np.linalg.norm(pts[:, None, :] - c[None, :, :], axis=2).min(axis=1)
    sel = np.argsort(d)[:k]
    m = len(sel)
    feat[:m, :3] = norm_pos(pts[sel], stats)
    feat[:m, 3:6] = nrm[sel]
    mask[:m] = 1.0
    return feat, mask


def obstacle_points_batch(field: "PegField", cables_xyz, stats, k: int = OBST_K,
                          n_ang=12, n_h=3):
    """Same selection as ``obstacle_points`` for many cables sharing one field.

    Surface points are sampled once; distances and per-row sorts are vectorized.
    Each row uses the identical float32 distances and sort kind, so the chosen
    points match the per-sample path exactly.
    """
    c = np.asarray(cables_xyz, np.float32)
    B = c.shape[0]
    feat = np.zeros((B, k, OBST_FEATS), np.float32)
    mask = np.zeros((B, k), np.float32)
    pts, nrm = field_surface_points(field, n_ang, n_h)
    if len(pts) == 0:
        return list(zip(feat, mask))
    d = np.empty((B, len(pts)), np.float32)
    for start in range(0, B, 256):
        rows = c[start:start+256].reshape(-1, c.shape[-2], 3)
        diff = pts[None, :, None, :] - rows[:, None, :, :]
        # sqrt is monotone and correctly rounded: sqrt(min(sum sq)) == min(norm) bit-for-bit.
        d[start:start+256] = np.sqrt(np.add.reduce(diff*diff, axis=3).min(axis=2))
    sel = np.argsort(d, axis=1)[:, :k]
    m = sel.shape[1]
    feat[:, :m, :3] = norm_pos(pts[sel], stats)
    feat[:, :m, 3:6] = nrm[sel]
    mask[:, :m] = 1.0
    return list(zip(feat, mask))
