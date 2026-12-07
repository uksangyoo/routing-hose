"""R-HDLO neural hose dynamics: (C_t, a_t, z) -> C_{t+1}.

Two modules:

MechanicsEncoder  -- permutation-invariant (deep-set) encoder over K context
    transitions of the SAME cable -> latent mechanics property z. An auxiliary
    head regresses the true (normalized, log-scaled) simulation parameters, so z
    is grounded in real mechanics ("mechanics-informed") while staying a learned
    representation that a small real2sim adapter can later map into. How the K
    per-interaction embeddings are combined is ``ctx_encoder`` (CTX_ENCODERS:
    mean | meanmax | attn | transformer) -- all order-free, 'mean' is the default.

CableDynamics -- transformer over the ordered centerline tokens (+ peg tokens,
    an action token, and a z token) predicting per-node displacement. The action
    enters both globally (action token) and locally (per-node arc-distance /
    proximity features to the two grasp points), which matters because a grasp
    is a hard positional constraint on specific nodes.

Both dynamics nets share one decoder tail (``decode_hypotheses``). By default it is a
point head. With ``n_hypotheses`` > 1 it emits M candidate next-centerlines
plus a scalar logit each, and a consumer picks between them:

    pred = dynamics(pre, action, pegs, z, peg_mask, node_mask)   # (B,N,3), 'best'
    dynamics.infer_mode = "mean"                                 # or the averaged one
    preds, logits = dynamics(..., return_hypotheses=True)        # (B,M,N,3), (B,M)
    select_hypotheses(preds, logits, "oracle", target=post)      # DIAGNOSTIC ONLY

The default (B,N,3) return is the DEPLOYABLE selection; 'oracle' reads the ground truth
and is never deployable.

All positions are in normalized scene coordinates (see rhdlo.data stats).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .data import ACTION_DIM, A_WP_OFFSETS, PARAM_KEYS, PEG_FEATS, A_S_1, A_S_2, A_WP_1, A_WP_2


def check_last_dim(name, x, expect, hint=""):
    """Fail loudly on a feature-dimension mismatch.

    Inputs are never padded or broadcast into shape: a wrong layout raises instead of
    producing a plausible-looking number. Build model input with
    rhdlo.io.build_model_input and these never fire."""
    if x.shape[-1] != expect:
        raise ValueError(f"{name}: expected last dim {expect}, got {tuple(x.shape)}."
                         + (f" {hint}" if hint else ""))


def check_batch(name, x, B):
    if x.shape[0] != B:
        raise ValueError(f"{name}: expected batch {B}, got {tuple(x.shape)}")


def check_dynamics_inputs(net, pre, action, pegs, z, peg_mask=None, node_mask=None):
    """Validate the dynamics I/O contract shared by CableDynamics and CableGNNDynamics.

    Every dimension the nets would otherwise silently pad, broadcast or index out of is
    named here, with the expected and received shapes in the message."""
    if pre.dim() != 3:
        raise ValueError(f"pre must be (B,N,3); got {tuple(pre.shape)}")
    check_last_dim("pre", pre, 3)
    B, N = pre.shape[0], pre.shape[1]
    check_last_dim("action", action, ACTION_DIM)
    check_batch("action", action, B)
    if pegs.dim() != 3:
        raise ValueError(f"pegs must be (B,P,*); got {tuple(pegs.shape)}")
    if getattr(net, "obst_points", False):
        # surface-point obstacles: position(3) + outward unit normal(3)
        check_last_dim("pegs", pegs, 6,
                       "this net was built with obst_points=True, so obstacles are "
                       "oriented SURFACE POINTS [x, y, z, nx, ny, nz] -- build them with "
                       "rhdlo.io.obstacle_points, not peg_features.")
    else:
        check_last_dim("pegs", pegs, PEG_FEATS,
                       "peg features are [x, y, z, radius, height] in normalized length "
                       "units -- build them with rhdlo.io.build_model_input / peg_features, "
                       "not as bare xyz points.")
    check_batch("pegs", pegs, B)
    check_last_dim("z", z, net.dz)
    check_batch("z", z, B)
    if peg_mask is not None and tuple(peg_mask.shape) != tuple(pegs.shape[:2]):
        raise ValueError(f"peg_mask {tuple(peg_mask.shape)} != pegs (B,P)="
                         f"{tuple(pegs.shape[:2])}")
    if node_mask is not None and tuple(node_mask.shape) != (B, N):
        raise ValueError(f"node_mask {tuple(node_mask.shape)} != pre (B,N)={(B, N)}")


# ---------------------------------------------------------------------------
# context-set aggregation
# ---------------------------------------------------------------------------
# The MechanicsEncoder embeds each context triplet (C0, a, C1) independently and then
# combines k of them with NO privileged order. The default combination is a masked MEAN,
# which is a weak set function for identification:
#   * it cannot express "ANY ONE of these interactions revealed a pinned end" -- that is
#     a max, and a mean of k terms attenuates the witness by 1/k;
#   * it dilutes as k grows, although more context should make identification easier.
# The other CTX_ENCODERS are strictly more expressive. Every one is permutation-
# invariant by construction (no positional encoding anywhere, no recurrence) and every
# one honours ctx_mask, so a padded slot enters no mean, max, softmax or attention key.
CTX_ENCODERS = ("mean", "meanmax", "attn", "transformer")

# All three non-default aggregators are MEAN-PRESERVING AT INITIALIZATION (see
# _init_ctx_encoder): a fresh meanmax/attn/transformer encoder returns exactly the mean
# encoder's z, so training starts from the mean aggregator and any difference is learned.


def masked_amax(x, m, dim, fill=0.0):
    """amax over ``dim`` counting only entries where ``m`` > 0.5; ``fill`` if none are.

    The naive masked max -- ``x.masked_fill(m < 0.5, -inf).amax(dim)`` -- returns -inf
    for a row with no valid entry, and that -inf turns into NaN the instant it is
    projected or subtracted (and into NaN gradients even where the value is later
    discarded). ``m`` broadcasts against ``x``; the -inf never escapes this function."""
    keep = (m > 0.5).expand(x.shape)
    out = x.masked_fill(~keep, float("-inf")).amax(dim=dim)
    has = keep.any(dim=dim)
    # torch.where selects (it does not multiply), so the -inf branch contributes neither
    # a value nor a gradient for an all-padded row.
    return torch.where(has, out, torch.full_like(out, fill))


def mlp(sizes, act=nn.GELU, out_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or out_act:
            layers.append(act())
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# multi-hypothesis decoding
# ---------------------------------------------------------------------------
# Under an L2/Huber loss the optimal prediction of a random outcome is its conditional
# MEAN. When several outcomes are plausible (e.g. the release-and-settle relaxation), a
# point head therefore moves the cable the right way but not far enough. A head that
# emits M hypotheses trained winner-take-all can keep the modes apart instead of
# averaging them.
HYP_MODES = ("best", "mean", "oracle")


def per_item_pred_loss(pred, post, node_mask=None, huber_delta=0.0):
    """Per-ITEM prediction loss, plus the coordinate count it was averaged over.

    ``pred`` is (B,N,3) or (B,M,N,3) (M hypotheses); ``post`` is (B,N,3) and broadcasts
    over the hypothesis axis. Returns (loss, weight), both (B,) or (B,M).

    The weight exists so the multi-hypothesis objective REDUCES EXACTLY to the point
    objective: ``(loss * weight).sum() / weight.sum()`` for a single hypothesis equals
    ``rhdlo.losses.pred_step_loss``, including the variable-N case where a plain
    per-item mean would silently reweight short cables."""
    if pred.dim() == post.dim() + 1:                       # (B,M,N,3) vs (B,N,3)
        # expand rather than rely on broadcasting: the arithmetic is identical (verified
        # bit-exact) but F.huber_loss warns on mismatched shapes, and a spurious
        # "likely incorrect results" line in every multi-hypothesis log is worse than
        # one expand of a view.
        post = post.unsqueeze(1).expand_as(pred)
        if node_mask is not None:
            node_mask = node_mask.unsqueeze(1)
    if huber_delta > 0:
        err = torch.nn.functional.huber_loss(pred, post, delta=huber_delta,
                                             reduction="none")
    else:
        err = (pred - post) ** 2
    if node_mask is None:
        w = torch.ones(err.shape[:-1], device=err.device, dtype=err.dtype)
    else:
        w = node_mask.expand(err.shape[:-1])
    num = (err.sum(dim=-1) * w).sum(dim=-1)
    den = w.sum(dim=-1) * err.shape[-1]
    return num / den.clamp(min=1.0), den


def select_hypotheses(preds, logits, mode="best", target=None, node_mask=None,
                      huber_delta=0.0):
    """M hypotheses -> one prediction. -> (pred (B,N,3), winning index (B,) or None).

    best   -- highest logit. The DEPLOYABLE rule: it reads only quantities the network
              has at inference time, so it is the number any planner would actually get.
    mean   -- logit-softmax-weighted average, i.e. the collapsed conditional-mean
              behaviour of a point head; useful as a control.
    oracle -- lowest error against ``target``. DIAGNOSTIC ONLY -- it reads the answer.
              It is an upper bound on what a perfect selector could reach, never a
              deployable score, and every site that reports it must say so.
    """
    if mode not in HYP_MODES:
        raise ValueError(f"unknown hypothesis mode {mode!r}; expected one of {HYP_MODES}")
    if preds.dim() != 4:
        raise ValueError(f"preds must be (B,M,N,3); got {tuple(preds.shape)}")
    if tuple(logits.shape) != tuple(preds.shape[:2]):
        raise ValueError(f"logits {tuple(logits.shape)} != preds (B,M)="
                         f"{tuple(preds.shape[:2])}")
    if mode == "mean":
        w = torch.softmax(logits, dim=1)[:, :, None, None]
        return (preds * w).sum(dim=1), None
    if mode == "oracle":
        if target is None:
            raise ValueError("mode='oracle' needs the ground-truth target -- it is a "
                             "DIAGNOSTIC that reads the answer, not a deployable rule")
        idx = per_item_pred_loss(preds, target, node_mask, huber_delta)[0].argmin(dim=1)
    else:
        idx = logits.argmax(dim=1)
    gather = idx[:, None, None, None].expand(-1, 1, preds.shape[2], preds.shape[3])
    return preds.gather(1, gather)[:, 0], idx


def decode_hypotheses(net, base, h, node_mask=None, return_hypotheses=False):
    """Shared decoder tail for both dynamics nets: node features -> next centerline.

    ``base`` is the state the predicted delta is added to (``pre``, already including
    the GNN's kinematic base when that is on), ``h`` the (B,N,d) cable-node features.

    With ``net.n_hypotheses == 1`` this is a point head. With M > 1 the output layer emits M deltas per node and a per-node vote
    that is masked-mean-pooled into one scalar logit per hypothesis (pooling, not a
    fixed-N flatten, so the selector is as resolution-agnostic as the rest of the net).

    Returns (B,N,3) collapsed by ``net.infer_mode``, or the full hypothesis set
    ((B,M,N,3), (B,M)) when ``return_hypotheses``."""
    raw = net.head(h)
    M = int(getattr(net, "n_hypotheses", 1))
    # DECODER SQUASHING. 'tanh' (default) hard-caps the per-node delta at delta_scale,
    # and near the cap tanh's gradient vanishes, so large target displacements are hard
    # to fit. 'linear' follows MeshGraphNets, which decodes the standardized target with
    # a LINEAR head: delta_scale becomes an output GAIN rather than a ceiling.
    squash = str(getattr(net, "decoder", "tanh")) != "linear"
    if M == 1:
        pred = base + net.delta_scale * (torch.tanh(raw) if squash else raw)
        if not return_hypotheses:
            return pred
        # a point head is a one-element hypothesis set with nothing to select between;
        # a constant logit keeps every downstream 'best'/'mean' path well defined
        return pred.unsqueeze(1), raw.new_zeros(raw.shape[0], 1)
    B, N = raw.shape[0], raw.shape[1]
    delta = net.delta_scale * (torch.tanh(raw) if squash else raw) \
        .view(B, N, M, 3).permute(0, 2, 1, 3)
    preds = base.unsqueeze(1) + delta                        # (B,M,N,3)
    # The selector reads DETACHED features by default: the winner-take-all regression
    # must be the same optimization problem with and without a selector, or an
    # oracle-vs-best gap could be the selector's gradient reshaping the trunk rather
    # than the target's multimodality. Same reasoning as the encoder's detached probe.
    hl = h.detach() if getattr(net, "mh_detach_logits", True) else h
    votes = net.logit_head(hl)                               # (B,N,M)
    # HOW THE PER-NODE VOTES BECOME ONE LOGIT PER HYPOTHESIS.
    #
    # 'mean' (default) averages the votes uniformly along the cable. Mode identity is
    # often SPATIAL ("which way did it fall", "which side of the peg did it settle on"),
    # so a few nodes near the contact carry the answer and a uniform average can outvote
    # them.
    #
    # 'attn' lets the selector weight the nodes it reads; it costs one extra (d -> 1)
    # projection on already-detached features. It is initialized to the uniform softmax
    # -- a zero-weight score layer -- so it STARTS as the masked mean and is learned away
    # from it.
    mode = str(getattr(net, "mh_selector", "mean"))
    if mode == "attn" and hasattr(net, "logit_attn"):
        score = net.logit_attn(hl)                           # (B,N,1)
        if node_mask is not None:
            score = score.masked_fill(node_mask.unsqueeze(-1) < 0.5, float("-inf"))
        a = torch.softmax(score, dim=1)
        # An item whose nodes are ALL masked softmaxes over nothing; fall back to zero
        # weight there rather than propagating NaN into every downstream logit.
        a = torch.nan_to_num(a, nan=0.0)
        logits = (votes * a).sum(dim=1)                      # (B,M)
    elif node_mask is not None:
        w = node_mask.unsqueeze(-1)
        logits = (votes * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
    else:
        logits = votes.mean(dim=1)
    if return_hypotheses:
        return preds, logits
    return select_hypotheses(preds, logits, net.infer_mode)[0]


def canonicalize(pre, post, action, node_mask=None):
    """Put each context interaction into an intrinsic, pose-free frame.

    The encoder must answer "what is this cable made of", which is invariant to where
    on the table the interaction happened and which way it was facing. Exploration and
    task happen in DIFFERENT poses, and the training data covers full-range yaw plus
    optional reflection, so without this the same cable at two orientations would look
    like two cables.

    Three nuisance transforms are removed, and the action is carried into the same
    frame so the (state-change, action) pairing the encoder reads stays consistent:
      translation -- subtract the masked centroid of ``pre``;
      yaw         -- rotate so the cable's principal axis lies along +x, with the sign
                     fixed by the node ordering (tail -> head), which is intrinsic;
      reflection  -- flip y when the signed area of the polyline is negative, so a
                     mirrored lay maps onto its unmirrored twin.
    Mechanics is genuinely invariant to all three, so this removes nuisance variation
    rather than discarding signal.

    pre/post (B,C,N,3), action (B,C,A), node_mask (B,N) -> (pre_c, post_c, action_c).
    """
    B, C, N, _ = pre.shape
    if node_mask is None:
        m = pre.new_ones(B, 1, N, 1)
    else:
        m = node_mask[:, None, :, None]
    msum = m.sum(dim=2, keepdim=True).clamp(min=1.0)
    ctr = (pre * m).sum(dim=2, keepdim=True) / msum          # (B,C,1,3)
    p, q = (pre - ctr) * m, (post - ctr) * m

    # --- yaw: principal axis of the masked xy scatter -----------------------------
    x, y = p[..., 0], p[..., 1]                              # (B,C,N)
    w = m[..., 0]
    n_eff = w.sum(dim=2).clamp(min=1.0)
    sxx = (x * x * w).sum(dim=2) / n_eff
    syy = (y * y * w).sum(dim=2) / n_eff
    sxy = (x * y * w).sum(dim=2) / n_eff
    theta = 0.5 * torch.atan2(2.0 * sxy, (sxx - syy))        # (B,C) principal direction
    # resolve the axis's 180-degree ambiguity with the intrinsic node ordering: the
    # tail->head chord must project positively onto the chosen direction
    if node_mask is None:
        head, tail = p[:, :, -1, :2], p[:, :, 0, :2]
    else:
        last = (node_mask.sum(dim=1).long() - 1).clamp(min=0)          # (B,)
        idx = last[:, None, None, None].expand(B, C, 1, 3)
        head, tail = p.gather(2, idx)[:, :, 0, :2], p[:, :, 0, :2]
    d = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)      # (B,C,2)
    flip = ((head - tail) * d).sum(-1) < 0
    theta = theta + flip.to(theta.dtype) * math.pi

    # rotate by -theta; keep the (B,C,1) shape so it broadcasts over the node axis
    cos, sin = torch.cos(-theta)[..., None], torch.sin(-theta)[..., None]

    def rot(v):                     # (..., 3) rotate xy, leave z (gravity axis) alone
        vx, vy = v[..., 0], v[..., 1]
        return torch.stack([cos * vx - sin * vy, sin * vx + cos * vy, v[..., 2]], dim=-1)

    p, q = rot(p), rot(q)

    # --- reflection: fix chirality by the sign of the polyline's signed area -------
    ex = m[:, :, :-1, 0] * m[:, :, 1:, 0]                              # valid edges
    cross = (p[:, :, :-1, 0] * p[:, :, 1:, 1] - p[:, :, 1:, 0] * p[:, :, :-1, 1])
    area = (cross * ex).sum(dim=2)                                     # (B,C)
    s = torch.where(area < 0, -torch.ones_like(area), torch.ones_like(area))[..., None]
    def mirror(v):
        return torch.stack([v[..., 0], s * v[..., 1], v[..., 2]], dim=-1)
    p, q = mirror(p), mirror(q)

    # --- carry the action into the same frame -------------------------------------
    # a = [s_1, s_2, gripper-1 3x(dx,dy,dz), gripper-2 3x(dx,dy,dz)]: the 18 waypoint
    # deltas are geometric and must ride the frame; the two arc fractions are
    # frame-independent scalars. BOTH grippers' waypoints are rotated -- leaving one in
    # the world frame while the state is canonicalized does not merely hide it, it feeds
    # the net a displacement in the wrong frame.
    a = action.clone()
    cos2, sin2 = cos[..., 0], sin[..., 0]                              # (B,C)
    for o in A_WP_OFFSETS:
        dx, dy = action[..., o], action[..., o + 1]
        a[..., o] = cos2 * dx - sin2 * dy
        a[..., o + 1] = s[..., 0] * (sin2 * dx + cos2 * dy)
    return p * m, q * m, a


class MechanicsEncoder(nn.Module):
    def __init__(self, dz=16, d=128, canonical=True, ctx_encoder="mean", node_action=False):
        super().__init__()
        self.canonical = canonical
        self.ctx_encoder = str(ctx_encoder)
        if self.ctx_encoder not in CTX_ENCODERS:
            raise ValueError(f"ctx_encoder must be one of {CTX_ENCODERS}; "
                             f"got {ctx_encoder!r}")
        # per-node features of one context transition: pos (3) + next-pos delta (3)
        self.node_action = bool(node_action)
        self.node_mlp = mlp([27 if self.node_action else 6, 64, d])
        self.act_mlp = mlp([ACTION_DIM, 64, d])
        self.trans_mlp = mlp([3 * d, d, d])
        self.z_head = nn.Linear(d, dz)
        self.aux_head = mlp([d, 64, len(PARAM_KEYS)])
        # Aggregator parameters are created LAST and ONLY for a non-default encoder, so
        # ctx_encoder='mean' allocates nothing, draws nothing from the RNG, and adds no
        # state_dict key.
        self.ctx_heads = 4 if (self.ctx_encoder != "mean" and d % 4 == 0) else 1
        self._init_ctx_encoder(d)

    def _init_ctx_encoder(self, d):
        """Build the set aggregator named by ``self.ctx_encoder`` (nothing for 'mean').

        Each is initialized so that it STARTS as the masked mean it replaces:
          meanmax      the projection starts as [I | 0] -- the max half is wired in with
                       zero weight and non-zero gradient, so it is learned into use;
          attn         a ZERO query gives a uniform softmax over the real slots (i.e. the
                       masked mean) and identity value/output projections pass it through;
          transformer  every residual branch's last projection starts at zero, so each
                       layer is exactly the identity and pooling reduces to the mean.
        """
        if self.ctx_encoder == "mean":
            return
        if self.ctx_encoder == "meanmax":
            self.ctx_proj = nn.Linear(2 * d, d)
            with torch.no_grad():
                self.ctx_proj.weight.zero_()
                self.ctx_proj.weight[:, :d].copy_(torch.eye(d))
                self.ctx_proj.bias.zero_()
        elif self.ctx_encoder == "attn":
            self.ctx_key = nn.Linear(d, d)
            self.ctx_val = nn.Linear(d, d)
            self.ctx_out = nn.Linear(d, d)
            self.ctx_query = nn.Parameter(torch.zeros(self.ctx_heads,
                                                      d // self.ctx_heads))
            with torch.no_grad():
                for lin in (self.ctx_val, self.ctx_out):
                    lin.weight.copy_(torch.eye(d))
                    lin.bias.zero_()
        elif self.ctx_encoder == "transformer":
            # NO positional encoding and no CLS token: that is precisely what keeps the
            # stack order-free. Items inform each other before being combined, which is
            # the thing neither a mean nor attention POOLING can do -- "this interaction
            # is the only one that moved the far end" is a statement about the set.
            layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=self.ctx_heads, dim_feedforward=4 * d,
                batch_first=True, norm_first=True, dropout=0.0)
            self.ctx_tf = nn.TransformerEncoder(layer, num_layers=2)
            with torch.no_grad():
                for lyr in self.ctx_tf.layers:
                    lyr.self_attn.out_proj.weight.zero_()
                    lyr.self_attn.out_proj.bias.zero_()
                    lyr.linear2.weight.zero_()
                    lyr.linear2.bias.zero_()

    def pool_context(self, e, ctx_mask=None):
        """(B,C,d) per-interaction embeddings + (B,C) 0/1 ctx_mask -> (B,d).

        Permutation-invariant in every mode; padded slots contribute nothing to any
        mean, max, softmax or attention key. A row with NO valid slot pools to zeros
        rather than to -inf or NaN (n_ctx >= 1 in this pipeline, but a set function that
        detonates on the empty set is a landmine, not an invariant)."""
        if e.dim() != 3:
            raise ValueError(f"pool_context expects (B,C,d); got {tuple(e.shape)}")
        if ctx_mask is not None and tuple(ctx_mask.shape) != tuple(e.shape[:2]):
            raise ValueError(f"ctx_mask {tuple(ctx_mask.shape)} != (B,C)="
                             f"{tuple(e.shape[:2])}")
        if self.ctx_encoder == "mean":
            # set-pool over the C context interactions, ignoring padded slots: n_ctx is
            # sampled per item, so a batch mixes different numbers of real interactions
            # and a padded slot must not drag the mean toward whatever an all-zero
            # interaction encodes.
            if ctx_mask is not None:
                cm = ctx_mask[..., None]                                     # (B,C,1)
                return (e * cm).sum(dim=1) / cm.sum(dim=1).clamp(min=1.0)
            return e.mean(dim=1)
        cm = (e.new_ones(e.shape[:2]) if ctx_mask is None
              else (ctx_mask > 0.5).to(e.dtype))
        w = cm[..., None]                                                    # (B,C,1)
        den = w.sum(dim=1).clamp(min=1.0)                                    # (B,1)
        # The empty set pools to EXACTLY zeros in every mode, as the mean does -- a
        # projection's bias would otherwise make "no interactions at all" a learned
        # non-zero code. Multiplying by 1.0 on every real row is bit-exact.
        alive = (w.sum(dim=1) > 0).to(e.dtype)                               # (B,1)
        if self.ctx_encoder == "meanmax":
            mean = (e * w).sum(dim=1) / den
            amax = masked_amax(e, w, dim=1)
            return self.ctx_proj(torch.cat([mean, amax], dim=-1)) * alive
        if self.ctx_encoder == "attn":
            B, C, d = e.shape
            H, dh = self.ctx_heads, e.shape[-1] // self.ctx_heads
            k = self.ctx_key(e).view(B, C, H, dh)
            v = self.ctx_val(e).view(B, C, H, dh)
            s = (k * self.ctx_query).sum(dim=-1) / math.sqrt(dh)             # (B,C,H)
            # A FINITE mask fill, not -inf: softmax over an all-padded row would be NaN,
            # and a NaN that is multiplied away in the forward pass still returns as a
            # NaN gradient. This underflows to exactly zero weight after the softmax's
            # max-subtraction (in float16 as well, hence finfo rather than a literal),
            # and the * w below drops the padded slots exactly.
            s = s.masked_fill(w < 0.5, -torch.finfo(s.dtype).max / 4)
            a = torch.softmax(s, dim=1) * w                                  # (B,C,H)
            pooled = (a.unsqueeze(-1) * v).sum(dim=1).reshape(B, d)
            return self.ctx_out(pooled) * alive
        # transformer: self-attention over the item set, then masked mean pooling
        has = cm.sum(dim=1) > 0                                              # (B,)
        # A fully padded row must not reach attention fully masked -- softmax over an
        # all-masked row is NaN in both directions. Let such a row attend to everything;
        # its output is zeroed by w immediately below.
        key_pad = (w[..., 0] < 0.5) & has[:, None]                           # True=ignore
        h = self.ctx_tf(e, src_key_padding_mask=key_pad)
        return (h * w).sum(dim=1) / den                    # already 0 when nothing is real

    def forward(self, ctx_pre, ctx_post, ctx_action, node_mask=None, ctx_mask=None):
        """ctx_pre/post: (B, C, N, 3), ctx_action: (B, C, A), node_mask (B, N)
        0/1 (padded cable nodes), ctx_mask (B, C) 0/1 (padded context slots, because
        n_ctx is sampled per item) -> z (B, dz), aux (B, P)."""
        if ctx_pre.dim() != 4:
            raise ValueError(f"ctx_pre must be (B,C,N,3); got {tuple(ctx_pre.shape)}")
        check_last_dim("ctx_pre", ctx_pre, 3)
        check_last_dim("ctx_post", ctx_post, 3)
        check_last_dim("ctx_action", ctx_action, ACTION_DIM)
        if ctx_post.shape != ctx_pre.shape:
            raise ValueError(f"ctx_post {tuple(ctx_post.shape)} != ctx_pre "
                             f"{tuple(ctx_pre.shape)}")
        if ctx_action.shape[:2] != ctx_pre.shape[:2]:
            raise ValueError(f"ctx_action {tuple(ctx_action.shape)} does not match "
                             f"ctx_pre batch/context dims {tuple(ctx_pre.shape[:2])}")
        if node_mask is not None and node_mask.shape != ctx_pre.shape[:1] + ctx_pre.shape[2:3]:
            raise ValueError(f"node_mask {tuple(node_mask.shape)} does not match ctx_pre "
                             f"(B,N)={(ctx_pre.shape[0], ctx_pre.shape[2])}")
        if ctx_mask is not None and tuple(ctx_mask.shape) != tuple(ctx_pre.shape[:2]):
            raise ValueError(f"ctx_mask {tuple(ctx_mask.shape)} != ctx_pre (B,C)="
                             f"{tuple(ctx_pre.shape[:2])}")
        if self.canonical:      # pose-free intrinsic frame
            ctx_pre, ctx_post, ctx_action = canonicalize(
                ctx_pre, ctx_post, ctx_action, node_mask)
        features = [ctx_pre, ctx_post - ctx_pre]
        if self.node_action:
            # Associate each observed response with where and how the hands drove
            # that node BEFORE pooling. A globally appended action alone loses this
            # spatial correspondence.
            B, C, N, _ = ctx_pre.shape
            count = (ctx_pre.new_full((B, 1), N) if node_mask is None
                     else node_mask.sum(-1, keepdim=True))
            arc = torch.arange(N, device=ctx_pre.device, dtype=ctx_pre.dtype)[None, :] / (count - 1).clamp(min=1)
            arc = arc[:, None, :, None].expand(B, C, N, 1)
            offsets = torch.cat([arc - ctx_action[..., s][:, :, None, None]
                                 for s in (A_S_1, A_S_2)], dim=-1)
            weights = 1 / (1 + (offsets / .2).square())
            paths = [ctx_action[..., sl][:, :, None, :] * weights[..., i:i+1]
                     for i, sl in enumerate((A_WP_1, A_WP_2))]
            features.extend([arc, offsets, *paths])
        h = self.node_mlp(torch.cat(features, dim=-1))  # (B,C,N,d)
        if node_mask is not None:
            m = node_mask[:, None, :, None]                                  # (B,1,N,1)
            mean = (h * m).sum(dim=2) / m.sum(dim=2).clamp(min=1.0)
            amax = h.masked_fill(m < 0.5, float("-inf")).amax(dim=2)
            pooled = torch.cat([mean, amax], dim=-1)                         # (B,C,2d)
        else:
            pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=-1)       # (B,C,2d)
        e = self.trans_mlp(torch.cat([pooled, self.act_mlp(ctx_action)], dim=-1))
        e = self.pool_context(e, ctx_mask)          # --ctx-encoder; 'mean' is the default
        z = self.z_head(e)
        # The aux head is a READ-ONLY PROBE OF z: it must read z itself, not the hidden e
        # before z_head, or a low probe error would not show that z carries mechanics.
        # The transpose of z_head serves as a parameter-free lift back to d dimensions.
        return z, self.predict_params(z, detach=True)

    def predict_params(self, z, detach=True):
        """Decode normalized physical properties from ``z``.

        ``detach=True`` is the read-only probe. Training may call with False under an
        explicit property-supervision weight to make z a physical-property code; no
        extra parameters are involved.
        """
        q = z.detach() if detach else z
        # A read-only probe must not shape either the encoder output *or* z_head's
        # projection.  Using a detached z with the live weight still leaked probe
        # gradients into z_head and violated that contract.
        lift = self.z_head.weight.detach().t() if detach else self.z_head.weight.t()
        e_from_z = torch.nn.functional.linear(q, lift)
        return self.aux_head(e_from_z)


class CableDynamics(nn.Module):
    NODE_FEATS = 8      # pos(3) + u(1) + du_1, du_2 (2) + bump_1, bump_2 (2)
    PEG_FEATS = PEG_FEATS   # x, y, z_top (normalized) + radius, height (scaled)

    def __init__(self, dz=16, d=128, n_layers=4, n_heads=4, delta_scale=0.5, dropout=0.0,
                 n_hypotheses=1, mh_detach_logits=True, decoder="tanh"):
        super().__init__()
        self.dz = dz
        self.delta_scale = delta_scale          # max |Δpos| in normalized units (~tanh cap)
        self.decoder = str(decoder)             # 'tanh' (capped) or 'linear' (MGN)
        if self.decoder not in ("tanh", "linear"):
            raise ValueError(f"decoder must be tanh|linear; got {decoder!r}")
        # M=1 is the point head: 3*M == 3 outputs and no logit head, so a cfg without
        # n_hypotheses builds the point model.
        self.n_hypotheses = max(1, int(n_hypotheses))
        self.mh_detach_logits = bool(mh_detach_logits)
        # Collapse rule for the (B,N,3) output. 'best' is the deployable one and is the
        # default; 'oracle' is NOT a forward mode because it needs the answer.
        self.infer_mode = "best"
        self.node_in = nn.Linear(self.NODE_FEATS, d)
        self.peg_in = nn.Linear(self.PEG_FEATS, d)
        self.act_in = mlp([ACTION_DIM, 64, d])
        self.z_in = nn.Linear(dz, d)
        self.type_emb = nn.Embedding(4, d)      # 0=node, 1=peg, 2=action, 3=z
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=4 * d,
                                           batch_first=True, norm_first=True, dropout=dropout)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(),
                                  nn.Linear(64, 3 * self.n_hypotheses))
        if self.n_hypotheses > 1:
            # Mirrors the delta head's shape (norm -> 64 -> out) so the selector is not
            # limited by the capacity of a bare linear probe on detached features.
            self.logit_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(),
                                            nn.Linear(64, self.n_hypotheses))

    def forward(self, pre, action, pegs, z, peg_mask=None, node_mask=None, *,
                return_hypotheses=False):
        """pre (B,N,3) normalized, action (B,A), pegs (B,P,PEG_FEATS) normalized,
        z (B,dz), peg_mask (B,P) 0/1 (padded pegs), node_mask (B,N) 0/1 (padded
        cable nodes) -> predicted next centerline (B,N,3), or, with
        ``return_hypotheses``, the full ((B,M,N,3), (B,M)) multi-hypothesis set."""
        check_dynamics_inputs(self, pre, action, pegs, z, peg_mask, node_mask)
        B, N, _ = pre.shape
        P = pegs.shape[1]
        if node_mask is not None:              # u = arc fraction over VALID nodes
            nv = node_mask.sum(dim=1, keepdim=True).clamp(min=2)
            u = (torch.arange(N, device=pre.device).float().expand(B, N)
                 / (nv - 1)).clamp(max=1.0)
        else:
            u = torch.linspace(0.0, 1.0, N, device=pre.device).expand(B, N)
        s_m, s_a = action[:, 0:1], action[:, 1:2]                  # arc fractions
        du_m, du_a = u - s_m, u - s_a
        sig = 0.08                                                 # grasp locality [arc frac]
        # no role channel: the two grippers are symmetric, and the grasp bumps already
        # say where each gripper is holding.
        feats = torch.stack([du_m, du_a,
                             torch.exp(-0.5 * (du_m / sig) ** 2),
                             torch.exp(-0.5 * (du_a / sig) ** 2)], dim=-1)
        nodes = self.node_in(torch.cat([pre, u.unsqueeze(-1), feats], dim=-1))
        toks = torch.cat([nodes + self.type_emb.weight[0],
                          self.peg_in(pegs) + self.type_emb.weight[1],   # pos + radius/height
                          (self.act_in(action) + self.type_emb.weight[2]).unsqueeze(1),
                          (self.z_in(z) + self.type_emb.weight[3]).unsqueeze(1)], dim=1)
        # mask padded peg AND padded cable-node tokens out of attention
        key_pad = None
        if peg_mask is not None or node_mask is not None:
            keep = torch.ones(B, N + P + 2, dtype=torch.bool, device=pre.device)
            if node_mask is not None:
                keep[:, :N] = node_mask > 0.5
            if peg_mask is not None:
                keep[:, N:N + P] = peg_mask > 0.5
            key_pad = ~keep                                        # True = ignore
        h = self.encoder(toks, src_key_padding_mask=key_pad)[:, :N]
        return decode_hypotheses(self, pre, h, node_mask, return_hypotheses)


class MINDModel(nn.Module):
    """Encoder + dynamics bundle (single checkpoint, shared config).

    z_mode:
      learned -- z from the MechanicsEncoder over context transitions (deployable);
      params  -- z embedded from the TRUE simulation parameters (oracle upper bound:
                 how much would perfect system identification help?);
      none    -- z = 0 (no mechanics conditioning; lower bound)."""

    def __init__(self, dz=16, d=128, n_layers=4, n_heads=4, z_mode="learned",
                 arch="transformer", dropout=0.0, global_action=False, film=False,
                 canonical=True, param_embed="mlp", delta_scale=0.5,
                 kin_base=False, kin_scale=1.0,
                 z_per_node=False, obst_points=False, obst_sdf=False,
                 n_levels=1, level_stride=2, n_hypotheses=1, mh_detach_logits=True,
                 mh_selector="mean",
                 edge_sets=False, edge_arc=False, edge_state=False, edge_agg="mean",
                 mlp_norm=False, mlp_hidden=1, encoder_mlp=False, sparse_edges=False,
                 decoder="tanh", ctx_encoder="mean",
                 node_geom=False, action_per_node="off", coarse_k=1,
                 edge_radius=0.45, path_phases=0, ctx_node_action=False):
        super().__init__()
        # MGN/HOOD-style processor flags (rhdlo.gnn). Every one defaults to the plain
        # processor, so a checkpoint cfg without them rebuilds the same model --
        # rhdlo.io.load_checkpoint does MINDModel(**cfg).
        modern = dict(edge_sets=bool(edge_sets), edge_arc=bool(edge_arc),
                      edge_state=bool(edge_state), edge_agg=str(edge_agg),
                      mlp_norm=bool(mlp_norm), mlp_hidden=int(mlp_hidden),
                      encoder_mlp=bool(encoder_mlp), sparse_edges=bool(sparse_edges))
        # GRAPH REPRESENTATION flags (rhdlo.gnn): what the message-passing net SEES
        # (intrinsic node geometry, a non-vanishing per-node action) and how far one
        # message travels (k-hop coarse chains). Same rule as `modern`: the defaults
        # reproduce a cfg that does not set them.
        repr_flags = dict(node_geom=bool(node_geom),
                          action_per_node=str(action_per_node),
                          coarse_k=int(coarse_k))
        # CONNECTION RADIUS (rhdlo.gnn, normalized length units; x pos_std for metres).
        # It does not change the ARCHITECTURE, only which node pairs get an edge, so it
        # stays a plain scalar rather than joining `modern`/`repr_flags` and their
        # arch='gnn' guards. The edge mask is built once from `pre`, while nodes can
        # travel farther than the radius within one transition, so a wider radius lets
        # the graph see contacts that happen along the path (at a quadratic edge cost).
        edge_radius = float(edge_radius)
        # TRAJECTORY HEAD (rhdlo.gnn). 0 = no phase head and no added state_dict keys;
        # >0 builds a phase head decoding that many intermediate states from the same
        # node latents. See CableGNNDynamics.__init__ for why it is a separate head
        # rather than a loop over the main decoder.
        path_phases = max(0, int(path_phases))
        self.cfg = dict(dz=dz, d=d, n_layers=n_layers, n_heads=n_heads, z_mode=z_mode,
                        arch=arch, dropout=dropout, global_action=global_action, film=film,
                        canonical=canonical, param_embed=param_embed,
                        delta_scale=delta_scale, kin_base=kin_base,
                        kin_scale=kin_scale, z_per_node=z_per_node,
                        obst_points=obst_points, obst_sdf=obst_sdf,
                        n_levels=n_levels, level_stride=level_stride,
                        n_hypotheses=n_hypotheses, mh_detach_logits=mh_detach_logits,
                        decoder=str(decoder), ctx_encoder=str(ctx_encoder),
                        edge_radius=edge_radius, path_phases=path_phases,
                        ctx_node_action=bool(ctx_node_action),
                        **modern, **repr_flags)
        self.z_mode = z_mode
        self.arch = arch
        self.encoder = MechanicsEncoder(dz=dz, d=d, canonical=canonical,
                                        ctx_encoder=ctx_encoder, node_action=ctx_node_action)
        # The 'params' reference asks "would perfect system identification help more
        # than a behaviourally identified latent?". An MLP of width comparable to the
        # deep-set encoder keeps that comparison from being confounded by capacity. This
        # is an ANALYSIS reference, never a training path for the deployed model.
        self.param_embed = (nn.Linear(len(PARAM_KEYS), dz) if param_embed == "linear"
                            else mlp([len(PARAM_KEYS), 2 * d, 2 * d, dz]))
        if arch == "gnn":
            from .gnn import CableGNNDynamics
            self.dynamics = CableGNNDynamics(dz=dz, d=d, n_layers=n_layers, dropout=dropout,
                                             global_action=global_action, film=film,
                                             delta_scale=delta_scale, kin_base=kin_base,
                                             kin_scale=kin_scale, z_per_node=z_per_node,
                                             obst_points=obst_points,
                                             obst_sdf=obst_sdf,
                                             n_levels=n_levels,
                                             level_stride=level_stride,
                                             n_hypotheses=n_hypotheses,
                                             mh_detach_logits=mh_detach_logits,
                                             mh_selector=mh_selector,
                                             decoder=decoder, radius=edge_radius,
                                             path_phases=path_phases,
                                             **modern, **repr_flags)
        else:
            if any(modern[k] != v for k, v in
                   dict(edge_sets=False, edge_arc=False, edge_state=False,
                        edge_agg="mean", mlp_norm=False, mlp_hidden=1,
                        encoder_mlp=False, sparse_edges=False).items()):
                raise ValueError(
                    "the MeshGraphNets modernization flags (edge_sets/edge_arc/"
                    "edge_state/edge_agg/mlp_norm/mlp_hidden/encoder_mlp/sparse_edges) "
                    "describe a message-passing processor and only apply to arch='gnn'; "
                    "the transformer has no edges to split. --decoder works on both.")
            if any(repr_flags[k] != v for k, v in
                   dict(node_geom=False, action_per_node="off", coarse_k=1).items()):
                raise ValueError(
                    "the graph representation flags (node_geom/action_per_node/"
                    "coarse_k) describe node features and coarse chain edges of a "
                    "message-passing net and only apply to arch='gnn'; the transformer "
                    "attends over every node at every layer and has neither.")
            if edge_radius != 0.45:
                raise ValueError(
                    "--edge-radius sets the spatial connection radius of a "
                    "message-passing graph and only applies to arch='gnn'; the "
                    "transformer attends over every node at every layer, so it is "
                    "already fully connected and has no radius to widen.")
            if path_phases:
                raise ValueError(
                    "--path-tags trains a phase head that decodes intermediate states "
                    "from message-passing node latents and only applies to arch='gnn'.")
            self.dynamics = CableDynamics(dz=dz, d=d, n_layers=n_layers, n_heads=n_heads,
                                          dropout=dropout, delta_scale=delta_scale,
                                          n_hypotheses=n_hypotheses,
                                          mh_detach_logits=mh_detach_logits,
                                          decoder=decoder)

    def infer_z(self, batch):
        """-> (z, aux). aux is meaningful only for z_mode == 'learned'."""
        if self.z_mode == "params":
            z = self.param_embed(batch["pvec"])
            return z, torch.zeros(z.shape[0], len(PARAM_KEYS), device=z.device)
        if self.z_mode == "none":
            ref = next((batch[k] for k in ("ctx_pre", "pre", "pre0", "pvec")
                        if k in batch), None)
            if ref is None:
                raise ValueError("z_mode='none' needs any batched tensor to infer batch size")
            B, dz = ref.shape[0], self.cfg["dz"]
            return (torch.zeros(B, dz, device=ref.device),
                    torch.zeros(B, len(PARAM_KEYS), device=ref.device))
        return self.encoder(batch["ctx_pre"], batch["ctx_post"], batch["ctx_action"],
                            batch.get("node_mask"), batch.get("ctx_mask"))

    def forward(self, batch):
        z, aux = self.infer_z(batch)
        pred = self.dynamics(batch["pre"], batch["action"], batch["pegs"], z,
                             batch.get("peg_mask"), batch.get("node_mask"))
        return pred, z, aux
