"""GNN (graph-network) dynamics variant for the R-HDLO hose model.

Encode-process-decode message-passing net (GNS / MeshGraphNets style) over a graph of
cable nodes + peg nodes. Edges are (a) CHAIN edges between nearby cable nodes along the
arc and (b) spatial RADIUS edges between any nodes within a distance R -- the radius
edges are what let the net represent SELF-CONTACT and cable-wraps-peg topology that a
fixed chain (or global attention) cannot localize. Message passing is local and
size-agnostic, which helps it generalize across cable length / node count.

Same conditioning as CableDynamics: the action enters globally (action embedding fed
into every message step) and locally (per-cable-node grasp-proximity features), pegs are
first-class graph nodes, and the mechanics latent z is broadcast global context. Same
I/O contract: dynamics(pre, action, pegs, z) -> predicted next centerline.

What the net SEES and how far a message travels are the ``node_geom`` / ``edge_agg`` /
``coarse_k`` / ``action_per_node`` knobs, documented at their assignments in __init__.
Every one defaults to the plain processor.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .data import (ACTION_DIM, A_S_1, A_S_2, A_WP_1, A_WP_2, N_WAYPOINTS,
                   PEG_FEATS as _PEG_FEATS)
from .model import check_dynamics_inputs, decode_hypotheses


def _mlp(sizes, act=nn.GELU, out_act=False, dropout=0.0, norm=False):
    """MLP. ``norm`` appends a LayerNorm to the OUTPUT (as in MeshGraphNets).

    MGN normalizes the output of every encoder and processor MLP, and of no decoder
    MLP. By default this net has no norm in the processor and a LayerNorm at the
    decoder INPUT (``self.head``); ``norm`` opts into the MGN placement. With
    norm=False the submodule indices are those of a plain MLP, so checkpoints built
    either way load.
    """
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or out_act:
            layers.append(act())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    if norm:
        layers.append(nn.LayerNorm(sizes[-1]))
    return nn.Sequential(*layers)


class CableGNNDynamics(nn.Module):
    # GRAPH-NATIVE action: the drag is injected as a per-node COMMANDED PATH at the
    # grasped node(s), not as a global vector. cable-node features =
    #   centered pos(3) + arc u(1) + grasp-1 weight(1) + grasp-2 weight(1)
    #   + gripper-1 path(9) + gripper-2 path(9)  = 24
    # EACH grasp node receives its OWN full localized drag path (soft arc-Gaussian).
    # Both grippers are movers and symmetric; a gripper that holds still is a zero path,
    # not a separate mode. Localizing the full path (not just the net displacement)
    # keeps all the action information while generalizing to ARBITRARY grasp points /
    # gripper counts with no global action encoder.
    NODE_FEATS = 24                  # the always-on block; the flags below add to it
    PEG_FEATS = _PEG_FEATS   # centered pos(3) + radius(1) + height(1), normalized lengths
    # edge: rel(3) + centre dist(1) + SURFACE clearance(1) + height-above-top(1)
    # + is-obstacle flag(1). Contact geometry lives on the edge, not as node attrs.
    EDGE_FEATS = 7
    # obst_sdf: exact CONVEX contact geometry instead of the two hand-rolled clearance
    # scalars. rel(3) + dist(1) + signed distance to the surface(1) + outward normal at
    # the closest point(3) + is-obstacle(1) = 9.
    EDGE_FEATS_SDF = 9
    # edge_arc: MESH-SPACE relative encoding. MGN's mesh edges E^M carry (u_ij, |u_ij|)
    # -- the relative coordinate in the *parameter* domain -- which the world edges E^W
    # do not. Without an arc-space quantity, a pair of arc-neighbours and a pair of
    # nodes touching after a wrap look identical to the edge MLP whenever their geometry
    # coincides. A cable's parameter domain is 1-D, so u_ij is a scalar:
    # (u_ij, |u_ij|, is_chain) = 3.
    EDGE_ARC_FEATS = 3
    # the three edge sets (chain / cable-cable contact / cable-obstacle)
    EDGE_SETS = ("chain", "contact", "obstacle")
    # node_geom: INTRINSIC differential geometry of the centerline, handed to the node
    # encoder instead of left for message passing to rediscover from raw positions. A
    # 1-D elastic rod's constitutive law is written in the curvature, not the position:
    # bending energy is integral(EI*kappa^2 ds), so kappa is the state variable the
    # dynamics are a function of. From positions alone, this second difference is what
    # a two-hop chain message would have to build.
    # tangent(3) + discrete curvature(1) + turn cosine(1) + local stretch(1) = 6.
    NODE_GEOM_FEATS = 6
    # action_per_node: signed arc offset to each grasp(2) + a heavy-tailed
    # (inverse-quadratic) arc proximity to each grasp(2); "path" mode adds the two
    # commanded paths re-weighted by that heavy tail (9 + 9 = 18).
    ACT_ARC_FEATS, ACT_PATH_FEATS = 4, 18
    ACTION_PER_NODE = ("off", "arc", "path")

    def __init__(self, dz=16, d=128, n_layers=4, radius=0.45, chain_k=2,
                 delta_scale=0.5, dropout=0.0, center=True, grasp_sigma=0.08,
                 global_action=False, film=False, kin_base=False, kin_scale=1.0,
                 z_per_node=False, obst_points=False, obst_sdf=False,
                 n_levels=1, level_stride=2, n_hypotheses=1, mh_detach_logits=True,
                 mh_selector="mean",
                 edge_sets=False, edge_arc=False, edge_state=False, edge_agg="mean",
                 mlp_norm=False, mlp_hidden=1, encoder_mlp=False, sparse_edges=False,
                 decoder="tanh", node_geom=False, action_per_node="off", coarse_k=1,
                 path_phases=0, state_features=0,
                 **_):
        super().__init__()
        # MULTI-HYPOTHESIS DECODER (see rhdlo.model.decode_hypotheses). M=1 is the
        # point head.
        self.n_hypotheses = max(1, int(n_hypotheses))
        self.mh_detach_logits = bool(mh_detach_logits)
        self.mh_selector = str(mh_selector)
        if self.mh_selector not in ("mean", "attn"):
            raise ValueError(f"mh_selector must be 'mean' or 'attn'; got {mh_selector!r}")
        self.infer_mode = "best"        # deployable collapse rule for the (B,N,3) contract
        # KINEMATIC BASE. While the grips are shut the grasped node follows most of its
        # gripper's commanded displacement, so `pre + net_delta` at the grasp is most of
        # the answer, and the network only has to regress the CORRECTION to it rather
        # than rediscover the kinematics.
        # kin_scale converts action units (metres/DELTA_SCALE) into the model's
        # normalized position units (metres/pos_std), so it is dataset-dependent and
        # must be passed in rather than assumed.
        self.kin_base, self.kin_scale = bool(kin_base), float(kin_scale)
        self.dz = dz
        self.d, self.M = d, n_layers
        self.radius, self.chain_k, self.delta_scale = radius, chain_k, delta_scale
        self.center, self.sig = center, grasp_sigma
        # film: the context g (mechanics z, +action) FiLM-modulates each node update
        # (per-layer scale+shift) instead of only being concatenated -- a stronger,
        # multiplicative way for z to reshape the dynamics.
        self.film = film
        if film:
            self.film_mlp = nn.ModuleList([nn.Linear(d, 2 * d) for _ in range(n_layers)])
        # global_action: also feed a global action summary into the context (hybrid).
        # The action is injected LOCALLY at the grasp node; a global copy gives distant
        # nodes immediate access (vs. waiting for M message hops to propagate the pull).
        self.global_action = global_action
        self.z_per_node = bool(z_per_node)
        # obst_points: obstacles enter as ORIENTED SURFACE POINTS instead of parametric
        # cylinders. Fixtures that are unions of cylinder posts do not need this path;
        # points are the opt-in representation for a collision mesh that cannot be
        # decomposed into the simulator's primitives.
        self.obst_points = bool(obst_points)
        # obst_sdf: give the edge the EXACT capped-cylinder signed distance field --
        # signed distance to the surface, and the outward normal at the closest point --
        # instead of `d_xy - r` and `-rel_z - h`, which are the right quantities only in
        # the two separate regimes (beside the peg / above it) and wrong near the rim
        # where a routed cable actually sits. An SDF is exact everywhere, is the natural
        # edge attribute for a message-passing net (it is a pairwise geometric relation,
        # which is what an edge IS), and generalizes: any convex body has one in closed
        # form, and a non-convex fixture is a union of convex parts (e.g. via CoACD), so
        # C/U/Y-clips drop in as several obstacle nodes.
        self.obst_sdf = bool(obst_sdf)
        # HIERARCHICAL MESSAGE PASSING. A cable is very nearly inextensible, so tension
        # applied at one point is transmitted along its whole length essentially
        # instantly -- wrapping a hose around a peg IS a long-range effect. A flat
        # processor struggles to express that: with M steps over chain_k-hop edges the
        # reach is M*chain_k nodes, and the response to an action change decays quickly
        # with arc distance from the grasp.
        #
        # Following HOOD (Grigorev et al., CVPR 2023), coarse levels carry the fast stiff
        # modes while the fine level keeps local detail. For a chain the coarsening is
        # trivial and exact: level l retains every stride**l-th node and joins
        # consecutive retained nodes, giving nested levels V_{l+1} subset V_l. One step at
        # level l moves information stride**l nodes.
        #
        # Coarse levels are gathered as explicit edge lists rather than dense (M,M) masks:
        # they hold only ~2N/stride**l edges, so materializing another dense tensor per
        # level per step would cost far more than the messages are worth.
        self.n_levels = max(1, int(n_levels))
        self.level_stride = max(2, int(level_stride))
        # coarse_k is chain_k for the coarse chains: how many kept nodes ahead a coarse
        # edge reaches. With coarse_k=1 the hierarchy does NOT extend the receptive
        # field at level 1: a coarse edge at stride 2 moves information 2 nodes, and the
        # FINE chain already moves chain_k=2 nodes per step. Reach per coarse step is
        # coarse_k * level_stride**l nodes, so raising coarse_k extends the reach without
        # adding parameters, whereas more levels add a coarse edge MLP each.
        self.coarse_k = max(1, int(coarse_k))
        # ------------------------------------------------------------------
        # MeshGraphNets / HOOD-style options. EVERY flag below defaults to the plain
        # processor, so a checkpoint cfg that omits them rebuilds the same module tree,
        # with the same state-dict keys and shapes.
        #
        #   edge_sets    -- three edge functions (chain / cable-cable contact /
        #                   cable-obstacle) and three SEPARATE aggregates, instead of
        #                   one shared edge MLP and one pooled mean. MGN keeps its mesh
        #                   and world edge functions distinct and passes their sums as
        #                   separate arguments to the node update; HOOD likewise
        #                   processes each edge set with a separate MLP.
        #   edge_arc     -- the mesh-space relative coordinate on the edge (above).
        #   edge_state   -- recurrent edge latents: e <- e + f(e, h_i, h_j) every step
        #                   (as in MGN and HOOD). Without it every step recomputes
        #                   its message from the same raw features and edges carry no
        #                   state at all.
        #   edge_agg     -- 'mean' (default), 'sum' (MGN), or 'mean_count' (mean
        #                   plus log1p degree per set). A pooled mean cannot represent
        #                   "three simultaneous contacts" differently from "one", and
        #                   a wrap is exactly an increase in the number of contacts.
        #   mlp_norm     -- LayerNorm on every encoder/processor MLP output (MGN).
        #   mlp_hidden   -- hidden layers per processor MLP (default 1; MGN uses 2).
        #   encoder_mlp  -- node/peg encoders as MLPs rather than a bare Linear (MGN).
        #   node_geom    -- intrinsic centerline geometry (tangent, discrete curvature,
        #                   turn cosine, local stretch) as node features. A rod's
        #                   bending law is written in kappa, a SECOND difference of
        #                   position: without this the net must build it out of two
        #                   chain hops before any layer can use it.
        #   action_per_node -- the commanded action as an arc-graded per-node feature
        #                   whose tail does not underflow (see the forward pass).
        #   coarse_k     -- hops per coarse chain edge; the receptive-field lever
        #                   documented at its assignment above.
        #   sparse_edges -- run the SAME arithmetic over a flat COO edge list instead
        #                   of the dense (B,M,M,*) tensor. Few dense cells carry an
        #                   edge, so this is a compute/memory change and NOT a
        #                   modelling one. PREFER IT WITH edge_sets: the
        #                   dense path has to evaluate all three edge functions over
        #                   the whole (B,M,M) tensor and mask afterwards, where the
        #                   sparse path evaluates each on its own sub-list.
        # ------------------------------------------------------------------
        self.edge_sets = bool(edge_sets)
        self.edge_arc = bool(edge_arc)
        self.edge_state = bool(edge_state)
        # edge_agg is EITHER one rule for every set or, with edge_sets, a per-set comma
        # spec ordered as EDGE_SETS -- e.g. "mean,sum,sum" normalizes the near-constant
        # chain degree while letting the two CONTACT channels COUNT. A wrap IS an
        # increase in the number of simultaneous contacts, and a mean reports the same
        # value for one contact as for five.
        self.edge_agg = str(edge_agg)
        aggs = [a.strip() for a in self.edge_agg.split(",")]
        if any(a not in ("mean", "sum", "mean_count") for a in aggs):
            raise ValueError("edge_agg entries must be mean|sum|mean_count; got "
                             f"{edge_agg!r}")
        if len(aggs) == 1:
            aggs = aggs * (len(self.EDGE_SETS) if self.edge_sets else 1)
        elif not self.edge_sets:
            raise ValueError("a per-set edge_agg spec needs edge_sets=True; without it "
                             f"the net has exactly one aggregate, got {edge_agg!r}")
        elif len(aggs) != len(self.EDGE_SETS):
            raise ValueError(f"a per-set edge_agg spec must name all "
                             f"{len(self.EDGE_SETS)} sets ({'/'.join(self.EDGE_SETS)}); "
                             f"got {edge_agg!r}")
        self.edge_aggs = tuple(aggs)                    # one rule per aggregate slot
        self.n_counts = sum(a == "mean_count" for a in self.edge_aggs)
        self.mlp_norm = bool(mlp_norm)
        self.mlp_hidden = max(1, int(mlp_hidden))
        self.encoder_mlp = bool(encoder_mlp)
        self.sparse_edges = bool(sparse_edges)
        self.node_geom = bool(node_geom)
        self.action_per_node = str(action_per_node)
        if self.action_per_node not in self.ACTION_PER_NODE:
            raise ValueError("action_per_node must be "
                             f"{'|'.join(self.ACTION_PER_NODE)}; got {action_per_node!r}")
        self.decoder = str(decoder)                     # read by rhdlo.model.decode_hypotheses
        if self.decoder not in ("tanh", "linear"):
            raise ValueError(f"decoder must be tanh|linear; got {decoder!r}")
        n_sets = len(self.EDGE_SETS) if self.edge_sets else 1

        def _proc(in_dim):
            """A processor/context MLP under the current depth and norm settings."""
            return _mlp([in_dim] + [d] * self.mlp_hidden + [d],
                        dropout=dropout, norm=self.mlp_norm)

        ef_dim = (self.EDGE_FEATS_SDF if obst_sdf else self.EDGE_FEATS) \
            + (self.EDGE_ARC_FEATS if self.edge_arc else 0)
        if self.n_levels > 1:
            # Coarse levels stay stateless: they are a separate, already-sparse edge
            # set whose job is long-range transport.
            self.coarse_edge_mlp = nn.ModuleList([
                nn.ModuleList([_proc(2 * d + ef_dim)
                               for _ in range(n_layers)])
                for _ in range(self.n_levels - 1)])
        n_node_feat = (self.NODE_FEATS
                       + (self.ACT_ARC_FEATS if self.action_per_node != "off" else 0)
                       + (self.ACT_PATH_FEATS if self.action_per_node == "path" else 0)
                       + (self.NODE_GEOM_FEATS if self.node_geom else 0)
                       + (dz if z_per_node else 0))
        n_peg_feat = 6 if self.obst_points else self.PEG_FEATS
        if self.encoder_mlp:
            self.node_in = _mlp([n_node_feat, d, d], dropout=dropout, norm=self.mlp_norm)
            self.peg_in = _mlp([n_peg_feat, d, d], dropout=dropout, norm=self.mlp_norm)
        else:
            self.node_in = nn.Linear(n_node_feat, d)
            self.peg_in = nn.Linear(n_peg_feat, d)
        self.type_emb = nn.Embedding(2, d)              # 0 = cable node, 1 = peg node
        self.g_in = _proc(dz + (ACTION_DIM if global_action else 0))
        # per-step edge and node update functions (GNS processor)
        ef = ef_dim
        # With recurrent edge state the message function reads the edge LATENT, not the
        # raw features; the raw features are consumed once by the edge encoder.
        edge_in = (3 * d) if self.edge_state else (2 * d + ef)
        self.edge_mlp = nn.ModuleList([_proc(edge_in) for _ in range(self.M)])
        if self.edge_sets:
            # `edge_mlp` is the CHAIN set, so a net with edge_sets can be initialized
            # from a shared-edge-function checkpoint when the widths agree.
            self.edge_mlp_contact = nn.ModuleList([_proc(edge_in) for _ in range(self.M)])
            self.edge_mlp_obstacle = nn.ModuleList([_proc(edge_in) for _ in range(self.M)])
        if self.edge_state:
            self.edge_enc = _mlp([ef, d, d], dropout=dropout, norm=self.mlp_norm)
            if self.edge_sets:
                self.edge_enc_contact = _mlp([ef, d, d], dropout=dropout, norm=self.mlp_norm)
                self.edge_enc_obstacle = _mlp([ef, d, d], dropout=dropout, norm=self.mlp_norm)
        # One extra aggregate slot carries the coarse levels; a flat model keeps its
        # input width.
        node_in_dim = (d + n_sets * d + d) + (d if self.n_levels > 1 else 0) \
            + self.n_counts
        self.node_mlp = nn.ModuleList([_proc(node_in_dim) for _ in range(self.M)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(),
                                  nn.Dropout(dropout),
                                  nn.Linear(64, 3 * self.n_hypotheses))
        if self.n_hypotheses > 1:
            # same shape as the delta head above, for the reason given in rhdlo.model:
            # the selector should not be limited by a linear probe's capacity
            self.logit_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(),
                                            nn.Dropout(dropout),
                                            nn.Linear(64, self.n_hypotheses))
            # Attention pooling over the per-node votes (see rhdlo.model.decode_hypotheses).
            # Built ONLY for mh_selector='attn', so the default allocates nothing, draws
            # nothing from the RNG and adds no state_dict key. The final projection
            # starts at ZERO, which makes the softmax exactly uniform over the valid
            # nodes, so training begins from the masked mean.
            if self.mh_selector == "attn":
                self.logit_attn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64),
                                                nn.GELU(), nn.Linear(64, 1))
                with torch.no_grad():
                    self.logit_attn[-1].weight.zero_()
                    self.logit_attn[-1].bias.zero_()
        # TRAJECTORY HEAD (opt-in; 0 = no phase head, no parameters added).
        #
        # WHAT IT IS FOR. `post` is the endpoint of a transition whose recorded motion
        # spans ~96 driven frames and ~276 settling frames. Regressing only that endpoint
        # lets the processor reach it by any internal route, including routes that pass
        # through configurations the cable could never occupy. Asking the SAME node
        # latents to also reproduce the intermediate states makes the path itself part of
        # what the representation has to explain.
        #
        # WHY IT IS A SEPARATE HEAD, NOT A LOOP OVER `self.head`. `self.head` is called
        # exactly once per forward and keeps its weight shape, so checkpoints with and
        # without the phase head share it, and a run with path_phases=0 has no extra
        # state_dict keys.
        #
        # WHY IT IS NOT AUTOREGRESSIVE. Feeding a prediction back in compounds error
        # across sub-steps and forces the grasp to be re-derived at each one. This head
        # decodes every phase in PARALLEL from one set of latents: there is no feedback
        # path, and the deployed prediction is the same one-shot computation. The phases
        # are an auxiliary target on the representation, not a rollout.
        self.path_phases = max(0, int(path_phases))
        if self.path_phases:
            # One learned vector per phase, added to the node latent -- the head is
            # shared across phases so S does not multiply the parameter count, and the
            # embedding is what tells it WHICH state to emit.
            self.phase_emb = nn.Embedding(self.path_phases, d)
            nn.init.normal_(self.phase_emb.weight, std=0.02)
            self.path_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(),
                                           nn.Dropout(dropout), nn.Linear(64, 3))
        # Optional predicted-motion state for the separate phase-rollout model.
        # The default allocates no parameters.
        self.state_features = int(state_features)
        if self.state_features:
            self.state_in = nn.Linear(self.state_features, d, bias=False)
            nn.init.zeros_(self.state_in.weight)

    def _coarse_levels(self, n_nodes, device):
        """[(src, dst)] index pairs joining consecutive nodes at each coarse stride.

        Level l keeps every ``stride**l``-th cable node and connects it to the next
        ``coarse_k`` kept nodes, in both directions -- so one step at level l carries
        information ``coarse_k * stride**l`` nodes. Obstacle nodes never appear: they are
        not part of the chain, and they already reach the cable through the fine-level
        radius edges.
        """
        if self.n_levels <= 1:
            return []
        key = (int(n_nodes), str(device))
        cached = getattr(self, "_level_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        levels = []
        for lvl in range(1, self.n_levels):
            stride = self.level_stride ** lvl
            kept = list(range(0, int(n_nodes), stride))
            if len(kept) < 2:
                break
            src, dst = [], []
            for off in range(1, self.coarse_k + 1):
                # offset 1 first, so coarse_k=1 gives the plain consecutive-node list
                for a, b in zip(kept[:-off], kept[off:]):
                    src += [a, b]
                    dst += [b, a]
            levels.append((torch.as_tensor(src, dtype=torch.long, device=device),
                           torch.as_tensor(dst, dtype=torch.long, device=device)))
        self._level_cache = (key, levels)
        return levels

    def _node_geom(self, pos, node_mask=None):
        """Intrinsic differential geometry of the centerline. (B,N,3) -> (B,N,6).

        Channels: unit tangent(3), discrete curvature |t_f - t_b| / local segment
        length(1), turn cosine t_b . t_f(1), local segment length / the cable's mean
        segment length(1).

        The last three are built only from DIFFERENCES of positions and the norms of
        those differences, so they are invariant under any rigid motion of the whole
        cable (and the stretch ratio is scale-invariant too). The tangent is
        EQUIVARIANT -- it rotates with the cable, exactly like the ``pre_c`` positions
        and the ``rel`` edge vector it sits beside; this net is not rotation-invariant
        by construction (gravity picks out z) and a geometry block that pretended
        otherwise would be throwing away the direction the cable points.

        Endpoints have one neighbour: the tangent is the one-sided difference and the
        two-sided quantities (curvature, turn cosine) are 0, which ``u`` already
        distinguishes. Neighbour indices are clamped into the VALID range, so no valid
        node ever reads a padded position, and padded rows are zeroed.
        """
        B, N, _ = pos.shape
        dev = pos.device
        eps = 1e-8
        idx = torch.arange(N, device=dev).expand(B, N)
        nv = (node_mask.sum(dim=1, keepdim=True) if node_mask is not None
              else torch.full((B, 1), float(N), device=dev, dtype=pos.dtype))
        last = (nv - 1).clamp(min=0).long()                          # (B,1) last valid
        il = torch.minimum((idx - 1).clamp(min=0), last)
        ir = torch.minimum(idx + 1, last)
        gl = il.unsqueeze(-1).expand(B, N, 3)
        gr = ir.unsqueeze(-1).expand(B, N, 3)
        xl, xr = torch.gather(pos, 1, gl), torch.gather(pos, 1, gr)
        e_f, e_b = xr - pos, pos - xl                                # forward/backward
        l_f, l_b = e_f.norm(dim=-1), e_b.norm(dim=-1)                # (B,N)
        t_f = e_f / l_f.unsqueeze(-1).clamp(min=eps)
        t_b = e_b / l_b.unsqueeze(-1).clamp(min=eps)
        has_f = (ir > idx).to(pos.dtype)                             # a forward neighbour
        has_b = (il < idx).to(pos.dtype)
        both = has_f * has_b
        tan = xr - xl
        tan = tan / tan.norm(dim=-1, keepdim=True).clamp(min=eps)    # central difference
        n_nb = (has_f + has_b).clamp(min=1.0)
        seg = (l_f * has_f).sum(dim=1, keepdim=True) \
            / has_f.sum(dim=1, keepdim=True).clamp(min=1.0)          # (B,1) mean segment
        loc = (l_f + l_b) / n_nb                                     # local segment length
        kappa = both * (t_f - t_b).norm(dim=-1) / loc.clamp(min=eps)
        turn = both * (t_f * t_b).sum(dim=-1)
        stretch = loc / seg.clamp(min=eps)
        geom = torch.cat([tan, kappa.unsqueeze(-1), turn.unsqueeze(-1),
                          stretch.unsqueeze(-1)], dim=-1)            # (B,N,6)
        if node_mask is not None:
            geom = geom * node_mask.unsqueeze(-1)
        return geom

    # ------------------------------------------------------------------
    # PROCESSOR INTERNALS. The dense (default) and sparse paths share one
    # arithmetic definition here, so ``sparse_edges`` is a compute change and not a
    # modelling one; they agree to fp tolerance, including under node/peg padding.
    # ------------------------------------------------------------------
    def _edge_mlps(self, step):
        if not self.edge_sets:
            return (self.edge_mlp[step],)
        return (self.edge_mlp[step], self.edge_mlp_contact[step],
                self.edge_mlp_obstacle[step])

    def _edge_encs(self):
        if not self.edge_sets:
            return (self.edge_enc,)
        return (self.edge_enc, self.edge_enc_contact, self.edge_enc_obstacle)

    def _edge_lists(self, mask, m_sets, edge_feat, M):
        """Dense adjacency -> flat COO edge list over the BATCHED graph.

        ``mask`` is exactly 0/1 (it is a product of indicator tensors), so nonzero()
        selects precisely the edges the dense path would have kept -- padded nodes
        included, i.e. excluded. Node indices are offset by b*M so one index_add_ over
        (B*M, d) does the whole batch.
        """
        sel = mask.nonzero(as_tuple=False)          # (E,3): batch, receiver i, sender j
        b, i, j = sel[:, 0], sel[:, 1], sel[:, 2]
        sp = dict(flat_i=b * M + i, flat_j=b * M + j, ef=edge_feat[b, i, j],
                  E=int(sel.shape[0]), sets=None)
        if m_sets is not None:
            sid = torch.zeros_like(b)
            for k, ms in enumerate(m_sets):
                sid = torch.where(ms[b, i, j] > 0, torch.full_like(sid, k), sid)
            sp["sets"] = [(sid == k).nonzero(as_tuple=True)[0]
                          for k in range(len(m_sets))]
        return sp

    def _degrees(self, mask, m_sets, sp, B, M, dtype, dev):
        """Per-set receiver degree -- EXACTLY the denominator the dense mean used."""
        sets = [mask] if m_sets is None else m_sets
        if sp is None:
            return [ms.sum(dim=2, keepdim=True) for ms in sets]
        out = []
        for k in range(len(sets)):
            idx = sp["flat_i"] if sp["sets"] is None else sp["flat_i"][sp["sets"][k]]
            deg = torch.zeros(B * M, 1, device=dev, dtype=dtype)
            deg.index_add_(0, idx, torch.ones(idx.shape[0], 1, device=dev, dtype=dtype))
            out.append(deg)
        return out

    def _encode_edges(self, edge_feat, mask, m_sets, sp):
        """e^0 = f_enc(edge features), per edge set. None unless ``edge_state``."""
        if not self.edge_state:
            return None
        encs = self._edge_encs()
        if sp is None:
            if m_sets is None:
                return encs[0](edge_feat) * mask[..., None]
            out = 0
            for enc, ms in zip(encs, m_sets):
                out = out + enc(edge_feat) * ms[..., None]
            return out
        ef = sp["ef"]
        if sp["sets"] is None:
            return encs[0](ef)
        out = ef.new_zeros(ef.shape[0], self.d)
        for enc, idx in zip(encs, sp["sets"]):
            if idx.numel():
                out = out.index_copy(0, idx, enc(ef[idx]))
        return out

    def _messages(self, step, h, edge_feat, mask, m_sets, sp, e_state, B, M):
        """One round of edge updates -> per-set messages, and the new edge latents."""
        mlps = self._edge_mlps(step)
        if sp is None:
            hi = h[:, :, None, :].expand(B, M, M, self.d)
            hj = h[:, None, :, :].expand(B, M, M, self.d)
            inp = torch.cat([hi, hj, e_state if self.edge_state else edge_feat], dim=-1)
            sets = [mask] if m_sets is None else m_sets
            msgs = [mlp(inp) * ms[..., None] for mlp, ms in zip(mlps, sets)]
        else:
            hf = h.reshape(B * M, self.d)
            inp = torch.cat([hf[sp["flat_i"]], hf[sp["flat_j"]],
                             e_state if self.edge_state else sp["ef"]], dim=-1)
            if sp["sets"] is None:
                msgs = [mlps[0](inp)]
            else:
                msgs = [mlp(inp[idx]) if idx.numel() else inp.new_zeros(0, self.d)
                        for mlp, idx in zip(mlps, sp["sets"])]
        if self.edge_state:
            # RESIDUAL edge update (as in MGN and HOOD): the updated latent
            # IS the message, and it persists into the next step, so an edge accumulates
            # state instead of every step re-deriving the same message from raw features.
            if sp is None:
                e_state = e_state + sum(msgs)
            elif sp["sets"] is None:
                e_state = e_state + msgs[0]
            else:
                for m, idx in zip(msgs, sp["sets"]):
                    if idx.numel():
                        e_state = e_state.index_add(0, idx, m)
        return msgs, e_state

    def _aggregate(self, msgs, degs, mask, m_sets, sp, B, M, dtype, dev):
        """Per-set aggregation. Sets stay SEPARATE and are concatenated by the caller."""
        aggs = []
        for k, msg in enumerate(msgs):
            if sp is None:
                agg = msg.sum(dim=2)                                    # (B,M,d)
            else:
                idx = (sp["flat_i"] if sp["sets"] is None
                       else sp["flat_i"][sp["sets"][k]])
                agg = torch.zeros(B * M, self.d, device=dev, dtype=dtype)
                if idx.numel():
                    agg = agg.index_add(0, idx, msg)
                agg = agg.reshape(B, M, self.d)
            if self.edge_aggs[k] != "sum":
                agg = agg / (degs[k].reshape(B, M, 1) + 1e-6)
            aggs.append(agg)
        return aggs

    def forward(self, pre, action, pegs, z, peg_mask=None, node_mask=None, *,
                return_hypotheses=False, return_path=False, state=None):
        """pre (B,N,3) norm, action (B,A), pegs (B,P,5) [pos3,radius,height], z (B,dz),
        peg_mask (B,P) 0/1 (padded pegs = 0), node_mask (B,N) 0/1 (padded cable nodes =
        0, variable cable resolution) -> (B,N,3) norm, or the full multi-hypothesis set
        ((B,M,N,3), (B,M)) when ``return_hypotheses``.

        ``return_path`` additionally returns the (B,S,N,3) intermediate trajectory from
        the opt-in phase head, as ``(prediction, path)``. It requires the net to have
        been built with ``path_phases>0`` and is used only by training; the returned
        prediction is identical either way, because the phase head is a SIBLING of the
        main decode and feeds nothing back into it."""
        check_dynamics_inputs(self, pre, action, pegs, z, peg_mask, node_mask)
        B, N, _ = pre.shape
        P = pegs.shape[1]
        M = N + P
        dev = pre.device
        # translation-invariant frame: center on the (valid) cable centroid.
        if self.center:
            if node_mask is not None:
                nm1 = node_mask[..., None]
                ctr = (pre * nm1).sum(dim=1, keepdim=True) / nm1.sum(dim=1, keepdim=True).clamp(min=1.0)
            else:
                ctr = pre.mean(dim=1, keepdim=True)
        else:
            ctr = torch.zeros(B, 1, 3, device=dev)
        pre_c = pre - ctr
        peg_pos_c = pegs[:, :, :3] - ctr                        # peg positions in same frame
        # --- graph-native action: commanded displacement localized at the grasp node ---
        # u = arc fraction over the VALID nodes (padding sits at the end)
        if node_mask is not None:
            nv = node_mask.sum(dim=1, keepdim=True).clamp(min=2)
            u = (torch.arange(N, device=dev).float().expand(B, N) / (nv - 1)).clamp(max=1.0)
        else:
            u = torch.linspace(0.0, 1.0, N, device=dev).expand(B, N)
        s_m = action[:, A_S_1:A_S_1 + 1]                        # grasp arc-fractions,
        s_a = action[:, A_S_2:A_S_2 + 1]                        # canonically ordered
        path_m = action[:, A_WP_1]                              # (B,9) gripper-1 path
        path_a = action[:, A_WP_2]                              # (B,9) gripper-2 path
        w_m = torch.exp(-0.5 * ((u - s_m) / self.sig) ** 2)     # (B,N) soft mover grasp
        w_a = torch.exp(-0.5 * ((u - s_a) / self.sig) ** 2)     # (B,N) soft anchor grasp
        # each arm's path lands on ITS OWN grasp node, so the two are distinguishable
        # even when both arms move and the grasps sit close together on the arc
        cmd_m = w_m.unsqueeze(-1) * path_m.unsqueeze(1)         # (B,N,9)
        cmd_a = w_a.unsqueeze(-1) * path_a.unsqueeze(1)         # (B,N,9)
        feats = [pre_c, u.unsqueeze(-1), w_m.unsqueeze(-1), w_a.unsqueeze(-1),
                 cmd_m, cmd_a]
        if self.action_per_node != "off":
            # The Gaussian above has support of about 3*grasp_sigma of arc: with the
            # default 0.08 a node half a cable from the grasp reads exp(-19.5) ~ 3e-9 of
            # the commanded path -- zero in fp32. Its only other route to the action is
            # M message-passing hops, which often do not reach the far end of the cable.
            # (--global-action makes the action reachable everywhere, but as ONE constant
            # summary: every node sees the same vector, un-graded by where it sits
            # relative to the grasp.)
            #
            # These channels give every node the SIGNED arc offset to each grasp -- which
            # side of the grasp am I on, and how far -- and an inverse-quadratic (Cauchy)
            # proximity, peaked at 1 on the grasp and falling as (sigma/du)^2 instead of
            # a Gaussian's exp(-du^2). With sigma = 0.08 a node half a cable away reads
            # 2.5e-2 of the command rather than 3e-9, i.e. a number the encoder can use
            # rather than one that is zero in fp32.
            du_m, du_a = u - s_m, u - s_a                        # (B,N) signed arc offset
            v_m = 1.0 / (1.0 + (du_m / self.sig) ** 2)
            v_a = 1.0 / (1.0 + (du_a / self.sig) ** 2)
            feats += [du_m.unsqueeze(-1), du_a.unsqueeze(-1),
                      v_m.unsqueeze(-1), v_a.unsqueeze(-1)]
            if self.action_per_node == "path":
                # the same commanded paths as cmd_m/cmd_a, under the heavy tail: a
                # per-node copy of the command GRADED by arc distance
                feats += [v_m.unsqueeze(-1) * path_m.unsqueeze(1),
                          v_a.unsqueeze(-1) * path_a.unsqueeze(1)]
        if self.node_geom:
            feats.append(self._node_geom(pre_c, node_mask))
        if self.z_per_node:
            # z on EVERY node, not only through the global context (g_in + FiLM).
            # Mechanics acts locally (how tightly THIS span bends), so it belongs in the
            # node features.
            feats.append(z.unsqueeze(1).expand(B, N, z.shape[-1]))
        h_cable = self.node_in(torch.cat(feats, dim=-1)) + self.type_emb.weight[0]
        if self.state_features:
            if state is None or state.shape != (B, N, self.state_features):
                raise ValueError('state must match (batch, nodes, state_features)')
            h_cable = h_cable + self.state_in(state)
        elif state is not None:
            raise ValueError('state requires an explicitly state-conditioned GNN')
        if self.obst_points:
            # pegs carries (B,P,6) = normalized position(3) + outward unit normal(3)
            h_peg = self.peg_in(torch.cat([peg_pos_c, pegs[:, :, 3:6]], dim=-1)) \
                + self.type_emb.weight[1]
        else:
            h_peg = self.peg_in(torch.cat([peg_pos_c, pegs[:, :, 3:5]], dim=-1)) \
                + self.type_emb.weight[1]
        h = torch.cat([h_cable, h_peg], dim=1)                  # (B, M, d)
        pos = torch.cat([pre_c, peg_pos_c], dim=1)              # (B, M, 3)
        # per-node obstacle geometry (0 for cable nodes) in normalized length units
        zN = torch.zeros(B, N, device=dev)
        if self.obst_points:
            # A surface point HAS no radius or height -- it is already on the wall, so
            # the clearance terms below degenerate to plain distance, which is correct:
            # the point cloud carries the geometry that r/h were standing in for.
            node_r = torch.cat([zN, torch.zeros(B, P, device=dev)], dim=1)
            node_h = torch.cat([zN, torch.zeros(B, P, device=dev)], dim=1)
            nrm = torch.cat([torch.zeros(B, N, 3, device=dev), pegs[:, :, 3:6]], dim=1)
        else:
            node_r = torch.cat([zN, pegs[:, :, 3]], dim=1)      # (B,M) cylinder radius
            node_h = torch.cat([zN, pegs[:, :, 4]], dim=1)      # (B,M) cylinder height
        is_peg = torch.cat([zN, torch.ones(B, P, device=dev)], dim=1)   # (B,M)
        # --- static graph: chain (arc-adjacent cable nodes) + spatial radius edges ---
        rel = pos[:, None, :, :] - pos[:, :, None, :]           # (B, M, M, 3) = x_j - x_i
        dist = rel.norm(dim=-1)                                 # (B, M, M)
        # SURFACE geometry: the cable responds to an obstacle's wall, not its centre.
        # clearance to j's lateral surface, and height of i above j's top face.
        d_xy = rel[:, :, :, :2].norm(dim=-1)                              # (B,M,M)
        surf = d_xy - node_r[:, None, :]                                  # signed wall gap
        top = -rel[:, :, :, 2] - node_h[:, None, :]                       # above j's top face
        eff = dist - node_r[:, None, :]                # centre dist minus j's radius
        if self.obst_sdf and not self.obst_points:
            # EXACT capped-cylinder SDF, evaluated per (node i, obstacle j) pair.
            # j's axis is vertical, base at pegs[..,2], height h, radius r; i is at pos_i.
            # Decompose the offset into radial and axial parts and take the standard
            # capped-cylinder distance -- correct beside the wall, above the cap AND
            # around the rim, which is exactly where a routed cable sits and where the
            # two separate clearance scalars disagree with the true surface.
            pj = pos[:, None, :, :]                                # (B,1,M,3) obstacle j
            pi = pos[:, :, None, :]                                # (B,M,1,3) node i
            radial = pi[..., :2] - pj[..., :2]                     # (B,M,M,2)
            rho = radial.norm(dim=-1).clamp(min=1e-9)              # radial distance
            r_j = node_r[:, None, :]                               # (B,1,M) radius
            h_j = node_h[:, None, :]                               # (B,1,M) height
            zc = pj[..., 2] + 0.5 * h_j                            # axis midpoint
            dz_ = pi[..., 2] - zc                                  # signed axial offset
            a = rho - r_j                                          # outside the wall
            b = dz_.abs() - 0.5 * h_j                              # outside the caps
            out = torch.stack([a.clamp(min=0.0), b.clamp(min=0.0)], dim=-1).norm(dim=-1)
            ins = torch.maximum(a, b).clamp(max=0.0)               # negative inside
            sdf = out + ins                                        # exact signed distance
            # outward normal: radial outside the wall, axial outside the caps, blended at
            # the rim by which constraint is active -- the gradient of the SDF itself.
            rad_u = radial / rho.unsqueeze(-1)
            wr = (a >= b).float().unsqueeze(-1)
            n_xy = rad_u * wr
            n_z = (torch.sign(dz_) * (1.0 - wr.squeeze(-1))).unsqueeze(-1)
            nrm_e = torch.cat([n_xy, n_z], dim=-1)
            nrm_e = nrm_e / nrm_e.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        elif self.obst_sdf:
            # An oriented surface sample is already ON the boundary.  Its local SDF is
            # the signed distance to the tangent plane: dot(x_i-x_j, n_j), positive on
            # the outward/legal side. (The cylinder SDF with r=h=0 would reduce every
            # sample to an unsigned point distance and discard the normal.)
            nrm_j = nrm[:, None, :, :].expand(B, M, M, 3)
            point_sdf = -(rel * nrm_j).sum(dim=-1)               # x_i-x_j dotted n_j
            obstacle_j = is_peg[:, None, :].bool().expand(B, M, M)
            # Cable source nodes are not surfaces.  Give their SDF edge slots the
            # ordinary point distance/direction; is_obstacle=0 lets the processor
            # distinguish these edges from tangent-plane obstacle edges.
            cable_nrm = -rel / dist.unsqueeze(-1).clamp(min=1e-9)
            sdf = torch.where(obstacle_j, point_sdf, dist)
            nrm_e = torch.where(obstacle_j[..., None], nrm_j, cable_nrm)
        idx = torch.arange(M, device=dev)
        cable = idx < N
        chain = ((idx[:, None] - idx[None, :]).abs() <= self.chain_k) \
            & cable[:, None] & cable[None, :]                  # (M, M)
        eye = idx[:, None] == idx[None, :]
        # Parametric cylinders connect by surface clearance.  Surface points connect by
        # Euclidean locality: a tangent-plane SDF is intentionally infinite in extent
        # and would otherwise join a cable node to distant samples on the same plane.
        near = (dist if self.obst_points else sdf) if self.obst_sdf else eff
        mask = ((chain[None] | (near < self.radius)) & ~eye[None]).float()  # (B, M, M)
        # drop every edge touching a PADDED node (peg padding AND cable-node padding):
        # padded nodes contribute no messages and receive none, so they cannot influence
        # the valid cable-node outputs (which are all this net emits).
        if peg_mask is not None or node_mask is not None:
            nm = node_mask if node_mask is not None else torch.ones(B, N, device=dev)
            pm = peg_mask if peg_mask is not None else torch.ones(B, P, device=dev)
            node_valid = torch.cat([nm, pm], dim=1)             # (B, M)
            mask = mask * node_valid[:, None, :] * node_valid[:, :, None]
        if self.obst_points:
            # SIGNED APPROACH: component of (x_j - x_i) along j's outward normal. Negative
            # means i sits on the OUTSIDE of j's surface (legal contact), positive means i
            # has passed through it. This is the quantity a contact model needs and the
            # parametric encoding could not express for any non-cylinder.
            approach = (rel * nrm[:, None, :, :]).sum(dim=-1)              # (B,M,M)
            top = approach
        if self.obst_sdf:
            edge_feat = torch.cat([rel, dist.unsqueeze(-1), sdf.unsqueeze(-1), nrm_e,
                                   is_peg[:, None, :].expand(B, M, M).unsqueeze(-1)],
                                  dim=-1)                                   # (B, M, M, 9)
        else:
            edge_feat = torch.cat([rel, dist.unsqueeze(-1), surf.unsqueeze(-1),
                                   top.unsqueeze(-1),
                                   is_peg[:, None, :].expand(B, M, M).unsqueeze(-1)],
                                  dim=-1)                                   # (B, M, M, 7)
        if self.edge_arc:
            # MESH-SPACE relative coordinate (as in MGN). Signed like `rel`, which
            # is x_j - x_i, so u_ij = u_j - u_i; |u_ij| is the second mesh-space term
            # MGN lists, and is_chain names the set explicitly for a net built without
            # `edge_sets`. Both arc terms are ZERO on any edge touching an obstacle:
            # a peg has no arc coordinate, and is_peg already marks those edges.
            u_all = torch.cat([u, torch.zeros(B, P, device=dev)], dim=1)         # (B,M)
            cc_pair = (cable[:, None] & cable[None, :]).float()[None]            # (1,M,M)
            du = (u_all[:, None, :] - u_all[:, :, None]) * cc_pair               # (B,M,M)
            edge_feat = torch.cat(
                [edge_feat, du.unsqueeze(-1), du.abs().unsqueeze(-1),
                 chain.float()[None].expand(B, M, M).unsqueeze(-1)],
                dim=-1)
        # THREE EDGE SETS (as in MGN and HOOD). Every edge lands in exactly one:
        # chain (arc-adjacent cable pair) / cable-cable contact (a radius edge that is
        # not arc-adjacent -- self-contact and wraps) / cable-obstacle. Chain edges
        # dominate and few nodes carry a contact edge, so a single pooled mean would
        # bury the contact channel.
        m_sets = None
        if self.edge_sets:
            cable_pair = (cable[:, None] & cable[None, :])[None]                  # (1,M,M)
            m_chain = mask * chain[None].float()
            m_obst = mask * (~cable_pair).float()
            m_sets = [m_chain, (mask - m_chain - m_obst).clamp(min=0.0), m_obst]
        g = self.g_in(torch.cat([z, action], dim=-1) if self.global_action else z)  # (B, d)
        # --- coarse chain levels (HOOD): explicit edge lists, built once per forward ---
        levels = self._coarse_levels(N, dev)
        node_valid_be = None
        if peg_mask is not None or node_mask is not None:
            node_valid_be = torch.cat(
                [node_mask if node_mask is not None else torch.ones(B, N, device=dev),
                 peg_mask if peg_mask is not None else torch.ones(B, P, device=dev)],
                dim=1)
        # --- message passing ---
        sp = self._edge_lists(mask, m_sets, edge_feat, M) if self.sparse_edges else None
        degs = self._degrees(mask, m_sets, sp, B, M, h.dtype, dev)
        e_state = self._encode_edges(edge_feat, mask, m_sets, sp)
        for step in range(self.M):
            msgs, e_state = self._messages(step, h, edge_feat, mask, m_sets, sp,
                                           e_state, B, M)
            aggs = self._aggregate(msgs, degs, mask, m_sets, sp, B, M, h.dtype, dev)
            parts = [h] + aggs
            if self.n_counts:
                # the count a mean throws away: one contact and five contacts differ
                parts += [torch.log1p(dk.reshape(B, M, 1))
                          for dk, a in zip(degs, self.edge_aggs) if a == "mean_count"]
            if levels:
                coarse = torch.zeros(B, M, self.d, device=dev, dtype=h.dtype)
                degree = torch.zeros(B, M, 1, device=dev, dtype=h.dtype)
                for lvl, (src, dst) in enumerate(levels):
                    # Node features are shared across levels and read at the FINEST level;
                    # only the edge function is per level (as in HOOD).
                    e_feat = edge_feat[:, src, dst]                     # (B,E,F)
                    m_c = self.coarse_edge_mlp[lvl][step](
                        torch.cat([h[:, src], h[:, dst], e_feat], dim=-1))   # (B,E,d)
                    if node_valid_be is not None:
                        ev = (node_valid_be[:, src] * node_valid_be[:, dst]).unsqueeze(-1)
                        m_c = m_c * ev
                    else:
                        ev = torch.ones(B, len(src), 1, device=dev, dtype=h.dtype)
                    coarse.index_add_(1, src, m_c)
                    degree.index_add_(1, src, ev)
                parts.append(coarse / (degree + 1e-6))
            parts.append(g[:, None, :].expand(B, M, self.d))
            upd = self.node_mlp[step](torch.cat(parts, dim=-1))
            if self.film:                                          # z FiLM-modulates the update
                gamma, beta = self.film_mlp[step](g).chunk(2, dim=-1)
                upd = (1.0 + torch.tanh(gamma)).unsqueeze(1) * upd + beta.unsqueeze(1)
            h = h + upd
        anchor = pre
        if self.kin_base:
            # net commanded displacement of each arm, localized on ITS OWN grasp by the
            # same soft arc-Gaussian used for the input features, so a node far from
            # both grasps gets no base and is predicted entirely by the network
            net_m = path_m.view(B, N_WAYPOINTS, 3).sum(1)              # (B,3)
            net_a = path_a.view(B, N_WAYPOINTS, 3).sum(1)
            base = (w_m.unsqueeze(-1) * net_m.unsqueeze(1)
                    + w_a.unsqueeze(-1) * net_a.unsqueeze(1)) * self.kin_scale
            # the anchor is added first, i.e. (pre + base) + delta
            anchor = pre + base
        out = decode_hypotheses(self, anchor, h[:, :N], node_mask, return_hypotheses)
        if not return_path:
            return out
        if not self.path_phases:
            raise ValueError(
                "return_path=True but this net was built with path_phases=0, so it has "
                "no phase head; construct it with path_phases=len(path_tags).")
        feat = h[:, :N]                                          # (B,N,d) node latents
        # (B,S,N,d): one shifted copy of the latents per phase. The shift is an ADD
        # rather than a concat so the head keeps the same input width as `self.head`.
        pf = feat.unsqueeze(1) + self.phase_emb.weight[None, :, None, :]
        raw = self.path_head(pf)                                 # (B,S,N,3)
        # Same squash and delta_scale as the main head, so a phase target and `post` are
        # expressed in one set of units.
        #
        # ANCHORED ON `pre`, NOT ON `anchor`. Under --kin-base `anchor` is
        # pre + net_commanded_displacement, i.e. where the grasped nodes end up once the
        # WHOLE action has been executed. That is a good prior for `post` and a wrong one
        # for every state on the way there: p0_1 is an eighth of the way through the
        # first leg, and offering it the full net displacement would make the head
        # regress a large negative correction to undo a base that has not happened yet.
        # The intermediate phases get no kinematic prior instead -- there is no per-leg
        # decomposition of the action to build one from (ACTION_DIM is one vector for the
        # whole transition) -- so they are predicted outright from `pre`. With
        # kin_base=False (the default), `anchor` IS `pre` and this changes nothing.
        squash = str(getattr(self, "decoder", "tanh")) != "linear"
        delta = self.delta_scale * (torch.tanh(raw) if squash else raw)
        return out, pre.unsqueeze(1) + delta
