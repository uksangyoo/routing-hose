"""Frozen global-z inference without importing a simulation runtime."""
from __future__ import annotations

import numpy as np
import torch

from rhdlo.io import build_context, build_model_input, denorm_pos, load_checkpoint
from rhdlo.latent_refinement import refine_latents


class FrozenDynamics:
    """Fit one global mechanics code from completed interactions, then predict.

    Centerlines are world meters at the checkpoint's 28 observation stations.
    Actions follow ``rhdlo.data.action_vector``: two sorted grasp fractions and
    three incremental xyz waypoint displacements per hand, divided by 0.12 m.
    ``fields`` is a PegField or a list of one PegField per interaction.
    Query targets never enter ``fit`` or ``predict``.
    """

    def __init__(self, checkpoint, *, device="cpu", profile="prediction", fixed_first=False):
        if profile not in ("prediction", "routing"):
            raise ValueError("profile must be prediction or routing")
        if fixed_first and profile != "routing":
            raise ValueError("The fixed-node rollout amendment is routing-only")
        self.model, self.stats, self.cfg = load_checkpoint(str(checkpoint), device=device)
        self.model.eval().requires_grad_(False)
        if self.cfg['dz'] != 16 or self.model.z_mode != 'learned':
            raise ValueError('Expected the released global 16D learned-z architecture')
        self.device, self.profile, self.fixed_first = device, profile, bool(fixed_first)
        self.z = None

    def _arrays(self, pre, actions, post=None):
        pre, actions = np.asarray(pre, np.float32), np.asarray(actions, np.float32)
        if pre.ndim == 2:
            pre = pre[None]
        if actions.ndim == 1:
            actions = actions[None]
        if pre.shape != (len(actions), self.cfg['n_points'], 3) or actions.shape != (len(pre), 20) or not len(pre):
            raise ValueError('Expected pre (B,28,3) and encoded actions (B,20)')
        if not np.isfinite(pre).all() or not np.isfinite(actions).all():
            raise ValueError('Inputs must be finite')
        if ((actions[:, :2] < 0) | (actions[:, :2] > 1)).any() or (actions[:, 0] > actions[:, 1]).any():
            raise ValueError('Grasp fractions must be sorted and in [0,1]')
        if post is not None:
            post = np.asarray(post, np.float32)
            if post.shape != pre.shape or not np.isfinite(post).all():
                raise ValueError('Completed context post must match pre and be finite')
        return pre, actions, post

    def fit(self, pre, post, actions, fields):
        pre, actions, post = self._arrays(pre, actions, post)
        if self.profile == 'routing' and len(pre) > 24:
            raise ValueError('Select at most 24 recent valid completed interactions')
        batch = build_model_input(pre, actions, fields, stats=self.stats, device=self.device,
                                  targets=post, obstacle_mode=self.model.dynamics.obst_points)
        context = build_context((pre, post, actions), stats=self.stats, device=self.device)
        with torch.no_grad():
            initial, _ = self.model.encoder(context['ctx_pre'], context['ctx_post'],
                                             context['ctx_action'], batch['node_mask'][:1])
        self.z, diagnostics = refine_latents(self.model.dynamics, batch, initial,
            steps=80, lr=.05, anchor_weight=.1, zero_action_anchor=self.profile == 'routing',
            fixed_first_node=self.fixed_first, retain_best=self.profile == 'routing')
        return diagnostics

    def predict(self, pre, actions, fields, *, batch_size=128):
        if self.z is None:
            raise ValueError('Fit z from completed interactions before predicting')
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        pre, actions, _ = self._arrays(pre, actions)
        batch = build_model_input(pre, actions, fields, stats=self.stats, device=self.device,
                                  obstacle_mode=self.model.dynamics.obst_points)
        output = []
        with torch.no_grad():
            for start in range(0, len(pre), batch_size):
                b = {k: v[start:start+batch_size] for k, v in batch.items()}
                z = self.z.expand(len(b['pre']), -1)
                pred = self.model.dynamics(b['pre'], b['action'], b['pegs'], z, b['peg_mask'], b['node_mask'])
                if self.profile == 'routing':
                    null = b['action'].clone(); null[:, 2:] = 0
                    baseline = self.model.dynamics(b['pre'], null, b['pegs'], z, b['peg_mask'], b['node_mask'])
                    pred = b['pre'] + pred - baseline
                if self.fixed_first:
                    pred[:, 0] = b['pre'][:, 0]
                output.append(denorm_pos(pred.cpu().numpy(), self.stats))
        return np.concatenate(output)
