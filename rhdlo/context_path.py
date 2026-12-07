"""Matched context-conditioned endpoint, parallel-path and free-rollout models.

Targets follow the path_v1 recording schedule: four samples per drag leg, s0,
then the released post state. The schedule is discrete after drag: the archive
does not store per-transition settling timestamps, so no physical dt is invented.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .gnn import CableGNNDynamics
from .model import MechanicsEncoder

PATH_TAGS = tuple(t for leg in range(3) for t in
                  (f'p{leg}_1', f'p{leg}_2', f'p{leg}_3', f'wp{leg}')) + ('s0',)
MODES = ('endpoint', 'parallel_path', 'coarse_rollout', 'dense_rollout')


def step_action(action, phase, coarse=False):
    """Prescribed micro-command from the macro action, never observed motion."""
    out = torch.zeros_like(action)
    out[:, :2] = action[:, :2]
    if phase < 12:
        leg = phase // 4
        scale = 1. if coarse else .25
        out[:, 2:5] = action[:, 2 + 3 * leg:5 + 3 * leg] * scale
        out[:, 11:14] = action[:, 11 + 3 * leg:14 + 3 * leg] * scale
    return out


class ContextPathModel(nn.Module):
    def __init__(self, mode, d=128, n_layers=6, dz=16, dropout=.1, radius=.45):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.cfg = dict(mode=mode, d=d, n_layers=n_layers, dz=dz, dropout=dropout, radius=radius)
        self.mode = mode
        self.encoder = MechanicsEncoder(dz=dz, d=d, canonical=True, ctx_encoder='mean')
        autoregressive = mode.endswith('rollout')
        self.dynamics = CableGNNDynamics(dz=dz, d=d, n_layers=n_layers, dropout=dropout,
            radius=radius, global_action=True, film=True, obst_points=True,
            edge_sets=True, edge_arc=True, edge_state=True, mlp_norm=True,
            mlp_hidden=2, encoder_mlp=True, edge_agg='mean_count', sparse_edges=True,
            decoder='linear', path_phases=len(PATH_TAGS) if mode == 'parallel_path' else 0,
            state_features=6 if autoregressive else 0)
        # Zero-initialised output heads: every mode starts by predicting no motion,
        # including every substep of the free rollout.
        for head in [self.dynamics.head] + ([self.dynamics.path_head] if mode == 'parallel_path' else []):
            last = [m for m in head.modules() if isinstance(m, nn.Linear)][-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        if autoregressive:
            self.phase = nn.Embedding(14, dz)
            nn.init.normal_(self.phase.weight, std=.02)
            self.macro = nn.Sequential(nn.Linear(20, d), nn.GELU(), nn.Linear(d, dz))

    def infer_z(self, batch, context_mode='learned'):
        if context_mode == 'zero':
            return batch['pre'].new_zeros((len(batch['pre']), self.cfg['dz']))
        return self.encoder(batch['ctx_pre'], batch['ctx_post'], batch['ctx_action'],
                            batch['node_mask'], batch['ctx_mask'])[0]

    def macro_step(self, initial, action, scene, z, scene_mask=None, node_mask=None):
        """Advance ONE macro action and return (settled endpoint, intra-action path).

        This is the single place the substep schedule lives, so a planner rolling the
        model forward drives it exactly as training did. A rollout model never sees a
        whole macro action in one dynamics() call: it sees `step_action` micro-commands
        with a phase embedding added to z and a (cur-previous, cur-initial) history
        tensor. Calling self.dynamics once with the full 20-dim action is out of
        distribution for these models and raises for state_features>0. The path
        modes return intermediate shapes so a planner can check clearance during
        the motion, not only in the settled state.
        """
        if self.mode == 'endpoint':
            return self.dynamics(initial, action, scene, z, scene_mask, node_mask), None
        if self.mode == 'parallel_path':
            return self.dynamics(initial, action, scene, z, scene_mask, node_mask, return_path=True)
        coarse = self.mode == 'coarse_rollout'
        phases = (3, 7, 11, 12, 13) if coarse else range(14)
        cur, previous, path = initial, initial, []
        macro = self.macro(action)
        for phase in phases:
            micro_action = step_action(action, phase, coarse)
            step_z = z + macro + self.phase.weight[phase]
            state = torch.cat([cur - previous, cur - initial], -1)

            def advance(x, controls, mechanics, history):
                return self.dynamics(x, controls, scene, mechanics, scene_mask, node_mask, state=history)

            nxt = (checkpoint(advance, cur, micro_action, step_z, state, use_reentrant=False)
                   if self.training and torch.is_grad_enabled()
                   else advance(cur, micro_action, step_z, state))
            if coarse and phase < 12:
                path.extend(cur + fraction * (nxt - cur) for fraction in (.25, .5, .75, 1.))
            elif phase < 13:
                path.append(nxt)
            previous, cur = cur, nxt
        return cur, torch.stack(path, 1)

    def forward(self, batch, context_mode='learned'):
        z = self.infer_z(batch, context_mode)
        return self.macro_step(batch['pre'], batch['action'], batch['obst'], z,
                               batch['obst_mask'], batch['node_mask'])
