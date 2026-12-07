"""Batched one-step evaluation of a frozen model on many independent worlds.

For every world: encode z from its context interactions, refine z on those same
interactions (80 Adam steps, network frozen), then predict the held-out query
interactions. Worlds are batched together; each world keeps its own z.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from rhdlo.io import PegField, build_context, build_model_input
from rhdlo.latent_refinement import refine_latents

INPUT_KEYS = ('pre', 'action', 'pegs', 'peg_mask', 'node_mask')


def interaction_batch(model, stats, device, episode, rows):
    """Model inputs (and targets) for interactions ``rows`` = [(t, world), ...] of an episode."""
    fields = [PegField.from_episode(episode, t, w) for t, w in rows]
    return build_model_input(np.stack([episode.pre[t, w] for t, w in rows]),
                             np.stack([episode.actions[t, w] for t, w in rows]),
                             fields, stats=stats, device=device,
                             targets=np.stack([episode.post[t, w] for t, w in rows]),
                             obstacle_mode=bool(getattr(model.dynamics, 'obst_points', False)))


def encode_contexts(model, stats, device, entries, batch_size=128):
    """Encoder z for each (episode, context rows) entry; worlds with equal shapes are batched."""
    groups = defaultdict(list)
    outputs = [None]*len(entries)
    for i, (ep, context) in enumerate(entries):
        groups[(len(context), ep.pre.shape[-2])].append((i, ep, context))
    with torch.no_grad():
        for items in groups.values():
            for begin in range(0, len(items), batch_size):
                chunk = items[begin:begin+batch_size]
                arrays = tuple(np.stack([np.stack([getattr(ep, key)[t, w] for t, w in context])
                                         for _, ep, context in chunk]) for key in ('pre', 'post', 'actions'))
                b = build_context(arrays, stats=stats, device=device)
                mask = b['ctx_pre'].new_ones(len(chunk), arrays[0].shape[-2])
                z, _ = model.encoder(b['ctx_pre'], b['ctx_post'], b['ctx_action'], mask)
                for j, (i, _ep, _context) in enumerate(chunk):
                    outputs[i] = z[j:j+1]
    return outputs


def refine_contexts(model, stats, device, entries, latents, *, steps=80, lr=.05, anchor_weight=.1,
                    worlds_per_batch=32):
    """Refine each world's z on its own context interactions only."""
    keys = INPUT_KEYS[:1]+('post',)+INPUT_KEYS[1:]
    groups = defaultdict(list)
    outputs = [None]*len(entries)
    diagnostics = [None]*len(entries)
    for i, ((episode, context), z) in enumerate(zip(entries, latents)):
        batch = interaction_batch(model, stats, device, episode, context)
        groups[tuple(tuple(batch[k].shape[1:]) for k in keys)].append((i, batch, z))
    for items in groups.values():
        for begin in range(0, len(items), worlds_per_batch):
            chunk = items[begin:begin+worlds_per_batch]
            batch = {k: torch.cat([b[k] for _, b, _ in chunk]) for k in keys}
            z0 = torch.cat([z for _, _, z in chunk])
            identities = torch.cat([torch.full((len(b['pre']),), j, dtype=torch.long, device=z0.device)
                                    for j, (_, b, _) in enumerate(chunk)])
            z, info = refine_latents(model.dynamics, batch, z0, identities, steps=steps, lr=lr,
                                     anchor_weight=anchor_weight)
            for j, (i, _b, _z) in enumerate(chunk):
                outputs[i] = z[j:j+1]
                diagnostics[i] = {k: v[j] if isinstance(v, list) else v for k, v in info.items()}
    return outputs, diagnostics


def predict_batched(model, inputs, batch_size=128):
    """Normalized predictions for [(batch, z), ...]; compatible shapes are batched."""
    groups = defaultdict(list)
    for i, (batch, z) in enumerate(inputs):
        groups[tuple(tuple(batch[key].shape[1:]) for key in INPUT_KEYS)].append((i, batch, z))
    outputs = [None]*len(inputs)
    with torch.no_grad():
        for items in groups.values():
            batch = {key: torch.cat([item[1][key] for item in items]) for key in INPUT_KEYS}
            latents = torch.cat([z.expand(len(b['pre']), -1) for _, b, z in items])
            predictions = []
            for begin in range(0, len(latents), batch_size):
                stop = begin+batch_size
                pred = model.dynamics(batch['pre'][begin:stop], batch['action'][begin:stop],
                                      batch['pegs'][begin:stop], latents[begin:stop],
                                      batch['peg_mask'][begin:stop], batch['node_mask'][begin:stop])
                predictions.append(pred.cpu().numpy())
            predictions = np.concatenate(predictions)
            offset = 0
            for i, b, _z in items:
                count = len(b['pre'])
                outputs[i] = predictions[offset:offset+count]
                offset += count
    return outputs
