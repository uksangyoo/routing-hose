"""One-step prediction on held-out simulated worlds from four simulators (paper Table I).

Each benchmark world provides four completed context interactions, one embargoed
interaction, then the query interactions to predict. z is encoded from the context,
refined on the same context (80 Adam steps, lr 0.05, 0.1 encoder anchor, network
frozen), and the queries are predicted in one step.

    python scripts/eval_sim_prediction.py --checkpoint checkpoints/rhdlo_multi.pt \\
        --data data/sim_prediction --out runs/sim_prediction --device cuda

Writes per-world metrics (``worlds.json``), predictions (``predictions.npz``) and a
``summary.json`` with node RMSE, tangent cosine and displacement cosine (mean and SD
over simulator-balanced worlds).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rhdlo.data import Episode
from rhdlo.evaluation import encode_contexts, interaction_batch, predict_batched, refine_contexts
from rhdlo.io import denorm_pos, load_checkpoint
from rhdlo.metrics import summarize_worlds, world_metrics

ENGINES = ('newton', 'isaac', 'xpbd', 'fem')
ENGINE_NAMES = dict(newton='AVBD', isaac='PhysX', xpbd='XPBD', fem='FEM')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True, help='Directory with benchmark.json and the world archives')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--worlds-per-engine', type=int, default=0, help='0: full benchmark; N: first N worlds per simulator')
    ap.add_argument('--batch-size', type=int, default=128)
    args = ap.parse_args()
    torch.set_num_threads(2)
    spec = json.loads((args.data/'benchmark.json').read_text())
    worlds, counts = [], {e: 0 for e in ENGINES}
    for world in spec['worlds']:
        if not args.worlds_per_engine or counts[world['engine']] < args.worlds_per_engine:
            worlds.append(world)
            counts[world['engine']] += 1
    episodes = {}
    for name in sorted({w['file'] for w in worlds}):
        if sha(args.data/name) != spec['files'][name]:
            raise ValueError(f'Benchmark archive changed: {name}')
        episodes[name] = Episode.load(str(args.data/name), 28, filter_policy='auto', max_waypoint=.1, driven_keep=set())
    entries = []
    for w in worlds:
        ep = episodes[w['file']]
        context = [tuple(c) for c in w['context']]
        queries = [tuple(q) for q in w['queries']]
        if ep.engine != w['engine'] or any(not ep.ok[t, k] for t, k in context+queries):
            raise ValueError(f"World identity or interaction validity changed: {w['file']} world {w['world']}")
        if min(t for t, _ in queries) <= max(t for t, _ in context)+1:
            raise ValueError('Queries must follow the context after one embargoed interaction')
        entries.append((ep, context))

    model, stats, cfg = load_checkpoint(str(args.checkpoint), device=args.device)
    model.eval().requires_grad_(False)
    latents = encode_contexts(model, stats, args.device, entries, args.batch_size)
    latents, diagnostics = refine_contexts(model, stats, args.device, entries, latents, steps=80, lr=.05, anchor_weight=.1)
    inputs = [(interaction_batch(model, stats, args.device, episodes[w['file']], [tuple(q) for q in w['queries']]), z)
              for w, z in zip(worlds, latents)]
    predictions = predict_batched(model, inputs, args.batch_size)

    rows, arrays, offsets = [], [], [0]
    for w, pred, info in zip(worlds, predictions, diagnostics):
        ep = episodes[w['file']]
        queries = [tuple(q) for q in w['queries']]
        pre, post = (np.stack([getattr(ep, key)[t, k] for t, k in queries]) for key in ('pre', 'post'))
        pred = denorm_pos(pred, stats)
        rows.append(dict(file=w['file'], world=w['world'], engine=w['engine'], queries=len(queries),
                         **world_metrics(pred, post, pre), latent_refinement=info))
        arrays.append((pred, post, pre))
        offsets.append(offsets[-1]+len(pred))
    summary = summarize_worlds(rows, ENGINES)
    summary.update(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha(args.checkpoint),
                   worlds={e: sum(r['engine'] == e for r in rows) for e in ENGINES}, queries=offsets[-1])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'worlds.json').write_text(json.dumps(rows, indent=1)+'\n')
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    np.savez_compressed(args.out/'predictions.npz', predicted_post=np.concatenate([a[0] for a in arrays]),
                        observed_post=np.concatenate([a[1] for a in arrays]), pre=np.concatenate([a[2] for a in arrays]),
                        world_offsets=offsets)
    print(f"{len(rows)} worlds, {offsets[-1]} query interactions")
    for key, label in (('rmse_cm', 'Node RMSE (cm)'), ('tangent_cosine', 'Tangent cosine'),
                       ('displacement_cosine', 'Displacement cosine')):
        s = summary[key]
        per = ', '.join(f'{ENGINE_NAMES[e]} {v:.3f}' for e, v in s['per_engine'].items())
        print(f"{label}: {s['mean']:.3f} ± {s['sd']:.3f}   ({per})")


if __name__ == '__main__':
    main()
