"""Train the R-HDLO multi-physics model on the four-simulator corpus (paper Sec. IV-A).

Two steps:

    # 1. split the corpus and build the training set (CPU, a few minutes)
    python scripts/train.py prepare --corpus data/corpus/<revision> --out runs/train
    # 2. train (one GPU)
    python scripts/train.py train --out runs/train --seed 0

The corpus split (configs/corpus_split.json) holds out whole material groups: 75%
train, 12.5% validation, 12.5% test. Its test side contains every world of the
simulated prediction benchmark. From each simulator, 128 training worlds are used; each world provides its
first four valid interactions as context, one embargoed interaction, and 16 query
interactions. The model is trained for 1600 AdamW updates with a Huber loss and the
final update is kept.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from rhdlo.data import DELTA_SCALE, PARAM_KEYS, TransitionDataset, collate_pad
from rhdlo.losses import pred_step_loss
from rhdlo.model import MINDModel

ENGINES = ('newton', 'isaac', 'xpbd', 'fem')
DATA = dict(n_points=28, n_ctx=4, ctx_policy='causal_prefix', max_waypoint=.10, use_obst=True, strict_manifest=True)
QUERIES_PER_WORLD = 16
MAX_WORLDS_PER_ENGINE = 128
TRAINING = dict(updates=1600, batch=64, learning_rate=6e-4, weight_decay=1e-3, huber=.5)
ARCHITECTURE = dict(dz=16, d=128, n_layers=6, z_mode='learned', arch='gnn', dropout=.1, global_action=True,
                    film=True, obst_points=True, n_levels=5, coarse_k=2, kin_base=True, z_per_node=True,
                    node_geom=True, action_per_node='path', decoder='linear', edge_sets=True, edge_arc=True,
                    edge_state=True, edge_agg='mean_count', mlp_norm=True, mlp_hidden=2, encoder_mlp=True,
                    sparse_edges=True, ctx_node_action=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+'\n')


def prepare(corpus: Path, out: Path, split: Path):
    out.mkdir(parents=True, exist_ok=False)
    spec = json.loads(split.read_text())
    partition = {}
    for entry in spec['files']:
        path = (corpus/entry['path']).resolve()
        if sha(path) != entry['sha256']:
            raise ValueError(f'Corpus file differs from the split manifest: {path}')
        partition[str(path)] = entry['side']
    write(out/'partition.json', partition)

    active = {p: s for p, s in partition.items() if s != 'test'}
    available = TransitionDataset(list(active), **DATA, episode_split=active)
    counts = Counter((e, w) for e, t, w in available.index)
    eligible = Counter(available.episodes[e].engine for (e, w), n in counts.items() if n >= QUERIES_PER_WORLD)
    if set(eligible) != set(ENGINES):
        raise ValueError(f'Missing training coverage: {dict(eligible)}')
    worlds = min(MAX_WORLDS_PER_ENGINE, min(eligible.values()))//4*4
    # The world budget is shared equally by the four simulators.
    ds = TransitionDataset(list(active), **DATA, episode_split=active, causal_world_budget=len(ENGINES)*worlds,
                           queries_per_world=QUERIES_PER_WORLD)
    selected = Counter(ds.episodes[e].engine for (e, w) in ds.causal_prefixes)
    if any(selected[e] != worlds for e in ENGINES) or len(ds.index) != QUERIES_PER_WORLD*len(ENGINES)*worlds:
        raise ValueError(f'Unexpected training selection: {dict(selected)}')
    context = [(ds.episodes[e].path, w, rows) for (e, w), rows in sorted(ds.causal_prefixes.items())]
    queries = [(ds.episodes[e].path, t, w) for e, t, w in ds.index]
    torch.save(dict(items=[ds[i] for i in range(len(ds))], stats=ds.stats, partition=active,
                    query_refs=queries, context_refs=context), out/'train_cache.pt')
    write(out/'prepared.json', dict(corpus=str(corpus.resolve()), split_sha256=sha(split),
                                    worlds_per_engine=worlds, queries=len(queries)))
    print(f'{len(ENGINES)}x{worlds} worlds, {len(queries)} query interactions', flush=True)


def train(out: Path, seed: int):
    run = out/f'seed{seed}'
    run.mkdir(exist_ok=False)
    cache = torch.load(out/'train_cache.pt', weights_only=False)
    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    p = TRAINING
    model = MINDModel(**ARCHITECTURE, kin_scale=float(DELTA_SCALE/cache['stats']['pos_std'])).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=p['learning_rate'], weight_decay=p['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, p['updates'], eta_min=p['learning_rate']*.05)
    loader = torch.utils.data.DataLoader(cache['items'], batch_size=p['batch'], shuffle=True,
                                         collate_fn=collate_pad, drop_last=True)
    iterator, history, start = iter(loader), [], time.time()
    for step in range(p['updates']):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = {k: v.cuda() for k, v in batch.items()}
        batch['pegs'], batch['peg_mask'] = batch['obst'], batch['obst_mask']
        model.train()
        opt.zero_grad(set_to_none=True)
        pred, z, _ = model(batch)
        loss = pred_step_loss(pred, batch['post'], batch['node_mask'], p['huber'])
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()
        if (step+1) % 100 == 0:
            row = dict(update=step+1, loss=float(loss.detach()), seconds=time.time()-start,
                       latent_std=float(z.detach().std(0).mean()))
            history.append(row)
            write(run/'history.json', history)
            print(row, flush=True)
    torch.save(dict(model=model.state_dict(), cfg=model.cfg, stats=cache['stats'], n_points=28, n_ctx=4,
                    param_keys=PARAM_KEYS, episode_split=cache['partition'],
                    train_args=dict(split='episode', source='pre', target='post', obst_points=True,
                                    max_waypoint=.10, filter_policy='auto', min_schema=1),
                    experiment=dict(seed=seed, updates=p['updates'], data_cache_sha256=sha(out/'train_cache.pt'))),
               run/'last.pt')
    write(run/'complete.json', dict(seconds=time.time()-start, updates=p['updates'], sha256=sha(run/'last.pt')))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['prepare', 'train'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--corpus', type=Path, help='prepare: corpus directory containing mind_data_4engine_clean/')
    ap.add_argument('--split', type=Path, default=Path(__file__).resolve().parents[1]/'configs/corpus_split.json')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    if args.mode == 'prepare':
        if args.corpus is None:
            ap.error('prepare needs --corpus')
        prepare(args.corpus, args.out.resolve(), args.split)
    else:
        train(args.out.resolve(), args.seed)


if __name__ == '__main__':
    main()
