"""Fit z from completed interactions and predict new ones with a frozen checkpoint.

Inputs (``--input``, NPZ; world meters, 28 material stations, actions encoded as in
``rhdlo.data.action_vector``):

    context_pre (C, 28, 3), context_post (C, 28, 3), context_actions (C, 20)
    query_pre   (Q, 28, 3), query_actions (Q, 20)

``--scene`` is a JSON file with the pegs for the context and query interactions:
``{"context": {...}, "query": {...}}`` where each value is a PegField
(``{"xy": [[x, y], ...], "radii": [...], "heights": [...], "table_z": 0.75}``) or a list
of one PegField per interaction.

    python scripts/predict.py --checkpoint checkpoints/rhdlo_multi.pt \
        --input inputs.npz --scene scene.json --out runs/predict/out.npz

``--profile routing`` is the planner's predictor: zero-action anchored rollouts and the
best refinement iterate; ``--fixed-first`` keeps node 0 fixed (clamped hose end).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rhdlo.inference import FrozenDynamics
from rhdlo.io import PegField


def fields(value):
    if isinstance(value, list):
        return [PegField(**item) for item in value]
    return PegField(**value)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--scene', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--profile', choices=['prediction', 'routing'], default='prediction')
    ap.add_argument('--fixed-first', action='store_true')
    args = ap.parse_args()
    if args.out.exists() or args.out.with_suffix('.json').exists():
        ap.error('Use a fresh output path')
    torch.set_num_threads(2)
    scene = json.loads(args.scene.read_text())
    model = FrozenDynamics(args.checkpoint, device=args.device, profile=args.profile, fixed_first=args.fixed_first)
    with np.load(args.input, allow_pickle=False) as arrays:
        diagnostics = model.fit(arrays['context_pre'], arrays['context_post'], arrays['context_actions'], fields(scene['context']))
        prediction = model.predict(arrays['query_pre'], arrays['query_actions'], fields(scene['query']))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('wb') as handle:
        np.savez_compressed(handle, predicted_post=prediction, z=model.z.cpu().numpy())
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    report = dict(checkpoint_sha256=digest(args.checkpoint), input_sha256=digest(args.input),
        scene_sha256=digest(args.scene), output_sha256=digest(args.out), profile=args.profile,
        fixed_first=args.fixed_first, shape=list(prediction.shape), latent_scope='one global 16D code',
        frozen_weights=True, adaptation=diagnostics)
    args.out.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
