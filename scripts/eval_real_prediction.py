"""One-step prediction on recorded real-hose sessions (paper Table II).

Per session, the context interactions (at most nine, in time order) condition the
model, one interaction is embargoed, and every later usable interaction is predicted.
Three conditions use the same frozen network and the same test rows:

* ``no_conditioning``  z = 0;
* ``conditioning``     z from the context encoder;
* ``refinement``       encoder z refined on the context interactions (Adam, lr 0.05,
                       prediction MSE + 0.1 mean squared deviation from the encoder z).

The score is the pooled RMS distance between predicted and observed 3-D node
displacement over all test interactions and nodes, in cm.

    python scripts/eval_real_prediction.py --checkpoint checkpoints/rhdlo_all.pt \\
        --data data/real_prediction --out runs/real_prediction
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rhdlo.data import Episode
from rhdlo.io import PegField, build_context, build_model_input, denorm_pos, load_checkpoint

CONDITIONS = ('no_conditioning', 'conditioning', 'refinement')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Predictor:
    """A frozen checkpoint applied to the interactions of one recorded session."""

    def __init__(self, checkpoint, device):
        self.model, self.stats, self.cfg = load_checkpoint(str(checkpoint), device=device)
        self.model.eval().requires_grad_(False)
        self.device = self.cfg['device']

    def batch(self, ep, rows):
        return build_model_input(np.stack([ep.pre[t, k] for t, k in rows]), np.stack([ep.actions[t, k] for t, k in rows]),
                                 [PegField.from_episode(ep, t, k) for t, k in rows], stats=self.stats,
                                 device=self.device, targets=np.stack([ep.post[t, k] for t, k in rows]),
                                 obstacle_mode=bool(self.model.dynamics.obst_points))

    def encode(self, ep, rows):
        b = self.batch(ep, rows)
        c = build_context(tuple(np.stack([getattr(ep, key)[t, k] for t, k in rows]) for key in ('pre', 'post', 'actions')),
                          stats=self.stats, device=self.device)
        with torch.no_grad():
            z, _ = self.model.encoder(c['ctx_pre'], c['ctx_post'], c['ctx_action'], b['node_mask'][:1])
        return z

    def refine(self, z, ep, rows, *, steps, lr=.05, anchor_weight=.1):
        """Optimize only z on the context interactions; the network stays frozen."""
        b = self.batch(ep, rows)
        prior = z.detach().clone()
        z = z.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        for _ in range(steps):
            pred = self.model.dynamics(b['pre'], b['action'], b['pegs'], z.expand(len(rows), -1),
                                       b['peg_mask'], b['node_mask'])
            loss = ((pred-b['post'])**2).mean()+anchor_weight*((z-prior)**2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return z.detach()

    def predict(self, ep, rows, z):
        b = self.batch(ep, rows)
        with torch.no_grad():
            pred = self.model.dynamics(b['pre'], b['action'], b['pegs'], z.expand(len(rows), -1),
                                       b['peg_mask'], b['node_mask'])
        return denorm_pos(pred.cpu().numpy(), self.stats)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True, help='Directory with protocol.json and sessions/')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    torch.set_num_threads(4)
    protocol = json.loads((args.data/'protocol.json').read_text())
    predictor = Predictor(args.checkpoint, args.device)
    errors = {c: [] for c in CONDITIONS}
    sessions = []
    for session in protocol['sessions']:
        path = args.data/session['file']
        if sha(path) != session['sha256']:
            raise ValueError(f'Session archive changed: {path}')
        ep = Episode(str(path), protocol['n_points'], action_channel=protocol['action_channel'])
        if [int(t) for t in np.flatnonzero(ep.ok[:, 0])] != session['usable']:
            raise ValueError(f"Interaction screening changed for session {session['session']}")
        context = [tuple(r) for r in session['context']]
        test = [tuple(r) for r in session['test']]
        post = np.stack([ep.post[t, k] for t, k in test])
        z_encoder = predictor.encode(ep, context)
        latents = dict(no_conditioning=torch.zeros(1, predictor.cfg['dz'], device=predictor.device),
                       conditioning=z_encoder,
                       refinement=predictor.refine(z_encoder, ep, context, steps=protocol['refine_steps']))
        row = dict(session=session['session'], context=len(context), test=len(test))
        for name, z in latents.items():
            # Displacement error (pred - pre) - (post - pre) equals the position error.
            e2 = np.square(predictor.predict(ep, test, z).astype(np.float64)-post).sum(-1)
            errors[name].append(e2)
            row[name+'_cm'] = float(100*np.sqrt(e2.mean()))
        sessions.append(row)
    summary = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha(args.checkpoint),
                   sessions=len(sessions), test_interactions=sum(s['test'] for s in sessions),
                   pooled_displacement_rms_cm={c: float(100*np.sqrt(np.concatenate(v).mean())) for c, v in errors.items()},
                   per_session=sessions)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(f"{summary['sessions']} sessions, {summary['test_interactions']} test interactions")
    for c in CONDITIONS:
        print(f"{c:16s} {summary['pooled_displacement_rms_cm'][c]:.3f} cm")


if __name__ == '__main__':
    main()
