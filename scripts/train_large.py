"""Train R-HDLO on a large packed corpus (the released ``all_v1`` model).

Packed archives (scripts/fetch_corpus.py) named in a split manifest are held in memory;
each step samples (query, context) pairs from the same world on the fly:

* query: one interaction of a training world;
* context view A: 2..C other interactions of that world; its z conditions the query;
* context view B: a disjoint set from the same world, giving z_B.

Loss = Huber(prediction from z_A and from z_B) + w_nce * InfoNCE(z_A, z_B)
+ z_var * hinge(1 - per-dimension batch std of z). Worlds with identical declared
mechanics are not each other's negatives. Batches are balanced across simulators.

    python scripts/train_large.py --split splits/split_all_v1.json --packed data/packed \
        --arm all --out runs/all_v1 --steps 160000 --corpus-store host --batch 256 \
        --lr 6e-4 --wd 1e-3 --huber 0.5 --cmax 6 --dual-pred --z-var 1 --w-nce 0.02 \
        --tau 0.1 --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from rhdlo.data import DELTA_SCALE, PARAM_KEYS
from rhdlo.losses import info_nce, pred_step_loss
from rhdlo.model import MINDModel

# Engine indices are fixed; 'newton_tet' (Newton VBD tetrahedral FEM) is fifth.
ENGINES = ('newton', 'isaac', 'xpbd', 'fem', 'newton_tet')
NE = len(ENGINES)


def packed_file(root, split_key):
    """Split keys name packed files by the raw archive's sha256."""
    digest = Path(split_key).stem
    return str(Path(root)/digest[:2]/f'{digest}.npz')


# --------------------------------------------------------------------------- data
def _chunked(a, dtype, device, chunk_rows, fn, out_device=None):
    """fn(rows uploaded as-is to ``device``) for row chunks, written into one preallocated
    tensor on ``out_device`` (default ``device``). The arithmetic always runs on ``device``,
    so a host-stored copy holds exactly the values a device-stored one would."""
    out_device = device if out_device is None else out_device
    out = torch.empty(a.shape, dtype=dtype, device=out_device)
    for i in range(0, len(a), chunk_rows):
        out[i:i + chunk_rows] = fn(torch.as_tensor(a[i:i + chunk_rows], device=device)).to(out_device)
    return out


class GpuCorpus:
    """All rows of one split side, world-contiguous and ordered by cycle."""

    def __init__(self, files, rows_by_file=None, device='cuda', stats=None, lean=True,
                 chunk_rows=1 << 18, store='device'):
        """store='host' keeps the five per-row arrays (pre, post, action, obst, obst_mask;
        ~1.4 kB/row) in CPU memory and only the index tensors on ``device``; batches are
        gathered on the CPU with the same indices and copied over, so they are bit-identical
        to store='device'. It needs lean=True."""
        assert store in ('device', 'host') and (lean or store == 'device')
        rows_dev = device if store == 'device' else 'cpu'
        pre, post, act, obst, omask, world, t, eng, mat = ([] for _ in range(9))
        world_meta, w0 = [], 0
        for f in files:
            z = np.load(f, allow_pickle=False)
            sel = np.ones(len(z['t']), bool)
            if rows_by_file is not None:
                keep = rows_by_file.get(str(z['sha256']))
                if keep is None:
                    continue
                sel &= keep
            if not sel.any():
                continue
            k, tt = z['k'][sel].astype(np.int64), z['t'][sel].astype(np.int64)
            uk, inv = np.unique(k, return_inverse=True)
            order = np.lexsort((tt, inv))
            e = ENGINES.index(str(z['engine']))
            pre.append(z['pre'][sel][order]); post.append(z['post'][sel][order])
            act.append(z['action'][sel][order]); obst.append(z['obst'][sel][order])
            omask.append(z['obst_mask'][sel][order]); t.append(tt[order])
            world.append(inv[order] + w0); eng.append(np.full(sel.sum(), e, np.int8))
            mat.append(z['material'][sel][order])
            for kk in uk:
                world_meta.append((str(z['sha256']), int(kk), e))
            w0 += len(uk)
        cat = np.concatenate
        self.world_meta = world_meta
        pre, post = cat(pre), cat(post)
        if stats is None:
            cent = pre - pre.mean(1, keepdims=True)
            stats = dict(pos_mean=pre.reshape(-1, 3).mean(0).astype(np.float32),
                         pos_std=float(cent.std() + 1e-6))
        self.stats = stats
        mean, std = torch.tensor(stats['pos_mean'], device=device), stats['pos_std']
        dev = lambda a, dt=None: torch.as_tensor(a, device=device, dtype=dt)  # noqa: E731
        if lean:
            # Same elementwise fp32 ops as below, applied to row chunks and written into
            # preallocated tensors: bit-identical, without the full-size fp32 obst upload
            # and the full-size temporaries (they dominate the load-time peak).
            self.pre = _chunked(pre, torch.float32, device, chunk_rows,
                                lambda x: (x - mean)/std, rows_dev)
            self.post = _chunked(post, torch.float32, device, chunk_rows,
                                 lambda x: (x - mean)/std, rows_dev)
            del pre, post
            self.action = torch.as_tensor(cat(act), device=rows_dev); del act

            def _obst(x):
                x = x.float()
                x[..., :3] = (x[..., :3] - mean)/std
                return x.half()
            self.obst = _chunked(cat(obst), torch.float16, device, chunk_rows, _obst,
                                 rows_dev); del obst
            self.omask = _chunked(cat(omask), torch.float16, device, chunk_rows,
                                  lambda x: x.float().half(), rows_dev); del omask
        else:
            self.pre = (dev(pre) - mean)/std
            self.post = (dev(post) - mean)/std
            self.action = dev(cat(act))
            ob = dev(cat(obst), torch.float32)
            ob[..., :3] = (ob[..., :3] - mean)/std
            self.obst = ob.half()
            self.omask = dev(cat(omask), torch.float32).half()
        self.world = dev(cat(world), torch.long)
        self.t = dev(cat(t), torch.long)
        self.engine = dev(cat(eng), torch.long)
        self.material = dev(cat(mat), torch.long)
        W = w0
        counts = torch.bincount(self.world, minlength=W)
        self.w_start = torch.cumsum(counts, 0) - counts
        self.w_len = counts
        self.w_engine = torch.zeros(W, dtype=torch.long, device=device)
        self.w_engine[self.world] = self.engine
        self.w_material = torch.zeros(W, dtype=torch.long, device=device)
        self.w_material[self.world] = self.material
        self.n_rows, self.n_worlds = len(self.world), W
        self.rows_by_engine = [torch.nonzero(self.engine == e).squeeze(1) for e in range(NE)]

    def describe(self):
        return {ENGINES[e]: dict(rows=int(len(r)),
                                 worlds=int((self.w_engine == e).sum()))
                for e, r in enumerate(self.rows_by_engine) if len(r)}

    def take(self, name, idx):
        """rows ``idx`` (a device tensor) of a per-row array, on idx's device."""
        a = getattr(self, name)
        return a[idx] if a.device == idx.device else a[idx.cpu()].to(idx.device)

    def gather(self, rows):
        t = lambda n: self.take(n, rows)  # noqa: E731
        return dict(pre=t('pre'), post=t('post'), action=t('action'),
                    obst=t('obst').float(), obst_mask=t('omask').float())


def sample_batch(C: GpuCorpus, B, cmax, gen, min_ctx=2, engine_balanced=True):
    """B queries (engine-balanced) + two disjoint same-world context views."""
    dev = C.world.device
    if engine_balanced:
        present = [e for e in range(NE) if len(C.rows_by_engine[e])]
        per = [B//len(present) + (1 if i < B % len(present) else 0) for i in range(len(present))]
        q = torch.cat([C.rows_by_engine[e][torch.randint(len(C.rows_by_engine[e]), (n,),
                                                         device=dev, generator=gen)]
                       for e, n in zip(present, per)])
    else:
        q = torch.randint(C.n_rows, (B,), device=dev, generator=gen)
    w = C.world[q]
    start, n = C.w_start[w], C.w_len[w]
    L = int(n.max())
    pos = torch.arange(L, device=dev).expand(B, L)
    key = torch.rand(B, L, device=dev, generator=gen)
    invalid = (pos >= n[:, None]) | (pos == (q - start)[:, None])
    key = key.masked_fill(invalid, 2.0)
    perm = key.argsort(1)[:, :2*cmax]
    avail = (n - 1).clamp(min=0)
    # per-item context count, both views equal size, disjoint
    c = torch.minimum(torch.randint(min_ctx, cmax + 1, (B,), device=dev, generator=gen),
                      avail // 2).clamp(min=1)
    ar = torch.arange(cmax, device=dev).expand(B, cmax)
    mask = (ar < c[:, None]).float()
    ia = (start[:, None] + perm[:, :cmax]).clamp(max=C.n_rows - 1)
    ib = (start[:, None] + perm[:, cmax:2*cmax]).clamp(max=C.n_rows - 1)
    if C.pre.device == dev:
        batch = C.gather(q)
        for tag, idx in (('a', ia), ('b', ib)):
            batch[f'ctx_pre_{tag}'] = C.pre[idx]
            batch[f'ctx_post_{tag}'] = C.post[idx]
            batch[f'ctx_action_{tag}'] = C.action[idx]
    else:
        # store='host': one index copy to the CPU, one pinned gather per array and an
        # asynchronous upload; the same rows as the device path, so identical values
        flat = torch.cat([q, ia.reshape(-1), ib.reshape(-1)]).cpu()
        na = ia.numel()

        def up(name, ix):
            src = getattr(C, name)
            buf = torch.empty((len(ix),) + tuple(src.shape[1:]), dtype=src.dtype,
                              pin_memory=True)
            torch.index_select(src, 0, ix, out=buf)
            return buf.to(dev, non_blocking=True)
        P, Q, A = up('pre', flat), up('post', flat), up('action', flat)
        batch = dict(pre=P[:B], post=Q[:B], action=A[:B], obst=up('obst', flat[:B]).float(),
                     obst_mask=up('omask', flat[:B]).float())
        for tag, sl, idx in (('a', slice(B, B + na), ia), ('b', slice(B + na, None), ib)):
            batch[f'ctx_pre_{tag}'] = P[sl].view(*idx.shape, *P.shape[1:])
            batch[f'ctx_post_{tag}'] = Q[sl].view(*idx.shape, *Q.shape[1:])
            batch[f'ctx_action_{tag}'] = A[sl].view(*idx.shape, *A.shape[1:])
    batch.update(node_mask=torch.ones(B, C.pre.shape[1], device=dev),
                 ctx_mask=mask, world=w, engine_id=C.engine[q], material=C.w_material[w])
    batch['pegs'], batch['peg_mask'] = batch['obst'], batch['obst_mask']
    return batch


# --------------------------------------------------------------------------- model
def build_model(stats, cfg_overrides=None):
    cfg = dict(dz=16, d=128, n_layers=6, z_mode='learned', arch='gnn', dropout=.1,
               global_action=True, film=True, obst_points=True, n_levels=5, coarse_k=2,
               kin_base=True, kin_scale=float(DELTA_SCALE/stats['pos_std']), z_per_node=True,
               node_geom=True, action_per_node='path', decoder='linear', edge_sets=True,
               edge_arc=True, edge_state=True, edge_agg='mean_count', mlp_norm=True,
               mlp_hidden=2, encoder_mlp=True, sparse_edges=True, ctx_node_action=True)
    cfg.update(cfg_overrides or {})
    return MINDModel(**cfg), cfg


def encode(model, batch, tag):
    return model.encoder(batch[f'ctx_pre_{tag}'], batch[f'ctx_post_{tag}'],
                         batch[f'ctx_action_{tag}'], batch['node_mask'], batch['ctx_mask'])[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', type=Path, required=True, help='split manifest JSON')
    ap.add_argument('--packed', type=Path, required=True, help='directory of packed archives')
    ap.add_argument('--arm', required=True, help="training arm of the split, e.g. 'all'")
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=200_000)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=6e-4)
    ap.add_argument('--wd', type=float, default=1e-3)
    ap.add_argument('--cmax', type=int, default=6)
    ap.add_argument('--w-nce', type=float, default=0.1)
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--huber', type=float, default=0.5)
    ap.add_argument('--z-var', type=float, default=0.0,
                    help='weight of hinge(1 - per-dim batch std of z): keeps z at unit scale so '
                         'the fixed refinement step size is meaningful and z cannot collapse')
    ap.add_argument('--dual-pred', action='store_true',
                    help='also predict the query from view B (z invariant to the probe set)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--val-every', type=int, default=5000)
    ap.add_argument('--cfg', type=json.loads, default={})
    ap.add_argument('--corpus-store', choices=('device', 'host'), default='device',
                    help="'host' keeps per-row arrays in CPU RAM (bit-identical batches; frees "
                         "~1.47 kB/row of GPU memory for large arms such as 'all')")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    split = json.loads(args.split.read_text())
    arm = split['arms'][args.arm]
    t0 = time.time()
    train = GpuCorpus([packed_file(args.packed, f) for f in arm['train_files']],
                      rows_by_file=_rows(split, arm, 'train', args.packed), store=args.corpus_store)
    val = GpuCorpus([packed_file(args.packed, f) for f in split['val_files']],
                    rows_by_file=_rows(split, None, 'val', args.packed), stats=train.stats,
                    store=args.corpus_store)
    print('loaded', round(time.time()-t0), 's', train.describe(), 'val', val.describe(),
          flush=True)
    model, cfg = build_model(train.stats, args.cfg)
    model = model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = 2000
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/warm) * (
        0.05 + 0.95*0.5*(1+math.cos(math.pi*min(1, s/args.steps)))))
    gen = torch.Generator(device='cuda'); gen.manual_seed(args.seed)
    vgen = torch.Generator(device='cuda')
    history, best = [], None
    start = time.time()
    for step in range(1, args.steps+1):
        model.train()
        b = sample_batch(train, args.batch, args.cmax, gen)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            za = encode(model, b, 'a')
            zb = encode(model, b, 'b')
            pred = model.dynamics(b['pre'], b['action'], b['pegs'], za, b['peg_mask'],
                                  b['node_mask'])
            if args.dual_pred:
                pred_b = model.dynamics(b['pre'], b['action'], b['pegs'], zb, b['peg_mask'],
                                        b['node_mask'])
        pred = pred.float()
        lp = pred_step_loss(pred, b['post'], b['node_mask'], args.huber)
        if args.dual_pred:
            lp = 0.5*(lp + pred_step_loss(pred_b.float(), b['post'], b['node_mask'], args.huber))
        ln = info_nce(za.float(), zb.float(), b['material'], args.tau)
        loss = lp + args.w_nce*ln
        if args.z_var > 0:
            zz = torch.cat([za, zb]).float()
            lv = F.relu(1 - (zz.var(0) + 1e-4).sqrt()).mean()
            loss = loss + args.z_var*lv
        if not torch.isfinite(loss):
            raise RuntimeError(f'nonfinite loss at step {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 500 == 0:
            print(dict(step=step, loss=round(float(lp.detach()), 5), nce=round(float(ln.detach()), 4),
                       lr=opt.param_groups[0]['lr'], s=round(time.time()-start)), flush=True)
        if step % args.val_every == 0 or step == args.steps:
            v = validate(model, val, args, vgen)
            row = dict(step=step, train_loss=float(lp.detach()), train_nce=float(ln.detach()),
                       seconds=time.time()-start, **v)
            history.append(row)
            (args.out/'history.json').write_text(json.dumps(history, indent=1))
            print('VAL', row, flush=True)
            ckpt = dict(model=model.state_dict(), cfg=cfg, stats=train.stats, n_points=28,
                        param_keys=PARAM_KEYS, arm=args.arm, step=step, args={k: str(v) if isinstance(v, Path) else v
                                                       for k, v in vars(args).items()},
                        split_sha=split.get('sha256'))
            torch.save(ckpt, args.out/'last.pt')
            if best is None or v['val_rmse_cm_macro'] < best:
                best = v['val_rmse_cm_macro']
                torch.save(ckpt, args.out/'best_val.pt')
    (args.out/'complete.json').write_text(json.dumps(dict(steps=args.steps,
                                                          seconds=time.time()-start)))


def _rows(split, arm, side, packed):
    """{sha256: bool row mask} for rows on this side (and arm) of the split."""
    wanted = split['world_side']            # {"sha:k": side}
    allowed_files = set(split[f'{side}_files'] if arm is None else arm[f'{side}_files'])
    out = {}
    for f, info in split['files'].items():
        if f not in allowed_files:
            continue
        z = np.load(packed_file(packed, f), allow_pickle=False)
        sha = str(z['sha256'])
        ks = z['k']
        m = np.array([wanted.get(f'{sha}:{int(k)}') == side for k in ks], dtype=bool)
        if arm is not None and 'worlds' in arm:
            aw = arm['worlds'].get(sha)
            if aw is not None:
                m &= np.isin(ks, aw)
        if 'quality' in info:
            q = np.unpackbits(np.frombuffer(bytes.fromhex(info['quality']), np.uint8))
            m &= q[:len(m)].astype(bool)
        out[sha] = m
    return out


@torch.no_grad()
def validate(model, val, args, gen, n_batches=40):
    """Macro (equal-engine) RMSE in cm with z from a disjoint same-world context set,
    plus z-separation diagnostics: retrieval accuracy and wrong-z degradation."""
    model.eval()
    gen.manual_seed(12345)
    sq = torch.zeros(NE, device='cuda'); cnt = torch.zeros(NE, device='cuda')
    sq_swap = torch.zeros(NE, device='cuda'); hits = 0.0; total = 0
    std_cm = val.stats['pos_std']*100
    for _ in range(n_batches):
        b = sample_batch(val, 256, args.cmax, gen)
        za, zb = encode(model, b, 'a'), encode(model, b, 'b')
        pred = model.dynamics(b['pre'], b['action'], b['pegs'], za, b['peg_mask'], b['node_mask'])
        # wrong z: another world of the SAME engine (rolled within engine blocks)
        perm = torch.arange(len(za), device='cuda')
        for e in range(NE):
            idx = torch.nonzero(b['engine_id'] == e).squeeze(1)
            if len(idx) > 1:
                perm[idx] = idx.roll(1)
        pswap = model.dynamics(b['pre'], b['action'], b['pegs'], za[perm], b['peg_mask'],
                               b['node_mask'])
        e = b['engine_id']
        err = (pred - b['post']).square().sum(-1).mean(-1)
        errs = (pswap - b['post']).square().sum(-1).mean(-1)
        sq.index_add_(0, e, err); sq_swap.index_add_(0, e, errs)
        cnt.index_add_(0, e, torch.ones_like(err))
        sim = F.normalize(za, dim=-1) @ F.normalize(zb, dim=-1).T
        same = b['material'][:, None] == b['material'][None, :]
        best = sim.argmax(1)
        hits += float(same[torch.arange(len(za)), best].float().sum()); total += len(za)
    rm = (sq/cnt.clamp(min=1)).sqrt()*std_cm
    rs = (sq_swap/cnt.clamp(min=1)).sqrt()*std_cm
    have = cnt > 0
    return dict(val_rmse_cm={e: (v if h else None) for e, v, h in zip(ENGINES, rm.tolist(), have.tolist())},
                val_rmse_cm_macro=float(rm[have].mean()),
                val_rmse_cm_wrong_z_macro=float(rs[have].mean()),
                z_retrieval_acc=hits/total)


if __name__ == '__main__':
    main()
