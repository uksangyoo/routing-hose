"""Download and pack the archives behind a large-corpus training split.

The split (e.g. ``split_all_v1.json``) and ``archive_index.json`` come from the corpus
extension ``extensions/20261015_rhdlo_release/splits`` of ``uyoo344/mind-cable-corpus``.
Every archive a split references is downloaded from the corpus repository and packed
into flat per-interaction arrays, named by the raw archive's sha256:

    <packed>/<sha[:2]>/<sha>.npz

    python scripts/fetch_corpus.py --split splits/split_all_v1.json \\
        --index splits/archive_index.json --arm all --raw data/raw --packed data/packed

Each packed file holds only the interactions the loader accepts:

    pre, post        (M, 28, 3) float32  world meters, 28 material stations
    action           (M, 20)    float32  object-centric action
    obst             (M, 48, 6) float16  nearest obstacle surface points (raw world meters)
                                         and unit normals
    obst_mask        (M, 48)    bool
    t, k             (M,)       int16    interaction / world inside the archive
    pvec             (M, P)     float32  declared material vector
    fixed_end        (M,)       int8
    material         (M,)       int64    hash of (simulator, material); worlds with the
                                         same declared mechanics share it

The split's per-file quality mask is applied at training time.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

N_POINTS = 28
RAW_STATS = dict(pos_mean=np.zeros(3, np.float32), pos_std=1.0)
REPOSITORY = 'uyoo344/mind-cable-corpus'


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def material_hash(engine, pvec):
    q = np.round(np.asarray(pvec, np.float64), 5)
    h = hashlib.sha256((engine+'|'+','.join(f'{x:.5g}' for x in q)).encode()).digest()
    return int.from_bytes(h[:8], 'little', signed=True)


def packed_path(root, digest):
    return Path(root)/digest[:2]/f'{digest}.npz'


def pack_one(path, out_root, max_waypoint=.10):
    from rhdlo.data import FE_IDX, Episode, pvec_for
    from rhdlo.io import OBST_K, PegField, obstacle_points_batch
    digest = sha256(path)
    out = packed_path(out_root, digest)
    if out.exists():
        return dict(path=str(path), sha256=digest, cached=True)
    try:
        ep = Episode(str(path), N_POINTS, filter_policy='auto', max_waypoint=max_waypoint)
    except ValueError as exc:
        if 'widens declared shard support' not in str(exc):
            raise
        ep = Episode(str(path), N_POINTS, filter_policy='auto', max_waypoint=None)  # the shard's declared cap
    tt, kk = np.nonzero(ep.ok)
    obst = np.zeros((len(tt), OBST_K, 6), np.float16)
    omask = np.zeros((len(tt), OBST_K), bool)
    groups = {}  # rows sharing one obstacle field: (segment, world)
    for i, (t, k) in enumerate(zip(tt, kk)):
        seg = int(ep.segment_id[t, k])
        groups.setdefault((seg, int(k)) if ep.per_env_pegs else (seg, -1), []).append(i)
    for rows in groups.values():
        field = PegField.from_episode(ep, int(tt[rows[0]]), int(kk[rows[0]]))
        for i, (f, m) in zip(rows, obstacle_points_batch(field, ep.pre[tt[rows], kk[rows]], RAW_STATS)):
            obst[i] = f.astype(np.float16)
            omask[i] = m > 0
    pv = np.stack([pvec_for(ep, int(k)) for k in range(ep.K)]).astype(np.float32)
    mat = np.array([material_hash(ep.engine, pv[k]) for k in range(ep.K)], np.int64)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f'{out.stem}.{os.getpid()}.partial.npz')
    np.savez(tmp, pre=ep.pre[tt, kk].astype(np.float32), post=ep.post[tt, kk].astype(np.float32),
             action=ep.actions[tt, kk].astype(np.float32), obst=obst, obst_mask=omask,
             t=tt.astype(np.int16), k=kk.astype(np.int16), pvec=pv[kk],
             fixed_end=np.round(pv[kk, FE_IDX]).astype(np.int8), material=mat[kk],
             engine=np.array(ep.engine), sim=np.array(ep.sim), T=np.array(ep.T), K=np.array(ep.K),
             table_z=np.array(ep.table_z), sha256=np.array(digest),
             cable_length=np.array(float(ep.params.get('cable_length', np.nan))),
             cable_radius=np.array(float(ep.params.get('cable_radius', np.nan))))
    os.replace(tmp, out)
    return dict(path=str(path), sha256=digest, rows=int(len(tt)), engine=ep.engine, cached=False)


def _safe(args):
    try:
        return pack_one(*args)
    except Exception as exc:
        return dict(path=str(args[0]), error=f'{type(exc).__name__}: {exc}', trace=traceback.format_exc(limit=3))


def required_archives(split, arm):
    files = set(split['val_files'])
    if arm is not None:
        files |= set(split['arms'][arm]['train_files'])
    return sorted(Path(f).stem for f in files)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', type=Path, required=True)
    ap.add_argument('--index', type=Path, required=True, help='archive_index.json')
    ap.add_argument('--arm', default='all', help="training arm of the split, e.g. 'all'")
    ap.add_argument('--raw', type=Path, required=True, help='download directory for raw archives')
    ap.add_argument('--packed', type=Path, required=True)
    ap.add_argument('--revision', default=None, help='corpus repository revision (default: main)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='only the first N archives (smoke test)')
    args = ap.parse_args()
    from huggingface_hub import hf_hub_download
    split = json.loads(args.split.read_text())
    index = json.loads(args.index.read_text())
    digests = required_archives(split, args.arm)
    if args.limit:
        digests = digests[:args.limit]
    missing = [d for d in digests if d not in index]
    if missing:
        raise ValueError(f'{len(missing)} split archives are not in the archive index')
    todo = [d for d in digests if not packed_path(args.packed, d).exists()]
    print(f'{len(digests)} archives, {len(todo)} to fetch and pack', flush=True)
    args.packed.mkdir(parents=True, exist_ok=True)
    log = args.packed/'pack_log.jsonl'
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool, open(log, 'a') as fh:
        futures = []
        for d in todo:
            raw = hf_hub_download(REPOSITORY, index[d]['hf_path'], repo_type='dataset', revision=args.revision,
                                  local_dir=args.raw)
            futures.append(pool.submit(_safe, (raw, str(args.packed))))
        for n, future in enumerate(as_completed(futures), 1):
            row = future.result()
            fh.write(json.dumps(row)+'\n')
            fh.flush()
            if 'error' in row:
                print('FAILED', row['path'], row['error'], flush=True)
            elif row.get('sha256') not in index:
                print('UNEXPECTED ARCHIVE', row['path'], flush=True)
            if n % 50 == 0:
                print(n, round(time.time()-start), 's', flush=True)


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
