"""Closed-loop hose routing in simulation with a learned R-HDLO model (Newton AVBD execution).

For one goal, every (hose, start seed) is first *calibrated*: a fresh starting shape is
settled and six prescribed probe interactions are executed and stored. Each trial then
infers the hose's mechanics code z from those six interactions, and repeats: plan with
MPPI over the learned model, execute the first action in Newton, observe, refit z.
A trial succeeds when all five settled observations after an action pass the goal's
shape contract and capsule-endpoint tolerances. All trials of a goal share one batched
Newton model; execution, not inference, dominates the run time.

    python scripts/route_sim.py --config configs/routing/G1.json \\
        --checkpoint rhdlo=checkpoints/rhdlo_multi.pt --out runs/sim/G1

Re-running the same command resumes: completed trials are kept and calibration is reused.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
DEFAULT_HOSES = REPO/'configs/hoses.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, payload):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2)+'\n')
    tmp.replace(path)


def execution_settings(config):
    from rhdlo.sim.newton import RELEASE_LIMIT
    ex = config['execution']
    return dict(iterations=ex['iterations'], substeps=ex['substeps'],
                release_limit=dict(RELEASE_LIMIT) if ex.get('release_limit') else None)


# --------------------------------------------------------------------------- calibration
def calibrate(task, config, hoses, seeds, directory):
    """Settle fresh starts and execute the six calibration probes for every (hose, seed)."""
    from rhdlo.routing.planner import probe_action
    from rhdlo.sim.newton import NewtonExecution
    directory.mkdir(parents=True, exist_ok=True)
    pairs = [(h, s) for h in hoses for s in seeds]
    todo = [(h, s) for h, s in pairs if not (directory/f'{h}_seed{s}.npz').exists()]
    if not todo:
        return
    if len(todo) != len(pairs):
        raise SystemExit(f'{directory} is partially calibrated; use a fresh output directory')
    executor = NewtonExecution(task, [hoses[h] for h, _ in pairs], **execution_settings(config))
    states = executor.initialize([s for _, s in pairs])
    pres, posts, actions, infos = [], [], [], []
    for i in range(6):
        pre = states[:, :task.n, :3].copy()
        aa = [probe_action(i, 6, c, task) for c in pre]
        bad = [f'{h}/seed{s}' for (h, s), a in zip(pairs, aa) if a is None]
        if bad:
            raise RuntimeError(f'Infeasible calibration probe {i+1} for {bad}')
        states, ii = executor.execute(states, np.stack(aa))
        bad = [f'{h}/seed{s}' for (h, s), v in zip(pairs, ii) if not v['valid'] or v['grasp_error_max_m'] > .015]
        if bad:
            raise RuntimeError(f'Invalid or poorly tracked calibration probe {i+1} for {bad}')
        pres.append(pre)
        posts.append(states[:, :task.n, :3].copy())
        actions.append(np.stack(aa))
        infos.append(ii)
        print('probe', i+1, '/ 6', flush=True)
    pres, posts, actions = map(np.asarray, (pres, posts, actions))
    for j, (hose, seed) in enumerate(pairs):
        np.savez_compressed(directory/f'{hose}_seed{seed}.npz', state=states[j], initial=executor.initial,
                            centerline=states[j, :task.n, :3], pre=pres[:, j], post=posts[:, j], actions=actions[:, j],
                            infos_json=json.dumps([ii[j] for ii in infos]))
    del executor


# --------------------------------------------------------------------------- one trial
def trial(job, task, config, execution, planning_slots):
    from rhdlo.routing.planner import LearnedDynamics, plan_action, settled_success
    from rhdlo.sim.newton import SimulatedHose
    out = job['out']
    out.mkdir(parents=True, exist_ok=False)
    start = time.time()
    with np.load(job['calibration'], allow_pickle=False) as z:
        hose = SimulatedHose(z['state'], z['initial'], execution)
        pre, post, actions = z['pre'], z['post'], z['actions']
        infos = json.loads(str(z['infos_json']))
        np.testing.assert_array_equal(hose.centers(), z['centerline'])
    initial = hose.centers()
    np.savez_compressed(out/'initial.npz', centerline=initial, state=hose.snapshot(),
                        context_pre=pre, context_post=post, context_actions=actions)
    record = dict(method=job['method'], checkpoint=job['checkpoint'], hose=job['hose'], goal=task.id, seed=job['seed'],
                  calibration_tracking=infos, phases=[])
    backend = LearnedDynamics(job['checkpoint'], (pre, post, actions), task, refinement=config['latent_refinement'],
                              chunk_size=config['rollout_chunk_size'])
    record['initial_latent_refinement'] = backend.adaptations[-1]
    write(out/'record.json', record)
    evaluator = task.evaluator()
    stable_success, _ = settled_success(infos[-1], evaluator)
    rng = np.random.default_rng(job['seed']+670000)
    states, committed, settled_observations = [initial], [], []
    for phase in range(config['phases']):
        current = hose.centers()
        cost, sat = evaluator.numpy(current)
        if stable_success:
            record['termination'] = 'terminal_success'
            break
        tick = time.time()
        try:
            # Release the inference slot before waiting at the execution barrier.
            with planning_slots:
                action, planning = plan_action(backend, current, evaluator, rng, config, task)
        except RuntimeError as exc:
            record['termination'] = 'planning_failure'
            record['error'] = str(exc)
            break
        planning_seconds = time.time()-tick
        next_state, info = hose.execute(action)
        states.append(next_state)
        committed.append(action)
        np.savez_compressed(out/f'execution_state_{phase+1:03d}.npz', state=hose.snapshot(), centerline=next_state,
                            action=action)
        stable_success, settled = settled_success(info, evaluator)
        observed = np.asarray(info.pop('settled_centerlines', []))
        if observed.shape != (5, *next_state.shape):
            raise RuntimeError('Missing settled observation sequence')
        settled_observations.append(observed)
        info['settled_costs'] = [float(c) for c, _ in settled]
        info['settled_satisfied'] = [float(s) for _, s in settled]
        pre_cost = cost
        cost, sat = evaluator.numpy(next_state) if info['valid'] else (1e6, 0.)
        predicted_first = planning.pop('predicted_first_state')
        if config.get('ineffective_grasps') and info['valid'] and hasattr(backend, 'ineffective'):
            planning['ineffective_grasps'] = backend.ineffective.update(action, len(current), pre_cost,
                                                                        evaluator.numpy(predicted_first)[0], cost)
        row = dict(phase=phase+1, final_cost=cost, satisfied=sat, planning_seconds=planning_seconds,
                   **planning, execution=info,
                   prediction_rms_cm=float(np.sqrt(np.square(predicted_first-next_state).sum(-1).mean())*100))
        row['adaptation_after_execution'] = backend.observe(current, action, next_state, info)
        record['phases'].append(row)
        write(out/'record.json', record)
        np.savez_compressed(out/'trajectory.npz', states=np.array(states), actions=np.array(committed),
                            settled_states=np.array(settled_observations))
        print(out.name, {k: row[k] for k in ('phase', 'final_cost', 'prediction_rms_cm', 'valid_candidates',
                                              'planning_seconds')}, flush=True)
        if not info['valid']:
            record['termination'] = 'execution_failure'
            break
    final_cost, final_sat = evaluator.numpy(hose.centers())
    failed = record.get('termination') == 'execution_failure'
    record.update(success=bool(stable_success and not failed), final_cost=1e6 if failed else final_cost,
                  final_satisfied=0. if failed else final_sat, seconds=time.time()-start, complete=True,
                  termination=record.get('termination', 'phase_budget'))
    write(out/'record.json', record)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, required=True, help='configs/routing/G*.json')
    ap.add_argument('--checkpoint', action='append', required=True, metavar='NAME=PATH',
                    help='Learned model to plan with; repeat to compare several on the same starts')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--hoses', nargs='+', default=['S1', 'V2S2', 'V2S3', 'V2S4'])
    ap.add_argument('--hose-file', type=Path, default=DEFAULT_HOSES)
    ap.add_argument('--seeds', nargs='+', type=int, default=[301, 302, 303])
    ap.add_argument('--phases', type=int, help='Override the action budget (smoke tests)')
    ap.add_argument('--planning-workers', type=int, default=2, help='Trials planning concurrently on the GPU')
    ap.add_argument('--refine-batch', type=int, default=8, help='Max trials whose z fits are batched together')
    args = ap.parse_args()
    from rhdlo.io import load_checkpoint
    from rhdlo.refinement_batch import RefinementBatch
    from rhdlo.routing.planner import LearnedDynamics
    from rhdlo.sim.newton import BatchedExecution, NewtonExecution
    from rhdlo.sim.task import RoutingTask

    config = json.loads(args.config.read_text())
    if args.phases:
        config['phases'] = args.phases
    task = RoutingTask.load(REPO/config['task'] if not Path(config['task']).is_absolute() else config['task'])
    materials = json.loads(args.hose_file.read_text())
    hoses = {h: materials[h] for h in args.hoses}
    checkpoints = dict(c.split('=', 1) for c in args.checkpoint)
    checkpoints = {name: str(Path(path).resolve()) for name, path in checkpoints.items()}
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    run = dict(config=config, task=task.spec, hoses=hoses, seeds=args.seeds,
               checkpoints={n: dict(path=p, sha256=sha(p)) for n, p in checkpoints.items()})
    if (out/'run.json').exists():
        previous = json.loads((out/'run.json').read_text())
        if {k: previous[k] for k in ('config', 'task', 'hoses')} != {k: run[k] for k in ('config', 'task', 'hoses')}:
            raise SystemExit(f'{out} was run with different settings; use a fresh --out')
        for name, entry in run['checkpoints'].items():
            if name in previous['checkpoints'] and previous['checkpoints'][name]['sha256'] != entry['sha256']:
                raise SystemExit(f'Checkpoint {name} changed since the earlier run in {out}')
        run['checkpoints'] = dict(previous['checkpoints'], **run['checkpoints'])
        run['seeds'] = sorted(set(previous['seeds']) | set(run['seeds']))
    write(out/'run.json', run)
    torch.set_num_threads(2)

    calibrate(task, config, hoses, args.seeds, out/'calibration')

    jobs = []
    for hose in hoses:
        for seed in args.seeds:
            for name, path in checkpoints.items():
                trial_dir = out/'trials'/f'{name}_{hose}_seed{seed}'
                if (trial_dir/'record.json').exists() and json.loads((trial_dir/'record.json').read_text()).get('complete'):
                    continue
                if trial_dir.exists():
                    # An interrupted trial is moved aside and restarted from its calibrated start.
                    trial_dir.rename(trial_dir.with_name(trial_dir.name+f'.interrupted_{int(time.time())}'))
                jobs.append(dict(method=name, checkpoint=path, hose=hose, seed=seed, out=trial_dir,
                                 calibration=out/'calibration'/f'{hose}_seed{seed}.npz'))
    if not jobs:
        print('All trials complete:', out)
        return
    for path in set(checkpoints.values()):
        loaded = load_checkpoint(path)
        loaded[0].eval().requires_grad_(False)
        LearnedDynamics.shared_checkpoints[path] = loaded
        LearnedDynamics.shared_refinement[path] = RefinementBatch(loaded[0].dynamics, max_worlds=args.refine_batch)
    with np.load(jobs[0]['calibration'], allow_pickle=False) as z:
        reference_state = z['state']
    execution = NewtonExecution(task, [hoses[j['hose']] for j in jobs], **execution_settings(config))
    broker = BatchedExecution(execution, reference_state)
    planning_slots = threading.BoundedSemaphore(args.planning_workers)
    errors = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = {pool.submit(trial, job, task, config, broker.proxy(i), planning_slots): i
                       for i, job in enumerate(jobs)}
            for future in concurrent.futures.as_completed(futures):
                i = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    errors.append(dict(trial=jobs[i]['out'].name, error=repr(exc)))
                    print('FAILED', jobs[i]['out'].name, repr(exc), flush=True)
                broker.retire(i)
    finally:
        broker.close()
        for refiner in LearnedDynamics.shared_refinement.values():
            refiner.close()
    if errors:
        write(out/'errors.json', errors)
        raise SystemExit(f'{len(errors)} trials failed; rerun the same command to retry them')
    print('All trials complete:', out)


if __name__ == '__main__':
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    main()
