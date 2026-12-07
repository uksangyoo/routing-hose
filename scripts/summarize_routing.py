"""Summarize simulated routing trials written by scripts/route_sim.py.

For each goal and checkpoint: success rate over every declared trial (hoses x starts)
and the mean final routing cost (normalized; lower is better). A trial whose execution
became invalid counts as a failure and reports its last valid observed cost. The
average row is the mean of the per-goal values. Planning time is the median logged
wall time per replan (it includes the z refit).

    python scripts/summarize_routing.py runs/routing/G1 runs/routing/G2 ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def reported_cost(record):
    if record.get('termination') != 'execution_failure':
        return record['final_cost']
    valid = [row['final_cost'] for row in record['phases'] if row['execution']['valid']]
    return valid[-1] if valid else record['phases'][0]['final_cost']


def collect(run):
    spec = json.loads((run/'run.json').read_text())
    goal = spec['task']['task_id']
    cells = {}
    for name in spec['checkpoints']:
        cell = cells.setdefault(name, dict(expected=0, records=[]))
        for hose in spec['hoses']:
            for seed in spec['seeds']:
                cell['expected'] += 1
                path = run/'trials'/f'{name}_{hose}_seed{seed}'/'record.json'
                if path.exists():
                    record = json.loads(path.read_text())
                    if record.get('complete'):
                        cell['records'].append(record)
    return goal, cells


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', type=Path, help='output directories of scripts/route_sim.py')
    ap.add_argument('--json', type=Path, help='also write the summary as JSON')
    args = ap.parse_args()
    table, times = {}, {}
    for run in args.runs:
        goal, cells = collect(run)
        for name, cell in cells.items():
            records = cell['records']
            times.setdefault(name, []).extend(row['planning_seconds'] for r in records for row in r['phases'])
            complete = len(records) == cell['expected']
            table.setdefault(name, {})[goal] = dict(
                trials=len(records), expected=cell['expected'], complete=complete,
                success_rate=float(np.mean([bool(r['success']) for r in records])) if records else None,
                mean_cost=float(np.mean([reported_cost(r) for r in records])) if records else None)
    goals = sorted({g for row in table.values() for g in row})
    print('| Checkpoint | ' + ' | '.join(goals) + ' | Average | Median plan time (s) |')
    print('|---|' + '---|'*(len(goals)+2))
    summary = {}
    for name, row in table.items():
        cells, done = [], all(row.get(g, {}).get('complete') for g in goals)
        for g in goals:
            c = row.get(g)
            if c is None or c['success_rate'] is None:
                cells.append('pending')
            else:
                mark = '' if c['complete'] else f" ({c['trials']}/{c['expected']})"
                cells.append(f"{100*c['success_rate']:.0f}% / {c['mean_cost']:.2f}{mark}")
        average = (f"{100*np.mean([row[g]['success_rate'] for g in goals]):.0f}% / "
                   f"{np.mean([row[g]['mean_cost'] for g in goals]):.2f}") if done else 'pending'
        median = float(np.median(times[name])) if times.get(name) else None
        print(f"| {name} | " + ' | '.join(cells) + f" | {average} | {median if median is None else round(median, 1)} |")
        summary[name] = dict(goals=row, median_planning_seconds=median)
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    main()
