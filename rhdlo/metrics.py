"""Prediction metrics on paired, ordered 3D centerlines in meters.

* Node RMSE: per world, root mean squared Euclidean node error over all of its query
  interactions and nodes (cm).
* Tangent cosine: cosine between predicted and observed post-state chords
  x[i+1]-x[i-1] (one-sided at the ends), averaged over nodes of a world.
* Displacement cosine: cosine between predicted and observed node motion
  (post - pre), over nodes that moved at least 1 mm.

Aggregation gives every world equal weight within its simulator and every simulator
weight 1/4. The reported SD is the spread of that simulator-balanced world distribution
(within-simulator variance plus differences between simulator means).
"""
from __future__ import annotations

import numpy as np

EPS_M = 1e-12
MOTION_THRESHOLD_M = .001


def error_metrics(pred, post):
    sq = np.square(np.asarray(pred, dtype=np.float64)-post).sum(axis=-1)
    return dict(disp_rms_cm=float(np.sqrt(sq.mean())*100), squared_error_m2=float(sq.sum()), nodes=int(sq.size))


def node_tangents(points):
    """Centered chords at interior nodes; one-sided chords at the endpoints."""
    points = np.asarray(points, dtype=np.float64)
    tangents = np.empty_like(points)
    tangents[:, 1:-1] = points[:, 2:]-points[:, :-2]
    tangents[:, 0] = points[:, 1]-points[:, 0]
    tangents[:, -1] = points[:, -1]-points[:, -2]
    return tangents


def mean_cosine(predicted, observed, *, reference_threshold_m=EPS_M):
    """Mean node cosine over nodes whose observed vector is at least the threshold long.

    A zero predicted vector on an eligible node counts as cosine 0. Returns None when no
    node of the world is eligible.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    pn = np.linalg.norm(predicted, axis=-1)
    rn = np.linalg.norm(observed, axis=-1)
    eligible = (rn >= reference_threshold_m) & (rn > EPS_M)
    defined = eligible & (pn > EPS_M)
    cosine = np.zeros_like(rn)
    cosine[defined] = np.clip(np.sum(predicted[defined]*observed[defined], axis=-1)/(pn[defined]*rn[defined]), -1., 1.)
    return float(cosine[eligible].mean()) if eligible.any() else None


def world_metrics(predicted_post, observed_post, pre):
    """All metrics for one world's query interactions, (queries, nodes, 3) each."""
    out = error_metrics(predicted_post, observed_post)
    out['tangent_cosine'] = mean_cosine(node_tangents(predicted_post), node_tangents(observed_post))
    out['displacement_cosine'] = mean_cosine(np.asarray(predicted_post, np.float64)-pre,
                                             np.asarray(observed_post, np.float64)-pre,
                                             reference_threshold_m=MOTION_THRESHOLD_M)
    return out


def balanced_summary(values_by_engine):
    """Simulator-balanced mean and SD of per-world values: {engine: [values]}."""
    groups = [np.asarray(v, dtype=np.float64) for v in values_by_engine.values()]
    if any(len(g) == 0 for g in groups):
        raise ValueError('Missing scored worlds for a simulator')
    means = np.array([g.mean() for g in groups])
    variances = np.array([g.var(ddof=0) for g in groups])
    overall = means.mean()
    return dict(mean=float(overall), sd=float(np.sqrt(np.mean(variances+(means-overall)**2))),
                per_engine={e: float(m) for e, m in zip(values_by_engine, means)})


def summarize_worlds(rows, engines):
    """Table-level numbers from per-world rows carrying ``engine`` and world metrics."""
    out = {}
    for key in ('rmse_cm', 'tangent_cosine', 'displacement_cosine'):
        source = 'disp_rms_cm' if key == 'rmse_cm' else key
        out[key] = balanced_summary({e: [r[source] for r in rows if r['engine'] == e and r[source] is not None]
                                     for e in engines})
    return out
