"""Fast checks that need neither a GPU, the simulator nor downloaded data."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rhdlo.io import PegField, build_model_input
from rhdlo.metrics import balanced_summary, mean_cosine, node_tangents, world_metrics
from rhdlo.model import MINDModel
from rhdlo.sim.task import RoutingTask

ROOT = Path(__file__).resolve().parents[1]
GOALS = ('G1', 'G2', 'G3', 'G4')


def architecture():
    import importlib.util
    spec = importlib.util.spec_from_file_location('train', ROOT/'scripts/train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ARCHITECTURE


def test_metrics_perfect_prediction():
    rng = np.random.default_rng(0)
    pre = rng.normal(size=(3, 28, 3))
    post = pre+.01*rng.normal(size=pre.shape)
    m = world_metrics(post, post, pre)
    assert m['disp_rms_cm'] == 0 and m['tangent_cosine'] == pytest.approx(1) and m['displacement_cosine'] == pytest.approx(1)


def test_cosine_conventions():
    observed = np.array([[[1., 0, 0], [0, 0, 0]]])
    assert mean_cosine(-observed, observed) == pytest.approx(-1)
    assert mean_cosine(np.zeros_like(observed), observed) == 0     # zero prediction counts as cosine 0
    assert mean_cosine(observed, np.zeros_like(observed)) is None  # no eligible node
    assert node_tangents(np.arange(9.).reshape(1, 3, 3)).shape == (1, 3, 3)


def test_balanced_summary_weights_simulators_equally():
    s = balanced_summary({'a': [1., 1., 1., 1.], 'b': [3.]})
    assert s['mean'] == pytest.approx(2) and s['sd'] == pytest.approx(1)


@pytest.mark.parametrize('goal', GOALS)
def test_routing_config_and_task(goal):
    config = json.loads((ROOT/f'configs/routing/{goal}.json').read_text())
    task = RoutingTask.load(ROOT/config['task'])
    evaluator = task.evaluator()
    cost, _ = evaluator.numpy(evaluator.target)
    assert np.isfinite(cost)
    start = task.seeded_centerline(301)
    assert np.isfinite(start).all() and start.shape[-1] == 3
    if not task.self_crossing:
        assert evaluator.numpy(evaluator.target)[1] == 1
    assert evaluator.numpy(task.rest_centerline())[1] == 0


def test_model_forward_shapes():
    torch.manual_seed(0)
    model = MINDModel(**architecture(), kin_scale=1.).eval()
    rng = np.random.default_rng(0)
    n, b = 28, 3
    pre = np.stack([np.c_[np.linspace(.4, .8, n), np.zeros(n), np.full(n, .756)]]*b).astype(np.float32)
    actions = np.zeros((b, 20), np.float32)
    actions[:, :2] = [.2, .8]
    actions[:, 2:] = .1*rng.normal(size=(b, 18))
    field = PegField(np.array([[.6, .05]]), np.array([.01]), np.array([.04]), .75)
    stats = dict(pos_mean=np.array([.6, 0, .76], np.float32), pos_std=.1)
    batch = build_model_input(pre, actions, [field]*b, stats=stats, targets=pre, obstacle_mode=True)
    with torch.no_grad():
        pred = model.dynamics(batch['pre'], batch['action'], batch['pegs'], torch.zeros(b, 16),
                              batch['peg_mask'], batch['node_mask'])
    assert pred.shape == (b, n, 3) and torch.isfinite(pred).all()
