# R-HDLO

**Routing Hoses and Tubing Using Learned Predictive Dynamics for Hollow Deformable Linear Objects**

[Project page](https://routing-hose.github.io/) ·
[Paper](https://routing-hose.github.io/assets/paper/r-hdlo.pdf) ·
[Citation](#citation)

<p align="center">
  <img src="docs/media/teaser.webp" width="720" alt="R-HDLO plans hose routes around pegs with a learned multi-physics dynamics model">
</p>

Code for *R-HDLO*: a multi-physics learned dynamics model for hollow deformable linear
objects (hoses and tubing), with test-time latent inference, and MPPI routing of a hose
around pegs.

- A graph network predicts the hose centerline (28 material stations) after a bimanual
  grasp-and-move action. It is trained on four simulators: Newton AVBD rods, PhysX,
  Newton XPBD and Genesis FEM.
- A 16-dimensional global latent `z` describes the hose's mechanics. The context encoder
  estimates it from a few completed interactions. Then 80 Adam steps refine it on those
  same interactions while the network weights stay frozen.
- An MPPI planner routes the hose to a target shape on a peg board. It replans after
  every executed action and refits `z` as interactions accumulate. Simulated execution
  uses Newton AVBD.

### Routing real hoses

<p align="center">
  <img src="docs/media/real-thin.webp" width="720" alt="Routing a thin hose: MPPI forecasts colored by cost, then the executed motion on the robot">
</p>
<p align="center"><em>Thin hose: sampled MPPI forecasts, colored by cost, and the executed action.</em></p>

<p align="center">
  <img src="docs/media/real-corrugated.webp" width="900" alt="Routing a corrugated hose: model forecasts next to the robot executing them">
</p>
<p align="center"><em>Corrugated hose: model forecasts next to the robot executing them.</em></p>

## Repository layout

```
rhdlo/                  the package
  model.py, gnn.py        dynamics model (graph network, context encoder)
  data.py, schema.py      corpus loading and screening
  io.py                   model inputs: normalization, obstacle point features
  latent_refinement.py    test-time z refinement (batched over worlds)
  evaluation.py, metrics.py  one-step prediction evaluation
  inference.py            fit z from completed interactions, then predict (API)
  losses.py
  routing/                MPPI planner, goal contract, staged peg subgoals, topology
  sim/                    routing tasks and Newton AVBD execution
scripts/
  eval_sim_prediction.py  one-step prediction on held-out simulated worlds
  eval_real_prediction.py one-step prediction on recorded real-hose sessions
  route_sim.py            closed-loop routing trials in simulation
  summarize_routing.py    success rate, final cost and planning time per goal
  train.py                multi-physics model on the four-simulator corpus
  fetch_corpus.py         download and pack the large training corpus
  train_large.py          large-corpus training
  predict.py              command-line inference on your own interactions
docs/media/             README animations
configs/
  tasks/G1-G4.json        peg boards, target shapes, start distributions
  routing/G1-G4.json      planner settings per goal
  hoses.json              simulated hose materials
  corpus_split.json       train/validation/test split of the training corpus
tests/
```

## Installation

You need Python 3.11 or later and an NVIDIA GPU with CUDA 12.8. Install the PyTorch
build that matches your CUDA, then:

```bash
pip install -e .            # model, training and prediction evaluation
pip install -e '.[sim]'     # + simulated routing (Warp 1.16, Newton at a pinned commit)
pip install -e '.[data]'    # + corpus download (huggingface_hub)
```

Simulated routing depends on Newton commit `8f66d506d096f5534e1bbbd1c69e5c839587550d`.
Other Newton versions change the simulated hose.

Run the fast checks with `pytest tests`.

Loading a corpus file writes a small index to `~/.cache/rhdlo/index_cache` so later
loads are faster. Set `RHDLO_INDEX_CACHE_DIR` to put it somewhere else, or
`RHDLO_INDEX_CACHE=0` to turn it off.

## Data and checkpoints

<!-- TODO before release: replace with the final Hugging Face locations of the release bundle. -->
The release bundle has this layout:

```
checkpoints/rhdlo_multi.pt    multi-physics model trained on the four-simulator corpus
checkpoints/rhdlo_all.pt      the same architecture trained on the full screened corpus
data/sim_prediction/          held-out simulated worlds + benchmark.json
data/real_prediction/         recorded real-hose sessions + protocol.json
```

The training corpus is the Hugging Face dataset `uyoo344/mind-cable-corpus`.
`train.py` uses revision `19254758c8b4fe0a7f426f534838c7bf9986cedc`, directory
`mind_data_4engine_clean/`. `train_large.py` uses the splits and archives of extension
`extensions/20261015_rhdlo_release`.

## Simulated one-step prediction

Each benchmark world provides four context interactions, then one embargoed interaction,
then the query interactions to predict.

```bash
python scripts/eval_sim_prediction.py --checkpoint checkpoints/rhdlo_multi.pt \
    --data data/sim_prediction --out runs/sim_prediction --device cuda
```

The script prints three metrics:

- node RMSE (cm);
- tangent cosine: agreement of local hose direction;
- displacement cosine: agreement of node motion, over nodes that moved at least 1 mm.

Each world counts equally within its simulator, and each simulator counts equally
overall. The script also writes per-world metrics and predictions.

## Real-hose one-step prediction

```bash
python scripts/eval_real_prediction.py --checkpoint checkpoints/rhdlo_all.pt \
    --data data/real_prediction --out runs/real_prediction
```

In each session, up to nine leading interactions condition the model and one
interaction is embargoed. All later interactions are predicted. The script reports
pooled displacement RMS error for three conditions: `z = 0`, encoder `z`, and refined
`z`.

## Simulated routing

There are four goals:

| Goal | Description |
|---|---|
| G1 | Clamped return around four pegs |
| G2 | Clamped alternating weave |
| G3 | Open figure-eight with a self-crossing |
| G4 | Clamped loop around a peg |

Every goal is run on four simulated hoses (`configs/hoses.json`) from three starts
(seeds 301 to 303).

```bash
for goal in G1 G2 G3 G4; do
  python scripts/route_sim.py --config configs/routing/$goal.json \
      --checkpoint multi=checkpoints/rhdlo_multi.pt \
      --checkpoint all=checkpoints/rhdlo_all.pt \
      --out runs/routing/$goal
done
python scripts/summarize_routing.py runs/routing/G1 runs/routing/G2 runs/routing/G3 runs/routing/G4
```

How one goal runs:

1. **Calibration.** Each (hose, start) pair is settled in Newton. Six fixed probe
   actions give the first context interactions. The results are saved under
   `calibration/` and shared by every checkpoint.
2. **Trials.** Each trial plans with MPPI (1024 samples, horizon 2) and executes one
   action in simulation. It then observes the settled hose, refits `z` on at most 24
   completed interactions, and replans. A trial stops when the goal holds in all
   released observations, or after 30 actions.
3. **Batching.** All trials of a run share one batched Newton model. Their `z` fits are
   batched together.

Two options control GPU load:

- `--planning-workers`: how many trials plan at once.
- `--refine-batch`: how many `z` fits are batched together.

Per trial, the run writes `record.json`, the executed trajectory and the simulator state
after each action. Rerunning the same command resumes an interrupted run.

Simulation is deterministic for a fixed batch of trials. Batched GPU inference can still
move results slightly when the set of trials or checkpoints in one run changes.

## Training

<p align="center">
  <img src="docs/media/simulators.webp" width="720" alt="Training interactions in the four simulators: AVBD, XPBD, PhysX and FEM">
</p>
<p align="center"><em>Training interactions from the four simulators.</em></p>

Multi-physics model on the four-simulator corpus. This takes a few minutes on one GPU
after preparation.

```bash
python scripts/train.py prepare \
    --corpus data/corpus/19254758c8b4fe0a7f426f534838c7bf9986cedc --out runs/train
python scripts/train.py train --out runs/train --seed 0
```

`prepare` checks every corpus file against `configs/corpus_split.json`. It then selects
128 training worlds per simulator, each with four context and 16 query interactions.

Large-corpus training (`rhdlo_all.pt`, 160k steps):

```bash
python scripts/fetch_corpus.py --split splits/split_all_v1.json \
    --index splits/archive_index.json --arm all --raw data/raw --packed data/packed
python scripts/train_large.py --split splits/split_all_v1.json --packed data/packed \
    --arm all --out runs/all --steps 160000 --corpus-store host --batch 256 \
    --lr 6e-4 --wd 1e-3 --huber 0.5 --cmax 6 --dual-pred --z-var 1 --w-nce 0.02 \
    --tau 0.1 --seed 0
```

GPU training uses non-deterministic scatter operations. A retrained model matches a
released checkpoint statistically, not bit for bit.

## Using the model on your own data

```python
from rhdlo.inference import FrozenDynamics
from rhdlo.io import PegField

model = FrozenDynamics('checkpoints/rhdlo_all.pt', device='cuda')
pegs = PegField(xy=[[0.6, 0.05]], radii=[0.01], heights=[0.04], table_z=0.75)
model.fit(context_pre, context_post, context_actions, pegs)   # (C,28,3), (C,28,3), (C,20)
next_centerlines = model.predict(query_pre, query_actions, pegs)
```

Units and conventions:

- Centerlines are in world meters, sampled at 28 material stations.
- An action has 20 values. The first two are the sorted grasp positions as fractions of
  hose length. The rest are three incremental xyz waypoints per hand, divided by
  0.12 m. `rhdlo.data.action_vector` encodes them.

`scripts/predict.py` wraps the same API for NPZ inputs.

## Citation

```bibtex
@misc{yoo2026rhdlo,
  title     = {R-HDLO: Routing Hoses and Tubing Using Learned Predictive Dynamics
               for Hollow Deformable Linear Objects},
  author    = {Yoo, Uksang and Gowda, Shamak and Jain, Nikhil and Kim, Daehwa and
               Jin, Shutong and Chen, Ziyang and Dinkel, Holly and Shirai, Yuki and
               Jha, Devesh and Hauser, Kris and Goldberg, Ken},
  note      = {Manuscript},
  year      = {2026}
}
```
