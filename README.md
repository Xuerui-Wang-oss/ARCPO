# ARCPO: Closing the Replay–Policy Loop in Online Goal-Conditioned RL

<!-- TODO: paper title, authors, venue, arXiv / project links -->
**[Paper Title]** · [Authors] · [Venue] · [arXiv] · [Project Page]

<p align="center">
  <img src="assets/arcpo_overview.png" width="100%" alt="Standard online GCRL vs. ARCPO">
</p>

## Overview

In long-horizon, sparse-reward tasks, an online goal-conditioned RL agent can stay stuck in a long
cold start, even while new trajectories keep piling up in its replay buffer. This raises two coupled
questions: **which stored trajectories are most useful at the agent's current stage of learning**,
and **how should actions be judged when rewards are sparse and delayed?** Standard online GCRL
**(a)** answers neither: it replays uniformly and learns only from weak, delayed reward signals.

**ARCPO** **(b)** couples an **A**daptive **R**eplay **C**urriculum with Future-Guided **P**olicy
**O**ptimization in a single replay–policy loop:

- **What to replay: Adaptive Replay Curriculum.** Every trajectory is scored on two things: how
  widely its achieved goals spread out (*diversity*) and how much closer it ends to its desired
  goal than where it started (*goal progress*). Early in training, replay favors diverse
  trajectories, which pushes broad exploration of the goal space. As learning advances, the
  emphasis moves to trajectories that make real progress toward their goals. The speed of this
  shift is not fixed: it follows the agent's recent success rate on its own rollouts, speeding up
  when the agent is doing better than its recent history and slowing down when it is not.
- **How to optimize the policy: Future-Guided Policy Optimization.** A dual-head critic learns
  from two sources at once. A contrastive head learns which future outcomes a state–action pair
  can reach, using goals actually reached later in the same trajectory, which gives dense
  supervision even without rewards. A TD value head grounds these representations in the task
  reward, so they become action values for the desired goal. The actor is then trained to pick
  higher-value actions.

The updated policy collects new experience, and its success rate in turn adapts the next replay
curriculum, which closes the loop.

## Contributions

1. **A simple learning intuition.** An online agent should replay experience suited to its current
   learning stage, and improve its policy by considering both the future outcomes of its current
   actions and how valuable those actions are for reaching the desired goal. The updated policy
   then collects new experience and feeds its performance back into replay, closing the
   replay–policy loop.
2. **A unified framework, ARCPO.** The Adaptive Replay Curriculum adapts what is replayed to the
   agent's evolving learning stage, and Future-Guided Policy Optimization combines future-outcome
   information with reward-grounded action values to guide policy improvement.
3. **Empirical evidence across task families.** Compared with replay-based and critic-based online
   GCRL baselines on PointMaze navigation and on Fetch and Shadow Hand manipulation, ARCPO reaches
   the highest final success rates on the hardest long-horizon tasks and learns more
   sample-efficiently. Critic-signal diagnostics and component ablations show that the two
   components complement each other.

This repository provides two implementations with trained models: a PyTorch + MPI version on 12
Gymnasium-Robotics tasks, and a JAX version inside
[JaxGCRL](https://github.com/MichalBortkiewicz/JaxGCRL) that runs the whole training loop on the
GPU, together with the JaxGCRL baselines.

## Repository layout

```
ARCPO/
├── ARCPO/          PyTorch + MPI implementation (Gymnasium-Robotics); its own uv environment
├── JaxARCPO/       JAX implementation inside JaxGCRL (MJX/Brax, GPU); its own uv environment
├── Videos/         MP4 rollouts of the trained policies (16 videos)
└── assets/         overview figure and the GIFs shown below
```

The two folders are independent: each has its own `pyproject.toml` and `uv.lock`, and
`uv sync` inside a folder creates that folder's `.venv` with the exact package versions we used.

Both need [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
pip install uv     # or: curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## Part 1: ARCPO on Gymnasium-Robotics (PyTorch + MPI)

<table>
  <tr>
    <td align="center"><img src="assets/gifs/arcpo_FetchReach-v4.gif" width="200"><br><sub>FetchReach</sub></td>
    <td align="center"><img src="assets/gifs/arcpo_FetchPush-v4.gif" width="200"><br><sub>FetchPush</sub></td>
    <td align="center"><img src="assets/gifs/arcpo_FetchPickAndPlace-v4.gif" width="200"><br><sub>FetchPickAndPlace</sub></td>
    <td align="center"><img src="assets/gifs/arcpo_FetchSlide-v4.gif" width="200"><br><sub>FetchSlide</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/gifs/arcpo_HandManipulateBlockRotateZ-v1.gif" width="200"><br><sub>Hand Block Rotate Z</sub></td>
    <td align="center"><img src="assets/gifs/arcpo_HandManipulateBlockRotateXYZ-v1.gif" width="200"><br><sub>Hand Block Rotate XYZ</sub></td>
    <td align="center"><img src="assets/gifs/arcpo_HandManipulateEggRotate-v1.gif" width="200"><br><sub>Hand Egg Rotate</sub></td>
    <td align="center"><img src="assets/gifs/arcpo_HandManipulatePenRotate-v1.gif" width="200"><br><sub>Hand Pen Rotate</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/gifs/arcpo_PointMaze_UMaze-v3.gif" width="200"><br><sub>PointMaze U-Maze</sub></td>
    <td align="center"><img src="assets/gifs/arcpo_PointMaze_Medium-v3.gif" width="200"><br><sub>PointMaze Medium</sub></td>
    <td align="center"><img src="assets/gifs/arcpo_PointMaze_Medium_Diverse_G-v3.gif" width="200"><br><sub>PointMaze Medium Diverse-G</sub></td>
    <td align="center"><img src="assets/gifs/arcpo_PointMaze_Large-v3.gif" width="200"><br><sub>PointMaze Large</sub></td>
  </tr>
</table>

Each clip plays five consecutive evaluation episodes of the released policy (seeds 0–4; seeds
4–8 for PointMaze Large), so failures are shown as well as successes. Full-resolution MP4s are
in [`Videos/`](Videos).

### Installation

```bash
cd ARCPO
uv sync            # creates ARCPO/.venv (Python 3.11)
```

What gets installed (pinned in [`ARCPO/uv.lock`](ARCPO/uv.lock)):

| Package | Version | Used for |
|---|---|---|
| torch | 2.15 (CPU build on Linux) | actor and critic networks |
| gymnasium | 1.4.0 | environment API |
| gymnasium-robotics | 1.4.2 | Fetch, Shadow Hand and PointMaze tasks |
| mujoco | 3.2.7 | physics |
| mpi4py + openmpi | 4.1 / 5.0 | parallel rollout workers (`mpirun` is installed inside `.venv`, no system MPI needed) |
| numpy | 2.x | |
| imageio + imageio-ffmpeg | | recording MP4s (`record_videos.py`) |

Training runs on CPU, one MPI worker per core; no GPU is needed.

### Training

One run, 8 MPI workers:

```bash
cd ARCPO
uv run mpirun -np 8 python -u -m mpi4py train.py --env-name FetchPush-v4 --seed 0 --n-epochs 200 --save-dir saved_models/
```

All 12 tasks with [`run_ARC_PO.sh`](ARCPO/run_ARC_PO.sh), which uses `.venv` automatically:

```bash
cd ARCPO
bash run_ARC_PO.sh                                             # 12 tasks, seed 0, 8 workers each, one at a time
NP=8 MAX_PARALLEL=3 bash run_ARC_PO.sh                         # 3 runs at once (24 cores)
ENVS="FetchPush-v4 PointMaze_Large-v3" SEEDS="0 1 2" bash run_ARC_PO.sh
```

Logs go to `arc_po_results/arc_po_<task>_seed<seed>.log`, one line per epoch (evaluation success
rate, λ, η, InfoNCE and TD losses). The final model goes to
`saved_models_arc_po/arc_po_np<NP>_seed<seed>/<EnvId>/model.pt`. Running as root (e.g. in
Docker) additionally needs `export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`.

| Task | `--env-name` |
|---|---|
| Fetch | `FetchReach-v4`, `FetchPush-v4`, `FetchPickAndPlace-v4`, `FetchSlide-v4` |
| Shadow Hand | `HandManipulateBlockRotateZ-v1`, `HandManipulateBlockRotateXYZ-v1`, `HandManipulateEggRotate-v1`, `HandManipulatePenRotate-v1` |
| PointMaze | `PointMaze_UMaze-v3`, `PointMaze_Medium-v3`, `PointMaze_Medium_Diverse_G-v3`, `PointMaze_Large-v3` |

Main hyperparameters (see `uv run python train.py --help` for all of them): 200 epochs × 50
cycles × 40 gradient steps, batch 256, γ = 0.98, learning rates 1e-3, λ from 0.1 to 5 over 150
epochs, InfoNCE temperature 0.1, representation dimension 64. PointMaze episodes end when the goal
is reached (sparse 0/1 reward, success threshold 0.45).

### Pretrained models and demo

[`ARCPO/pretrained/`](ARCPO/pretrained) holds the trained policy of every task (seed 0, 8 workers,
200 epochs) and its training log. Final evaluation success rates:

| Fetch | | Shadow Hand | | PointMaze | |
|---|---|---|---|---|---|
| Reach | 1.000 | Block Rotate Z | 1.000 | U-Maze | 1.000 |
| Push | 1.000 | Block Rotate XYZ | 0.863 | Medium | 0.925 |
| PickAndPlace | 1.000 | Egg Rotate | 0.988 | Medium Diverse-G | 0.962 |
| Slide | 0.925 | Pen Rotate | 0.375 | Large | 0.500 |

Watch a policy in the MuJoCo viewer:

```bash
cd ARCPO
uv run python demo.py --env-name FetchPush-v4 --save-dir pretrained/ --demo-length 10
```

Record MP4s (into `ARCPO/videos/`):

```bash
uv run python record_videos.py                                       # all 12 tasks, 5 episodes each
uv run python record_videos.py PointMaze_Large-v3 --scan --episodes 50   # which seeds succeed, no video
uv run python record_videos.py PointMaze_Large-v3 --seeds 4 5 6 7 8
```

Unit tests: `uv run python -m unittest discover -s tests -t .`

---

## Part 2: ARCPO in JaxGCRL (JAX, GPU)

<table>
  <tr>
    <td align="center"><img src="assets/gifs/jax_arcpo_simple_big_maze.gif" width="200"><br><sub>Simple Big Maze</sub></td>
    <td align="center"><img src="assets/gifs/jax_arcpo_pusher_hard.gif" width="200"><br><sub>Pusher Hard</sub></td>
    <td align="center"><img src="assets/gifs/jax_arcpo_pusher_easy.gif" width="200"><br><sub>Pusher Easy</sub></td>
    <td align="center"><img src="assets/gifs/jax_arcpo_cheetah.gif" width="200"><br><sub>Cheetah</sub></td>
  </tr>
</table>

These clips show successful episodes of the released seed-0 policies, cut a moment after the
goal is reached.

`JaxARCPO/` is [JaxGCRL](https://github.com/MichalBortkiewicz/JaxGCRL) with ARCPO added as a
new agent ([`jaxgcrl/agents/arcpo/`](JaxARCPO/jaxgcrl/agents/arcpo)). Environment stepping,
replay, relabeling, the ARC curriculum and the gradient updates are compiled into one XLA
program, so training runs entirely on the GPU (roughly 10k–20k environment steps per second
with 1024 parallel environments, depending on the task).

### Installation

```bash
cd JaxARCPO
uv sync            # creates JaxARCPO/.venv (Python 3.12)
```

What gets installed (pinned in [`JaxARCPO/uv.lock`](JaxARCPO/uv.lock)):

| Package | Version | Note |
|---|---|---|
| jax | 0.7.2 | Linux: `jax[cuda12]`, the CUDA 12 plugin and NVIDIA libraries come from PyPI; macOS: CPU only |
| flax / optax / orbax-checkpoint | 0.12.0 / 0.2.9 / 0.12.12 | networks, optimizers, checkpoints |
| brax | 0.12.1 | training utilities and HTML renderer |
| mujoco + mujoco-mjx | 3.2.7 | physics on the GPU |
| numpy | 2.x | |
| tyro / wandb | 1.0.17 / latest | command line, optional logging |
| imageio, imageio-ffmpeg, pillow | | MP4 / GIF rendering |

A Linux machine with an NVIDIA GPU and a CUDA 12 capable driver is needed for training at full
scale. Check that JAX sees the GPU:

```bash
uv run python -c "import jax; print(jax.devices())"     # expect [CudaDevice(id=0), ...]
```

On macOS everything installs and runs on the CPU (about 1k steps per second), which is enough
for the demo and the tests but not for training.

### Training

One ARCPO run (run options before the agent name, agent options after it):

```bash
cd JaxARCPO
uv run python run.py --env pusher_hard --seed 0 --num-envs 1024 --total-env-steps 50000000 \
    --episode-length 1001 --num-evals 50 --no-log-wandb \
    arcpo --discounting 0.99 --batch-size 256 --unroll-length 62 \
          --min-replay-size 2100 --max-replay-size 10000
```

The comparison of the paper, with every method under one configuration
([`scripts/run_benchmark.sh`](JaxARCPO/scripts/run_benchmark.sh) documents what is shared and what
is method-specific):

```bash
cd JaxARCPO
METHOD=arcpo                                 bash scripts/run_benchmark.sh
METHOD=crl                                   bash scripts/run_benchmark.sh
METHOD=sac TAG=sac_her AGENT_ARGS=--use-her  bash scripts/run_benchmark.sh
ENVS="pusher_hard" SEEDS="0 1" DEVICE=1 METHOD=td3 bash scripts/run_benchmark.sh
```

The whole sweep (4 tasks × 7 methods × 4 seeds), with any number of workers sharing one queue,
two per GPU:

```bash
DEVICE=0 bash scripts/run_sweep.sh
```

Each run writes `arcpo_results/<method>_<task>_seed<seed>.log` and
`runs/run_<method>_<task>_s_<seed>/` (`metrics.csv`, `args.pkl`, `ckpt/final`). Summarize them
into the final success rate and AUC per task and method:

```bash
uv run python scripts/collect_results.py --plot results.png
```

Tasks used in the paper: `simple_big_maze`, `pusher_hard`, `pusher_easy`, `cheetah`; every
other JaxGCRL environment (`ant`, `ant_u_maze`, `humanoid`, `reacher`, …) works as well.
Shared settings: 50M environment steps, 1024 environments, episode length 1000, γ = 0.99,
batch 256, unroll 62, replay 10k per environment, [256, 256] networks. ARCPO uses policy /
critic learning rates 6e-4 / 3e-4 and a 2100-step prefill, so that every sampled window of two
episode lengths contains a complete episode for the ARC scores.

### Pretrained models and demo

[`JaxARCPO/pretrained/`](JaxARCPO/pretrained) holds the seed-0 ARCPO run of each task
(`args.pkl`, `ckpt/final`, `metrics.csv`). Success rate (goal reached at least once), mean of
the last 5 of 50 evaluations:

| Simple Big Maze | Pusher Hard | Pusher Easy | Cheetah |
|---|---|---|---|
| 0.978 | 0.678 | 0.927 | 1.000 |

```bash
cd JaxARCPO
uv run python scripts/demo_arcpo.py pretrained/pusher_hard            # success rate + interactive HTML video
uv run python scripts/render_arcpo_video.py pretrained/pusher_hard    # MP4 + GIF
```

Tests: `uv run pytest tests`

---

## Citation

```bibtex
@inproceedings{arcpo,
  title     = {TODO},
  author    = {TODO},
  booktitle = {TODO},
  year      = {TODO}
}
```

## Acknowledgements

- `ARCPO/` builds on the PyTorch HER implementation by Tianhong Dai
  ([hindsight-experience-replay](https://github.com/TianhongDai/hindsight-experience-replay),
  MIT License, see [`ARCPO/LICENSE`](ARCPO/LICENSE)).
- `JaxARCPO/` is built on [JaxGCRL](https://github.com/MichalBortkiewicz/JaxGCRL) by Bortkiewicz
  et al. (Apache License 2.0, see [`JaxARCPO/LICENSE`](JaxARCPO/LICENSE)). We added the `arcpo`
  agent and the `scripts/` for the benchmark, results and videos, and made small changes to
  `run.py`, the CRL agent, the evaluator and the environment utilities.
