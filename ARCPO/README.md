# ARCPO on Gymnasium-Robotics (PyTorch + MPI)

ARCPO for the Fetch, Shadow Hand and PointMaze tasks of Gymnasium-Robotics.
See the [main README](../README.md#part-1-arcpo-on-gymnasium-robotics-pytorch--mpi) for
installation, training, the pretrained models and the demo.

```bash
uv sync                                                      # creates .venv
uv run mpirun -np 8 python -u -m mpi4py train.py --env-name FetchPush-v4 --seed 0
uv run python demo.py --env-name FetchPush-v4 --save-dir pretrained/
```

| File | Content |
|---|---|
| `train.py`, `arguments.py` | entry point and all hyperparameters |
| `her_modules/her_curriculum.py` | Adaptive Replay Curriculum: diversity/quality episode sampling, λ schedule |
| `rl_modules/adaptive_lr_manager.py` | success-rate feedback that sets how fast λ grows |
| `rl_modules/ddpg_agent_contrastive.py` | Future-Guided Policy Optimization: InfoNCE critic + TD value head, actor update, training loop |
| `rl_modules/models.py` | actor, contrastive encoders f(s,a) and φ(g), TD value head |
| `rl_modules/replay_buffer_contrastive.py` | episode buffer with per-episode diversity and quality |
| `rl_modules/gym_compat.py` | Gymnasium wrapper (maze tasks end on success, sparse reward) |
| `mpi_utils/` | MPI gradient averaging and observation normalizer |
| `run_ARC_PO.sh` | runs several tasks and seeds |
| `demo.py`, `record_videos.py` | watch a policy, record MP4s |
| `pretrained/` | trained policy (`model.pt`) and training log of every task |

Based on [hindsight-experience-replay](https://github.com/TianhongDai/hindsight-experience-replay)
by Tianhong Dai (MIT License, see `LICENSE`).
