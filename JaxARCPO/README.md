# ARCPO in JaxGCRL (JAX, GPU)

ARCPO as an agent of [JaxGCRL](https://github.com/MichalBortkiewicz/JaxGCRL), with the JaxGCRL
environments and baselines. See the
[main README](../README.md#part-2-arcpo-in-jaxgcrl-jax-gpu) for installation, training, the
benchmark scripts, the pretrained models and the demo.

```bash
uv sync                                                      # creates .venv
METHOD=arcpo ENVS=pusher_hard SEEDS=0 bash scripts/run_benchmark.sh
uv run python scripts/demo_arcpo.py pretrained/pusher_hard
```

| Path | Content |
|---|---|
| `jaxgcrl/agents/arcpo/arcpo.py` | ARCPO agent: training loop, replay windows, λ curriculum |
| `jaxgcrl/agents/arcpo/arc.py` | Adaptive Replay Curriculum: relabeling, per-episode diversity/quality, sampling probabilities, success-rate feedback |
| `jaxgcrl/agents/arcpo/losses.py` | InfoNCE critic, TD value head and target, actor loss |
| `jaxgcrl/agents/{crl,sac,td3,ppo}` | JaxGCRL baselines |
| `jaxgcrl/envs/` | JaxGCRL environments |
| `run.py` | entry point (`python run.py --help`, `python run.py arcpo --help`) |
| `scripts/run_benchmark.sh`, `scripts/run_sweep.sh` | the paper's comparison: 4 tasks × 7 methods |
| `scripts/collect_results.py` | final success rate and AUC table, learning curves |
| `scripts/demo_arcpo.py`, `scripts/render_arcpo_video.py` | replay a trained run, render MP4/GIF |
| `pretrained/` | seed-0 ARCPO runs of the four tasks |

Built on JaxGCRL by Bortkiewicz et al. (Apache License 2.0, see `LICENSE`). Changes to the
original code: the new `arcpo` agent and `scripts/`, plus small changes to `run.py`, the CRL
agent, the evaluator and `jaxgcrl/utils/{config,env}.py`.
