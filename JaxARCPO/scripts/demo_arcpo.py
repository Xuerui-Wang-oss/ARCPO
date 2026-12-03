"""Replay a trained ARC-PO policy: report its success rate and write a video you can open.

This is the JaxGCRL counterpart of ../ARCPO/demo.py. That one replays PyTorch checkpoints in
gymnasium-robotics; these runs store Flax parameters for Brax environments instead.

A run directory (runs/run_<method>_<env>_s_<seed>/) holds
    args.pkl     the configuration the run used, including the network shape
    ckpt/final   the parameters: (actor_params, critic_params) for ARC-PO
so the policy can be rebuilt from the run alone, with nothing passed on the command line.

    uv run python scripts/demo_arcpo.py pretrained/pusher_hard          # the released checkpoints
    python scripts/demo_arcpo.py runs/run_arcpo_ant_s_0
    python scripts/demo_arcpo.py runs/run_arcpo_ant_s_0 --episodes 64 --no-render
    python scripts/demo_arcpo.py runs/run_arcpo_ant_s_0 -o ant.html --rollouts 3

The video is a self-contained HTML file (brax's renderer, no GPU or GL needed): copy it to your
own machine and open it in a browser, where you can rotate the camera and scrub the timeline.
"""

import argparse
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np
from brax.io import html, model

from jaxgcrl.agents.arcpo.arcpo import ARCPO
from jaxgcrl.utils.env import create_env


def load_run(run_dir):
    """Return (config, actor_params) for a finished run."""
    with open(os.path.join(run_dir, "args.pkl"), "rb") as f:
        config = pickle.load(f)
    checkpoint = os.path.join(run_dir, "ckpt", "final")
    if not os.path.exists(checkpoint):
        raise SystemExit(
            f"{checkpoint} does not exist yet: the run writes it only when it finishes.\n"
            "Pick a run that has completed, or wait for this one."
        )
    if not isinstance(config["agent"], ARCPO):
        # The baselines have other actor networks (CRL and SAC a Gaussian head, PPO brax's own),
        # which this script does not rebuild. Their runs already contain a video of the final
        # policy, written by the training loop itself.
        videos = sorted(f for f in os.listdir(run_dir) if f.endswith(".html"))
        raise SystemExit(
            f"{run_dir} is a {type(config['agent']).__name__} run; this script replays ARC-PO runs only.\n"
            "The run's own videos, rendered during training (the highest step is the final policy):\n  "
            + ("\n  ".join(videos) if videos else "(none found)")
        )
    params = model.load_params(checkpoint)
    actor_params = params[0]  # ARC-PO saves (actor, critic)
    return config, actor_params


def build_actor(agent, env):
    """Rebuild the deterministic actor exactly as the agent did during training."""
    from jaxgcrl.agents.arcpo.losses import policy_action

    networks = {
        "actor": __import__(
            "jaxgcrl.agents.crl.networks", fromlist=["Encoder"]
        ).Encoder(
            repr_dim=env.action_size,
            network_width=agent.h_dim,
            network_depth=agent.n_hidden,
            skip_connections=agent.skip_connections,
            use_relu=agent.use_relu,
            use_ln=agent.use_ln,
        )
    }
    state_size = env.state_dim

    def act(params, obs):
        return policy_action(networks, params, obs[..., :state_size], obs[..., state_size:])

    return act


def evaluate(env, act, params, episodes, episode_length, seed):
    """Run `episodes` episodes in parallel and return the paper's two metrics."""
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    jit_act = jax.jit(act)

    state = reset(jax.random.split(jax.random.PRNGKey(seed), episodes))
    reached, steps_at_goal = jnp.zeros(episodes, dtype=bool), jnp.zeros(episodes)
    for _ in range(episode_length):
        state = step(state, jit_act(params, state.obs))
        success = state.metrics["success"] > 0
        reached = reached | success
        steps_at_goal = steps_at_goal + success
    # "success rate" is reaching the goal at least once; "time near goal" is how long it stayed
    return float(jnp.mean(reached)), float(jnp.mean(steps_at_goal))


def record(env, act, params, episode_length, rollouts, seed):
    """Collect physics states for the renderer, resetting between rollouts."""
    reset, step, jit_act = jax.jit(env.reset), jax.jit(env.step), jax.jit(act)
    states = []
    for index in range(rollouts):
        state = reset(jax.random.PRNGKey(seed + index))
        for _ in range(episode_length):
            states.append(state.pipeline_state)
            state = step(state, jit_act(params, state.obs))
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="runs/run_<method>_<env>_s_<seed>")
    parser.add_argument("--episodes", type=int, default=128, help="episodes for the success rate (default: %(default)s)")
    parser.add_argument("--rollouts", type=int, default=2, help="rollouts to record in the video (default: %(default)s)")
    parser.add_argument("--episode-length", type=int, default=None, help="steps per episode (default: the run's)")
    parser.add_argument("--seed", type=int, default=0, help="evaluation seed (default: %(default)s)")
    parser.add_argument("-o", "--out", default=None, help="video path (default: <run_dir>/demo.html)")
    parser.add_argument("--no-render", action="store_true", help="only report the metrics")
    args = parser.parse_args()

    config, actor_params = load_run(args.run_dir)
    run, agent = config["run"], config["agent"]
    episode_length = args.episode_length or run.episode_length
    env = create_env(env_name=run.env, backend=run.backend)
    act = build_actor(agent, env)

    print(f"run: {args.run_dir}\nenv: {run.env}  seed: {run.seed}  trained for {run.total_env_steps:,} steps")
    success, time_at_goal = evaluate(env, act, actor_params, args.episodes, episode_length, args.seed)
    print(f"success rate (reached the goal at least once): {success:.3f}  over {args.episodes} episodes")
    print(f"time near goal: {time_at_goal:.0f} of {episode_length} steps")

    if not args.no_render:
        states = record(env, act, actor_params, episode_length, args.rollouts, args.seed)
        out = args.out or os.path.join(args.run_dir, "demo.html")
        with open(out, "w") as f:
            f.write(html.render(env.sys.tree_replace({"opt.timestep": env.dt}), states, height=720))
        print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB) - open it in a browser")


if __name__ == "__main__":
    main()
