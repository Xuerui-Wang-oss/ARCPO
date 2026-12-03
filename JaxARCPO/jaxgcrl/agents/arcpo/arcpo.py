import functools
import logging
import math
import random
import time
from typing import Callable, Optional, Tuple, Union

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from brax import base, envs
from brax.training import types
from brax.v1 import envs as envs_v1
from flax.struct import dataclass
from flax.training.train_state import TrainState

from jaxgcrl.agents.crl.crl import Transition, save_params
from jaxgcrl.agents.crl.networks import Encoder
from jaxgcrl.envs.wrappers import TrajectoryIdWrapper
from jaxgcrl.utils.evaluator import ActorEvaluator
from jaxgcrl.utils.replay_buffer import TrajectoryUniformSamplingQueue

from .arc import AdaptiveGrowthRate, arc_probabilities, episode_success_rate, relabel_window
from .losses import policy_action, update_networks

Metrics = types.Metrics


@dataclass
class TrainingState:
    """Contains training state for the learner"""

    env_steps: jnp.ndarray
    gradient_steps: jnp.ndarray
    actor_state: TrainState
    critic_state: TrainState
    target_actor_params: types.Params
    target_critic_params: types.Params


@dataclass
class ARCPO:
    """ARC-PO agent: adaptive replay curriculum (ARC) + contrastive/TD critic with a deterministic actor (PO)."""

    # JaxGCRL benchmark values (paper Table 2)
    policy_lr: float = 6e-4
    critic_lr: float = 3e-4
    batch_size: int = 256

    # gamma: TD discount, and the discount of the future goals used as contrastive positives
    discounting: float = 0.99

    # PO: weight of the InfoNCE loss next to the TD loss, and the InfoNCE temperature
    infonce_weight: float = 1.0
    temperature: float = 0.1
    # soft-update rate of the target networks, applied after every gradient step
    tau: float = 0.05
    # actor: L2 penalty on actions; exploration: Gaussian noise scale and probability of a uniform random action
    action_l2: float = 0.1
    noise_eps: float = 0.2
    random_eps: float = 0.3

    # ARC: probability of relabeling the commanded goal with a future achieved goal (HER, replay_k = 4)
    future_p: float = 0.8
    # ARC: lambda (quality weight of the replay distribution) grows from lambda_start to lambda_max;
    # at the base rate it gets there after lambda_target_frac of the run
    lambda_start: float = 0.1
    lambda_max: float = 5.0
    lambda_target_frac: float = 0.75
    # EMA coefficient of the epoch-level growth rate eta
    lambda_eta_beta: float = 0.7

    # gradient steps per training step = train_step_multiplier * num_envs * (episode_length - 1) / batch_size
    train_step_multiplier: int = 1

    max_replay_size: int = 10000
    # Prefill, in steps per environment. Raised from the JaxGCRL benchmark's 1000 because ARC
    # samples windows of two episode lengths (so that a window always holds a complete episode),
    # and the first training step must not sample a window the prefill has not filled.
    min_replay_size: int = 2100
    unroll_length: int = 62
    h_dim: int = 256
    n_hidden: int = 2
    skip_connections: int = 4
    use_relu: bool = False

    # f(s,a) and phi(g) repr dimension
    repr_dim: int = 64

    # layer norm
    use_ln: bool = False

    def check_config(self, config):
        assert config.num_envs * (config.episode_length - 1) % self.batch_size == 0, (
            "num_envs * (episode_length - 1) must be divisible by batch_size"
        )
        assert 0 < self.discounting < 1, "discounting must be within (0, 1)"
        assert 0 < self.lambda_start <= self.lambda_max, "need 0 < lambda_start <= lambda_max"
        # ARC scores whole episodes, so a sampled window has to be able to contain one wherever
        # the episode boundaries fall, and the prefill has to fill a whole window before the
        # first training step samples from it.
        window_length = 2 * config.episode_length
        prefilled = int(np.ceil(self.min_replay_size / self.unroll_length)) * self.unroll_length
        assert prefilled > window_length, (
            f"min_replay_size {self.min_replay_size} prefills {prefilled} steps per env, which is "
            f"not more than the {window_length}-step window ARC samples; raise it above "
            f"{window_length}"
        )
        assert self.max_replay_size > window_length, (
            f"max_replay_size {self.max_replay_size} is smaller than the {window_length}-step window"
        )

    def train_fn(
        self,
        config: "RunConfig",
        train_env: Union[envs_v1.Env, envs.Env],
        eval_env: Optional[Union[envs_v1.Env, envs.Env]] = None,
        randomization_fn: Optional[
            Callable[[base.System, jnp.ndarray], Tuple[base.System, base.System]]
        ] = None,
        progress_fn: Callable[[int, Metrics], None] = lambda *args: None,
    ):
        self.check_config(config)

        unwrapped_env = train_env
        train_env = TrajectoryIdWrapper(train_env)
        train_env = envs.training.wrap(
            train_env,
            episode_length=config.episode_length,
            action_repeat=config.action_repeat,
        )

        eval_env = TrajectoryIdWrapper(eval_env)
        eval_env = envs.training.wrap(
            eval_env,
            episode_length=config.episode_length,
            action_repeat=config.action_repeat,
        )

        env_steps_per_actor_step = config.num_envs * self.unroll_length
        num_prefill_env_steps = self.min_replay_size * config.num_envs
        num_prefill_actor_steps = np.ceil(self.min_replay_size / self.unroll_length)
        # ceil, so the run reaches total_env_steps (floor leaves it short of the assert below)
        num_training_steps_per_epoch = -(
            -(config.total_env_steps - num_prefill_env_steps)
            // (config.num_evals * env_steps_per_actor_step)
        )

        assert num_training_steps_per_epoch > 0, (
            "total_env_steps too small for given num_envs and episode_length"
        )

        logging.info("num_prefill_env_steps: %d", num_prefill_env_steps)
        logging.info("num_prefill_actor_steps: %d", num_prefill_actor_steps)
        logging.info("num_training_steps_per_epoch: %d", num_training_steps_per_epoch)

        random.seed(config.seed)
        np.random.seed(config.seed)
        key = jax.random.PRNGKey(config.seed)
        key, buffer_key, eval_env_key, env_key, actor_key, sa_key, g_key, v_key = jax.random.split(key, 8)

        env_keys = jax.random.split(env_key, config.num_envs)
        env_state = jax.jit(train_env.reset)(env_keys)
        train_env.step = jax.jit(train_env.step)

        # Dimensions definitions and sanity checks
        action_size = train_env.action_size
        state_size = train_env.state_dim
        goal_indices = train_env.goal_indices
        goal_size = len(goal_indices)
        obs_size = state_size + goal_size
        assert obs_size == train_env.observation_size, (
            f"obs_size: {obs_size}, observation_size: {train_env.observation_size}"
        )
        # the TD head needs the reward of relabeled goals: success is defined by this radius
        goal_reach_thresh = train_env.goal_reach_thresh

        # Network setup: all four are JaxGCRL's MLP (`Encoder`), differing in input and output size
        mlp = functools.partial(
            Encoder,
            network_width=self.h_dim,
            network_depth=self.n_hidden,
            skip_connections=self.skip_connections,
            use_relu=self.use_relu,
            use_ln=self.use_ln,
        )
        networks = dict(
            actor=mlp(repr_dim=action_size),  # deterministic: action = tanh(output)
            sa_encoder=mlp(repr_dim=self.repr_dim),
            g_encoder=mlp(repr_dim=self.repr_dim),
            v_head=mlp(repr_dim=1),  # TD value head on [f(s,a), phi(g)]
        )
        actor_params = networks["actor"].init(actor_key, np.ones([1, obs_size]))
        critic_params = {
            "sa_encoder": networks["sa_encoder"].init(sa_key, np.ones([1, state_size + action_size])),
            "g_encoder": networks["g_encoder"].init(g_key, np.ones([1, goal_size])),
            "v_head": networks["v_head"].init(v_key, np.ones([1, 2 * self.repr_dim])),
        }

        training_state = TrainingState(
            env_steps=jnp.zeros(()),
            gradient_steps=jnp.zeros(()),
            actor_state=TrainState.create(
                apply_fn=None, params=actor_params, tx=optax.adam(learning_rate=self.policy_lr)
            ),
            critic_state=TrainState.create(
                apply_fn=None, params=critic_params, tx=optax.adam(learning_rate=self.critic_lr)
            ),
            target_actor_params=actor_params,
            target_critic_params=critic_params,
        )

        # Replay Buffer
        dummy_transition = Transition(
            observation=jnp.zeros((obs_size,)),
            action=jnp.zeros((action_size,)),
            reward=0.0,
            discount=0.0,
            extras={
                "state_extras": {
                    "truncation": 0.0,
                    "traj_id": 0.0,
                }
            },
        )

        def jit_wrap(buffer):
            buffer.insert_internal = jax.jit(buffer.insert_internal)
            buffer.sample_internal = jax.jit(buffer.sample_internal)
            return buffer

        # The queue's `episode_length` is the length of the windows it hands out. ARC needs whole
        # episodes, so ask for twice the episode length: wherever the boundaries fall, such a
        # window contains at least one episode that both starts and ends inside it.
        window_length = 2 * config.episode_length
        replay_buffer = jit_wrap(
            TrajectoryUniformSamplingQueue(
                max_replay_size=self.max_replay_size,
                dummy_data_sample=dummy_transition,
                sample_batch_size=self.batch_size,
                num_envs=config.num_envs,
                episode_length=window_length,
            )
        )
        buffer_state = jax.jit(replay_buffer.init)(buffer_key)

        def env_transition(env, env_state, actions, extra_fields):
            nstate = env.step(env_state, actions)
            state_extras = {x: nstate.info[x] for x in extra_fields}
            return nstate, Transition(
                observation=env_state.obs,
                action=actions,
                reward=nstate.reward,
                discount=1 - nstate.done,
                extras={"state_extras": state_extras},
            )

        def actor_action(actor_params, obs):
            return policy_action(networks, actor_params, obs[..., :state_size], obs[..., state_size:])

        def deterministic_actor_step(training_state, env, env_state, extra_fields):
            actions = actor_action(training_state.actor_state.params, env_state.obs)
            return env_transition(env, env_state, actions, extra_fields)

        def actor_step(actor_state, env, env_state, key, extra_fields):
            noise_key, random_key, choose_key = jax.random.split(key, 3)
            actions = actor_action(actor_state.params, env_state.obs)
            # Gaussian noise, then with probability random_eps a uniformly random action instead
            actions = actions + self.noise_eps * jax.random.normal(noise_key, actions.shape)
            actions = jnp.clip(actions, -1.0, 1.0)
            random_actions = jax.random.uniform(random_key, actions.shape, minval=-1.0, maxval=1.0)
            use_random = jax.random.bernoulli(choose_key, self.random_eps, actions.shape[:-1] + (1,))
            actions = jnp.where(use_random, random_actions, actions)
            return env_transition(env, env_state, actions, extra_fields)

        @jax.jit
        def get_experience(actor_state, env_state, buffer_state, key):
            @jax.jit
            def f(carry, unused_t):
                env_state, current_key = carry
                current_key, next_key = jax.random.split(current_key)
                env_state, transition = actor_step(
                    actor_state,
                    train_env,
                    env_state,
                    current_key,
                    extra_fields=("truncation", "traj_id"),
                )
                return (env_state, next_key), transition

            (env_state, _), data = jax.lax.scan(f, (env_state, key), (), length=self.unroll_length)

            buffer_state = replay_buffer.insert(buffer_state, data)
            # per step and environment: was the agent at its goal? With the episode each step
            # belongs to, this becomes the curriculum's per-episode feedback over the epoch.
            achieved = data.observation[..., goal_indices]
            commanded = data.observation[..., state_size:]
            success = jnp.linalg.norm(achieved - commanded, axis=-1) < goal_reach_thresh
            return env_state, buffer_state, (success, data.extras["state_extras"]["traj_id"])

        def prefill_replay_buffer(training_state, env_state, buffer_state, key):
            @jax.jit
            def f(carry, unused):
                del unused
                training_state, env_state, buffer_state, key = carry
                key, new_key = jax.random.split(key)
                env_state, buffer_state, _ = get_experience(
                    training_state.actor_state,
                    env_state,
                    buffer_state,
                    key,
                )
                training_state = training_state.replace(
                    env_steps=training_state.env_steps + env_steps_per_actor_step,
                )
                return (training_state, env_state, buffer_state, new_key), ()

            return jax.lax.scan(
                f,
                (training_state, env_state, buffer_state, key),
                (),
                length=num_prefill_actor_steps,
            )[0]

        context = dict(**vars(self), **vars(config))
        relabel = functools.partial(
            relabel_window,
            gamma=self.discounting,
            future_p=self.future_p,
            state_size=state_size,
            goal_indices=goal_indices,
            goal_reach_thresh=goal_reach_thresh,
        )
        num_sampled_transitions = self.train_step_multiplier * config.num_envs * (config.episode_length - 1)

        @jax.jit
        def training_step(training_state, env_state, buffer_state, key, lambda_quality):
            experience_key, relabel_key, arc_key = jax.random.split(key, 3)

            # update buffer
            env_state, buffer_state, rollout_success = get_experience(
                training_state.actor_state,
                env_state,
                buffer_state,
                experience_key,
            )

            training_state = training_state.replace(
                env_steps=training_state.env_steps + env_steps_per_actor_step,
            )

            # candidate pool: one window of episode_length steps per env, relabeled and scored
            buffer_state, windows = replay_buffer.sample(buffer_state)
            relabel_keys = jax.random.split(relabel_key, windows.observation.shape[0])
            pool = jax.vmap(relabel)(windows, relabel_keys)
            pool = jax.tree_util.tree_map(lambda x: jnp.reshape(x, (-1,) + x.shape[2:]), pool)

            # ARC: resample the pool with probability ~ diversity + lambda * quality of the episode
            probs = arc_probabilities(pool, lambda_quality)
            idx = jax.random.choice(arc_key, probs.shape[0], shape=(num_sampled_transitions,), p=probs)
            transitions = jax.tree_util.tree_map(
                lambda x: jnp.reshape(x[idx], (-1, self.batch_size) + x.shape[1:]), pool
            )

            # PO: one gradient step per batch
            training_state, metrics = jax.lax.scan(
                lambda ts, batch: update_networks(context, networks, batch, ts), training_state, transitions
            )
            metrics = jax.tree_util.tree_map(jnp.mean, metrics)

            return (training_state, env_state, buffer_state), (metrics, rollout_success)

        @jax.jit
        def training_epoch(training_state, env_state, buffer_state, key, lambda_quality, eta):
            # one training step is one collection cycle of ARC-PO: lambda is fixed while its batches
            # are drawn and then grows once, by exp(eta / cycles per epoch), up to lambda_max
            growth = jnp.exp(eta / num_training_steps_per_epoch)

            @jax.jit
            def f(carry, unused_t):
                ts, es, bs, k, lam = carry
                k, train_key = jax.random.split(k, 2)
                (ts, es, bs), outputs = training_step(ts, es, bs, train_key, lam)
                lam = jnp.minimum(lam * growth, self.lambda_max)
                return (ts, es, bs, k, lam), outputs

            (training_state, env_state, buffer_state, key, lambda_quality), (
                metrics,
                (success, traj_id),
            ) = jax.lax.scan(
                f,
                (training_state, env_state, buffer_state, key, lambda_quality),
                (),
                length=num_training_steps_per_epoch,
            )

            metrics["buffer_current_size"] = replay_buffer.size(buffer_state)
            # the curriculum's feedback: the share of this epoch's exploratory training episodes
            # in which the goal was reached at least once. The scan stacks one (unroll, num_envs)
            # block per training step; flatten them back into one stream per environment.
            flatten = lambda x: jnp.reshape(x, (-1, x.shape[-1]))
            metrics["feedback_success"] = episode_success_rate(flatten(success), flatten(traj_id))
            return training_state, env_state, buffer_state, lambda_quality, metrics

        key, prefill_key = jax.random.split(key, 2)

        training_state, env_state, buffer_state, _ = prefill_replay_buffer(
            training_state, env_state, buffer_state, prefill_key
        )

        """Setting up evaluator"""
        evaluator = ActorEvaluator(
            deterministic_actor_step,
            eval_env,
            num_eval_envs=config.num_eval_envs,
            episode_length=config.episode_length,
            key=eval_env_key,
        )

        # lambda schedule: the base rate reaches lambda_max after lambda_target_frac of the epochs
        target_epochs = max(1, round(self.lambda_target_frac * config.num_evals))
        eta_manager = AdaptiveGrowthRate(
            base_eta=(math.log(self.lambda_max) - math.log(self.lambda_start)) / target_epochs,
            smoothing_factor=self.lambda_eta_beta,
        )
        lambda_quality = jnp.asarray(self.lambda_start, dtype=jnp.float32)

        make_policy = lambda param: lambda obs, rng: (actor_action(param, obs), {})

        training_walltime = 0
        logging.info("starting training....")
        for ne in range(config.num_evals):
            t = time.time()

            key, epoch_key = jax.random.split(key)

            eta_used = eta_manager.current_eta
            lambda_used = float(lambda_quality)
            training_state, env_state, buffer_state, lambda_quality, metrics = training_epoch(
                training_state, env_state, buffer_state, epoch_key, lambda_quality, eta_used
            )

            metrics = jax.tree_util.tree_map(jnp.mean, metrics)
            metrics = jax.tree_util.tree_map(lambda x: x.block_until_ready(), metrics)

            epoch_training_time = time.time() - t
            training_walltime += epoch_training_time

            # the rate used above stays attached to the progress it produced; the training-rollout
            # feedback only changes the rate of later epochs
            eta_manager.update(float(metrics["feedback_success"]))

            sps = (env_steps_per_actor_step * num_training_steps_per_epoch) / epoch_training_time
            metrics = {
                "training/sps": sps,
                "training/walltime": training_walltime,
                "training/envsteps": training_state.env_steps.item(),
                "training/lambda": lambda_used,
                "training/eta": eta_used,
                **{f"training/{name}": value for name, value in metrics.items()},
            }
            current_step = int(training_state.env_steps.item())

            metrics = evaluator.run_evaluation(training_state, metrics)
            logging.info("step: %d", current_step)

            do_render = ne % config.visualization_interval == 0

            progress_fn(
                current_step,
                metrics,
                make_policy,
                training_state.actor_state.params,
                unwrapped_env,
                do_render=do_render,
            )

            params = (training_state.actor_state.params, training_state.critic_state.params)
            if config.checkpoint_logdir:
                # Save current policy and critic params.
                path = f"{config.checkpoint_logdir}/step_{int(training_state.env_steps)}.pkl"
                save_params(path, params)

        total_steps = current_step
        assert total_steps >= config.total_env_steps

        logging.info("total steps: %s", total_steps)

        return make_policy, params, metrics
