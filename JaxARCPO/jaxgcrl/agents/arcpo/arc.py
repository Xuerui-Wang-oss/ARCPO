"""ARC: the adaptive replay curriculum of ARC-PO, on JaxGCRL's trajectory replay buffer.

ARC-PO's own replay (ARCPO/her_modules/her_curriculum.py, rl_modules/replay_buffer_contrastive.py)
stores whole episodes, scores each one by diversity and quality, draws episodes with probability
proportional to  diversity + lambda * quality  and then a time step uniformly inside the episode.

JaxGCRL's buffer stores one continuous stream per environment and hands out windows of
consecutive steps, one per environment, which cover parts of several episodes (`traj_id` tells
them apart). The windows of one draw are the candidate pool. Because diversity and quality are
properties of a whole episode, only episodes that lie entirely inside their window are scored
and sampled; the agent therefore asks the buffer for windows of twice the episode length, so
each one contains at least one complete episode. The pool's transitions are then resampled with
the ARC probabilities. Goal relabeling (HER 'future' goal for the TD head, discounted future
goal as the contrastive positive) never crosses an episode boundary.
"""

from collections import deque

import jax
import jax.numpy as jnp
import numpy as np

QUALITY_SIGMA = 0.5  # sigma_rel of ARC-PO's quality score
EPS = 1e-8


def relabel_window(window, key, *, gamma, future_p, state_size, goal_indices, goal_reach_thresh):
    """Turns one window (seq_len consecutive steps of one env) into seq_len - 1 ARC-PO transitions.

    Returns a dict of arrays with leading dimension seq_len - 1:
        state, action, next_state : the transition
        goal      : commanded goal; with probability future_p an achieved goal from a later step
                    of the same episode (HER 'future')
        goal_pos  : contrastive positive, the achieved goal k steps later in the same episode,
                    P(k) ~ gamma^(k-1) truncated to the steps the episode has left
        reward    : 1 if the next achieved goal is within goal_reach_thresh of `goal`, else 0
        discount  : 0 if the episode terminated at this step (no bootstrapping), else 1
        valid     : False for transitions that must not be trained on: those of an episode cut
                    by a window edge (whose ARC scores would be computed from a fragment), and
                    the step that hit the time limit, whose successor in the buffer is the next
                    episode's reset state
        diversity, quality : ARC scores of the transition's episode
        seg_len   : number of valid transitions of that episode
    """
    obs = window.observation
    seq_len = obs.shape[0]
    t = jnp.arange(seq_len)
    traj_id = window.extras["state_extras"]["traj_id"]
    truncation = window.extras["state_extras"]["truncation"]

    state = obs[:, :state_size]
    achieved = state[:, goal_indices]
    commanded = obs[:, state_size:]

    # traj_id is non-decreasing along the window, so each episode is the index range [start, end]
    seg_start = jnp.searchsorted(traj_id, traj_id, side="left")
    seg_end = jnp.searchsorted(traj_id, traj_id, side="right") - 1
    remaining = seg_end - t  # later steps of the same episode inside the window
    has_future = remaining > 0

    key_geom, key_her, key_future = jax.random.split(key, 3)

    # contrastive positive: inverse CDF of the geometric distribution truncated to [1, remaining]
    span = jnp.maximum(remaining, 1)
    u = jax.random.uniform(key_geom, (seq_len,))
    log_gamma = jnp.log(gamma)
    offset = jnp.ceil(jnp.log1p(u * jnp.expm1(span * log_gamma)) / log_gamma)
    offset = jnp.clip(offset, 1, span).astype(jnp.int32)
    # an episode's last step has no later achieved goal: fall back to its own, as CRL does
    goal_pos = achieved[jnp.where(has_future, t + offset, t)]

    # HER 'future': uniform over the later steps of the same episode
    future_idx = t + 1 + jnp.floor(jax.random.uniform(key_future, (seq_len,)) * remaining).astype(jnp.int32)
    future_idx = jnp.minimum(future_idx, seg_end)
    relabel = (jax.random.uniform(key_her, (seq_len,)) < future_p) & has_future
    goal = jnp.where(relabel[:, None], achieved[future_idx], commanded)

    # The buffer keeps no next observation; inside an episode it is the next row. The row after an
    # episode's last step belongs to the next episode (the environment auto-resets), so for that
    # step the successor is masked to the state itself, nothing is bootstrapped from it
    # (discount 0), and its reward falls back to the current achieved goal.
    next_idx = jnp.minimum(t + 1, seq_len - 1)
    next_state = jnp.where(has_future[:, None], state[next_idx], state)
    next_achieved = jnp.where(has_future[:, None], achieved[next_idx], achieved)
    reward = (jnp.linalg.norm(next_achieved - goal, axis=-1) < goal_reach_thresh).astype(jnp.float32)
    terminated = (window.discount == 0) & (truncation == 0)

    # ARC scores whole episodes, so only episodes that both start and end inside the window can be
    # scored: a segment touching either edge is a fragment whose first or last achieved goal is
    # missing, which would make its diversity and quality a different quantity. Training uses the
    # same restriction, so every sampled transition belongs to a fully observed episode.
    complete_episode = (seg_start > 0) & (seg_end < seq_len - 1)
    valid = complete_episode & (has_future | terminated) & (t < seq_len - 1)

    # ARC scores per episode, from prefix sums over the window
    def segment_sum(x):
        prefix = jnp.concatenate([jnp.zeros_like(x[:1]), jnp.cumsum(x, axis=0)])
        return prefix[seg_end + 1] - prefix[seg_start]

    n_points = (seg_end - seg_start + 1).astype(jnp.float32)
    # diversity: mean squared distance of the achieved goals from their own centroid
    centered = achieved - jnp.mean(achieved, axis=0)  # translation invariant; keeps the sums small
    centroid = segment_sum(centered) / n_points[:, None]
    diversity = segment_sum(jnp.sum(centered**2, axis=-1)) / n_points - jnp.sum(centroid**2, axis=-1)
    diversity = jnp.maximum(diversity, 0.0)
    # quality: fraction of the initial distance to the commanded goal that is left at the end
    init_dist = jnp.linalg.norm(achieved[seg_start] - commanded, axis=-1)
    final_dist = jnp.linalg.norm(achieved[seg_end] - commanded, axis=-1)
    progress = final_dist / (init_dist + EPS)
    quality = jnp.exp(-(progress**2) / (2 * QUALITY_SIGMA**2))

    transitions = dict(
        state=state,
        action=window.action,
        next_state=next_state,
        goal=goal,
        goal_pos=goal_pos,
        reward=reward,
        discount=has_future.astype(jnp.float32),
        valid=valid,
        diversity=diversity,
        quality=quality,
        seg_len=segment_sum(valid.astype(jnp.float32)),
    )
    return jax.tree_util.tree_map(lambda x: x[:-1], transitions)


def episode_success_rate(success, traj_id):
    """Fraction of an epoch's training episodes in which the goal was reached at least once.

    This is the curriculum's feedback signal, the quantity ddpg_agent.learn() aggregates over the
    epoch's exploratory rollouts. `success` and `traj_id` are (timesteps, num_envs): an episode is
    a run of equal traj_id within one environment's column, so it is counted once however many
    steps of it fall in the epoch, and however many episodes an environment gets through.
    """

    def step(carry, timestep):
        seen, previous_id = carry
        reached, current_id = timestep
        started = current_id != previous_id
        seen = jnp.where(started, False, seen)          # a new episode has not succeeded yet
        first = reached & jnp.logical_not(seen)         # count each episode's first success once
        return (seen | reached, current_id), (first, started)

    initial = (jnp.zeros(success.shape[1], dtype=bool), traj_id[0])
    _, (first, started) = jax.lax.scan(step, initial, (success, traj_id))
    # every episode that starts inside the epoch, plus the one each environment was already in
    episodes = jnp.sum(started) + success.shape[1]
    return jnp.sum(first) / jnp.maximum(episodes, 1.0)


def arc_probabilities(transitions, lambda_quality):
    """Sampling probability of every transition of the (flattened) candidate pool.

    Same distribution as her_sampler.sample_her_diversity_transitions: an episode is drawn with
    probability proportional to  diversity / sum(diversity) + lambda * quality / sum(quality)
    (sums over the pool's episodes), then one of its transitions uniformly.
    """
    # each episode's valid transitions share a total weight of one
    per_episode = transitions["valid"] / jnp.maximum(transitions["seg_len"], 1.0)
    diversity = transitions["diversity"] + EPS
    quality = transitions["quality"] + EPS
    diversity_weights = diversity / jnp.sum(per_episode * diversity)
    quality_weights = quality / jnp.sum(per_episode * quality)
    probs = per_episode * (diversity_weights + lambda_quality * quality_weights)
    return probs / jnp.sum(probs)


class AdaptiveGrowthRate:
    """Epoch-level log-growth rate eta of lambda, adapted from the training-rollout success rate.

    A port of ARCPO/rl_modules/adaptive_lr_manager.py: each epoch's success is compared with the
    33rd / 66th percentiles of the last 50 epochs and eta moves (EMA) toward 0.5x / 1x / 2x
    base_eta; until 5 epochs are seen or while nothing has succeeded, toward 0.5x.
    """

    warmup = 5
    eps_zero = 1e-6
    low_percentile = 33
    high_percentile = 66

    def __init__(self, base_eta, smoothing_factor=0.7):
        self.base_eta = float(base_eta)
        self.smoothing_factor = float(smoothing_factor)
        self.current_eta = float(base_eta)
        self.success_rate_history = deque(maxlen=50)

    def update(self, success_rate):
        self.success_rate_history.append(float(success_rate))
        history = list(self.success_rate_history)
        if len(history) < self.warmup or max(history) <= self.eps_zero:
            target_eta = 0.5 * self.base_eta
        else:
            low = np.percentile(history, self.low_percentile)
            high = np.percentile(history, self.high_percentile)
            if success_rate < low:
                target_eta = 0.5 * self.base_eta
            elif success_rate <= high:
                target_eta = self.base_eta
            else:
                target_eta = 2.0 * self.base_eta
        self.current_eta = self.smoothing_factor * self.current_eta + (1.0 - self.smoothing_factor) * target_eta
        return self.current_eta
