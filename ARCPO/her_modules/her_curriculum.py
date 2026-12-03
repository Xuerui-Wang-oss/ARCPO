import numpy as np
import math
from rl_modules.adaptive_lr_manager import AdaptiveLearningRateManager

class her_sampler:
    def __init__(self, replay_strategy, replay_k, reward_func=None,
                 lambda_starter_quality=0.1, learning_rate=None,
                 goal_type='full', gamma=0.98, *, lambda_max=5.0,
                 cycles_per_epoch=50, target_epochs=150,
                 eta_smoothing_factor=0.7):
        self.replay_strategy = replay_strategy
        self.replay_k = replay_k

        # discount used to sample geometric (discounted) future achieved goals as contrastive positives
        if not np.isfinite(gamma) or gamma < 0.0 or gamma > 1.0:
            raise ValueError("gamma must be finite and within [0, 1]")
        self.gamma = float(gamma)

        if learning_rate is not None:
            raise ValueError(
                "learning_rate no longer defines the lambda schedule; "
                "set target_epochs instead"
            )

        # Stateful adaptive-curriculum schedule. eta is calibrated at the
        # epoch level, while lambda advances smoothly once per collection
        # cycle by exp(eta / cycles_per_epoch).
        self.lambda_starter_quality = float(lambda_starter_quality)
        self.lambda_max = float(lambda_max)
        if (isinstance(cycles_per_epoch, bool)
                or not isinstance(cycles_per_epoch, (int, np.integer))):
            raise TypeError("cycles_per_epoch must be an integer")
        if (isinstance(target_epochs, bool)
                or not isinstance(target_epochs, (int, np.integer))):
            raise TypeError("target_epochs must be an integer")
        self.cycles_per_epoch = int(cycles_per_epoch)
        self.target_epochs = int(target_epochs)

        if (not np.isfinite(self.lambda_starter_quality)
                or self.lambda_starter_quality <= 0.0):
            raise ValueError("lambda_starter_quality must be finite and positive")
        if (not np.isfinite(self.lambda_max)
                or self.lambda_max < self.lambda_starter_quality):
            raise ValueError(
                "lambda_max must be finite and no smaller than lambda_starter_quality"
            )
        if self.cycles_per_epoch <= 0:
            raise ValueError("cycles_per_epoch must be positive")
        if self.target_epochs <= 0:
            raise ValueError("target_epochs must be positive")

        self.eta_base = (
            math.log(self.lambda_max) - math.log(self.lambda_starter_quality)
        ) / self.target_epochs
        self.lambda_quality = self.lambda_starter_quality

        # Set goal_type
        self.goal_type = goal_type

        if self.replay_strategy == 'future':
            self.future_p = 1 - (1. / (1 + replay_k))
        else:
            self.future_p = 0
        self.reward_func = reward_func

        # The manager updates eta only after aggregating an epoch's
        # exploratory training-rollout outcomes.
        self.adaptive_lr_manager = AdaptiveLearningRateManager(
            base_eta=self.eta_base,
            smoothing_factor=eta_smoothing_factor,
        )

    def get_learning_rate_info(self):
        """Return adaptive growth-rate and lambda statistics for monitoring."""
        statistics = self.adaptive_lr_manager.get_statistics()
        statistics["lambda_quality"] = self.lambda_quality
        return statistics

    @property
    def current_eta(self):
        return self.adaptive_lr_manager.current_eta

    def get_lambda_quality(self):
        """Return the replay coefficient without advancing the schedule."""
        return self.lambda_quality

    def update_eta(self, success_rate):
        """Update the rate from training-rollout feedback for later cycles."""
        return self.adaptive_lr_manager.update_growth_rate(success_rate)

    def advance_lambda_one_cycle(self):
        """Advance lambda exactly once after a rollout-collection cycle."""
        cycle_log_growth = self.current_eta / self.cycles_per_epoch
        remaining_log_growth = (
            math.log(self.lambda_max) - math.log(self.lambda_quality)
        )
        if cycle_log_growth >= remaining_log_growth:
            self.lambda_quality = self.lambda_max
        else:
            self.lambda_quality *= math.exp(cycle_log_growth)
        return self.lambda_quality

    @staticmethod
    def _get_episode_lengths(episode_batch, horizon):
        """Return the valid transition count for every fixed-size episode."""
        if 'episode_length' not in episode_batch:
            return np.full(episode_batch['actions'].shape[0], horizon, dtype=np.int64)

        lengths = np.asarray(episode_batch['episode_length']).reshape(-1).astype(np.int64)
        if lengths.shape[0] != episode_batch['actions'].shape[0]:
            raise ValueError("episode_length must contain one value per episode")
        if np.any(lengths < 1) or np.any(lengths > horizon):
            raise ValueError(f"episode_length must be within [1, {horizon}]")
        return lengths

    @staticmethod
    def _sample_valid_timesteps(selected_lengths):
        """Sample t uniformly from [0, episode_length) for each selected episode."""
        if np.all(selected_lengths == selected_lengths[0]):
            return np.random.randint(int(selected_lengths[0]), size=selected_lengths.shape[0])
        return (np.random.uniform(size=selected_lengths.shape[0]) * selected_lengths).astype(np.int64)

    @staticmethod
    def _sample_future_timesteps(t_samples, selected_lengths):
        """Sample achieved-goal indices uniformly from [t+1, episode_length]."""
        future_span = selected_lengths - t_samples
        future_offset = (np.random.uniform(size=t_samples.shape[0]) * future_span).astype(np.int64)
        return t_samples + 1 + future_offset

    def _sample_truncated_geometric_offsets(self, remaining):
        """Sample k in [1, R] with probability proportional to gamma**(k-1).

        This is the discounted future-state distribution conditioned on the
        sampled offset fitting in the valid remainder of its episode.  Unlike
        sampling an unbounded geometric variable and clipping it to R, it does
        not accumulate all out-of-range probability at the terminal state.
        """
        remaining = np.asarray(remaining, dtype=np.int64).reshape(-1)
        if np.any(remaining < 1):
            raise ValueError("remaining future horizon must be at least one")

        u = np.random.uniform(size=remaining.shape[0])

        # gamma == 0 puts all probability on the immediately following state.
        if self.gamma == 0.0:
            return np.ones_like(remaining)

        # At gamma == 1 the finite geometric weights are all equal.  The
        # tolerance also avoids a poorly conditioned division for values that
        # are numerically indistinguishable from one.
        if 1.0 - self.gamma <= 1e-12:
            return (u * remaining).astype(np.int64) + 1

        # Invert F(k) = (1 - gamma**k) / (1 - gamma**R).  expm1/log1p keep
        # this stable when gamma is close to one or R is large.
        log_gamma = np.log(self.gamma)
        one_minus_gamma_r = -np.expm1(remaining * log_gamma)
        offsets = np.ceil(
            np.log1p(-u * one_minus_gamma_r) / log_gamma
        ).astype(np.int64)

        # Guard only against floating-point boundary roundoff; this is not the
        # terminal-state clipping used by the previous unbounded sampler.
        return np.clip(offsets, 1, remaining)

    def sample_her_transitions(self, episode_batch, batch_size_in_transitions, learning_step=None):
        # plain HER 'future' relabeling; used only to feed the input normalizer
        T = episode_batch['actions'].shape[1]

        # rollout_batch_size is the total number of episodes available to sample from
        rollout_batch_size = episode_batch['actions'].shape[0]
        episode_lengths = self._get_episode_lengths(episode_batch, T)

        # number of transitions to sample
        batch_size = batch_size_in_transitions

        # Select uniformly over valid transitions. Preserve the original random
        # path when every episode is full length (Fetch/Hand).
        if np.all(episode_lengths == T):
            episode_idxs = np.random.randint(0, rollout_batch_size, batch_size)
        else:
            episode_prob = episode_lengths.astype(np.float64)
            episode_prob /= episode_prob.sum()
            episode_idxs = np.random.choice(
                rollout_batch_size, size=batch_size, replace=True, p=episode_prob
            )
        selected_lengths = episode_lengths[episode_idxs]
        t_samples = self._sample_valid_timesteps(selected_lengths)

        time_keys = ['obs', 'ag', 'g', 'actions', 'obs_next', 'ag_next']

        # extract the sampled data
        transitions = {key: (episode_batch[key][episode_idxs, t_samples].copy() if key in time_keys
                    else episode_batch[key][episode_idxs].copy())
                    for key in episode_batch.keys()}

        # select which samples get their goal replaced by a future achieved goal (HER)
        her_indexes = np.where(np.random.uniform(size=batch_size) < self.future_p)

        # offset to a future time step
        future_t_all = self._sample_future_timesteps(t_samples, selected_lengths)
        future_t = future_t_all[her_indexes]

        # replace the goal with the achieved goal at that future step
        future_ag = episode_batch['ag'][episode_idxs[her_indexes], future_t]
        transitions['g'][her_indexes] = future_ag

        # recompute the reward for the (possibly relabeled) goal
        transitions['r'] = np.expand_dims(self.reward_func(transitions['ag_next'], transitions['g'], None), 1)
        transitions = {k: transitions[k].reshape(batch_size, *transitions[k].shape[1:]) for k in transitions.keys()}

        return transitions

    def dynamic_lambda(self, learning_step=None, success_rate=None):
        """Backward-compatible, read-only accessor for the current lambda.

        Historical progress must not be recomputed using the newest eta.  The
        learning_step is therefore intentionally ignored; state changes only
        via update_eta() and advance_lambda_one_cycle().
        """
        if success_rate is not None:
            raise ValueError(
                "dynamic_lambda() is read-only; call update_eta(success_rate) "
                "after aggregating the epoch's exploratory rollouts"
            )
        return self.lambda_quality

    def sample_her_diversity_transitions(self, episode_batch, batch_size_in_transitions,
                                         learning_step, lambda_val=None):
        # adaptive-curriculum sampling: weight episodes by (diversity + lambda * quality),
        # then attach an HER-relabeled goal (g) and a contrastive positive goal (g_pos) per transition.
        T = episode_batch['actions'].shape[1]

        # rollout_batch_size is the total number of trajectories
        rollout_batch_size = episode_batch['actions'].shape[0]
        episode_lengths = self._get_episode_lengths(episode_batch, T)

        # number of transitions to sample
        batch_size = batch_size_in_transitions

        # lambda trades off diversity vs quality (grows over training via the adaptive curriculum)
        if lambda_val is not None:
            lambda_quality = lambda_val  # use the provided value directly
        else:
            lambda_quality = self.lambda_quality  # read-only fallback

        # add a tiny floor so all-zero diversity/quality (e.g. AntMaze early on, or quality underflow)
        # degrades to a uniform contribution instead of producing 0/0 = NaN; eps is negligible vs
        # real div/quality values, so it does not distort the weighting when there IS signal.
        eps = 1e-8
        div = episode_batch['div'].flatten().astype(np.float64) + eps
        qual = episode_batch['quality'].flatten().astype(np.float64) + eps
        diversity_weights = div / div.sum()
        quality_weights = qual / qual.sum()

        # combined per-episode sampling weights, normalized to a probability distribution
        combined_weights = diversity_weights + lambda_quality * quality_weights
        combined_weights = combined_weights / combined_weights.sum()

        episode_idxs = np.random.choice(
            rollout_batch_size,
            size=batch_size,
            replace=True,
            p=combined_weights
        )

        # randomly select a time step t within each selected trajectory
        selected_lengths = episode_lengths[episode_idxs]
        t_samples = self._sample_valid_timesteps(selected_lengths)

        time_keys = ['obs', 'ag', 'g', 'actions', 'obs_next', 'ag_next']

        # extract the sampled data
        transitions = {
            key: (episode_batch[key][episode_idxs, t_samples].copy() if key in time_keys
                  else episode_batch[key][episode_idxs].copy())
            for key in episode_batch.keys()
        }

        # select which samples get their goal replaced by a future achieved goal (HER)
        her_indexes = np.where(np.random.uniform(size=batch_size) < self.future_p)

        # offset to a future time step
        future_t = self._sample_future_timesteps(t_samples, selected_lengths)

        episode_idxs = np.array(episode_idxs)
        selected_episode_idxs = episode_idxs[her_indexes]

        # replace the goal with the achieved goal at that future step
        future_ag = episode_batch['ag'][selected_episode_idxs, future_t[her_indexes]]
        transitions['g'][her_indexes] = future_ag

        # Contrastive positive goal: sample from the discounted future-state
        # distribution truncated and renormalized to this episode's remainder.
        remaining = selected_lengths - t_samples
        geom_offset = self._sample_truncated_geometric_offsets(remaining)
        future_t_pos = t_samples + geom_offset
        transitions['g_pos'] = episode_batch['ag'][episode_idxs, future_t_pos]

        # recompute the reward for the (possibly relabeled) goal
        transitions['r'] = np.expand_dims(self.reward_func(transitions['ag_next'], transitions['g'], None), 1)
        transitions = {k: transitions[k].reshape(batch_size, *transitions[k].shape[1:]) for k in transitions.keys()}

        return transitions
