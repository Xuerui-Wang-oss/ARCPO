import threading
import numpy as np

class replay_buffer:
    def __init__(self, env_params, buffer_size, sample_func, goal_type='full',
                 track_episode_length=False):
        self.env_params = env_params
        self.T = env_params['max_timesteps']
        self.size = buffer_size // self.T
        # memory management
        self.current_size = 0
        self.n_transitions_stored = 0
        self.sample_func = sample_func

        # Set goal type
        self.goal_type = goal_type
        self.track_episode_length = track_episode_length

        # create the buffer to store info
        self.buffers = {'obs': np.empty([self.size, self.T + 1, self.env_params['obs']]),
                        'ag': np.empty([self.size, self.T + 1, self.env_params['goal']]),
                        'g': np.empty([self.size, self.T, self.env_params['goal']]),
                        'actions': np.empty([self.size, self.T, self.env_params['action']]),
                        'div': np.empty([self.size, 1]),
                        'quality': np.empty([self.size, 1]),
                        }
        if self.track_episode_length:
            self.buffers['episode_length'] = np.empty([self.size, 1], dtype=np.int32)

        # thread lock
        self.lock = threading.Lock()

    # store the episode
    def store_episode(self, episode_batch):
        if self.track_episode_length:
            if len(episode_batch) != 5:
                raise ValueError("Maze replay requires one episode_length per episode")
            mb_obs, mb_ag, mb_g, mb_actions, mb_episode_lengths = episode_batch
            mb_episode_lengths = np.asarray(mb_episode_lengths, dtype=np.int32).reshape(-1)
        else:
            mb_obs, mb_ag, mb_g, mb_actions = episode_batch
            mb_episode_lengths = None

        batch_size = mb_obs.shape[0]
        if self.track_episode_length:
            if mb_episode_lengths.shape[0] != batch_size:
                raise ValueError("episode_length must contain one value per episode")
            if np.any(mb_episode_lengths < 1) or np.any(mb_episode_lengths > self.T):
                raise ValueError(f"episode_length must be within [1, {self.T}]")

        with self.lock:
            idxs = self._get_storage_idx(inc=batch_size)
            # store the information
            self.buffers['obs'][idxs] = mb_obs
            self.buffers['ag'][idxs] = mb_ag
            self.buffers['g'][idxs] = mb_g
            self.buffers['actions'][idxs] = mb_actions

            if self.track_episode_length:
                self.buffers['episode_length'][idxs] = mb_episode_lengths.reshape(-1, 1)
                self.buffers['div'][idxs] = self.compute_diversity(
                    mb_ag, episode_lengths=mb_episode_lengths
                ).reshape(-1, 1)
                self.buffers['quality'][idxs] = self.compute_quality(
                    mb_ag, mb_g, episode_lengths=mb_episode_lengths
                ).reshape(-1, 1)
                self.n_transitions_stored += int(np.sum(mb_episode_lengths))
            else:
                # Preserve the existing full-horizon Fetch/Hand path exactly.
                self.buffers['div'][idxs] = self.compute_diversity(mb_ag).reshape(-1, 1)
                self.buffers['quality'][idxs] = self.compute_quality(mb_ag, mb_g).reshape(-1, 1)
                self.n_transitions_stored += self.T * batch_size

    # Calculate the diversity: translation-invariant spatial spread of each trajectory's
    # achieved goals -- the mean squared distance from the trajectory's OWN centroid   
    def compute_diversity(self, trajectory_goals, clip_max=None, episode_lengths=None):
        # select the goal features (full = whole goal, rotate = quaternion part)
        if self.goal_type == 'full':
            traj = trajectory_goals
        elif self.goal_type == 'rotate':
            traj = trajectory_goals[:, :, 3:]
        else:
            raise ValueError("Invalid goal_type. Choose 'full' or 'rotate'.")

        if episode_lengths is None:
            centered = traj - traj.mean(axis=1, keepdims=True)
            diversity_scores = np.mean(np.sum(centered ** 2, axis=2), axis=1)
        else:
            lengths = np.asarray(episode_lengths, dtype=np.int32).reshape(-1)
            diversity_scores = np.empty(traj.shape[0], dtype=np.float64)
            for episode_idx, length in enumerate(lengths):
                # L transitions have L+1 valid achieved goals.
                valid_traj = traj[episode_idx, :length + 1]
                centered = valid_traj - valid_traj.mean(axis=0, keepdims=True)
                diversity_scores[episode_idx] = np.mean(
                    np.sum(centered ** 2, axis=1)
                )

        if clip_max is not None:
            diversity_scores = np.clip(diversity_scores, 0, clip_max)

        return diversity_scores

    # Calculate the quality of each trajectory: scale-free fraction of the INITIAL goal-distance closed.
    # progress = 0 -> reached the goal; = 1 -> no progress; > 1 -> moved away. Closer -> higher quality.
    def compute_quality(self, achieved_goals, desired_goals, episode_lengths=None):
        # select the goal features (full = whole goal, rotate = quaternion part)
        if self.goal_type == 'full':
            ag = achieved_goals
            goals = desired_goals
        elif self.goal_type == 'rotate':
            ag = achieved_goals[:, :, 3:]
            goals = desired_goals[:, :, 3:]
        else:
            raise ValueError("Invalid goal_type. Choose 'full' or 'rotate'.")

        if episode_lengths is None:
            g = goals[:, -1, :]
            final_ag = ag[:, -1, :]
        else:
            lengths = np.asarray(episode_lengths, dtype=np.int32).reshape(-1)
            episode_idxs = np.arange(ag.shape[0])
            g = goals[episode_idxs, lengths - 1, :]
            final_ag = ag[episode_idxs, lengths, :]

        init_dist = np.linalg.norm(ag[:, 0, :] - g, axis=1)
        final_dist = np.linalg.norm(final_ag - g, axis=1)
        progress = final_dist / (init_dist + 1e-8)
        sigma_rel = 0.5
        return np.exp(-(progress ** 2) / (2 * sigma_rel ** 2))

    # sample the data from the replay buffer
    def sample(self, batch_size, learning_step, sampling_func=None, lambda_val=None):
        temp_buffers = {}

        # Copy the stored data up to current size into a temporary dictionary
        with self.lock:
            for key in self.buffers.keys():
                temp_buffers[key] = self.buffers[key][:self.current_size]

        # Get the stored trajectory data (states, actions, goals)
        temp_buffers['obs_next'] = temp_buffers['obs'][:, 1:, :]
        temp_buffers['ag_next'] = temp_buffers['ag'][:, 1:, :]

        if sampling_func is None:
            sampling_func = self.sample_func

        if lambda_val is not None:
            transitions = sampling_func(temp_buffers, batch_size, learning_step, lambda_val)
        else:
            transitions = sampling_func(temp_buffers, batch_size, learning_step)

        return transitions

    def _get_storage_idx(self, inc=None):
        inc = inc or 1

        # Current buffer not full and has enough consecutive space for new episode
        if self.current_size + inc <= self.size:
            idx = np.arange(self.current_size, self.current_size + inc)

        # Current buffer not full, but remaining consecutive space is not enough
        elif self.current_size < self.size:
            overflow = inc - (self.size - self.current_size)
            idx_a = np.arange(self.current_size, self.size)
            idx_b = np.random.randint(0, self.current_size, overflow)
            idx = np.concatenate([idx_a, idx_b])
        else:
            idx = np.random.randint(0, self.size, inc)

        self.current_size = min(self.size, self.current_size + inc)
        if inc == 1:
            idx = idx[0]
        return idx
