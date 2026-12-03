"""
Compatibility shim: wrap a modern Farama gymnasium goal-conditioned env so it
presents the legacy gym API this codebase was written against:

    reset()            -> obs (dict)                 (NOT (obs, info))
    step(a)            -> (obs, reward, done, info)   (NOT the 5-tuple)
    seed(s)            -> set seed for the next reset (no standalone seed() in gymnasium)
    env._max_episode_steps                            (from spec.max_episode_steps)
    env.compute_reward(achieved_goal, desired_goal, info)

It also:
  * normalises the success flag so info['is_success'] exists for BOTH
    AntMaze (which reports info['success']) and Hand (info['is_success']);
  * freezes the episode after `terminated` or `truncated` so storage remains
    fixed-length. Maze replay records the valid prefix and excludes the padding.
"""
import gymnasium as gym
import gymnasium_robotics

# register the robotics envs (import side-effect; the call is a harmless no-op on newer versions)
try:
    gym.register_envs(gymnasium_robotics)
except Exception:
    pass


class OldGymCompat:
    def __init__(self, env, seed=None):
        self.env = env
        self._seed = seed
        self._max_episode_steps = env.spec.max_episode_steps
        self._frozen = False
        self._last_obs = None
        self._last_reward = 0.0
        self._last_info = None

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def observation_space(self):
        return self.env.observation_space

    def seed(self, seed):
        # gymnasium seeds through reset(seed=...); store it for the next reset
        self._seed = seed

    def _wrap_info(self, info):
        info = dict(info)
        if 'is_success' in info:
            info['is_success'] = float(info['is_success'])
        else:
            info['is_success'] = float(info.get('success', 0.0))
        return info

    def reset(self):
        obs, info = self.env.reset(seed=self._seed)
        self._seed = None  # only seed the first reset; later resets advance the RNG
        self._frozen = False
        self._last_obs = obs
        self._last_info = self._wrap_info(info)
        return obs

    def step(self, action):
        if self._frozen:
            # episode already ended: hold the terminal state so the rollout stays fixed-length
            return self._last_obs, self._last_reward, True, self._last_info
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = self._wrap_info(info)
        done = bool(terminated or truncated)
        self._last_obs, self._last_reward, self._last_info = obs, reward, info
        # freeze on ANY episode end (terminated or truncated) so trajectories stay fixed-length
        if done:
            self._frozen = True
        return obs, reward, done, info

    def compute_reward(self, achieved_goal, desired_goal, info):
        return self.env.unwrapped.compute_reward(achieved_goal, desired_goal, info)

    def close(self):
        return self.env.close()


def make_compat_env(env_name, seed=None, **make_kwargs):
    # Maze envs (AntMaze, PointMaze): episodic single-goal HER -> sparse reward + terminate on reaching
    # the goal (continuing_task=False), so each episode has ONE fixed goal and a clean success metric.
    # Without this, mazes default to continuing_task=True (goal is resampled mid-episode), which makes
    # the stored goal mismatch the env's goal and makes the "success rate" ill-defined.
    if 'Maze' in env_name:
        if make_kwargs.get('reward_type', 'sparse') != 'sparse':
            raise ValueError(
                'Maze terminal targets require reward_type="sparse" '
                '(failure=0, success=1).'
            )
        if make_kwargs.get('continuing_task', False):
            raise ValueError(
                'Maze terminal targets require continuing_task=False.'
            )
        make_kwargs['reward_type'] = 'sparse'
        make_kwargs['continuing_task'] = False
    env = gym.make(env_name, **make_kwargs)
    return OldGymCompat(env, seed=seed)
