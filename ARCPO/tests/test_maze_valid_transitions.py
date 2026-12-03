import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

import rl_modules.ddpg_agent_contrastive as agent_module
from arguments import get_args
from her_modules.her_curriculum import her_sampler
from rl_modules.ddpg_agent_contrastive import ddpg_agent
from rl_modules.models import actor, critic
from rl_modules.replay_buffer_contrastive import replay_buffer


def sparse_maze_reward(achieved_goal, desired_goal, _info):
    distance = np.linalg.norm(achieved_goal - desired_goal, axis=-1)
    return (distance <= 0.45).astype(np.float64)


def make_episode_batch(lengths=(2, 5), horizon=6, include_lengths=True):
    episodes = len(lengths)
    obs = np.empty((episodes, horizon + 1, 1), dtype=np.float64)
    ag = np.empty_like(obs)
    for episode_idx in range(episodes):
        for t in range(horizon + 1):
            value = episode_idx * 100 + t
            obs[episode_idx, t, 0] = value
            ag[episode_idx, t, 0] = value

    batch = {
        'obs': obs,
        'ag': ag,
        'g': np.zeros((episodes, horizon, 1), dtype=np.float64),
        'actions': np.zeros((episodes, horizon, 1), dtype=np.float64),
        'obs_next': obs[:, 1:, :],
        'ag_next': ag[:, 1:, :],
        'div': np.ones((episodes, 1), dtype=np.float64),
        'quality': np.ones((episodes, 1), dtype=np.float64),
    }
    if include_lengths:
        batch['episode_length'] = np.asarray(lengths, dtype=np.int32).reshape(-1, 1)
    return batch


class ScaledTargetSemanticsTest(unittest.TestCase):
    def setUp(self):
        self.agent = ddpg_agent.__new__(ddpg_agent)
        self.agent.args = SimpleNamespace(gamma=0.98)

    def test_maze_success_is_scaled_terminal_and_bounds_are_enforced(self):
        self.agent.is_maze = True
        reward = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
        next_value = torch.tensor([[999.0], [0.75], [-2.0], [999.0]])

        target = self.agent._compute_td_target(reward, next_value)
        scale = 1.0 / (1.0 - self.agent.args.gamma)

        torch.testing.assert_close(
            target,
            torch.tensor([[scale], [0.735], [0.0], [scale]]),
        )

    def test_fetch_target_formula_is_unchanged(self):
        self.agent.is_maze = False
        reward = torch.tensor([[-1.0], [0.0], [0.0]])
        next_value = torch.tensor([[2.0], [-60.0], [60.0]])

        target = self.agent._compute_td_target(reward, next_value)
        scale = 1.0 / (1.0 - self.agent.args.gamma)
        # Fetch rewards are -1/0, so returns lie in [-1/(1-gamma), 0] (standard HER clip_return)
        expected = torch.clamp(
            reward + self.agent.args.gamma * next_value,
            -scale,
            0.0,
        )

        torch.testing.assert_close(target, expected)


class _FakeMazeEnv:
    def __init__(self, done_step):
        self.done_step = done_step
        self.t = 0

    def reset(self):
        self.t = 0
        return self._observation(0)

    @staticmethod
    def _observation(value):
        point = np.array([float(value)])
        return {
            'observation': point.copy(),
            'achieved_goal': point.copy(),
            'desired_goal': np.array([10.0]),
        }

    def step(self, _action):
        current_t = self.t
        self.t += 1
        done = current_t >= self.done_step
        value = min(self.t, self.done_step + 1)
        return self._observation(value), float(done), done, {'is_success': float(done)}


class _CaptureBuffer:
    def __init__(self):
        self.episode_batch = None

    def store_episode(self, episode_batch):
        self.episode_batch = episode_batch


class _CaptureSchedule:
    def __init__(self, events):
        self.events = events
        self.update_eta_args = []
        self.lambda_quality = 0.1
        self.current_eta = 0.01

    def get_lambda_quality(self):
        self.events.append('read_lambda')
        return self.lambda_quality

    def advance_lambda_one_cycle(self):
        self.events.append('advance_lambda')
        self.lambda_quality += 0.1
        return self.lambda_quality

    def update_eta(self, success_rate):
        self.events.append('update_eta')
        self.update_eta_args.append(success_rate)
        return self.current_eta


class _SingleProcessComm:
    """Minimal mpi4py communicator substitute for single-process learn tests."""

    def __init__(self, rank=1):
        self.rank = rank

    def Get_rank(self):
        return self.rank

    @staticmethod
    def Get_size():
        return 1

    @staticmethod
    def allreduce(value, op=None):
        del op
        return value

    @staticmethod
    def Allreduce(send, receive, op=None):
        del op
        np.copyto(receive, send)


def _single_process_mpi(rank=1):
    return SimpleNamespace(
        COMM_WORLD=_SingleProcessComm(rank=rank),
        SUM=object(),
    )


class _ScriptedSuccessEnv:
    """Environment whose per-step training successes are fixed per rollout."""

    def __init__(self, success_sequences):
        self.success_sequences = tuple(tuple(sequence) for sequence in success_sequences)
        self.rollout_idx = -1
        self.t = 0

    def reset(self):
        self.rollout_idx += 1
        self.t = 0
        return _FakeMazeEnv._observation(0)

    def step(self, _action):
        success = self.success_sequences[self.rollout_idx][self.t]
        self.t += 1
        return (
            _FakeMazeEnv._observation(self.t),
            float(success),
            False,
            {'is_success': float(success)},
        )


class RolloutLengthTest(unittest.TestCase):
    def _collect_once(self, is_maze, done_step):
        agent = ddpg_agent.__new__(ddpg_agent)
        agent.args = SimpleNamespace(
            n_epochs=1,
            n_cycles=1,
            num_rollouts_per_mpi=1,
            n_batches=0,
        )
        agent.is_maze = is_maze
        agent.env_params = {'max_timesteps': 6}
        agent.env = _FakeMazeEnv(done_step=done_step)
        agent.buffer = _CaptureBuffer()
        agent.her_module = SimpleNamespace(
            current_eta=0.01,
            get_lambda_quality=lambda: 0.1,
            advance_lambda_one_cycle=lambda: 0.1,
            update_eta=lambda _success_rate: 0.01,
        )
        agent._grad_diagnostic_sums = np.zeros(6, dtype=np.float64)
        agent._grad_diagnostic_count = 0
        agent.actor_network = lambda _inputs: torch.zeros((1, 1))
        agent._preproc_inputs = lambda _obs, _goal: torch.zeros((1, 2))
        agent._select_actions = lambda _pi: np.zeros(1)
        agent._update_normalizer = lambda _batch: None
        agent._eval_agent = lambda: 0.0

        with mock.patch.object(agent_module, 'MPI', _single_process_mpi()):
            agent.learn()

        return agent.buffer.episode_batch

    def test_first_done_at_t4_records_length5_and_keeps_fixed_shapes(self):
        episode_batch = self._collect_once(is_maze=True, done_step=4)

        self.assertEqual(len(episode_batch), 5)
        np.testing.assert_array_equal(episode_batch[4], np.array([5], dtype=np.int32))
        self.assertEqual(episode_batch[0].shape[1], 7)
        self.assertEqual(episode_batch[1].shape[1], 7)
        self.assertEqual(episode_batch[2].shape[1], 6)
        self.assertEqual(episode_batch[3].shape[1], 6)

    def test_fetch_keeps_original_four_item_episode_batch(self):
        episode_batch = self._collect_once(is_maze=False, done_step=4)
        self.assertEqual(len(episode_batch), 4)

    def test_lambda_advances_once_per_cycle_not_per_gradient_batch(self):
        events = []
        used_lambdas = []
        agent = ddpg_agent.__new__(ddpg_agent)
        agent.args = SimpleNamespace(
            n_epochs=1,
            n_cycles=2,
            num_rollouts_per_mpi=1,
            n_batches=3,
        )
        agent.is_maze = False
        agent.env_params = {'max_timesteps': 1}
        agent.env = _FakeMazeEnv(done_step=10)
        agent.buffer = _CaptureBuffer()
        agent.her_module = _CaptureSchedule(events)
        agent._grad_diagnostic_sums = np.zeros(6, dtype=np.float64)
        agent._grad_diagnostic_count = 0
        agent.actor_network = lambda _inputs: torch.zeros((1, 1))
        agent.actor_target_network = None
        agent.critic_target_network = None
        agent.critic_network = None
        agent._preproc_inputs = lambda _obs, _goal: torch.zeros((1, 2))
        agent._select_actions = lambda _pi: np.zeros(1)
        agent._update_normalizer = lambda _batch: None
        agent._update_network = lambda _step, value: used_lambdas.append(value)
        agent._soft_update_target_network = lambda _target, _source: None
        agent._eval_agent = lambda: events.append('evaluate') or 0.0

        # Rank 1 verifies that schedule state changes are not hidden inside
        # the rank-0-only logging/checkpoint branch.
        with mock.patch.object(agent_module, 'MPI', _single_process_mpi()):
            agent.learn()

        self.assertEqual(used_lambdas, [0.1] * 3 + [0.2] * 3)
        self.assertEqual(events, [
            'read_lambda', 'advance_lambda',
            'read_lambda', 'advance_lambda',
            'update_eta', 'evaluate',
        ])

    def test_eta_uses_training_rollout_any_step_success_not_evaluation(self):
        events = []
        agent = ddpg_agent.__new__(ddpg_agent)
        agent.args = SimpleNamespace(
            n_epochs=1,
            n_cycles=2,
            num_rollouts_per_mpi=2,
            n_batches=0,
        )
        agent.is_maze = False
        agent.env_params = {'max_timesteps': 3}
        agent.env = _ScriptedSuccessEnv([
            (0, 1, 0),  # Success occurs before the final step.
            (0, 0, 0),
            (1, 0, 0),
            (0, 0, 0),
        ])
        agent.buffer = _CaptureBuffer()
        agent.her_module = _CaptureSchedule(events)
        agent._grad_diagnostic_sums = np.zeros(6, dtype=np.float64)
        agent._grad_diagnostic_count = 0
        agent.actor_network = lambda _inputs: torch.zeros((1, 1))
        agent._preproc_inputs = lambda _obs, _goal: torch.zeros((1, 2))
        agent._select_actions = lambda _pi: np.zeros(1)
        agent._update_normalizer = lambda _batch: None
        evaluation_success_rate = 0.875
        agent._eval_agent = (
            lambda: events.append('evaluate') or evaluation_success_rate
        )

        with mock.patch.object(agent_module, 'MPI', _single_process_mpi()):
            agent.learn()

        self.assertEqual(events.count('evaluate'), 1)
        self.assertEqual(agent.her_module.update_eta_args, [0.5])
        self.assertNotEqual(
            agent.her_module.update_eta_args[0],
            evaluation_success_rate,
        )


class ValidEpisodeSamplingTest(unittest.TestCase):
    def setUp(self):
        self.batch = make_episode_batch()
        self.lengths = self.batch['episode_length'].reshape(-1)
        self.sampler = her_sampler(
            replay_strategy='future',
            replay_k=4,
            reward_func=sparse_maze_reward,
            gamma=0.98,
        )

    def assert_only_valid_transitions(self, transitions):
        obs_codes = transitions['obs'][:, 0].astype(np.int64)
        episode_idxs = obs_codes // 100
        t_samples = obs_codes % 100
        self.assertTrue(np.all(t_samples < self.lengths[episode_idxs]))

    def test_plain_her_never_samples_padding(self):
        np.random.seed(11)
        transitions = self.sampler.sample_her_transitions(self.batch, 5000)
        self.assert_only_valid_transitions(transitions)

        episode_zero_fraction = np.mean(transitions['obs'][:, 0] < 100)
        self.assertAlmostEqual(episode_zero_fraction, 2.0 / 7.0, delta=0.04)

    def test_plain_her_future_goal_never_uses_padding(self):
        batch = make_episode_batch()
        batch['ag'][0, 3:, 0] = 9999.0
        batch['ag'][1, 6:, 0] = 9999.0

        np.random.seed(13)
        transitions = self.sampler.sample_her_transitions(batch, 5000)

        self.assertFalse(np.any(transitions['g'][:, 0] == 9999.0))

    def test_future_goal_endpoint_is_inclusive_without_entering_padding(self):
        t_samples = np.array([0, 4], dtype=np.int64)
        selected_lengths = np.array([1, 5], dtype=np.int64)
        near_one = np.nextafter(np.ones(2), np.zeros(2))

        with mock.patch.object(np.random, 'uniform', return_value=near_one):
            future_t = self.sampler._sample_future_timesteps(
                t_samples, selected_lengths
            )

        np.testing.assert_array_equal(future_t, np.array([1, 5]))

    def test_curriculum_her_and_infonce_future_stay_in_valid_prefix(self):
        np.random.seed(12)
        transitions = self.sampler.sample_her_diversity_transitions(
            self.batch, 5000, learning_step=0, lambda_val=1.0
        )
        self.assert_only_valid_transitions(transitions)

        obs_codes = transitions['obs'][:, 0].astype(np.int64)
        episode_idxs = obs_codes // 100
        t_samples = obs_codes % 100
        future_codes = transitions['g_pos'][:, 0].astype(np.int64)
        future_episode_idxs = future_codes // 100
        future_t = future_codes % 100

        np.testing.assert_array_equal(future_episode_idxs, episode_idxs)
        self.assertTrue(np.all(future_t > t_samples))
        self.assertTrue(np.all(future_t <= self.lengths[episode_idxs]))

    def test_replay_statistics_ignore_padded_suffix(self):
        batch = make_episode_batch()
        obs = batch['obs'].copy()
        ag = batch['ag'].copy()
        goals = batch['g'].copy()
        actions = batch['actions'].copy()
        lengths = batch['episode_length'].reshape(-1)

        ag[0, 3:, 0] = 9999.0
        ag[1, 6:, 0] = 9999.0
        goals[0, :, 0] = 2.0
        goals[1, :, 0] = 105.0

        buffer = replay_buffer(
            {'max_timesteps': 6, 'obs': 1, 'goal': 1, 'action': 1},
            buffer_size=60,
            sample_func=self.sampler.sample_her_transitions,
            track_episode_length=True,
        )
        buffer.store_episode([obs, ag, goals, actions, lengths])

        self.assertEqual(buffer.n_transitions_stored, 7)
        self.assertAlmostEqual(buffer.buffers['div'][0, 0], 2.0 / 3.0)
        self.assertAlmostEqual(buffer.buffers['quality'][0, 0], 1.0)
        self.assertAlmostEqual(buffer.buffers['quality'][1, 0], 1.0)


class FetchRegressionTest(unittest.TestCase):
    def setUp(self):
        self.sampler = her_sampler(
            replay_strategy='future',
            replay_k=4,
            reward_func=sparse_maze_reward,
            gamma=0.98,
        )
        self.old_style_batch = make_episode_batch(
            lengths=(6, 6), horizon=6, include_lengths=False
        )
        self.full_length_batch = {
            key: value.copy() for key, value in self.old_style_batch.items()
        }
        self.full_length_batch['episode_length'] = np.array([[6], [6]], dtype=np.int32)

    def _assert_common_outputs_equal(self, first, second):
        for key in first.keys() & second.keys():
            if key != 'episode_length':
                np.testing.assert_array_equal(first[key], second[key])

    def test_full_length_plain_her_preserves_outputs_and_rng_state(self):
        np.random.seed(123)
        old_output = self.sampler.sample_her_transitions(self.old_style_batch, 512)
        old_rng_tail = np.random.random(16)

        np.random.seed(123)
        new_output = self.sampler.sample_her_transitions(self.full_length_batch, 512)
        new_rng_tail = np.random.random(16)

        self._assert_common_outputs_equal(old_output, new_output)
        np.testing.assert_array_equal(old_rng_tail, new_rng_tail)

    def test_full_length_curriculum_preserves_outputs_and_rng_state(self):
        np.random.seed(456)
        old_output = self.sampler.sample_her_diversity_transitions(
            self.old_style_batch, 512, learning_step=0, lambda_val=1.0
        )
        old_rng_tail = np.random.random(16)

        np.random.seed(456)
        new_output = self.sampler.sample_her_diversity_transitions(
            self.full_length_batch, 512, learning_step=0, lambda_val=1.0
        )
        new_rng_tail = np.random.random(16)

        self._assert_common_outputs_equal(old_output, new_output)
        np.testing.assert_array_equal(old_rng_tail, new_rng_tail)

    def test_fetch_replay_keeps_original_schema(self):
        buffer = replay_buffer(
            {'max_timesteps': 6, 'obs': 1, 'goal': 1, 'action': 1},
            buffer_size=60,
            sample_func=self.sampler.sample_her_transitions,
            track_episode_length=False,
        )
        self.assertNotIn('episode_length', buffer.buffers)

        batch = self.old_style_batch
        buffer.store_episode([
            batch['obs'], batch['ag'], batch['g'], batch['actions']
        ])
        self.assertEqual(buffer.n_transitions_stored, 12)


class GradientDiagnosticsTest(unittest.TestCase):
    @staticmethod
    def _losses(network, obs, actions, goal, positive_goal, target):
        state_action = F.normalize(network.sa_repr(obs, actions), dim=1)
        positive = F.normalize(network.g_repr(positive_goal), dim=1)
        logits = torch.matmul(state_action, positive.t()) / 0.1
        labels = torch.arange(logits.shape[0])
        infonce_loss = 0.5 * (
            F.cross_entropy(logits, labels)
            + F.cross_entropy(logits.t(), labels)
        )
        value = network.td_value(obs, actions, goal, detach_trunk=False)
        td_loss = (target - value).pow(2).mean()
        return infonce_loss, td_loss

    def test_diagnostics_do_not_change_gradients_or_rng_state(self):
        torch.manual_seed(7)
        env_params = {'obs': 3, 'goal': 2, 'action': 2, 'action_max': 1.0}
        diagnostic_network = critic(env_params)
        baseline_network = critic(env_params)
        baseline_network.load_state_dict(diagnostic_network.state_dict())

        obs = torch.randn(8, 3)
        actions = torch.randn(8, 2)
        goal = torch.randn(8, 2)
        positive_goal = torch.randn(8, 2)
        target = torch.randn(8, 1)

        diagnostic_nce, diagnostic_td = self._losses(
            diagnostic_network, obs, actions, goal, positive_goal, target
        )
        baseline_nce, baseline_td = self._losses(
            baseline_network, obs, actions, goal, positive_goal, target
        )

        agent = ddpg_agent.__new__(ddpg_agent)
        agent.critic_network = diagnostic_network
        shared_prefixes = (
            'sa_fc1.', 'sa_fc2.', 'sa_fc3.', 'sa_out.',
            'g_fc1.', 'g_fc2.', 'g_out.',
        )
        agent._shared_critic_params = tuple(
            parameter for name, parameter in diagnostic_network.named_parameters()
            if name.startswith(shared_prefixes)
        )
        agent.infonce_weight = 0.1
        agent.td_weight = 1.0
        agent.detach_td_trunk = False
        agent.grad_cosine_interval = 1
        agent._critic_update_count = 0
        agent._grad_diagnostic_sums = np.zeros(6, dtype=np.float64)
        agent._grad_diagnostic_count = 0

        numpy_rng_before = np.random.get_state()
        torch_rng_before = torch.random.get_rng_state().clone()
        agent._maybe_record_gradient_diagnostics(diagnostic_nce, diagnostic_td)

        self.assertTrue(all(parameter.grad is None for parameter in diagnostic_network.parameters()))
        np.testing.assert_array_equal(numpy_rng_before[1], np.random.get_state()[1])
        torch.testing.assert_close(torch_rng_before, torch.random.get_rng_state())

        diagnostics = agent._consume_gradient_diagnostics()
        self.assertTrue(np.isfinite(diagnostics['cosine']))
        self.assertGreater(diagnostics['td_norm'], 0.0)
        self.assertGreater(diagnostics['nce_norm'], 0.0)

        (0.1 * diagnostic_nce + diagnostic_td).backward()
        (0.1 * baseline_nce + baseline_td).backward()
        for diagnostic_parameter, baseline_parameter in zip(
                diagnostic_network.parameters(), baseline_network.parameters()):
            torch.testing.assert_close(
                diagnostic_parameter.grad,
                baseline_parameter.grad,
            )

    def test_shared_parameter_set_excludes_td_only_head(self):
        network = critic({'obs': 3, 'goal': 2, 'action': 2, 'action_max': 1.0})
        shared_prefixes = (
            'sa_fc1.', 'sa_fc2.', 'sa_fc3.', 'sa_out.',
            'g_fc1.', 'g_fc2.', 'g_out.',
        )
        selected_names = [
            name for name, _parameter in network.named_parameters()
            if name.startswith(shared_prefixes)
        ]

        self.assertTrue(selected_names)
        self.assertTrue(all(not name.startswith('v_') for name in selected_names))
        self.assertEqual(len(selected_names), 14)

    def test_detached_td_has_zero_shared_gradient_and_trains_value_head(self):
        torch.manual_seed(8)
        network = critic({'obs': 3, 'goal': 2, 'action': 2, 'action_max': 1.0})
        obs = torch.randn(8, 3)
        actions = torch.randn(8, 2)
        goal = torch.randn(8, 2)
        target = torch.randn(8, 1)

        value = network.td_value(obs, actions, goal, detach_trunk=True)
        (target - value).pow(2).mean().backward()

        shared_prefixes = ('sa_', 'g_')
        shared_grads = [
            parameter.grad for name, parameter in network.named_parameters()
            if name.startswith(shared_prefixes)
        ]
        value_head_grads = [
            parameter.grad for name, parameter in network.named_parameters()
            if name.startswith('v_')
        ]
        self.assertTrue(all(gradient is None for gradient in shared_grads))
        self.assertTrue(all(gradient is not None for gradient in value_head_grads))
        self.assertGreater(
            sum(gradient.abs().sum().item() for gradient in value_head_grads),
            0.0,
        )

    def test_detached_diagnostics_report_undefined_cosine(self):
        torch.manual_seed(9)
        env_params = {'obs': 3, 'goal': 2, 'action': 2, 'action_max': 1.0}
        network = critic(env_params)
        obs = torch.randn(8, 3)
        actions = torch.randn(8, 2)
        goal = torch.randn(8, 2)
        positive_goal = torch.randn(8, 2)
        target = torch.randn(8, 1)
        infonce_loss, td_loss = self._losses(
            network, obs, actions, goal, positive_goal, target
        )
        # Recompute TD with the detached representation used by the third run.
        detached_value = network.td_value(obs, actions, goal, detach_trunk=True)
        td_loss = (target - detached_value).pow(2).mean()

        agent = ddpg_agent.__new__(ddpg_agent)
        agent.critic_network = network
        shared_prefixes = (
            'sa_fc1.', 'sa_fc2.', 'sa_fc3.', 'sa_out.',
            'g_fc1.', 'g_fc2.', 'g_out.',
        )
        agent._shared_critic_params = tuple(
            parameter for name, parameter in network.named_parameters()
            if name.startswith(shared_prefixes)
        )
        agent.infonce_weight = 1.0
        agent.td_weight = 1.0
        agent.detach_td_trunk = True
        agent.grad_cosine_interval = 1
        agent._critic_update_count = 0
        agent._grad_diagnostic_sums = np.zeros(6, dtype=np.float64)
        agent._grad_diagnostic_count = 0

        agent._maybe_record_gradient_diagnostics(infonce_loss, td_loss)
        diagnostics = agent._consume_gradient_diagnostics()

        self.assertTrue(np.isnan(diagnostics['cosine']))
        self.assertEqual(diagnostics['td_norm'], 0.0)
        self.assertGreater(diagnostics['nce_norm'], 0.0)
        self.assertTrue(np.isnan(diagnostics['weighted_nce_td_ratio']))
        self.assertTrue(all(parameter.grad is None for parameter in network.parameters()))

        (infonce_loss + td_loss).backward()
        shared_parameters = [
            parameter for name, parameter in network.named_parameters()
            if name.startswith(shared_prefixes)
        ]
        value_head_parameters = [
            parameter for name, parameter in network.named_parameters()
            if name.startswith('v_')
        ]
        self.assertTrue(all(parameter.grad is not None for parameter in shared_parameters))
        self.assertTrue(all(parameter.grad is not None for parameter in value_head_parameters))

    def test_actor_path_remains_attached_to_action_value(self):
        torch.manual_seed(10)
        env_params = {'obs': 3, 'goal': 2, 'action': 2, 'action_max': 1.0}
        policy = actor(env_params)
        network = critic(env_params)
        obs = torch.randn(8, 3)
        goal = torch.randn(8, 2)
        actions = policy(torch.cat([obs, goal], dim=1))

        actor_loss = -network.td_value(
            obs, actions, goal, detach_trunk=False
        ).mean()
        actor_loss.backward()

        actor_grad_norm = sum(
            parameter.grad.abs().sum().item()
            for parameter in policy.parameters()
            if parameter.grad is not None
        )
        self.assertGreater(actor_grad_norm, 0.0)


class InfonceArgumentTest(unittest.TestCase):
    def test_defaults_and_custom_weight(self):
        with mock.patch('sys.argv', ['train.py']):
            default_args = get_args()
        self.assertEqual(default_args.infonce_weight, 1.0)
        self.assertEqual(default_args.grad_cosine_interval, 500)
        self.assertEqual(default_args.lambda_start, 0.1)
        self.assertEqual(default_args.lambda_max, 5.0)
        self.assertEqual(default_args.lambda_target_epochs, 150)
        self.assertEqual(default_args.lambda_eta_beta, 0.7)

        with mock.patch('sys.argv', [
                'train.py', '--infonce-weight', '0.1',
                '--grad-cosine-interval', '200', '--detach-td-trunk']):
            custom_args = get_args()
        self.assertEqual(custom_args.infonce_weight, 0.1)
        self.assertEqual(custom_args.grad_cosine_interval, 200)
        self.assertTrue(custom_args.detach_td_trunk)


if __name__ == '__main__':
    unittest.main()
