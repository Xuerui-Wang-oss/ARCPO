import torch
import torch.nn.functional as F
import os
from datetime import datetime
import numpy as np
from mpi4py import MPI
from mpi_utils.mpi_utils import sync_networks, sync_grads
from rl_modules.replay_buffer_contrastive import replay_buffer
from rl_modules.models import actor, critic
from mpi_utils.normalizer import normalizer
from her_modules.her_curriculum import her_sampler


"""
DDPG actor with a joint contrastive + TD critic and HER (MPI version).

InfoNCE trains the shared state-action/goal representation with geometric future
goals, while a TD value head trains on the commanded (possibly HER-relabeled) goal.
Maze uses valid episodic transitions and terminal masking; Fetch/Hand preserve the
existing full-horizon replay and continuing target semantics.
"""
class ddpg_agent:
    def __init__(self, args, env, env_params):

        self.args = args
        self.env = env
        self.env_params = env_params
        self.is_maze = 'Maze' in self.args.env_name

        # Ensure the goal type
        if not hasattr(args, 'goal_type'):
            self.goal_type = self._determine_goal_type(args.env_name)
        else:
            self.goal_type = args.goal_type

        # create the network
        self.actor_network = actor(env_params)
        self.critic_network = critic(env_params)
        # sync the networks across the cpus
        sync_networks(self.actor_network)
        sync_networks(self.critic_network)
        # target networks for the TD value head's 1-step bootstrap
        self.actor_target_network = actor(env_params)
        self.critic_target_network = critic(env_params)
        self.actor_target_network.load_state_dict(self.actor_network.state_dict())
        self.critic_target_network.load_state_dict(self.critic_network.state_dict())

        if self.args.cuda:
            self.actor_network.cuda()
            self.critic_network.cuda()
            self.actor_target_network.cuda()
            self.critic_target_network.cuda()

        shared_prefixes = (
            'sa_fc1.', 'sa_fc2.', 'sa_fc3.', 'sa_out.',
            'g_fc1.', 'g_fc2.', 'g_out.',
        )
        self._shared_critic_params = tuple(
            param for name, param in self.critic_network.named_parameters()
            if name.startswith(shared_prefixes)
        )

        # create the optimizer
        self.actor_optim = torch.optim.Adam(self.actor_network.parameters(), lr=self.args.lr_actor)
        self.critic_optim = torch.optim.Adam(self.critic_network.parameters(), lr=self.args.lr_critic)

        # temperature for the contrastive (InfoNCE) head: logits = <f(s,a), phi(g)> / tau
        self.critic_tau = 0.1
        # weight of the TD value-head loss (head 2) relative to the InfoNCE loss (head 1)
        self.td_weight = 1.0
        self.infonce_weight = getattr(self.args, 'infonce_weight', 1.0)
        self.detach_td_trunk = getattr(self.args, 'detach_td_trunk', False)
        self.grad_cosine_interval = getattr(self.args, 'grad_cosine_interval', 0)
        self._critic_update_count = 0
        self._grad_diagnostic_sums = np.zeros(6, dtype=np.float64)
        self._grad_diagnostic_count = 0

        # her sampler (adaptive-curriculum sampling; gamma drives the geometric future-goal positives)
        self.her_module = her_sampler(self.args.replay_strategy,
                                      self.args.replay_k,
                                      self.env.compute_reward,
                                      lambda_starter_quality=getattr(self.args, 'lambda_start', 0.1),
                                      lambda_max=getattr(self.args, 'lambda_max', 5.0),
                                      cycles_per_epoch=self.args.n_cycles,
                                      target_epochs=getattr(self.args, 'lambda_target_epochs', 150),
                                      eta_smoothing_factor=getattr(self.args, 'lambda_eta_beta', 0.7),
                                      goal_type=self.goal_type,
                                      gamma=self.args.gamma)

        # create the replay buffer
        self.buffer = replay_buffer(self.env_params, self.args.buffer_size,
                                    self.her_module.sample_her_transitions,
                                    goal_type=self.goal_type,
                                    track_episode_length=self.is_maze)

        # create the normalizer
        self.o_norm = normalizer(size=env_params['obs'], default_clip_range=self.args.clip_range)
        self.g_norm = normalizer(size=env_params['goal'], default_clip_range=self.args.clip_range)

        # create the dict for store the model
        if MPI.COMM_WORLD.Get_rank() == 0:
            if not os.path.exists(self.args.save_dir):
                os.mkdir(self.args.save_dir)
            # path to save the model
            self.model_path = os.path.join(self.args.save_dir, self.args.env_name)
            if not os.path.exists(self.model_path):
                os.mkdir(self.model_path)

    # determine the goal type
    def _determine_goal_type(self, env_name):
        if 'Fetch' in env_name:
            return 'full'
        elif 'HandManipulateEggFull-v0' in env_name:
            return 'full'
        elif 'HandManipulateBlockRotateXYZ-v0' in env_name:
            return 'rotate'
        elif 'HandManipulatePenRotate-v0' in env_name:
            return 'rotate'
        else:
            return 'full'

    # learn the agent
    def learn(self):
        """
        train the network
        """
        # Current step
        current_step = 0

        # start to collect samples
        for epoch in range(self.args.n_epochs):
            # Curriculum competence feedback is computed only from the
            # exploratory rollouts already collected for training.  Keep this
            # separate from deterministic evaluation, which is reporting-only.
            epoch_rollout_successes = []

            for _ in range(self.args.n_cycles):
                mb_obs, mb_ag, mb_g, mb_actions, mb_episode_lengths = [], [], [], [], []

                for _ in range(self.args.num_rollouts_per_mpi):
                    # reset the rollouts
                    ep_obs, ep_ag, ep_g, ep_actions = [], [], [], []
                    rollout_success = 0.0
                    episode_length = self.env_params['max_timesteps']
                    episode_ended = False
                    # reset the environment
                    observation = self.env.reset()
                    obs = observation['observation']
                    ag = observation['achieved_goal']
                    g = observation['desired_goal']

                    # start to collect samples
                    for t in range(self.env_params['max_timesteps']):
                        with torch.no_grad():
                            input_tensor = self._preproc_inputs(obs, g)
                            pi = self.actor_network(input_tensor)
                            action = self._select_actions(pi)

                        # feed the actions into the environment
                        observation_new, _, done, info = self.env.step(action)
                        obs_new = observation_new['observation']
                        ag_new = observation_new['achieved_goal']
                        step_success = float(np.max(np.asarray(
                            info.get('is_success', 0.0),
                            dtype=np.float32,
                        )))
                        rollout_success = max(
                            rollout_success,
                            float(step_success > 0.5),
                        )

                        # append rollouts
                        ep_obs.append(obs.copy())
                        ep_ag.append(ag.copy())
                        ep_g.append(g.copy())
                        ep_actions.append(action.copy())

                        # The fixed-size suffix is storage-only padding for Maze. Keep
                        # the first terminal transition, then exclude later steps.
                        if self.is_maze and done and not episode_ended:
                            episode_length = t + 1
                            episode_ended = True

                        # re-assign the observation
                        obs = obs_new
                        ag = ag_new

                    ep_obs.append(obs.copy())
                    ep_ag.append(ag.copy())
                    mb_obs.append(ep_obs)
                    mb_ag.append(ep_ag)
                    mb_g.append(ep_g)
                    mb_actions.append(ep_actions)
                    epoch_rollout_successes.append(rollout_success)
                    if self.is_maze:
                        mb_episode_lengths.append(episode_length)

                mb_obs = np.array(mb_obs)
                mb_ag = np.array(mb_ag)
                mb_g = np.array(mb_g)
                mb_actions = np.array(mb_actions)

                # store the episodes
                episode_batch = [mb_obs, mb_ag, mb_g, mb_actions]
                if self.is_maze:
                    episode_batch.append(np.asarray(mb_episode_lengths, dtype=np.int32))
                self.buffer.store_episode(episode_batch)

                # Update input data normalizer with collected episode data
                self._update_normalizer([mb_obs, mb_ag, mb_g, mb_actions])

                # Freeze lambda within this collection cycle so all gradient
                # batches use the same replay distribution.
                cycle_lambda = self.her_module.get_lambda_quality()
                for _ in range(self.args.n_batches):
                    # train the network (contrastive critic + actor)
                    self._update_network(current_step, cycle_lambda)
                    # soft-update the targets EVERY gradient step (standard DDPG cadence).
                    self._soft_update_target_network(self.actor_target_network, self.actor_network)
                    self._soft_update_target_network(self.critic_target_network, self.critic_network)

                # The replay coefficient advances exactly once per rollout-
                # collection cycle, independently of the number of batches.
                self.her_module.advance_lambda_one_cycle()

                # Update current_step
                current_step += self.args.num_rollouts_per_mpi * self.env_params['max_timesteps']

            # Aggregate the episode-level any-step success indicator across
            # all training workers. These rollouts are already part of the
            # replay/training interaction budget, so curriculum adaptation
            # introduces no additional environment interaction.
            local_success_sum = float(np.sum(epoch_rollout_successes))
            local_rollout_count = int(len(epoch_rollout_successes))
            global_success_sum = MPI.COMM_WORLD.allreduce(
                local_success_sum, op=MPI.SUM
            )
            global_rollout_count = MPI.COMM_WORLD.allreduce(
                local_rollout_count, op=MPI.SUM
            )
            if global_rollout_count <= 0:
                raise RuntimeError(
                    "cannot update the curriculum without training rollouts"
                )
            feedback_success_rate = (
                global_success_sum / global_rollout_count
            )

            # The rate used above remains attached to the progress it
            # generated; training-rollout feedback updates only subsequent
            # cycles. Deterministic evaluation is kept reporting-only.
            eta_used = self.her_module.current_eta
            eta_next = self.her_module.update_eta(feedback_success_rate)
            success_rate = self._eval_agent()

            grad_info = self._consume_gradient_diagnostics()

            if MPI.COMM_WORLD.Get_rank() == 0:
                # gain the learning rate information
                lr_info = self.her_module.get_learning_rate_info()

                eta_base = lr_info['eta_base']
                lambda_val = lr_info['lambda_quality']

                print('[{}] epoch is: {}, success rate is: {:.3f}, '
                    'feedback success rate is: {:.3f}, '
                    'lambda: {:.3f}, eta_used: {:.5f}, eta_next: {:.5f}, eta_base: {:.5f}, '
                    'infonce_weight: {:.3f}, detach_td_trunk: {}, '
                    'infonce_loss: {:.4f}, td_loss: {:.4f}, '
                    'shared_grad_cos: {:.4f}, shared_td_grad_norm: {:.4e}, '
                    'shared_nce_grad_norm: {:.4e}, weighted_nce_td_ratio: {:.4f}'.format(
                    datetime.now(), epoch, success_rate, feedback_success_rate,
                    lambda_val, eta_used, eta_next, eta_base,
                    self.infonce_weight, self.detach_td_trunk,
                    grad_info['infonce_loss'],
                    grad_info['td_loss'], grad_info['cosine'],
                    grad_info['td_norm'], grad_info['nce_norm'],
                    grad_info['weighted_nce_td_ratio']))

                torch.save([self.o_norm.mean, self.o_norm.std, self.g_norm.mean, self.g_norm.std, self.actor_network.state_dict()], \
                            self.model_path + '/model.pt')

    # pre_process the inputs
    def _preproc_inputs(self, obs, g):
        obs_norm = self.o_norm.normalize(obs)
        g_norm = self.g_norm.normalize(g)
        # concatenate the stuffs
        inputs = np.concatenate([obs_norm, g_norm])
        inputs = torch.tensor(inputs, dtype=torch.float32).unsqueeze(0)
        if self.args.cuda:
            inputs = inputs.cuda()
        return inputs

    # this function will choose action for the agent and do the exploration
    def _select_actions(self, pi):
        action = pi.cpu().numpy().squeeze()
        # add the gaussian
        action += self.args.noise_eps * self.env_params['action_max'] * np.random.randn(*action.shape)
        action = np.clip(action, -self.env_params['action_max'], self.env_params['action_max'])
        # random actions...
        random_actions = np.random.uniform(low=-self.env_params['action_max'], high=self.env_params['action_max'], \
                                            size=self.env_params['action'])
        # choose if use the random actions
        action += np.random.binomial(1, self.args.random_eps, 1)[0] * (random_actions - action)
        return action

    # update the normalizer
    def _update_normalizer(self, episode_batch):
        mb_obs, mb_ag, mb_g, mb_actions = episode_batch
        mb_obs_next = mb_obs[:, 1:, :]
        mb_ag_next = mb_ag[:, 1:, :]
        # get the number of normalization transitions
        num_transitions = mb_actions.shape[1]
        # create the new buffer to store them
        buffer_temp = {'obs': mb_obs,
                       'ag': mb_ag,
                       'g': mb_g,
                       'actions': mb_actions,
                       'obs_next': mb_obs_next,
                       'ag_next': mb_ag_next,
                       }

        sampling_func = self.her_module.sample_her_transitions

        transitions = self.buffer.sample(num_transitions, learning_step=None,
                                         sampling_func=sampling_func)

        obs, g = transitions['obs'], transitions['g']
        # pre process the obs and g
        transitions['obs'], transitions['g'] = self._preproc_og(obs, g)
        # update
        self.o_norm.update(transitions['obs'])
        self.g_norm.update(transitions['g'])
        # recompute the stats
        self.o_norm.recompute_stats()
        self.g_norm.recompute_stats()

    def _preproc_og(self, o, g):
        o = np.clip(o, -self.args.clip_obs, self.args.clip_obs)
        g = np.clip(g, -self.args.clip_obs, self.args.clip_obs)
        return o, g

    # soft update for the TD value-head target networks
    def _soft_update_target_network(self, target, source):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_((1 - self.args.polyak) * param.data + self.args.polyak * target_param.data)

    def _maybe_record_gradient_diagnostics(self, infonce_loss, td_loss):
        self._critic_update_count += 1
        interval = self.grad_cosine_interval
        if interval <= 0 or self._critic_update_count % interval != 0:
            return

        nce_grads = torch.autograd.grad(
            infonce_loss,
            self._shared_critic_params,
            retain_graph=True,
            create_graph=False,
            allow_unused=False,
        )
        if self.detach_td_trunk:
            td_grads = tuple(
                torch.zeros_like(param) for param in self._shared_critic_params
            )
        else:
            td_grads = torch.autograd.grad(
                td_loss,
                self._shared_critic_params,
                retain_graph=True,
                create_graph=False,
                allow_unused=False,
            )

        with torch.no_grad():
            dot = td_loss.new_zeros(())
            td_norm_sq = td_loss.new_zeros(())
            nce_norm_sq = td_loss.new_zeros(())
            for td_grad, nce_grad in zip(td_grads, nce_grads):
                dot += torch.sum(td_grad * nce_grad)
                td_norm_sq += torch.sum(td_grad.square())
                nce_norm_sq += torch.sum(nce_grad.square())

            local_stats = np.array([
                dot.item(),
                td_norm_sq.item(),
                nce_norm_sq.item(),
                td_loss.detach().item(),
                infonce_loss.detach().item(),
            ], dtype=np.float64)

        global_stats = np.zeros_like(local_stats)
        comm = MPI.COMM_WORLD
        comm.Allreduce(local_stats, global_stats, op=MPI.SUM)
        world_size = comm.Get_size()

        td_norm = np.sqrt(max(global_stats[1] / world_size, 0.0))
        nce_norm = np.sqrt(max(global_stats[2] / world_size, 0.0))
        denominator = np.sqrt(max(global_stats[1] * global_stats[2], 0.0))
        cosine = global_stats[0] / denominator if denominator > 0 else np.nan
        weighted_ratio = (
            self.infonce_weight * nce_norm / (self.td_weight * td_norm)
            if td_norm > 0 else np.nan
        )

        diagnostics = np.array([
            cosine,
            td_norm,
            nce_norm,
            weighted_ratio,
            global_stats[3] / world_size,
            global_stats[4] / world_size,
        ])
        self._grad_diagnostic_sums += diagnostics
        self._grad_diagnostic_count += 1

    def _consume_gradient_diagnostics(self):
        if self._grad_diagnostic_count == 0:
            averages = np.full(6, np.nan)
        else:
            averages = self._grad_diagnostic_sums / self._grad_diagnostic_count

        self._grad_diagnostic_sums.fill(0.0)
        self._grad_diagnostic_count = 0
        return {
            'cosine': averages[0],
            'td_norm': averages[1],
            'nce_norm': averages[2],
            'weighted_nce_td_ratio': averages[3],
            'td_loss': averages[4],
            'infonce_loss': averages[5],
        }

    def _compute_td_target(self, r_tensor, v_next):
        clip_return = 1 / (1 - self.args.gamma)

        if self.is_maze:
            terminal_her = (r_tensor > 0.5).to(r_tensor.dtype)
            target_v = clip_return * r_tensor + self.args.gamma * (1.0 - terminal_her) * v_next
            return torch.clamp(target_v, 0.0, clip_return)

        # Preserve the existing Fetch/Hand target calculation exactly.
        target_v = r_tensor + self.args.gamma * v_next
        return torch.clamp(target_v, -clip_return, 0)

    # update the network (contrastive critic + deterministic actor)
    def _update_network(self, current_step, lambda_val):
        learning_step = current_step / (self.args.num_rollouts_per_mpi * self.env_params['max_timesteps'])

        # adaptive-curriculum sampling (the contrastive learning now lives in the critic)
        sampling_func = self.her_module.sample_her_diversity_transitions
        transitions = self.buffer.sample(self.args.batch_size, learning_step,
                                         sampling_func=sampling_func, lambda_val=lambda_val)

        # pre-process observation, next observation, commanded goal, and the contrastive positive goal
        o = np.clip(transitions['obs'], -self.args.clip_obs, self.args.clip_obs)
        o_next = np.clip(transitions['obs_next'], -self.args.clip_obs, self.args.clip_obs)
        g = np.clip(transitions['g'], -self.args.clip_obs, self.args.clip_obs)
        g_pos = np.clip(transitions['g_pos'], -self.args.clip_obs, self.args.clip_obs)
        obs_norm = self.o_norm.normalize(o)
        obs_next_norm = self.o_norm.normalize(o_next)
        g_norm = self.g_norm.normalize(g)
        g_pos_norm = self.g_norm.normalize(g_pos)

        obs_tensor = torch.tensor(obs_norm, dtype=torch.float32)
        obs_next_tensor = torch.tensor(obs_next_norm, dtype=torch.float32)
        g_tensor = torch.tensor(g_norm, dtype=torch.float32)
        g_pos_tensor = torch.tensor(g_pos_norm, dtype=torch.float32)
        actions_tensor = torch.tensor(transitions['actions'], dtype=torch.float32)
        r_tensor = torch.tensor(transitions['r'], dtype=torch.float32).reshape(-1, 1)
        if self.args.cuda:
            obs_tensor = obs_tensor.cuda()
            obs_next_tensor = obs_next_tensor.cuda()
            g_tensor = g_tensor.cuda()
            g_pos_tensor = g_pos_tensor.cuda()
            actions_tensor = actions_tensor.cuda()
            r_tensor = r_tensor.cuda()

        # ---- head 1: contrastive (InfoNCE) loss over the BxB logit matrix; trains the shared trunk ----
        f = F.normalize(self.critic_network.sa_repr(obs_tensor, actions_tensor), dim=1)   # [B, d]
        phi_pos = F.normalize(self.critic_network.g_repr(g_pos_tensor), dim=1)            # [B, d]
        logits = torch.matmul(f, phi_pos.t()) / self.critic_tau                           # [B, B]
        labels = torch.arange(logits.shape[0], device=logits.device)
        infonce_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

        # ---- head 2: reachable-only 1-step TD on the commanded goal  ----
        with torch.no_grad():
            actions_next = self.actor_target_network(torch.cat([obs_next_tensor, g_tensor], dim=1))
            v_next = self.critic_target_network.td_value(obs_next_tensor, actions_next, g_tensor)
            target_v = self._compute_td_target(r_tensor, v_next)

        v = self.critic_network.td_value(
            obs_tensor,
            actions_tensor,
            g_tensor,
            detach_trunk=self.detach_td_trunk,
        )

        td_loss = (target_v - v).pow(2).mean()

        critic_loss = self.infonce_weight * infonce_loss + self.td_weight * td_loss

        # ---- actor loss: maximise the reward-grounded TD value V(s, mu(s,g), g) ----
        actor_inputs = torch.cat([obs_tensor, g_tensor], dim=1)
        actions_real = self.actor_network(actor_inputs)
        actor_loss = -self.critic_network.td_value(
            obs_tensor, actions_real, g_tensor, detach_trunk=False
        ).mean()
        actor_loss += self.args.action_l2 * (actions_real / self.env_params['action_max']).pow(2).mean()

        # update the actor
        self.actor_optim.zero_grad()
        actor_loss.backward()
        sync_grads(self.actor_network)
        self.actor_optim.step()
        # update the critic (InfoNCE trunk + TD value head)
        self.critic_optim.zero_grad()
        self._maybe_record_gradient_diagnostics(infonce_loss, td_loss)
        critic_loss.backward()
        sync_grads(self.critic_network)
        self.critic_optim.step()

    # do the evaluation
    def _eval_agent(self):
        total_success_rate = []
        for _ in range(self.args.n_test_rollouts):
            per_success_rate = []
            observation = self.env.reset()
            obs = observation['observation']
            g = observation['desired_goal']
            for _ in range(self.env_params['max_timesteps']):
                with torch.no_grad():
                    input_tensor = self._preproc_inputs(obs, g)
                    pi = self.actor_network(input_tensor)
                    # convert the actions
                    actions = pi.detach().cpu().numpy().squeeze()
                observation_new, _, _, info = self.env.step(actions)
                obs = observation_new['observation']
                g = observation_new['desired_goal']
                per_success_rate.append(info['is_success'])
            total_success_rate.append(per_success_rate)
        total_success_rate = np.array(total_success_rate)
        # success = "reached the goal at any point in the episode" (robust even if the success
        # flag is not sticky-after-termination); identical to last-step success when it is sticky.
        local_success_rate = np.mean(np.max(total_success_rate, axis=1))
        global_success_rate = MPI.COMM_WORLD.allreduce(local_success_rate, op=MPI.SUM)
        return global_success_rate / MPI.COMM_WORLD.Get_size()
