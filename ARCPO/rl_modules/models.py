import torch
import torch.nn as nn
import torch.nn.functional as F

"""
the input x in both networks should be [o, g], where o is the observation and g is the goal.

"""

# define the actor network
class actor(nn.Module):
    def __init__(self, env_params):
        super(actor, self).__init__()
        self.max_action = env_params['action_max']
        self.fc1 = nn.Linear(env_params['obs'] + env_params['goal'], 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.action_out = nn.Linear(256, env_params['action'])

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        actions = self.max_action * torch.tanh(self.action_out(x))

        return actions

class critic(nn.Module):
    """
    Contrastive critic for goal-conditioned RL.
    Q(s, a, g) = < f_psi(obs, a), phi_omega(g) >  (cosine similarity; temperature applied in the agent).
    f_psi encodes the state-action pair (it does NOT take the goal); phi_omega encodes the goal.
    Use sa_repr()/g_repr() to get the embeddings for the InfoNCE loss; forward() returns the scalar Q.
    """
    def __init__(self, env_params, repr_dim=64):
        super(critic, self).__init__()
        self.max_action = env_params['action_max']
        # state-action encoder f_psi(obs, a)
        self.sa_fc1 = nn.Linear(env_params['obs'] + env_params['action'], 256)
        self.sa_fc2 = nn.Linear(256, 256)
        self.sa_fc3 = nn.Linear(256, 256)
        self.sa_out = nn.Linear(256, repr_dim)
        # goal encoder phi_omega(g)
        self.g_fc1 = nn.Linear(env_params['goal'], 256)
        self.g_fc2 = nn.Linear(256, 256)
        self.g_out = nn.Linear(256, repr_dim)
        # TD value head V(o,a,g) on the shared trunk [sa_repr, g_repr] -> scalar.
        # Critic TD training can optionally detach this representation for ablations;
        # the actor path remains attached so value gradients can reach its actions.
        self.v_fc1 = nn.Linear(repr_dim * 2, 256)
        self.v_fc2 = nn.Linear(256, 256)
        self.v_out = nn.Linear(256, 1)

    def sa_repr(self, obs, actions):
        x = torch.cat([obs, actions / self.max_action], dim=1)
        x = F.relu(self.sa_fc1(x))
        x = F.relu(self.sa_fc2(x))
        x = F.relu(self.sa_fc3(x))
        return self.sa_out(x)

    def g_repr(self, g):
        y = F.relu(self.g_fc1(g))
        y = F.relu(self.g_fc2(y))
        return self.g_out(y)

    def forward(self, obs, actions, g):
        # Cosine score of HEAD 1 (the InfoNCE representation head): <f_hat, phi_hat>.
        # NOT the control value -- the actor optimizes the TD-calibrated td_value() head.
        # Unused on the train/eval path; kept only for representation diagnostics. Do not
        # mistake this for the agent's Q.
        f = F.normalize(self.sa_repr(obs, actions), dim=1)
        phi = F.normalize(self.g_repr(g), dim=1)
        return (f * phi).sum(dim=1, keepdim=True)

    def td_value(self, obs, actions, g, detach_trunk=False):
        # reward-grounded value level read off the (optionally detached) shared trunk
        sa = F.normalize(self.sa_repr(obs, actions))
        gg = F.normalize(self.g_repr(g))
        if detach_trunk:
            sa = sa.detach()
            gg = gg.detach()
        x = torch.cat([sa, gg], dim=1)
        x = F.relu(self.v_fc1(x))
        x = F.relu(self.v_fc2(x))
        return self.v_out(x)
