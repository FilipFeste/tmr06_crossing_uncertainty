"""Ensemble of QR-DQN agents and the uncertainty estimates of the paper.

For K members and N quantiles, theta[k, i, a] is quantile i of the return for action a
according to member k. The ensemble acts greedily on the mean Q-value of the members,
and the estimates are computed for that action (Clements et al.):

  sigma_ale^2     = Var_i( mean_k theta[k, i] )   spread of the mean return distribution, Eq. (4)
  sigma_epi^2     = mean_i( Var_k theta[k, i] )   disagreement per quantile, averaged, Eq. (5)
  sigma_epi_eqn^2 = Var_k( mean_i theta[k, i] )   disagreement of the members' Q-values (EQN measure)

All three are returned as standard deviations, in units of the discounted return.
"""
import numpy as np
import torch as th
from sb3_contrib import QRDQN


def load_members(paths):
    return [QRDQN.load(path, device="cpu") for path in paths]


class Ensemble:
    def __init__(self, members):
        assert len(members) >= 2, "an ensemble needs at least two members"
        self.members = members

    @th.no_grad()
    def quantiles(self, obs):
        """theta with shape (K, N, number of actions) for one observation."""
        obs_tensor = th.as_tensor(obs, dtype=th.float32).unsqueeze(0)
        return np.stack([member.policy.quantile_net(obs_tensor).squeeze(0).cpu().numpy() for member in self.members], axis=0)

    def act(self, obs):
        theta = self.quantiles(obs)
        q_values = theta.mean(axis=(0, 1))
        action = int(np.argmax(q_values))
        theta_a = theta[:, :, action]  # (K, N)
        return dict(
            action=action,
            q=float(q_values[action]),
            sigma_ale=np.sqrt(float(np.var(theta_a.mean(axis=0)))),
            sigma_epi=np.sqrt(float(np.mean(np.var(theta_a, axis=0)))),
            sigma_epi_eqn=np.sqrt(float(np.var(theta_a.mean(axis=1)))),
        )
