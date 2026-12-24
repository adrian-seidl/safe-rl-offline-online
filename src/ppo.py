# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""Proximal Policy Optimization (PPO) agent."""

import torch
from torch import nn, optim
from torch.distributions import Normal

from src.networks import MLP


class PPO:
    """Proximal Policy Optimization (PPO) algorithm implementation."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        device: torch.device,
        hidden_dim: int = 64,
        lr: float = 3e-4,
    ) -> None:
        """Initialize the PPO agent.

        Args:
            state_dim: Dimension of the state space.
            action_dim: Dimension of the action space.
            device: Device to run the networks on (CPU or GPU).
            hidden_dim: Dimension of the hidden layers in the networks.
            lr: Learning rate for the optimizer.

        """
        self.device: torch.device = device
        self.actor: MLP = MLP(
            input_dim=state_dim,
            hidden_dim=hidden_dim,
            output_dim=action_dim,
        ).to(device)
        self.log_std: nn.Parameter = nn.Parameter(
            torch.zeros(action_dim, device=device)
        )

        self.critic: MLP = MLP(
            input_dim=state_dim, hidden_dim=hidden_dim, output_dim=1, output_std=1.0
        ).to(device)

        self.actor_optimizer: optim.Adam = optim.Adam(
            [*self.actor.parameters(), self.log_std], lr=lr, eps=1e-5
        )
        self.critic_optimizer: optim.Adam = optim.Adam(
            self.critic.parameters(), lr=lr, eps=1e-5
        )

    @torch.no_grad()
    def get_action(
        self, state: torch.Tensor, *, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get an action from the policy given a state.

        Args:
            state: Current state.
            deterministic: Whether to sample an action or take the mean.

        Returns:
            Action sampled from the policy.
            Log probability of the action.
            State value estimated by the critic.

        """
        state = state.to(self.device)
        mean: torch.Tensor = self.actor(state)
        std: torch.Tensor = torch.exp(self.log_std)
        dist: Normal = Normal(mean, std)

        action: torch.Tensor = mean if deterministic else dist.sample()
        log_prob: torch.Tensor = dist.log_prob(action).sum(dim=-1)
        value: torch.Tensor = self.critic(state).squeeze(-1)
        return action, log_prob, value

    @torch.no_grad()
    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        """Get the value of a state from the critic.

        Args:
            state: Current state.

        Returns:
            Value of the state according to the critic.

        """
        state = state.to(self.device)
        return self.critic(state).squeeze(-1)
