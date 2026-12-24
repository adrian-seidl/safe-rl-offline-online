# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""Proximal Policy Optimization (PPO) agent."""

import torch
from torch import nn

from src.networks import MLP


class PPO:
    """Proximal Policy Optimization (PPO) algorithm implementation."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        device: torch.device,
        hidden_dim: int = 128,
    ) -> None:
        """Initialize the PPO agent.

        Args:
            state_dim: Dimension of the state space.
            action_dim: Dimension of the action space.
            device: Device to run the networks on (CPU or GPU).
            hidden_dim: Dimension of the hidden layers in the networks.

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
