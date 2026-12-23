# Copyright (c) 2026 Adrian Seidl
"""Neural network architectures for continuous-control RL."""

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional

if TYPE_CHECKING:
    from pathlib import Path


class Actor(nn.Module):
    """Actor network for continuous action spaces."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float,
        hidden_dim: int = 128,
    ) -> None:
        """Initialize the Actor network.

        Args:
            state_dim: Dimension of the state space.
            action_dim: Dimension of the action space.
            max_action: Maximum value of the actions.
            hidden_dim: Dimension of the hidden layers.

        """
        super().__init__()
        self.layer_1: nn.Linear = nn.Linear(
            in_features=state_dim, out_features=hidden_dim
        )
        self.layer_2: nn.Linear = nn.Linear(
            in_features=hidden_dim, out_features=hidden_dim
        )
        self.layer_3: nn.Linear = nn.Linear(
            in_features=hidden_dim, out_features=action_dim
        )
        self.max_action: float = max_action

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Actor network.

        Args:
            x: Input tensor of shape (batch_size, state_dim)

        Returns:
            Scaled action tensor of shape (batch_size, action_dim)
            with values in the range [-max_action, max_action]

        """
        h_1: torch.Tensor = functional.silu(self.layer_1(x))
        h_2: torch.Tensor = functional.silu(self.layer_2(h_1))
        return torch.tanh(self.layer_3(h_2)) * self.max_action

    def save(self, filename: str | Path) -> None:
        """Save the model parameters to a file.

        Args:
            filename: Path to the file where the model parameters will be saved.

        """
        torch.save(self.state_dict(), filename)

    def load(
        self,
        filename: str | Path,
        map_location: torch.device | None = None,
    ) -> None:
        """Load the model parameters from a file.

        Args:
            filename: Path to the file containing the saved model parameters.
            map_location: Device to map the loaded parameters to.

        """
        target_device: torch.device = (
            next(self.parameters()).device if map_location is None else map_location
        )
        state_dict: dict[str, torch.Tensor] = torch.load(
            filename, map_location=target_device, weights_only=True
        )
        self.load_state_dict(state_dict)


class Critic(nn.Module):
    """Critic network for estimating the value of state-action pairs."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        """Initialize the Critic network.

        Args:
            state_dim: Dimension of the state space.
            action_dim: Dimension of the action space.
            hidden_dim: Dimension of the hidden layers.

        """
        super().__init__()
        self.layer_1: nn.Linear = nn.Linear(
            in_features=state_dim + action_dim, out_features=hidden_dim
        )
        self.layer_2: nn.Linear = nn.Linear(
            in_features=hidden_dim, out_features=hidden_dim
        )
        self.layer_3: nn.Linear = nn.Linear(in_features=hidden_dim, out_features=1)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Critic network.

        Args:
            s: Input tensor of shape (batch_size, state_dim)
            a: Input tensor of shape (batch_size, action_dim)

        Returns:
            Estimated Q-value tensor of shape (batch_size, 1)
            for the given state-action pairs.

        """
        x: torch.Tensor = torch.cat((s, a), dim=1)
        h_1: torch.Tensor = functional.silu(self.layer_1(x))
        h_2: torch.Tensor = functional.silu(self.layer_2(h_1))
        return self.layer_3(h_2)

    def save(self, filename: str | Path) -> None:
        """Save the model parameters to a file.

        Args:
            filename: Path to the file where the model parameters will be saved.

        """
        torch.save(self.state_dict(), filename)

    def load(
        self, filename: str | Path, map_location: torch.device | None = None
    ) -> None:
        """Load the model parameters from a file.

        Args:
            filename: Path to the file containing the saved model parameters.
            map_location: Device to map the loaded parameters to.

        """
        target_device: torch.device = (
            next(self.parameters()).device if map_location is None else map_location
        )
        state_dict: dict[str, torch.Tensor] = torch.load(
            filename, map_location=target_device, weights_only=True
        )
        self.load_state_dict(state_dict)
