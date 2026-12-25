# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""Neural network architectures for continuous-control RL."""

from pathlib import Path

import torch
from torch import nn
from torch.distributions import Normal


class BaseNetwork(nn.Module):
    """Base class for neural networks."""

    def save(self, filename: str | Path) -> None:
        """Save the model parameters to a file.

        Args:
            filename: Path to the file where the model parameters will be saved.

        """
        path: Path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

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
        self.to(target_device)


class MLP(BaseNetwork):
    """MLP backbone for actor and critic networks."""

    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int, output_std: float = 0.01
    ) -> None:
        """Initialize the MLP backbone.

        Args:
            input_dim: Dimension of the input features.
            hidden_dim: Dimension of the hidden layers.
            output_dim: Dimension of the output features.
            output_std: Orthogonal gain for the output layer weights.

        """
        super().__init__()
        self.layer_1: nn.Linear = nn.Linear(input_dim, hidden_dim)
        self.layer_2: nn.Linear = nn.Linear(hidden_dim, hidden_dim)
        self.layer_3: nn.Linear = nn.Linear(hidden_dim, output_dim)

        self._init_layer(self.layer_1, std=2**0.5)
        self._init_layer(self.layer_2, std=2**0.5)
        self._init_layer(self.layer_3, std=output_std)

    @staticmethod
    def _init_layer(layer: nn.Linear, std: float) -> None:
        """Initialize the weights and biases of a linear layer.

        Args:
            layer: The linear layer to initialize.
            std: Standard deviation for weight initialization.

        """
        nn.init.orthogonal_(layer.weight, gain=std)
        nn.init.constant_(layer.bias, val=0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the MLP.

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            Output tensor of shape (batch_size, output_dim)

        """
        h_1: torch.Tensor = nn.functional.silu(self.layer_1(x))
        h_2: torch.Tensor = nn.functional.silu(self.layer_2(h_1))
        return self.layer_3(h_2)


class GaussianActor(BaseNetwork):
    """Tanh-squashed Gaussian policy network."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        log_std_bounds: tuple[float, float] = (-20.0, 2.0),
    ) -> None:
        """Initialize the Tanh-squashed Gaussian policy network.

        Args:
            state_dim: Dimension of the input features.
            action_dim: Dimension of the action space.
            hidden_dim: Dimension of the hidden layers.
            log_std_bounds: Log standard deviation for weight initialization.

        """
        super().__init__()
        self.backbone: MLP = MLP(
            input_dim=state_dim,
            hidden_dim=hidden_dim,
            output_dim=action_dim,
        )
        self.log_std: nn.Parameter = nn.Parameter(torch.zeros(action_dim))
        self.log_std_min: float
        self.log_std_max: float
        self.log_std_min, self.log_std_max = log_std_bounds

    def _distribution(self, state: torch.Tensor) -> Normal:
        """Construct the base Gaussian distribution for a given state.

        Args:
            state: Input state tensor.

        Returns:
            Base Normal distribution over unsquashed actions.

        """
        mean: torch.Tensor = self.backbone(state)
        std: torch.Tensor = torch.exp(
            torch.clamp(self.log_std, min=self.log_std_min, max=self.log_std_max)
        )
        return Normal(mean, std)

    @staticmethod
    def _squashed_log_prob(
        dist: Normal, raw_action: torch.Tensor, squashed_action: torch.Tensor
    ) -> torch.Tensor:
        """Compute log probability of a tanh-squashed Gaussian action.

        Args:
            dist: Base Normal distribution.
            raw_action: Unsquashed action sample from the base distribution.
            squashed_action: Action after applying tanh squashing.

        Returns:
            Log probability accounting for the tanh change of variables.

        """
        log_prob: torch.Tensor = dist.log_prob(raw_action).sum(dim=-1)
        correction: torch.Tensor = torch.log(1.0 - squashed_action.pow(2) + 1e-6).sum(
            dim=-1
        )
        return log_prob - correction

    def sample(
        self, state: torch.Tensor, *, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a bounded action in [-1. 1] and its log probability.

        Args:
            state: Input state tensor.
            deterministic: Whether to sue the distribution mean instead of sampling.

        Returns:
            Tuple of squashed action and its log probability.

        """
        dist: Normal = self._distribution(state)
        raw_action: torch.Tensor = dist.mean if deterministic else dist.rsample()
        action: torch.Tensor = torch.tanh(raw_action)
        log_prob: torch.Tensor = self._squashed_log_prob(dist, raw_action, action)
        return action, log_prob

    def evaluate_actions(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log probability and base entropy for given state-action pairs.

        Args:
            state: Batch of states.
            action: Batch of squashed actions in [-1, 1].

        Returns:
            Tuple of log probabilities and base distribution entropy.

        """
        dist: Normal = self._distribution(state)
        clamped_action: torch.Tensor = torch.clamp(
            action, min=-1.0 + 1e-6, max=1.0 + 1e-6
        )
        raw_actions: torch.Tensor = torch.atanh(clamped_action)
        log_prob: torch.Tensor = self._squashed_log_prob(
            dist, raw_actions, clamped_action
        )
        entropy: torch.Tensor = dist.entropy().sum(dim=-1)
        return log_prob, entropy


class ValueNetwork(MLP):
    """State-value critic network V(s)."""

    def __init__(self, state_dim: int, hidden_dim: int = 64) -> None:
        """Initialize the state-value network.

        Args:
            state_dim: Dimension of the input features.
            hidden_dim: Dimension of the hidden layers.

        """
        super().__init__(
            input_dim=state_dim,
            hidden_dim=hidden_dim,
            output_dim=1,
            output_std=1.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Estimate state value V(s).

        Args:
            x: Input state tensor.

        Returns:
            Value tensor.

        """
        return super().forward(x).squeeze(-1)
