# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""Neural network architectures for continuous-control RL."""

import torch
from torch import nn
from torch.distributions import Normal


class MLP(nn.Module):
    """MLP backbone with LayerNorm and SiLU for continuous-control RL.

    Attributes:
        net: Sequential container of orthogonal-initialized linear, LayerNorm, and
            SiLU layers.

    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: tuple[int, ...],
        hidden_std: float,
        output_std: float,
    ) -> None:
        """Initialize the MLP backbone.

        Args:
            input_dim: Dimension of the input features.
            output_dim: Dimension of the output features.
            hidden_dims: Dimension of the hidden layers.
            hidden_std: Orthogonal gain for the hidden layer weights.
            output_std: Orthogonal gain for the output layer weights.

        """
        super().__init__()
        layers: list[nn.Module] = []
        in_dim: int = input_dim

        for h_dim in hidden_dims:
            linear = nn.Linear(in_dim, h_dim)
            self._init_layer(linear, std=hidden_std)
            layers.extend([linear, nn.LayerNorm(h_dim), nn.SiLU()])
            in_dim = h_dim

        out_layer = nn.Linear(in_dim, output_dim)
        self._init_layer(out_layer, std=output_std)
        layers.append(out_layer)

        self.net: nn.Sequential = nn.Sequential(*layers)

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
        return self.net(x)


class GaussianActor(nn.Module):
    """Diagonal Gaussian policy network.

    Attributes:
        backbone: MLP network predicting the Gaussian action mean.
        log_std: Learnable state-independent log standard deviation parameter.
        log_std_min: Lower bound for clamping log standard deviation.
        log_std_max: Upper bound for clamping log standard deviation.

    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...],
        log_std_bounds: tuple[float, float],
        init_log_std: float,
        hidden_std: float,
        output_std: float,
    ) -> None:
        """Initialize the diagonal Gaussian policy network.

        Args:
            state_dim: Dimension of the input features.
            action_dim: Dimension of the action space.
            hidden_dims: Dimension of the hidden layers.
            log_std_bounds: Log standard deviation bounds.
            init_log_std: Initial value for the learnable log standard deviation.
            hidden_std: Orthogonal gain for hidden layer weights.
            output_std: Orthogonal gain for output layer weights.

        """
        super().__init__()
        self.backbone: MLP = MLP(
            input_dim=state_dim,
            output_dim=action_dim,
            hidden_dims=hidden_dims,
            hidden_std=hidden_std,
            output_std=output_std,
        )
        self.log_std: nn.Parameter = nn.Parameter(
            torch.full((action_dim,), init_log_std)
        )
        self.log_std_min: float
        self.log_std_max: float
        self.log_std_min, self.log_std_max = log_std_bounds

    def distribution(self, state: torch.Tensor) -> Normal:
        """Construct the Gaussian distribution for a given state.

        Args:
            state: Input state tensor.

        Returns:
            Base Normal distribution over actions.

        """
        mean: torch.Tensor = self.backbone(state)
        std: torch.Tensor = torch.exp(
            torch.clamp(self.log_std, min=self.log_std_min, max=self.log_std_max)
        )
        return Normal(mean, std)

    def sample(
        self, state: torch.Tensor, *, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample an action and its log probability.

        Args:
            state: Input state tensor.
            deterministic: Whether to use the distribution mean instead of sampling.

        Returns:
            Tuple of action and its log probability.

        """
        dist: Normal = self.distribution(state)
        action: torch.Tensor = dist.mean if deterministic else dist.rsample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob

    def evaluate_actions(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log probability and entropy for given state-action pairs.

        Args:
            state: Batch of states.
            action: Batch of actions.

        Returns:
            Tuple of log probabilities and distribution entropy.

        """
        dist: Normal = self.distribution(state)
        entropy: torch.Tensor = dist.entropy().sum(dim=-1)
        log_prob = dist.log_prob(action).sum(dim=-1)
        return log_prob, entropy


class ValueNetwork(MLP):
    """State-value critic network V(s).

    Attributes:
        net: Sequential MLP backbone inherited from MLP outputting scalar values.

    """

    def __init__(
            self,
            state_dim: int,
            hidden_dims: tuple[int, ...],
            hidden_std: float,
            output_std: float
    ) -> None:
        """Initialize the state-value network.

        Args:
            state_dim: Dimension of the input features.
            hidden_dims: Dimension of the hidden layers.
            hidden_std: Orthogonal gain for hidden layer weights.
            output_std: Orthogonal gain for output layer weights.

        """
        super().__init__(
            input_dim=state_dim,
            output_dim=1,
            hidden_dims=hidden_dims,
            hidden_std=hidden_std,
            output_std=output_std,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Estimate state value V(s).

        Args:
            x: Input state tensor.

        Returns:
            Value tensor.

        """
        return super().forward(x).squeeze(-1)
