# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""Neural network architectures for continuous-control RL."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional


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
        h_1: torch.Tensor = functional.silu(self.layer_1(x))
        h_2: torch.Tensor = functional.silu(self.layer_2(h_1))
        return self.layer_3(h_2)
