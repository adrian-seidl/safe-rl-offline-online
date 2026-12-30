# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""Base agent interface for Safe RL algorithms."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch


class BaseAgent(ABC):
    """Abstract base class for RL agents with standardized checkpointing.

    Attributes:
        device: Device on which the agent's tensors and networks reside.
        global_step: Total environment interaction steps completed by the agent.

    """

    def __init__(self, device: torch.device) -> None:
        """Initialize the base agent.

        Args:
            device: Device on which the agent's tensors and networks reside.

        """
        self.device: torch.device = device
        self.global_step: int = 0

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Return a dictionary containing all serializable agent state.

        Returns:
            Dictionary mapping state keys to serializable objects.

        """

    @abstractmethod
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore agent state from a state dictionary.

        Args:
            state_dict: Dictionary containing all serializable agent state.

        """

    def save(self, filename: str | Path) -> None:
        """Save the full agent checkpoint to disk.

        Args:
            filename: Path to save the agent checkpoint to disk.

        """
        path: Path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), str(path))

    def load(self, filename: str | Path) -> None:
        """Load the full agent checkpoint from disk onto self.device.

        Args:
            filename: Path to load the agent checkpoint from disk.

        """
        checkpoint: dict[str, Any] = torch.load(
            filename, map_location=self.device, weights_only=True
        )
        self.load_state_dict(checkpoint)
