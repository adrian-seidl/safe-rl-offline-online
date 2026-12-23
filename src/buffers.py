# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""Rollout buffer for storing trajectories in Proximal Policy Optimization (PPO)."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclass(slots=True)
class Transition:
    """Dataclass for storing a single transition in the rollout buffer."""

    state: torch.Tensor
    action: torch.Tensor
    log_prob: torch.Tensor
    reward: float
    done: bool
    value: torch.Tensor


class RolloutBuffer:
    """Rollout buffer for storing trajectories."""

    def __init__(
        self,
        buffer_size: int,
        state_dim: int,
        action_dim: int,
        device: torch.device,
    ) -> None:
        """Initialize the rollout buffer.

        Args:
            buffer_size: Maximum number of transitions to store in the buffer.
            state_dim: Dimension of the state space.
            action_dim: Dimension of the action space.
            device: Device to store the buffer tensors on.

        """
        self.buffer_size: int = buffer_size
        self.device: torch.device = device
        self.ptr: int = 0

        self.states: torch.Tensor = torch.zeros((buffer_size, state_dim), device=device)
        self.actions: torch.Tensor = torch.zeros(
            (buffer_size, action_dim), device=device
        )
        self.log_probs: torch.Tensor = torch.zeros(buffer_size, device=device)
        self.rewards: torch.Tensor = torch.zeros(buffer_size, device=device)
        self.dones: torch.Tensor = torch.zeros(buffer_size, device=device)
        self.values: torch.Tensor = torch.zeros(buffer_size, device=device)

        self.advantages: torch.Tensor = torch.zeros(buffer_size, device=device)
        self.returns: torch.Tensor = torch.zeros(buffer_size, device=device)

    def add(self, transition: Transition) -> None:
        """Add a transition to the buffer.

        Args:
            transition: Transition object containing step data.

        Raises:
            IndexError: If the buffer is full and cannot accommodate more transitions.

        """
        if self.ptr >= self.buffer_size:
            msg: str = (
                f"Rollout buffer is full. Current pointer: {self.ptr}, "
                f"buffer size: {self.buffer_size}."
            )
            raise IndexError(msg)

        self.states[self.ptr] = transition.state
        self.actions[self.ptr] = transition.action
        self.log_probs[self.ptr] = transition.log_prob
        self.rewards[self.ptr] = transition.reward
        self.dones[self.ptr] = transition.done
        self.values[self.ptr] = transition.value

        self.ptr += 1

    def compute_returns_and_advantages(
        self,
        last_value: torch.Tensor,
        *,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        """Compute returns and advantages using GAE.

        Args:
            last_value: Value estimate for the last state.
            gamma: Discount factor.
            gae_lambda: GAE lambda parameter.

        """
        last_value = last_value.squeeze()
        last_advantage: torch.Tensor = torch.tensor(0.0, device=self.device)
        for step in reversed(range(self.ptr)):
            next_non_terminal: float | torch.Tensor = 1.0 - self.dones[step]
            next_value: torch.Tensor = (
                last_value if step == self.ptr - 1 else self.values[step + 1]
            )

            delta: torch.Tensor = (
                self.rewards[step]
                + gamma * next_value * next_non_terminal
                - self.values[step]
            )
            last_advantage = (
                delta + gamma * gae_lambda * next_non_terminal * last_advantage
            )
            self.advantages[step] = last_advantage

        self.returns[: self.ptr] = self.advantages[: self.ptr] + self.values[: self.ptr]

    def get_batches(
        self, minibatch_size: int
    ) -> Iterator[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ]:
        """Yield batches of transitions from the buffer.

        Args:
            minibatch_size: Size of each minibatch.

        Yields:
            Minibatches of transitions.

        """
        indices = torch.randperm(self.ptr, device=self.device)
        for start in range(0, self.ptr, minibatch_size):
            end = start + minibatch_size
            batch_idx = indices[start:end]
            yield (
                self.states[batch_idx],
                self.actions[batch_idx],
                self.log_probs[batch_idx],
                self.returns[batch_idx],
                self.advantages[batch_idx],
            )

    def reset(self) -> None:
        """Reset the buffer pointer for the next rollout."""
        self.ptr = 0
