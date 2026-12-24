# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""Rollout buffer for storing trajectories in Proximal Policy Optimization (PPO)."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclass(slots=True)
class Transition:
    """Dataclass for storing a single transition in the rollout buffer.

    Args:
        state: The state at the current time step.
        action: The action taken at the current time step.
        log_prob: The log probability of the action taken.
        reward: The reward received after taking the action.
        done: A boolean indicating whether the episode has terminated.
        value: The value estimate of the state.

    """

    state: torch.Tensor
    action: torch.Tensor
    log_prob: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    value: torch.Tensor


class RolloutBuffer:
    """Rollout buffer for storing trajectories."""

    def __init__(
        self,
        buffer_size: int,
        state_dim: int,
        action_dim: int,
        device: torch.device,
        num_envs: int = 1,
    ) -> None:
        """Initialize the rollout buffer.

        Args:
            buffer_size: Maximum number of transitions to store in the buffer.
            state_dim: Dimension of the state space.
            action_dim: Dimension of the action space.
            device: Device to store the buffer tensors on.
            num_envs: Number of parallel environments.

        """
        self.buffer_size: int = buffer_size
        self.num_envs: int = num_envs
        self.device: torch.device = device
        self.ptr: int = 0

        self.states: torch.Tensor = torch.zeros(
            (buffer_size, num_envs, state_dim), device=device
        )
        self.actions: torch.Tensor = torch.zeros(
            (buffer_size, num_envs, action_dim), device=device
        )
        self.log_probs: torch.Tensor = torch.zeros(buffer_size, num_envs, device=device)
        self.rewards: torch.Tensor = torch.zeros(buffer_size, num_envs, device=device)
        self.dones: torch.Tensor = torch.zeros(buffer_size, num_envs, device=device)
        self.values: torch.Tensor = torch.zeros(buffer_size, num_envs, device=device)

        self.advantages: torch.Tensor = torch.zeros(
            buffer_size, num_envs, device=device
        )
        self.returns: torch.Tensor = torch.zeros(buffer_size, num_envs, device=device)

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

        self.states[self.ptr] = transition.state.detach()
        self.actions[self.ptr] = transition.action.detach()
        self.log_probs[self.ptr] = transition.log_prob.detach()
        self.rewards[self.ptr] = transition.reward.detach()
        self.dones[self.ptr] = transition.done.detach()
        self.values[self.ptr] = transition.value.detach()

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
        if self.ptr == 0:
            return

        last_value = last_value.detach().to(self.device)
        last_advantage = torch.zeros(self.num_envs, device=self.device)
        for step in reversed(range(self.ptr)):
            next_non_terminal: torch.Tensor = 1.0 - self.dones[step]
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
        total_samples: int = self.ptr * self.num_envs
        indices: torch.Tensor = torch.randperm(total_samples, device=self.device)

        states: torch.Tensor = self.states[: self.ptr].reshape(total_samples, -1)
        actions: torch.Tensor = self.actions[: self.ptr].reshape(total_samples, -1)
        log_probs: torch.Tensor = self.log_probs[: self.ptr].reshape(total_samples)
        advantages: torch.Tensor = self.advantages[: self.ptr].reshape(total_samples)
        returns: torch.Tensor = self.returns[: self.ptr].reshape(total_samples)

        for start in range(0, total_samples, minibatch_size):
            batch_idx: torch.Tensor = indices[start : start + minibatch_size]
            yield (
                states[batch_idx],
                actions[batch_idx],
                log_probs[batch_idx],
                advantages[batch_idx],
                returns[batch_idx],
            )

    def reset(self) -> None:
        """Reset the buffer pointer for the next rollout."""
        self.ptr = 0
