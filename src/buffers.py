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

    Attributes:
        state: The state at the current time step.
        action: The action taken at the current time step.
        log_prob: The log probability of the action taken.
        reward: The reward received after taking the action.
        terminated: Boolean tensor indicating true environment termination.
        truncated: Boolean tensor indicating episode truncation (e.g., time limit).
        value: The value estimate of the state.
        final_value: Optional value estimate of the pre-reset next state for
            truncated steps.
        valid: Optional boolean tensor indicating valid environment steps (False for
            NEXT_STEP autoreset transitions).
        cost: Optional step cost received after taking the action.
        cost_value: Optional cost-value estimate of the pre-reset next state
            for truncated steps.

    """

    state: torch.Tensor
    action: torch.Tensor
    log_prob: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    value: torch.Tensor
    final_value: torch.Tensor | None = None
    valid: torch.Tensor | None = None
    cost: torch.Tensor | None = None
    cost_value: torch.Tensor | None = None
    final_cost_value: torch.Tensor | None = None


@dataclass(slots=True)
class RolloutBatch:
    """Minibatch of flattened rollout transitions.

    Attributes:
        states: Batch of observations.
        actions: Batch of actions.
        log_probs: Batch of action log probabilities.
        advantages: Batch of GAE advantage estimates.
        returns: Batch of returns.

    """

    states: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    cost_advantages: torch.Tensor
    cost_returns: torch.Tensor


class RolloutBuffer:
    """Rollout buffer for storing trajectories.

    Attributes:
        buffer_size: Maximum number of steps per environment stored in the buffer.
        state_dim: Dimension of the observation space.
        action_dim: Dimension of the action space.
        num_envs: Number of parallel vectorized environments.
        device: PyTorch device storing the buffer tensors.
        ptr: Current write pointer into the rollout buffer.
        states: Stored observations.
        actions: Stored actions.
        log_probs: Stored action log probabilities.
        rewards: Stored rewards.
        terminated: Stored termination flags.
        truncated: Stored truncation flags.
        values: Stored state-value estimates.
        final_values: Stored pre-reset next-state value estimates for truncated steps.
        valid: Boolean mask of valid transitions (False on NEXT_STEP autoreset steps).
        advantages: Computed GAE advantage estimates.
        returns: Computed target returns.

    """

    def __init__(
        self,
        buffer_size: int,
        state_dim: int,
        action_dim: int,
        device: torch.device,
        num_envs: int,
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
        self.state_dim: int = state_dim
        self.action_dim: int = action_dim
        self.num_envs: int = num_envs
        self.device: torch.device = device
        self.ptr: int = 0

        self.states: torch.Tensor = torch.zeros(
            (buffer_size, num_envs, state_dim), dtype=torch.float32, device=device
        )
        self.actions: torch.Tensor = torch.zeros(
            (buffer_size, num_envs, action_dim), dtype=torch.float32, device=device
        )
        self.log_probs: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.float32, device=device
        )
        self.rewards: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.float32, device=device
        )
        self.terminated: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.bool, device=device
        )
        self.truncated: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.bool, device=device
        )
        self.values: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.float32, device=device
        )
        self.final_values: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.float32, device=device
        )
        self.valid: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.bool, device=device
        )

        self.advantages: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.float32, device=device
        )
        self.returns: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.float32, device=device
        )

        self.costs: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.float32, device=device
        )
        self.cost_values: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.float32, device=device
        )
        self.final_cost_values: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.float32, device=device
        )
        self.cost_advantages: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.float32, device=device
        )
        self.cost_returns: torch.Tensor = torch.zeros(
            (buffer_size, num_envs), dtype=torch.float32, device=device
        )

    @property
    def is_full(self) -> bool:
        """True if the buffer has reached capacity.

        Returns:
            True if the buffer has reached capacity; otherwise False.

        """
        return self.ptr >= self.buffer_size

    def _prepare_tensor(
        self,
        tensor: torch.Tensor,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Detach, move to buffer device, cast dtype, and reshape a tensor.

        Args:
            tensor: Input tensor to prepare.
            shape: Target shape for the tensor.
            dtype: Target data type for the tensor.

        Returns:
            Detached, reshaped tensor on the buffer device with the target dtype.

        """
        return tensor.detach().to(self.device, dtype=dtype).reshape(shape)

    def add(self, transition: Transition) -> None:
        """Add a transition to the buffer.

        Args:
            transition: Transition object containing step data.

        Raises:
            IndexError: If the buffer is full and cannot accommodate more transitions.

        """
        if self.is_full:
            msg: str = (
                f"Rollout buffer is full. Current pointer: {self.ptr}, "
                f"buffer size: {self.buffer_size}."
            )
            raise IndexError(msg)

        env_shape = (self.num_envs,)
        self.states[self.ptr] = self._prepare_tensor(
            transition.state, (self.num_envs, self.state_dim)
        )
        self.actions[self.ptr] = self._prepare_tensor(
            transition.action, (self.num_envs, self.action_dim)
        )
        self.log_probs[self.ptr] = self._prepare_tensor(transition.log_prob, env_shape)
        self.rewards[self.ptr] = self._prepare_tensor(transition.reward, env_shape)
        self.terminated[self.ptr] = self._prepare_tensor(
            transition.terminated, env_shape, dtype=torch.bool
        )
        self.truncated[self.ptr] = self._prepare_tensor(
            transition.truncated, env_shape, dtype=torch.bool
        )
        self.values[self.ptr] = self._prepare_tensor(transition.value, env_shape)

        if transition.final_value is not None:
            self.final_values[self.ptr] = self._prepare_tensor(
                transition.final_value, env_shape
            )
        else:
            self.final_values[self.ptr].zero_()

        if transition.valid is not None:
            self.valid[self.ptr] = self._prepare_tensor(
                transition.valid, env_shape, dtype=torch.bool
            )
        else:
            self.valid[self.ptr] = True

        if transition.cost is not None:
            self.costs[self.ptr] = self._prepare_tensor(transition.cost, env_shape)
        else:
            self.costs[self.ptr].zero_()

        if transition.cost_value is not None:
            self.cost_values[self.ptr] = self._prepare_tensor(
                transition.cost_value, env_shape
            )
        else:
            self.cost_values[self.ptr].zero_()

        if transition.final_cost_value is not None:
            self.final_cost_values[self.ptr] = self._prepare_tensor(
                transition.final_cost_value, env_shape
            )
        else:
            self.final_cost_values[self.ptr].zero_()

        self.ptr += 1

    def _compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        final_values: torch.Tensor,
        last_value: torch.Tensor,
        *,
        gamma: float,
        gae_lambda: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute GAE advantages and returns for a reward or cost stream.

        Args:
            rewards: Step rewards or costs tensor.
            values: State value estimates.
            final_values: Pre-reset next-state value estimates for truncated steps.
            last_value: Bootstrap value estimate for the state after the last step.
            gamma: Discount factor.
            gae_lambda: GAE smoothing parameter.

        Returns:
            Tuple of computed advantages and target returns tensor.

        """
        last_val: torch.Tensor = self._prepare_tensor(last_value, (self.num_envs,))
        last_advantage: torch.Tensor = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        advantages: torch.Tensor = torch.zeros_like(values)

        for step in reversed(range(self.ptr)):
            episode_end: torch.Tensor = torch.logical_or(
                self.terminated[step], self.truncated[step]
            ).float()
            next_non_episode_end: torch.Tensor = 1.0 - episode_end

            next_non_terminal: torch.Tensor = 1.0 - self.terminated[step].float()
            default_next_value: torch.Tensor = (
                last_val if step == self.ptr - 1 else values[step + 1]
            )
            next_value: torch.Tensor = torch.where(
                self.truncated[step],
                final_values[step],
                default_next_value,
            )
            delta: torch.Tensor = (
                rewards[step] + gamma * next_value * next_non_terminal - values[step]
            )
            last_advantage = (
                delta + gamma * gae_lambda * next_non_episode_end * last_advantage
            )
            advantages[step] = last_advantage

        returns: torch.Tensor = advantages[: self.ptr] + values[: self.ptr]
        return advantages[: self.ptr], returns

    def compute_returns_and_advantages(
        self,
        last_value: torch.Tensor,
        *,
        gamma: float,
        gae_lambda: float,
        last_cost_value: torch.Tensor | None = None,
        cost_gamma: float | None = None,
        cost_gae_lambda: float | None = None,
    ) -> None:
        """Compute returns and advantages using GAE.

        Args:
            last_value: Value estimate for the last state.
            gamma: Discount factor.
            gae_lambda: GAE lambda parameter.
            last_cost_value: Optional cost-value estimate for the last state.
            cost_gamma: Optional discount factor for costs (defaults to gamma).
            cost_gae_lambda: Optional GAE lambda for costs (defaults to gae_lambda).

        """
        if self.ptr == 0:
            return
        self.advantages[: self.ptr], self.returns[: self.ptr] = self._compute_gae(
            self.rewards,
            self.values,
            self.final_values,
            last_value,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )

        if last_cost_value is not None:
            resolved_cost_gamma: float = (
                gamma if cost_gamma is None else cost_gamma
            )
            resolved_cost_gae_lambda: float = (
                gae_lambda if cost_gae_lambda is None else cost_gae_lambda
            )
            self.cost_advantages[:self.ptr], self.cost_returns[:self.ptr] = (
                self._compute_gae(
                    self.costs,
                    self.cost_values,
                    self.final_cost_values,
                    last_cost_value,
                    gamma=resolved_cost_gamma,
                    gae_lambda=resolved_cost_gae_lambda,
                )
            )

    def normalize_advantages(
        self,
        eps: float,
        *,
        normalize_cost: bool = False,
    ) -> None:
        """Normalize stored reward advantages (and optionally center cost advantages).

        Args:
            eps: Numerical stability epsilon added to standard deviation.
            normalize_cost: Whether to zero-center stored cost advantages.

        """
        if self.ptr == 0:
            return
        valid_mask: torch.Tensor = self.valid[: self.ptr]
        advantages: torch.Tensor = self.advantages[: self.ptr][valid_mask]
        if advantages.numel() > 1:
            self.advantages[: self.ptr][valid_mask] = (
                advantages - advantages.mean()
            ) / (advantages.std() + eps)

        if normalize_cost:
            cost_adv: torch.Tensor = self.cost_advantages[: self.ptr][valid_mask]
            if cost_adv.numel() > 1:
                self.cost_advantages[: self.ptr][valid_mask] = (
                    cost_adv - cost_adv.mean()
                )

    def get_batches(self, minibatch_size: int) -> Iterator[RolloutBatch]:
        """Yield batches of transitions from the buffer.

        Args:
            minibatch_size: Size of each minibatch.

        Yields:
            Minibatches of transitions.

        Raises:
            ValueError: If minibatch_size is less than 1.

        """
        if minibatch_size <= 0:
            msg = f"minibatch_size must be positive, got {minibatch_size}."
            raise ValueError(msg)

        total_samples: int = self.ptr * self.num_envs
        valid_flat: torch.Tensor = self.valid[: self.ptr].reshape(total_samples)
        valid_indices: torch.Tensor = torch.nonzero(valid_flat).squeeze(-1)
        indices: torch.Tensor = valid_indices[
            torch.randperm(valid_indices.numel(), device=self.device)
        ]

        states: torch.Tensor = self.states[: self.ptr].reshape(
            total_samples, self.state_dim
        )
        actions: torch.Tensor = self.actions[: self.ptr].reshape(
            total_samples,
            self.action_dim,
        )
        log_probs: torch.Tensor = self.log_probs[: self.ptr].reshape(total_samples)
        advantages: torch.Tensor = self.advantages[: self.ptr].reshape(total_samples)
        returns: torch.Tensor = self.returns[: self.ptr].reshape(total_samples)
        cost_advantages: torch.Tensor = self.cost_advantages[: self.ptr].reshape(
            total_samples
        )
        cost_returns: torch.Tensor = self.cost_returns[: self.ptr].reshape(
            total_samples
        )

        for start in range(0, indices.numel(), minibatch_size):
            batch_idx: torch.Tensor = indices[start: start + minibatch_size]
            yield RolloutBatch(
                states=states[batch_idx],
                actions=actions[batch_idx],
                log_probs=log_probs[batch_idx],
                advantages=advantages[batch_idx],
                returns=returns[batch_idx],
                cost_advantages=cost_advantages[batch_idx],
                cost_returns=cost_returns[batch_idx],
            )

    def reset(self) -> None:
        """Reset the buffer pointer for the next rollout."""
        self.ptr = 0
