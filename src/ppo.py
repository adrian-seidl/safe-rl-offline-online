# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""Proximal Policy Optimization (PPO) agent."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn, optim

from .base import BaseAgent
from .networks import GaussianActor, ValueNetwork

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .buffers import RolloutBatch, RolloutBuffer


@dataclass(frozen=True, slots=True)
class PPOConfig:
    """Configuration for PPO agent.

    hidden_dims: Width of the hidden layers for actor and critic MLPs.
    hidden_init_std: Orthogonal weight gain for hidden layers.
    actor_output_std: Orthogonal weight gain for the actor output layer.
    critic_output_std: Orthogonal weight gain for the critic output layer.
    init_log_std: Initial value for learnable action log standard deviation.
    log_std_bounds: Minimum and maximum clipping bounds for log standard deviation.
    gamma: Discount factor for future rewards.
    gae_lambda: Smoothing parameter for Generalized Advantage Estimation (GAE).
    advantage_eps: Numerical stability epsilon for advantage normalization.
    lr: Initial Adam learning rate for actor and critic optimizers.
    adam_eps: Epsilon parameter for Adam optimizers.
    anneal_lr: Whether to linearly anneal the learning rate to zero over training.
    update_epochs: Number of passes over the rollout buffer per update.
    minibatch_size: Number of transitions per gradient update minibatch.
    max_grad_norm: Maximum L2 norm for gradient clipping.
    clip_epsilon: Surrogate objective clipping threshold.
    log_ratio_clip: Symmetric clamp bound for policy log-probability ratios.
    entropy_coef: Weight of the policy entropy bonus in the actor loss.
    target_kl: Optional KL divergence threshold for early-stopping update epochs.

    """

    hidden_dims: tuple[int, ...] = (256, 256)
    hidden_init_std: float = 2**0.5
    actor_output_std: float = 0.01
    critic_output_std: float = 1.0
    init_log_std: float = -0.5
    log_std_bounds: tuple[float, float] = (-5.0, 0.0)

    gamma: float = 0.99
    gae_lambda: float = 0.95
    advantage_eps: float = 1e-8

    lr: float = 3e-4
    adam_eps: float = 1e-5
    anneal_lr: bool = True
    update_epochs: int = 10
    minibatch_size: int = 256
    max_grad_norm: float = 0.5

    clip_epsilon: float = 0.2
    log_ratio_clip: float = 20.0
    entropy_coef: float = 0.0
    target_kl: float | None = 0.03


class PPO(BaseAgent):
    """Proximal Policy Optimization (PPO) algorithm implementation.

    Attributes:
        cfg: Hyperparameter configuration for the PPO agent.
        actor: Diagonal Gaussian policy network.
        critic: State-value function network V(s).
        actor_optimizer: Adam optimizer for the actor parameters.
        critic_optimizer: Adam optimizer for the critic parameters.

    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        device: torch.device,
        cfg: PPOConfig | None = None,
    ) -> None:
        """Initialize the PPO agent.

        Args:
            state_dim: Dimension of the state space.
            action_dim: Dimension of the action space.
            device: Device to run the networks on (CPU or GPU).
            cfg: Configuration for PPO.

        """
        super().__init__(device)
        self.cfg: PPOConfig = PPOConfig() if cfg is None else cfg

        self.actor: GaussianActor = GaussianActor(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dims=self.cfg.hidden_dims,
            log_std_bounds=self.cfg.log_std_bounds,
            init_log_std=self.cfg.init_log_std,
            hidden_std=self.cfg.hidden_init_std,
            output_std=self.cfg.actor_output_std
        ).to(device)
        self.critic: ValueNetwork = ValueNetwork(
            state_dim=state_dim,
            hidden_dims=self.cfg.hidden_dims,
            hidden_std=self.cfg.hidden_init_std,
            output_std=self.cfg.critic_output_std,
        ).to(device)

        self.actor_optimizer: optim.Adam = optim.Adam(
            self.actor.parameters(), lr=self.cfg.lr, eps=self.cfg.adam_eps
        )
        self.critic_optimizer: optim.Adam = optim.Adam(
            self.critic.parameters(), lr=self.cfg.lr, eps=self.cfg.adam_eps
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
            Tuple of the sampled action, action log probability, and state value
                estimate.

        """
        state = state.to(device=self.device, dtype=torch.float32)
        action, log_prob = self.actor.sample(state, deterministic=deterministic)
        value: torch.Tensor = self.critic(state)
        return action, log_prob, value

    @torch.no_grad()
    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        """Get the value of a state from the critic.

        Args:
            state: Current state.

        Returns:
            Value of the state according to the critic.

        """
        state = state.to(device=self.device, dtype=torch.float32)
        return self.critic(state)

    def set_lr_progress(self, progress_remaining: float) -> None:
        """Linearly anneal actor and critic learning rates if enabled.

        Args:
            progress_remaining: Fraction of training remaining in [0.0, 1.0].

        """
        if not self.cfg.anneal_lr:
            return
        current_lr: float = self.cfg.lr * max(0.0, progress_remaining)
        for optimizer in (self.actor_optimizer, self.critic_optimizer):
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

    def update(
        self,
        buffer: RolloutBuffer,
        last_value: torch.Tensor,
    ) -> dict[str, float]:
        """Update the actor and critic networks using the collected experiences.

        Args:
            buffer: Rollout buffer containing collected experiences.
            last_value: Value estimate for the state after the last rollout step.

        Returns:
            Dictionary containing the updated metrics.

        """
        if buffer.ptr == 0:
            return {}

        buffer.compute_returns_and_advantages(
            last_value, gamma=self.cfg.gamma, gae_lambda=self.cfg.gae_lambda
        )
        buffer.normalize_advantages(eps=self.cfg.advantage_eps)

        total_samples: int = int(buffer.valid[: buffer.ptr].sum().item())
        if total_samples == 0:
            return {}

        totals: dict[str, float] = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
        }
        num_updates: int = 0

        for _ in range(self.cfg.update_epochs):
            epoch_kl: float = 0.0

            for batch in buffer.get_batches(minibatch_size=self.cfg.minibatch_size):
                metrics: dict[str, float] = self._update_minibatch(batch)
                for key, value in metrics.items():
                    totals[key] += value
                epoch_kl += metrics["approx_kl"] * batch.states.shape[0]
                num_updates += 1

            if (
                self.cfg.target_kl is not None
                and (epoch_kl / total_samples) > self.cfg.target_kl
            ):
                break

        if num_updates == 0:
            return {}

        return {key: value / num_updates for key, value in totals.items()}

    def _update_minibatch(
        self,
        batch: RolloutBatch,
    ) -> dict[str, float]:
        """Update the actor and critic networks using a minibatch of experiences.

        Args:
            batch: Tuple containing states, actions, old log probabilities,
                advantages, and returns.

        Returns:
            Dictionary containing the updated metrics for this minibatch.

        """
        actor_loss, policy_loss, entropy, approx_kl, clip_fraction = (
            self._compute_actor_loss(
                batch.states, batch.actions, batch.log_probs, batch.advantages
            )
        )
        self._step_optimizer(
            self.actor_optimizer,
            actor_loss,
            self.actor.parameters(),
        )
        value_loss: torch.Tensor = self._compute_critic_loss(
            batch.states, batch.returns
        )
        self._step_optimizer(
            self.critic_optimizer,
            value_loss,
            self.critic.parameters(),
        )

        return {
            "policy_loss": policy_loss,
            "value_loss": value_loss.item(),
            "entropy": entropy,
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
        }

    def _compute_actor_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
    ) -> tuple[torch.Tensor, float, float, float, float]:
        """Compute the actor loss using PPO's clipped objective.

        Args:
            states: Batch of states.
            actions: Batch of actions taken.
            old_log_probs: Log probabilities of the actions under the old policy.
            advantages: Advantage estimates for the actions.


        Returns:
            Tuple of actor loss, policy loss, entropy, approximate KL and clip fraction.

        """
        new_log_probs, entropy_per_sample = self.actor.evaluate_actions(states, actions)
        entropy: torch.Tensor = entropy_per_sample.mean()

        log_ratio: torch.Tensor = torch.clamp(
            new_log_probs - old_log_probs,
            min=-self.cfg.log_ratio_clip, max=self.cfg.log_ratio_clip,
        )
        ratio: torch.Tensor = torch.exp(log_ratio)
        surrogate_1: torch.Tensor = ratio * advantages
        surrogate_2: torch.Tensor = (
            torch.clamp(
                ratio,
                min=1.0 - self.cfg.clip_epsilon,
                max=1.0 + self.cfg.clip_epsilon,
            )
            * advantages
        )
        policy_loss: torch.Tensor = -torch.min(surrogate_1, surrogate_2).mean()
        actor_loss: torch.Tensor = policy_loss - self.cfg.entropy_coef * entropy

        with torch.no_grad():
            approx_kl: float = ((ratio - 1.0) - log_ratio).mean().item()
            clip_fraction: float = (
                ((ratio - 1.0).abs() > self.cfg.clip_epsilon).float().mean().item()
            )

        return (
            actor_loss,
            policy_loss.item(),
            entropy.item(),
            approx_kl,
            clip_fraction,
        )

    def _compute_critic_loss(
        self, states: torch.Tensor, returns: torch.Tensor
    ) -> torch.Tensor:
        """Compute the value function MSE loss.

        Args:
            states: Batch of states.
            returns: Batch of returns.

        Returns:
            Returns the MSE loss.

        """
        return 0.5 * nn.functional.mse_loss(self.critic(states), returns)

    def _step_optimizer(
        self,
        optimizer: optim.Optimizer,
        loss: torch.Tensor,
        parameters: Iterable[nn.Parameter],
    ) -> None:
        """Backpropagate loss, clip gradients, and step the optimizer.

        Args:
            optimizer: Optimizer object.
            loss: Loss function.
            parameters: List of nn.Parameters objects.

        """
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, max_norm=self.cfg.max_grad_norm)
        optimizer.step()

    def state_dict(self) -> dict[str, Any]:
        """Return a dictionary containing all serializable agent state.

        Returns:
            Dictionary mapping state keys to serializable objects.

        """
        return {
            "global_step": self.global_step,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore agent state from a state dictionary.

        Args:
            state_dict: Dictionary containing all serializable agent state.

        """
        self.global_step = int(state_dict.get("global_step", 0))
        self.actor.load_state_dict(state_dict["actor"])
        self.critic.load_state_dict(state_dict["critic"])
        self.actor_optimizer.load_state_dict(state_dict["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state_dict["critic_optimizer"])
