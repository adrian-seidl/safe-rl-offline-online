# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""Proximal Policy Optimization (PPO) agent."""

from typing import TYPE_CHECKING, Any

import torch
from torch import nn, optim

from .base import BaseAgent
from .configs import AgentConfig, PPOConfig
from .networks import GaussianActor, ValueNetwork

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .buffers import RolloutBatch, RolloutBuffer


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
        cfg: AgentConfig | None = None,
        cost_limit: float = float("inf"),
    ) -> None:
        """Initialize the PPO agent.

        Args:
            state_dim: Dimension of the state space.
            action_dim: Dimension of the action space.
            device: Device to run the networks on (CPU or GPU).
            cfg: Configuration for PPO.
            cost_limit: Unused in unconstrained PPO; accepted for uniform
                agent construction.

        Raises:
            TypeError: If 'cfg' is not a 'PPOConfig' instance.

        """
        del cost_limit
        super().__init__(device)
        resolved_cfg: AgentConfig = PPOConfig() if cfg is None else cfg
        if not isinstance(resolved_cfg, PPOConfig):
            msg = f"Expected PPOConfig, got {type(resolved_cfg).__name__}"
            raise TypeError(msg)
        self.cfg: PPOConfig = resolved_cfg

        self.actor: GaussianActor = GaussianActor(
            state_dim=state_dim,
            action_dim=action_dim,
            cfg=self.cfg.actor,
        ).to(device)
        self.critic: ValueNetwork = ValueNetwork(
            state_dim=state_dim,
            cfg=self.cfg.critic,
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

    @torch.no_grad()
    def get_cost_value(self, state: torch.Tensor) -> torch.Tensor | None:
        """Return None for unconstrained PPO (overridden by constrained agents).

        Args:
            state: Current state.

        Returns:
            None for unconstrained agents.

        """
        del self, state
        return None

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

    def _prepare_buffer(
        self,
        buffer: RolloutBuffer,
        last_value: torch.Tensor,
        *,
        last_cost_value: torch.Tensor | None = None,
        rollout_cost: float = float("nan"),
    ) -> None:
        """Compute GAE returns and normalized advantages in the rollout buffer.

        Args:
            buffer: Rollout buffer containing collected experiences.
            last_value: Value estimate for the state after the last rollout step.
            last_cost_value: Unused in unconstrained PPO; used by constrained
                subclasses.
            rollout_cost: Unused in unconstrained PPO; used by constrained
                subclasses.

        """
        del last_cost_value, rollout_cost
        buffer.compute_returns_and_advantages(
            last_value, gamma=self.cfg.gamma, gae_lambda=self.cfg.gae_lambda
        )
        buffer.normalize_advantages(eps=self.cfg.advantage_eps)

    def update(
        self,
        buffer: RolloutBuffer,
        last_value: torch.Tensor,
        *,
        last_cost_value: torch.Tensor | None = None,
        rollout_cost: float = float("nan"),
    ) -> dict[str, float]:
        """Update the actor and critic networks using the collected experiences.

        Args:
            buffer: Rollout buffer containing collected experiences.
            last_value: Value estimate for the state after the last rollout step.
            last_cost_value: Optional cost-value bootstrap estimate forwarded to
                '_prepare_buffer'.
            rollout_cost: Optional mean episodic cost for the rollout forwarded to
                '_prepare_buffer'.

        Returns:
            Dictionary containing the averaged update metrics.

        """
        if buffer.ptr == 0:
            return {}

        self._prepare_buffer(
            buffer,
            last_value,
            last_cost_value=last_cost_value,
            rollout_cost=rollout_cost,
        )

        total_samples: int = int(buffer.valid[: buffer.ptr].sum().item())
        if total_samples == 0:
            return {}

        totals: dict[str, torch.Tensor] = {}
        num_updates: int = 0

        for _ in range(self.cfg.update_epochs):
            epoch_kl: torch.Tensor = torch.zeros(
                (), dtype=torch.float32, device=self.device
            )

            for batch in buffer.get_batches(minibatch_size=self.cfg.minibatch_size):
                metrics: dict[str, torch.Tensor] = self._update_minibatch(batch)
                for key, value in metrics.items():
                    if key in totals:
                        totals[key] += value
                    else:
                        totals[key] = value
                epoch_kl += metrics["approx_kl"] * batch.states.shape[0]
                num_updates += 1

            if (
                self.cfg.target_kl is not None
                and (epoch_kl / total_samples) > self.cfg.target_kl
            ):
                break

        if num_updates == 0:
            return {}

        return {key: (value / num_updates).item() for key, value in totals.items()}

    def _update_minibatch(
        self,
        batch: RolloutBatch,
    ) -> dict[str, torch.Tensor]:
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
            "policy_loss": policy_loss.detach(),
            "value_loss": value_loss.detach(),
            "entropy": entropy.detach(),
            "approx_kl": approx_kl.detach(),
            "clip_fraction": clip_fraction.detach(),
        }

    def _compute_actor_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
            min=-self.cfg.log_ratio_clip,
            max=self.cfg.log_ratio_clip,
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
            approx_kl: torch.Tensor = ((ratio - 1.0) - log_ratio).mean()
            clip_fraction: torch.Tensor = (
                ((ratio - 1.0).abs() > self.cfg.clip_epsilon).float().mean()
            )

        return (
            actor_loss,
            policy_loss.detach(),
            entropy.detach(),
            approx_kl.detach(),
            clip_fraction.detach(),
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
