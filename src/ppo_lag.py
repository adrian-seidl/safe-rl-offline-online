# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""PID-Lagrangian Proximal Policy Optimization (CPPO-PID / PPO-Lag) agent."""

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any, override

import torch
from torch import nn

from .configs import AgentConfig, PPOLagConfig
from .networks import ValueNetwork
from .ppo import PPO

if TYPE_CHECKING:
    from .buffers import RolloutBatch, RolloutBuffer


class PPOLag(PPO):
    """Constrained PPO agent with PID-Lagrangian dual control.

    Attributes:
        cfg: Hyperparameter configuration for PID-Lagrangian PPO.
        cost_critic: State cost-value estimation network.
        cost_critic_optimizer: Adam optimizer for the cost critic network.
        lagrangian_multiplier: Current non-negative dual penalty weight 'lambda'.

    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        device: torch.device,
        cfg: AgentConfig | None = None,
        *,
        cost_limit: float = float("inf"),
    ) -> None:
        """Initialize actor, reward critic, cost critic, and PID dual state.

        Args:
            state_dim: Dimensionality of the observation space.
            action_dim: Dimensionality of the continuous action space.
            device: PyTorch device on which models and tensors reside.
            cfg: Optional PID-Lagrangian PPO hyperparameter configuration.
            cost_limit: Episodic cost budget threshold for PID dual control.

        Raises:
            TypeError: If 'cfg' is not a 'PPOLagConfig' instance.

        """
        lag_cfg: AgentConfig = PPOLagConfig() if cfg is None else cfg
        if not isinstance(lag_cfg, PPOLagConfig):
            msg = f"Expected PPOLagConfig, got {type(lag_cfg).__name__}"
            raise TypeError(msg)
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            device=device,
            cfg=lag_cfg,
        )
        self.cfg: PPOLagConfig = lag_cfg
        self.cost_limit: float = cost_limit

        self.cost_critic: ValueNetwork = ValueNetwork(
            state_dim=state_dim, cfg=self.cfg.cost_critic
        ).to(device)
        self.cost_critic_optimizer: torch.optim.Adam = torch.optim.Adam(
            self.cost_critic.parameters(),
            lr=self.cfg.cost_lr,
            eps=self.cfg.adam_eps,
        )

        self.lagrangian_multiplier: float = max(0.0, self.cfg.lagrangian.init_lambda)
        self._integral: float = self.lagrangian_multiplier
        self._prev_cost: float | None = None

    @override
    def set_lr_progress(self, progress_remaining: float) -> None:
        """Anneal actor, reward critic and cost critic learning rates.

        Args:
            progress_remaining: Progress remaining during learning rate annealing.

        """
        super().set_lr_progress(progress_remaining)
        if not self.cfg.anneal_lr:
            return

        clamped: float = max(0.0, min(1.0, progress_remaining))
        for param_group in self.cost_critic_optimizer.param_groups:
            param_group["lr"] = self.cfg.cost_lr * clamped

    @override
    @torch.no_grad()
    def get_cost_value(self, state: torch.Tensor) -> torch.Tensor:
        """Evaluate the state cost-value function without tracking gradients.

        Args:
            state: Observation tensor.

        Returns:
            Cost-value estimate tensor.

        """
        state = state.to(device=self.device, dtype=torch.float32)
        return self.cost_critic(state)

    def update_lagrangian(self, mean_ep_cost: float, cost_limit: float) -> None:
        """Update the Lagrange multiplier via PID control on episodic cost.

        Args:
            mean_ep_cost: Mean episodic cost over completed episodes in the rollout.
            cost_limit: Target episodic cost budget threshold.

        """
        if math.isnan(mean_ep_cost):
            return

        pid = self.cfg.lagrangian
        error: float = mean_ep_cost - cost_limit

        self._integral = max(0.0, self._integral + pid.ki * error)
        if pid.max_lambda is not None:
            self._integral = min(pid.max_lambda, self._integral)

        derivative: float = (
            max(0.0, mean_ep_cost - self._prev_cost)
            if self._prev_cost is not None
            else 0.0
        )
        self._prev_cost = mean_ep_cost

        raw_lambda: float = pid.kp * error + self._integral + pid.kd * derivative
        self.lagrangian_multiplier = max(0.0, raw_lambda)
        if pid.max_lambda is not None:
            self.lagrangian_multiplier = min(pid.max_lambda, self.lagrangian_multiplier)

    @override
    def _prepare_buffer(
        self,
        buffer: RolloutBuffer,
        last_value: torch.Tensor,
        *,
        last_cost_value: torch.Tensor | None = None,
        rollout_cost: float = float("nan"),
    ) -> None:
        """Compute reward and cost GAE returns/advantages and normalize them.

        Args:
            buffer: Rollout buffer containing collected experiences and costs.
            last_value: Reward value estimate after the last rollout step.
            last_cost_value: Cost value estimate after the last rollout step.
            rollout_cost: Mean episodic cost over completed episodes in the rollout.

        Raises:
            ValueError: If 'last_cost_value' is None.

        """
        if last_cost_value is None:
            msg = "last_cost_value must be provided for PPOLag updates."
            raise ValueError(msg)

        if math.isfinite(self.cost_limit):
            self.update_lagrangian(rollout_cost, self.cost_limit)

        buffer.compute_returns_and_advantages(
            last_value, gamma=self.cfg.gamma, gae_lambda=self.cfg.gae_lambda
        )
        buffer.compute_returns_and_advantages(
            last_cost_value,
            gamma=self.cfg.cost_gamma,
            gae_lambda=self.cfg.cost_gae_lambda,
            stream="cost",
        )
        buffer.normalize_advantages(eps=self.cfg.advantage_eps, normalize_cost=True)

    @override
    def _update_minibatch(self, batch: RolloutBatch) -> dict[str, torch.Tensor]:
        """Update actor with Lagrangian-penalized advantages, plus both critics.

        Args:
            batch: Minibatch of flattened rollout transitions.

        Returns:
            Dictionary containing the updated metrics for this minibatch.

        """
        lam: torch.Tensor = torch.tensor(
            self.lagrangian_multiplier, dtype=torch.float32, device=self.device
        )
        combined_adv: torch.Tensor = (
            batch.advantages - lam * batch.cost_advantages
        ) / (1.0 + lam)

        metrics: dict[str, torch.Tensor] = super()._update_minibatch(
            replace(batch, advantages=combined_adv)
        )

        cost_value_loss: torch.Tensor = 0.5 * nn.functional.mse_loss(
            self.cost_critic(batch.states), batch.cost_returns
        )
        self._step_optimizer(
            self.cost_critic_optimizer,
            cost_value_loss,
            self.cost_critic.parameters(),
        )

        metrics["cost_value_loss"] = cost_value_loss.detach()
        metrics["lagrangian_multiplier"] = lam
        return metrics

    @override
    def state_dict(self) -> dict[str, Any]:
        """Return a dictionary containing all serializable agent and dual state.

        Returns:
            Dictionary mapping state keys to serializable objects.

        """
        state: dict[str, Any] = super().state_dict()
        state.update({
            "cost_critic": self.cost_critic.state_dict(),
            "cost_critic_optimizer": self.cost_critic_optimizer.state_dict(),
            "lagrangian_multiplier": self.lagrangian_multiplier,
            "pid_integral": self._integral,
            "pid_prev_cost": self._prev_cost,
        })
        return state

    @override
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore agent and PID dual state from a state dictionary.

        Args:
            state_dict: Dictionary containing all serializable agent state.

        """
        super().load_state_dict(state_dict)
        self.cost_critic.load_state_dict(state_dict["cost_critic"])
        self.cost_critic_optimizer.load_state_dict(state_dict["cost_critic_optimizer"])
        self.lagrangian_multiplier = float(
            state_dict.get("lagrangian_multiplier", self.cfg.lagrangian.init_lambda)
        )
        self._integral = float(
            state_dict.get("pid_integral", self.lagrangian_multiplier)
        )
        prev_cost = state_dict.get("pid_prev_cost")
        self._prev_cost = float(prev_cost) if prev_cost is not None else None
