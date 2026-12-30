# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""Environment wrappers for bridging Gymnasium and Pytorch."""

from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

if TYPE_CHECKING:
    from gymnasium.wrappers.utils import RunningMeanStd

    from .configs import EnvConfig


class VelocityCostWrapper(gym.vector.VectorWrapper):
    """Compute step and cumulative episodic costs from forward x-velocity.

    Attributes:
        velocity_limit: Maximum allowed forward x-velocity before incurring cost.
        ep_costs: Running cumulative cost per parallel environment.

    """

    def __init__(self, env: gym.vector.VectorEnv, velocity_limit: float) -> None:
        """Initialize the Gymnasium VectorEnv wrapper.

        Args:
            env: Gymnasium vectorized environment to wrap.
            velocity_limit: Forward velocity threshold for binary cost emission.

        """
        super().__init__(env)
        self.velocity_limit: float = velocity_limit
        self.ep_costs: np.ndarray = np.zeros(env.num_envs, dtype=np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset environments and clear running episode costs.

        Args:
            seed: Optional random seed(s) for resetting the environments.
            options: Optional reset configuration dictionary.

        Returns:
            Tuple of observation tensor on self.device and info dictionary.

        """
        obs, info = self.env.reset(seed=seed, options=options)
        self.ep_costs.fill(0.0)
        return obs, info

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Step environments, record step and episodic velocity costs in info.

        Args:
            actions: Action batch passed to the underlying environment.

        Returns:
            Tuple of obs, rewards, terminated, truncated, and info with cost stats.

        """
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        x_vel: np.ndarray = np.asarray(
            info.get("x_velocity", np.zeros(self.num_envs, dtype=np.float32)),
            dtype=np.float32,
        )
        step_cost: np.ndarray = (x_vel > self.velocity_limit).astype(np.float32)
        self.ep_costs += step_cost

        info["cost"] = step_cost
        done_mask: np.ndarray = np.logical_or(terminated, truncated)
        if np.any(done_mask):
            info["episode_cost"] = self.ep_costs.copy()
            info["_episode_cost"] = done_mask
            self.ep_costs[done_mask] = 0.0

        return obs, rewards, terminated, truncated, info


class TorchVecEnvWrapper(gym.vector.VectorWrapper):
    """Bridge Gymnasium vector environment (NumPy) and PyTorch agents (Tensors).

    Attributes:
        device: Target PyTorch device for returned tensors.
        action_low: Lower action bounds tensor on self.device.
        action_high: Upper action bounds tensor on self.device.

    """

    def __init__(self, env: gym.vector.VectorEnv, device: torch.device) -> None:
        """Initialize the Gymnasium VectorEnv wrapper.

        Args:
            env: Gymnasium vectorized environment to wrap.
            device: Target PyTorch device for returned tensors.

        Raises:
            TypeError: If env is not a Gymnasium vector environment.

        """
        super().__init__(env)
        if not isinstance(env.single_action_space, gym.spaces.Box):
            msg = (
                f"Expected continuous Box action space,"
                f"got {type(env.single_action_space).__name__}."
            )
            raise TypeError(msg)

        self.device: torch.device = device
        self.action_low: torch.Tensor = torch.as_tensor(
            env.single_action_space.low, dtype=torch.float32, device=device
        )
        self.action_high: torch.Tensor = torch.as_tensor(
            env.single_action_space.high, dtype=torch.float32, device=device
        )
        self._episode_start: torch.Tensor = torch.zeros(
            env.num_envs, dtype=torch.bool, device=device
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Reset all environments and return initial observations as a tensor.

        Args:
            seed: Optional random seed(s) for resetting the environments.
            options: Optional reset configuration dictionary.

        Returns:
            Tuple of observation tensor on self.device and info dictionary.

        """
        obs, info = self.env.reset(seed=seed, options=options)
        self._episode_start.zero_()
        return self._to_tensor(obs), info

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Step all environments with a tensor of actions.

        Args:
            actions: Actions taken by the environment.

        Returns:
            Tuple of next_obs, rewards, terminated, truncated tensors, and info.

        """
        clipped_actions: torch.Tensor = torch.clamp(
            actions.detach(), min=self.action_low, max=self.action_high
        )
        np_actions: np.ndarray = clipped_actions.cpu().numpy()

        obs, rewards, terminated, truncated, info = self.env.step(np_actions)
        term_t: torch.Tensor = self._to_tensor(terminated, dtype=torch.bool)
        trunc_t: torch.Tensor = self._to_tensor(truncated, dtype=torch.bool)

        info["valid_mask"] = ~self._episode_start
        raw_cost: np.ndarray = info.get(
            "cost", np.zeros(self.env.num_envs, dtype=np.float32)
        )
        info["cost"] = self._to_tensor(raw_cost)
        self._episode_start = torch.logical_or(term_t, trunc_t)

        return (
            self._to_tensor(obs),
            self._to_tensor(rewards),
            term_t,
            trunc_t,
            info,
        )

    def _to_tensor(
        self, array: np.ndarray, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """Convert a NumPy array to a tensor on self.device.

        Args:
            array: Input NumPy array.
            dtype: Target PyTorch data type.

        Returns:
            Tensor on self.device with the specified dtype.

        """
        return torch.as_tensor(array, dtype=dtype, device=self.device)


def make_env(
    cfg: EnvConfig,
    device: torch.device,
    *,
    training: bool = True,
    render_mode: str | None = None,
    obs_rms: RunningMeanStd | None = None,
) -> tuple[TorchVecEnvWrapper, gym.wrappers.vector.NormalizeObservation]:
    """Create a normalized, PyTorch-wrapped Gymnasium vector environment.

    Args:
        cfg: Environment safety, normalization, and vectorization configuration.
        device: Target PyTorch device for environment tensors.
        training: Whether to normalize rewards and update observation stats.
        render_mode: Optional Gymnasium render mode (e.g., "human").
        obs_rms: Optional running mean/variance statistics to share with the normalizer.

    Returns:
        Tuple of the PyTorch-wrapped vector environment and observation normalizer.

    """
    num_envs: int = (
        cfg.num_envs
        if training
        else 1
        if render_mode is not None
        else cfg.eval_num_envs
    )
    raw_env: gym.vector.VectorEnv = gym.make_vec(
        cfg.env_id,
        num_envs=num_envs,
        vectorization_mode="async" if training else "sync",
        render_mode=render_mode,
    )
    if cfg.velocity_limit is not None:
        raw_env = VelocityCostWrapper(raw_env, velocity_limit=cfg.velocity_limit)
    raw_env = gym.wrappers.vector.RecordEpisodeStatistics(raw_env)
    norm_obs_env: gym.wrappers.vector.NormalizeObservation = (
        gym.wrappers.vector.NormalizeObservation(raw_env)
    )
    if obs_rms is not None:
        norm_obs_env.obs_rms = obs_rms
    clipped_obs_env: gym.vector.VectorEnv = gym.wrappers.vector.TransformObservation(
        norm_obs_env,
        lambda obs: np.clip(obs, -cfg.obs_clip, cfg.obs_clip),
        norm_obs_env.observation_space,
    )
    if training:
        norm_rew_env: gym.vector.VectorEnv = gym.wrappers.vector.NormalizeReward(
            clipped_obs_env, gamma=cfg.gamma
        )
        clipped_rew_env: gym.vector.VectorEnv = gym.wrappers.vector.TransformReward(
            norm_rew_env,
            lambda rew: np.clip(rew, -cfg.reward_clip, cfg.reward_clip),
        )
        return TorchVecEnvWrapper(clipped_rew_env, device=device), norm_obs_env

    norm_obs_env.update_running_mean = False
    return TorchVecEnvWrapper(clipped_obs_env, device=device), norm_obs_env
