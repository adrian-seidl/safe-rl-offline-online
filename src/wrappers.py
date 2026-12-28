# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""Environment wrappers for bridging Gymnasium and Pytorch."""

from typing import Any

import gymnasium as gym
import numpy as np
import torch


class TorchVecEnvWrapper(gym.vector.VectorWrapper):
    """Wrap a Gymnasium VectorEnv to accept and return Pytorch tensors.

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
    env_id: str,
    num_envs: int,
    device: torch.device,
    *,
    training: bool = True,
    gamma: float = 0.99,
) -> tuple[TorchVecEnvWrapper, gym.wrappers.vector.NormalizeObservation]:
    """Create a normalized, PyTorch-wrapped Gymnasium vector environment.

    Args:
        env_id: Gymnasium environment identifier.
        num_envs: Number of parallel vectorized environments.
        device: Target PyTorch device for environment tensors.
        training: Whether to normalize rewards and update observation stats.
        gamma: Discount factor used for running return variance normalization.

    Returns:
        Tuple of the PyTorch-wrapped vector environment and observation normalizer.

    """
    raw_env: gym.vector.VectorEnv = gym.make_vec(
        env_id,
        num_envs=num_envs,
        vectorization_mode="async" if training else "sync",
    )
    raw_env = gym.wrappers.vector.RecordEpisodeStatistics(raw_env)
    norm_obs_env: gym.wrappers.vector.NormalizeObservation = (
        gym.wrappers.vector.NormalizeObservation(raw_env)
    )
    clipped_obs_env: gym.vector.VectorEnv = gym.wrappers.vector.TransformObservation(
        norm_obs_env,
        lambda obs: np.clip(obs, -10.0, 10.0),
        norm_obs_env.observation_space,
    )
    if training:
        norm_rew_env: gym.vector.VectorEnv = gym.wrappers.vector.NormalizeReward(
            clipped_obs_env, gamma=gamma
        )
        clipped_rew_env: gym.vector.VectorEnv = gym.wrappers.vector.TransformReward(
            norm_rew_env,
            lambda rew: np.clip(rew, -10.0, 10.0),
        )
        return TorchVecEnvWrapper(clipped_rew_env, device=device), norm_obs_env

    norm_obs_env.update_running_mean = False
    return TorchVecEnvWrapper(clipped_obs_env, device=device), norm_obs_env
