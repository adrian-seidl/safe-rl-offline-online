# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""On-policy training, evaluation, and checkpoint utilities."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import polars as pl
import torch

from .buffers import RolloutBuffer, Transition
from .wrappers import make_env

if TYPE_CHECKING:
    from .ppo import PPO
    from .wrappers import TorchVecEnvWrapper

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Configuration for PPO training and evaluation.

    Attributes:
        env_id: Gymnasium environment identifier.
        num_envs: Number of parallel vectorized environments.
        buffer_size: Number of rollout steps per environment before each update.
        total_timesteps: Total environment interaction steps across training.
        save_every: Update interval for saving checkpoints and metrics.
        eval_episodes: Number of episodes used during deterministic evaluation.
        seed: Base random seed for environment resets.
        resume: Whether to resume training from an existing checkpoint.
        run_root: Root directory for storing run outputs.

    """

    env_id: str = "Hopper-v5"
    num_envs: int = 1
    buffer_size: int = 2048
    total_timesteps: int = 1_000_000
    save_every: int = 25
    eval_episodes: int = 10
    seed: int = 42
    resume: bool = False
    run_root: Path = Path("runs")

    @property
    def run_dir(self) -> Path:
        """Directory storing checkpoints, environment stats, and metrics.

        Returns:
            Path to the environment-specific run directory.

        """
        return self.run_root / self.env_id.lower()

    @property
    def ckpt_path(self) -> Path:
        """Path to the serialized agent checkpoint.

        Returns:
            Path to the PyTorch checkpoint file.

        """
        return self.run_dir / "ppo_agent.pt"

    @property
    def env_stats_path(self) -> Path:
        """Path to the serialized observation normalization statistics.

        Returns:
            Path to the saved observation statistics file.

        """
        return self.run_dir / "env_stats.pt"

    @property
    def metrics_path(self) -> Path:
        """Path to the Parquet training metrics log.

        Returns:
            Path to the Polars Parquet metrics file.

        """
        return self.run_dir / "ppo_metrics.parquet"


def _resume_training(
    cfg: TrainConfig,
    norm_obs_env: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    train_metrics: list[dict[str, float | int]],
) -> tuple[int, int]:
    """Load checkpoint, environment stats, and prior metrics to resume training.

    Args:
        cfg: Training configuration dataclass.
        norm_obs_env: Observation normalization wrapper to restore stats into.
        agent: PPO agent instance to load weights into.
        train_metrics: List to extend with previously logged training metrics.

    Returns:
        Tuple of the next update index and the current global environment step.

    Raises:
        FileNotFoundError: If checkpoint or metrics files are missing.

    """
    if not (cfg.ckpt_path.exists() and cfg.metrics_path.exists()):
        msg = f"Cannot resume: missing checkpoint or metrics in {cfg.run_dir}"
        raise FileNotFoundError(msg)

    agent.load(cfg.ckpt_path)

    if cfg.env_stats_path.exists():
        env_stats: dict[str, torch.Tensor] = torch.load(
            cfg.env_stats_path, weights_only=True
        )
        norm_obs_env.obs_rms.mean = env_stats["obs_mean"].numpy()
        norm_obs_env.obs_rms.var = env_stats["obs_var"].numpy()
        norm_obs_env.obs_rms.count = float(env_stats["obs_count"])

    # noinspection bad-argument-type
    prev_df: pl.DataFrame = pl.read_parquet(cfg.metrics_path)
    train_metrics.extend(prev_df.to_dicts())
    start_update = int(prev_df["update"][-1]) + 1
    global_step = int(prev_df["global_step"][-1])
    logger.info("Resumed from update %d (step %d)", start_update - 1, global_step)
    return start_update, global_step


def _record_episode_stats(
    info: dict[str, Any],
    ep_returns: list[float],
    ep_lengths: list[int],
) -> None:
    """Append completed episode returns and lengths from a step info dict.

    Args:
        info: Step info dictionary returned by the vectorized environment.
        ep_returns: List to append completed episode returns to.
        ep_lengths: List to append completed episode lengths to.

    """
    if "episode" not in info:
        return

    done_mask = info["_episode"]
    for ep_ret, ep_len in zip(
        info["episode"]["r"][done_mask],
        info["episode"]["l"][done_mask],
        strict=True,
    ):
        ep_returns.append(float(ep_ret))
        ep_lengths.append(int(ep_len))


def _collect_rollout(
    cfg: TrainConfig,
    env: TorchVecEnvWrapper,
    agent: PPO,
    buffer: RolloutBuffer,
    obs: torch.Tensor,
) -> tuple[torch.Tensor, list[float], list[int]]:
    """Collect one buffer of rollout transitions and record episode statistics.

    Args:
        cfg: Training configuration dataclass.
        env: PyTorch-wrapped vectorized training environment.
        agent: PPO agent selecting actions and estimating state values.
        buffer: Pre-allocated rollout storage buffer to populate.
        obs: Initial observation tensor for the rollout.

    Returns:
        Tuple of the final observation tensor, episode returns, and episode lengths.

    """
    buffer.reset()
    ep_returns: list[float] = []
    ep_lengths: list[int] = []

    for _ in range(cfg.buffer_size):
        action, log_prob, value = agent.get_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        final_value: torch.Tensor | None = (
            agent.get_value(info["final_obs_tensor"])
            if truncated.any() and "final_obs_tensor" in info
            else None
        )

        buffer.add(
            Transition(
                state=obs,
                action=action,
                log_prob=log_prob,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                value=value,
                final_value=final_value,
            )
        )

        _record_episode_stats(info, ep_returns, ep_lengths)
        obs = next_obs

    return obs, ep_returns, ep_lengths


def _save_checkpoint(
    cfg: TrainConfig,
    norm_obs_env: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    train_metrics: list[dict[str, float | int]],
) -> None:
    """Persist agent weights, observation normalization stats, and metrics.

    Args:
        cfg: Training configuration dataclass.
        norm_obs_env: Observation normalization wrapper for saving/restoring stats.
        agent: PPO agent instance to train.
        train_metrics: Training metrics dataclass.

    """
    agent.save(cfg.ckpt_path)
    torch.save(
        {
            "obs_mean": torch.as_tensor(norm_obs_env.obs_rms.mean),
            "obs_var": torch.as_tensor(norm_obs_env.obs_rms.var),
            "obs_count": float(norm_obs_env.obs_rms.count),
        },
        cfg.env_stats_path,
    )
    # noinspection PyTypeChecker
    pl.DataFrame(train_metrics).write_parquet(cfg.metrics_path)


def train(
    cfg: TrainConfig,
    env: TorchVecEnvWrapper,
    norm_obs_env: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    buffer: RolloutBuffer,
) -> pl.DataFrame:
    """Run PPO training with optional checkpoint resume and Polars logging.

    Args:
        cfg: Training configuration dataclass.
        env: PyTorch-wrapped vectorized training environment.
        norm_obs_env: Observation normalization wrapper for saving/restoring stats.
        agent: PPO agent instance to train.
        buffer: Pre-allocated rollout storage buffer.

    Returns:
        Polars DataFrame containing per-update training metrics.

    """
    train_metrics: list[dict[str, float | int]] = []
    start_update, global_step = (
        _resume_training(cfg, norm_obs_env, agent, train_metrics)
        if cfg.resume
        else (1, 0)
    )

    total_updates: int = cfg.total_timesteps // (cfg.buffer_size * cfg.num_envs)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)

    obs, _ = env.reset(seed=cfg.seed + start_update)
    recent_returns: list[float] = []
    recent_lengths: list[int] = []

    for update in range(start_update, total_updates + 1):
        obs, ep_returns, ep_lengths = _collect_rollout(cfg, env, agent, buffer, obs)
        recent_returns.extend(ep_returns)
        recent_lengths.extend(ep_lengths)
        global_step += cfg.buffer_size * cfg.num_envs
        update_metrics: dict[str, float] = agent.update(buffer, agent.get_value(obs))

        mean_return: float = (
            sum(recent_returns[-20:]) / len(recent_returns[-20:])
            if recent_returns
            else float("nan")
        )
        mean_length: float = (
            sum(recent_lengths[-20:]) / len(recent_lengths[-20:])
            if recent_lengths
            else float("nan")
        )

        train_metrics.append({
            "update": update,
            "global_step": global_step,
            "mean_ep_return": mean_return,
            "mean_ep_length": mean_length,
            **update_metrics,
        })

        if update % 10 == 0:
            logger.info(
                "Update %d/%d | Step %d | Return: %.1f | Length: %.1f | KL: %.4f",
                update,
                total_updates,
                global_step,
                mean_return,
                mean_length,
                update_metrics.get("approx_kl", 0.0),
            )

        if update % cfg.save_every == 0 or update == total_updates:
            _save_checkpoint(cfg, norm_obs_env, agent, train_metrics)

    return pl.DataFrame(train_metrics)


def evaluate(
    cfg: TrainConfig,
    train_norm_obs: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    device: torch.device,
) -> pl.DataFrame:
    """Run deterministic policy evaluation using frozen observation statistics.

    Args:
        cfg: Training configuration dataclass specifying environment and episodes.
        train_norm_obs: Training observation normalizer providing frozen stats.
        agent: Trained PPO agent to evaluate.
        device: Target PyTorch device for environment tensors.

    Returns:
        Polars DataFrame containing per-episode evaluation returns and lengths.

    """
    eval_env, eval_norm_obs = make_env(
        cfg.env_id, num_envs=1, device=device, training=False
    )
    eval_norm_obs.obs_rms = train_norm_obs.obs_rms

    eval_obs, _ = eval_env.reset(seed=cfg.seed + 100)
    eval_returns: list[float] = []
    eval_lengths: list[int] = []

    while len(eval_returns) < cfg.eval_episodes:
        eval_action, _, _ = agent.get_action(eval_obs, deterministic=True)
        eval_obs, _, _, _, eval_info = eval_env.step(eval_action)

        _record_episode_stats(eval_info, eval_returns, eval_lengths)

    eval_env.close()
    return pl.DataFrame({
        "episode": list(range(1, len(eval_returns) + 1)),
        "return": eval_returns,
        "length": eval_lengths,
    })


def render_eval(
    cfg: TrainConfig,
    train_norm_obs: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    device: torch.device,
    num_episodes: int = 3,
) -> None:
    """Render deterministic evaluation episodes in MuJoCo's interactive viewer.

    Args:
        cfg: Training configuration dataclass specifying environment and episodes.
        train_norm_obs: Training observation normalizer providing frozen stats.
        agent: Trained PPO agent to evaluate.
        device: Target PyTorch device for environment tensors.
        num_episodes: Number of episodes to render.

    """
    env = gym.make(cfg.env_id, render_mode="human")
    obs_mean: np.ndarray = train_norm_obs.obs_rms.mean
    obs_var: np.ndarray = train_norm_obs.obs_rms.var
    eps: float = 1e-8

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=cfg.seed + 200 + ep)
        done: bool = False
        while not done:
            norm_obs: np.ndarray = np.clip(
                (obs - obs_mean) / np.sqrt(obs_var + eps), -10.0, 10.0
            )
            obs_tensor: torch.Tensor = torch.tensor(
                norm_obs, dtype=torch.float32, device=device
            ).unsqueeze(0)
            action, _, _ = agent.get_action(obs_tensor, deterministic=True)
            np_action: np.ndarray = action.squeeze(0).cpu().numpy()

            obs, _, terminated, truncated, _ = env.step(np_action)
            done = bool(terminated or truncated)

    env.close()
