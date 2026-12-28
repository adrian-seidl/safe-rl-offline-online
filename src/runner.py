# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""On-policy training, evaluation, and checkpoint utilities."""

import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import polars as pl
import torch

from .buffers import RolloutBuffer, Transition
from .wrappers import EnvConfig, make_env

if TYPE_CHECKING:
    from .ppo import PPO
    from .wrappers import TorchVecEnvWrapper

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Configuration for PPO training and evaluation.

    Attributes:
        env: Environment safety, normalization and vectorization configuration.
        buffer_size: Number of rollout steps per environment before each update.
        total_timesteps: Total environment interaction steps across training.
        log_every: Update interval for logging training progress.
        metrics_window: Sliding window size for rolling episode statistics.
        save_every: Update interval for saving checkpoints and metrics.
        eval_every_steps: Timestep interval for periodic deterministic evaluation.
        eval_episodes: Number of episodes used during deterministic evaluation.
        render_episodes: Number of episodes rendered in interactive evaluation.
        seed: Base random seed for environment resets.
        eval_seed_offset: Seed offset applied during interactive evaluation.
        render_seed_offset: Seed offset applied during interactive rendering.
        resume: Whether to resume training from an existing checkpoint.
        run_root: Root directory for storing run outputs.

    """

    env: EnvConfig = field(default_factory=EnvConfig)
    buffer_size: int = 128
    total_timesteps: int = 1_000_000
    log_every: int = 10
    metrics_window: int = 20
    save_every: int = 25
    eval_every_steps: int = 20_000
    eval_episodes: int = 10
    render_episodes: int = 3
    seed: int = 42
    eval_seed_offset: int = 100
    render_seed_offset: int = 200
    resume: bool = False
    run_root: Path = Path("runs")

    @property
    def run_dir(self) -> Path:
        """Directory storing checkpoints, environment stats, and metrics.

        Returns:
            Path to the environment-specific run directory.

        """
        return self.run_root / self.env.env_id.lower()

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
    def best_ckpt_path(self) -> Path:
        """Path to the best-performing serialized agent checkpoint.

        Returns:
            Path to the best PyTorch checkpoint file.

        """
        return self.run_dir / "best_ppo_agent.pt"

    @property
    def best_env_stats_path(self) -> Path:
        """Path to the observation normalization stats for the best checkpoint.

        Returns:
            Path to the best observation statistics file.

        """
        return self.run_dir / "best_env_stats.pt"

    @property
    def metrics_path(self) -> Path:
        """Path to the Parquet training metrics log.

        Returns:
            Path to the Polars Parquet metrics file.

        """
        return self.run_dir / "ppo_metrics.parquet"

    @property
    def eval_metrics_path(self) -> Path:
        """Path to the periodic deterministic evaluation Parquet log.

        Returns:
            Path to the Polars Parquet evaluation metrics file.

        """
        return self.run_dir / "eval_metrics.parquet"


@dataclass(slots=True)
class _MetricsTracker:
    """Track rolling episode statistics and per-update training/evaluation logs.

    Attributes:
        cost_limit: Episodic cost budget threshold for computing violation rate.
        window_size: Maximum number of recent episodes retained for rolling means.
        train_metrics: List of per-update training metric dictionaries.
        eval_metrics: List of periodic deterministic evaluation DataFrames.
        recent_returns: Bounded deque storing the most recent episode returns.
        recent_lengths: Bounded deque storing the most recent episode lengths.
        recent_costs: Bounded deque storing the most recent episode costs.
        best_eval_return: Highest mean deterministic evaluation return recorded so far.

    """

    cost_limit: float
    window_size: int
    train_metrics: list[dict[str, float | int]] = field(default_factory=list)
    eval_metrics: list[pl.DataFrame] = field(default_factory=list)
    recent_returns: deque[float] = field(init=False)
    recent_lengths: deque[int] = field(init=False)
    recent_costs: deque[float] = field(init=False)
    best_eval_return: float = float("-inf")

    def __post_init__(self) -> None:
        """Initialize bounded deques using configured window_size."""
        self.recent_returns = deque(maxlen=self.window_size)
        self.recent_lengths = deque(maxlen=self.window_size)
        self.recent_costs = deque(maxlen=self.window_size)

    def record_rollout(
        self,
        update: int,
        global_step: int,
        ep_returns: list[float],
        ep_lengths: list[int],
        ep_costs: list[float],
        update_metrics: dict[str, float],
    ) -> dict[str, float | int]:
        """Update rolling episode stats and append a training metrics row.

        Args:
            update: Current policy update index.
            global_step: Total environment interaction steps completed so far.
            ep_returns: Episode returns completed during the current rollout.
            ep_lengths: Episode lengths completed during the current rollout.
            ep_costs: Episode costs completed during the current rollout.
            update_metrics: Dictionary of scalar loss and diagnostic metrics.

        Returns:
            Dictionary representing the newly recorded training metrics row.

        """
        self.recent_returns.extend(ep_returns)
        self.recent_lengths.extend(ep_lengths)
        self.recent_costs.extend(ep_costs)

        mean_return: float = (
            sum(self.recent_returns) / len(self.recent_returns)
            if self.recent_returns
            else float("nan")
        )
        mean_length: float = (
            sum(self.recent_lengths) / len(self.recent_lengths)
            if self.recent_lengths
            else float("nan")
        )
        mean_cost: float = (
            sum(self.recent_costs) / len(self.recent_costs)
            if self.recent_costs
            else float("nan")
        )
        violation_rate: float = (
            sum(c > self.cost_limit for c in self.recent_costs) / len(self.recent_costs)
            if self.recent_costs
            else float("nan")
        )

        row: dict[str, float | int] = {
            "update": update,
            "global_step": global_step,
            "mean_ep_return": mean_return,
            "mean_ep_length": mean_length,
            "mean_ep_cost": mean_cost,
            "violation_rate": violation_rate,
            **update_metrics,
        }
        self.train_metrics.append(row)
        return row

    def record_eval(self, eval_df: pl.DataFrame) -> bool:
        """Append an evaluation DataFrame and check if mean return sets a new best.

        Args:
            eval_df: Polars DataFrame containing per-episode evaluation metrics.

        Returns:
            True if the mean return exceeds best_eval_return; otherwise False.

        """
        self.eval_metrics.append(eval_df)
        returns: list[float] = eval_df["return"].to_list()
        if not returns:
            return False

        mean_return: float = sum(returns) / len(returns)
        if mean_return > self.best_eval_return:
            self.best_eval_return = mean_return
            return True
        return False

    def to_dataframes(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Convert accumulated training and evaluation metrics into Polars DataFrames.

        Returns:
            Tuple of training metrics DataFrame and evaluation metrics DataFrame.

        """
        train_df: pl.DataFrame = pl.DataFrame(self.train_metrics)
        eval_df: pl.DataFrame = (
            pl.concat(self.eval_metrics) if self.eval_metrics else pl.DataFrame()
        )
        return train_df, eval_df


def _resume_training(
    cfg: TrainConfig,
    norm_obs_env: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    tracker: _MetricsTracker,
) -> tuple[int, int]:
    """Load checkpoint, environment stats, and prior metrics to resume training.

    Args:
        cfg: Training configuration dataclass.
        norm_obs_env: Observation normalization wrapper to restore stats into.
        agent: PPO agent instance to load weights into.
        tracker: Metrics tracker instance to populate with prior training and
            evaluation logs.

    Returns:
        Tuple of the next update index and the current global environment step.

    Raises:
        FileNotFoundError: If checkpoint or metrics files are missing.

    """
    if not (cfg.ckpt_path.exists() and cfg.metrics_path.exists()):
        msg = f"Cannot resume: missing checkpoint or metrics in {cfg.run_dir}"
        raise FileNotFoundError(msg)

    load_checkpoint(cfg, norm_obs_env, agent, best=False)

    # noinspection bad-argument-type
    prev_df: pl.DataFrame = pl.read_parquet(cfg.metrics_path)
    tracker.train_metrics.extend(prev_df.to_dicts())

    if cfg.eval_metrics_path.exists():
        # noinspection bad-argument-type
        prev_eval_df: pl.DataFrame = pl.read_parquet(cfg.eval_metrics_path)
        tracker.eval_metrics.append(prev_eval_df)
        grouped: pl.DataFrame = prev_eval_df.group_by("global_step").agg(
            pl.col("return").mean()
        )
        step_means: list[float] = grouped["return"].to_list()
        if step_means:
            tracker.best_eval_return = max(step_means)

    start_update = int(prev_df["update"][-1]) + 1
    global_step = int(prev_df["global_step"][-1])
    logger.info("Resumed from update %d (step %d)", start_update - 1, global_step)
    return start_update, global_step


def _record_episode_stats(
    info: dict[str, Any],
    ep_returns: list[float],
    ep_lengths: list[int],
    ep_costs: list[float],
) -> None:
    """Append completed episode returns and lengths from a step info dict.

    Args:
        info: Step info dictionary returned by the vectorized environment.
        ep_returns: List to append completed episode returns to.
        ep_lengths: List to append completed episode lengths to.
        ep_costs: List to append completed episode costs to.

    """
    if "episode" not in info:
        return

    done_mask = info["_episode"]
    costs_arr: np.ndarray = (
        info["episode_cost"]
        if "episode_cost" in info
        else np.zeros_like(info["episode"]["r"])
    )
    for ep_ret, ep_len, ep_cost in zip(
        info["episode"]["r"][done_mask],
        info["episode"]["l"][done_mask],
        costs_arr[done_mask],
        strict=True,
    ):
        ep_returns.append(float(ep_ret))
        ep_lengths.append(int(ep_len))
        ep_costs.append(float(ep_cost))


def _collect_rollout(
    cfg: TrainConfig,
    env: TorchVecEnvWrapper,
    agent: PPO,
    buffer: RolloutBuffer,
    obs: torch.Tensor,
) -> tuple[torch.Tensor, list[float], list[int], list[float]]:
    """Collect one buffer of rollout transitions and record episode statistics.

    Args:
        cfg: Training configuration dataclass.
        env: PyTorch-wrapped vectorized training environment.
        agent: PPO agent selecting actions and estimating state values.
        buffer: Pre-allocated rollout storage buffer to populate.
        obs: Initial observation tensor for the rollout.

    Returns:
        Tuple of the final observation tensor, episode returns, episode lengths,
            and episode costs.

    """
    buffer.reset()
    ep_returns: list[float] = []
    ep_lengths: list[int] = []
    ep_costs: list[float] = []

    for _ in range(cfg.buffer_size):
        action, log_prob, value = agent.get_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        final_value: torch.Tensor = agent.get_value(next_obs)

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
                valid=info.get("valid_mask"),
            )
        )

        _record_episode_stats(info, ep_returns, ep_lengths, ep_costs)
        obs = next_obs

    return obs, ep_returns, ep_lengths, ep_costs


def _save_agent_and_stats(
    ckpt_path: Path,
    env_stats_path: Path,
    norm_obs_env: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
) -> None:
    """Persist agent weights and observation normalization statistics.

    Args:
        ckpt_path: Path to checkpoint.
        env_stats_path: Path to save stats to.
        norm_obs_env: Observation normalization wrapper for saving/restoring stats.
        agent: PPO agent instance to train.

    """
    agent.save(ckpt_path)
    torch.save(
        {
            "obs_mean": torch.as_tensor(norm_obs_env.obs_rms.mean),
            "obs_var": torch.as_tensor(norm_obs_env.obs_rms.var),
            "obs_count": float(norm_obs_env.obs_rms.count),
        },
        env_stats_path
    )


def load_checkpoint(
    cfg: TrainConfig,
    norm_obs_env: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    *,
    best: bool = True,
) -> None:
    """Load saved agent weights and observation normalization statistics.

    Args:
        cfg: Training configuration dataclass.
        norm_obs_env: Observation normalization wrapper for saving/restoring stats.
        agent: PPO agent instance to train.
        best: Whether to load the best checkpoint instead of the latest one.

    Raises:
        FileNotFoundError: If the target checkpoint file does not exist.

    """
    ckpt_path: Path = cfg.best_ckpt_path if best else cfg.ckpt_path
    stats_path: Path = cfg.best_env_stats_path if best else cfg.env_stats_path

    if not ckpt_path.exists():
        msg = f"Checkpoint not found: {ckpt_path}"
        raise FileNotFoundError(msg)

    agent.load(ckpt_path)

    if stats_path.exists():
        env_stats: dict[str, torch.Tensor] = torch.load(
            stats_path, weights_only=True
        )
        norm_obs_env.obs_rms.mean = env_stats["obs_mean"].numpy()
        norm_obs_env.obs_rms.var = env_stats["obs_var"].numpy()
        norm_obs_env.obs_rms.count = float(env_stats["obs_count"])


def _save_checkpoint(
    cfg: TrainConfig,
    norm_obs_env: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    tracker: _MetricsTracker
) -> None:
    """Persist agent weights, observation normalization stats, and metrics.

    Args:
        cfg: Training configuration dataclass.
        norm_obs_env: Observation normalization wrapper for saving/restoring stats.
        agent: PPO agent instance to train.
        tracker: Metrics tracker containing accumulated training and evaluation logs.

    """
    _save_agent_and_stats(cfg.ckpt_path, cfg.env_stats_path, norm_obs_env, agent)
    train_df, eval_df = tracker.to_dataframes()
    # noinspection PyTypeChecker
    train_df.write_parquet(cfg.metrics_path)
    if not eval_df.is_empty():
        # noinspection PyTypeChecker
        eval_df.write_parquet(cfg.eval_metrics_path)


def train(
    cfg: TrainConfig,
    env: TorchVecEnvWrapper,
    norm_obs_env: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    buffer: RolloutBuffer,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Run PPO training with optional checkpoint resume and Polars logging.

    Args:
        cfg: Training configuration dataclass.
        env: PyTorch-wrapped vectorized training environment.
        norm_obs_env: Observation normalization wrapper for saving/restoring stats.
        agent: PPO agent instance to train.
        buffer: Pre-allocated rollout storage buffer.

    Returns:
        Tuple of per-update training metrics DataFrame and periodic evaluation
            metrics DataFrame.

    """
    tracker = _MetricsTracker(
        cost_limit=cfg.env.cost_limit, window_size=cfg.metrics_window
    )
    start_update, global_step = (
        _resume_training(cfg, norm_obs_env, agent, tracker) if cfg.resume else (1, 0)
    )

    next_eval_step: int = (
        (global_step // cfg.eval_every_steps) + 1
    ) * cfg.eval_every_steps
    batch_size: int = cfg.buffer_size * cfg.env.num_envs
    total_updates: int = (cfg.total_timesteps + batch_size - 1) // batch_size
    cfg.run_dir.mkdir(parents=True, exist_ok=True)

    obs, _ = env.reset(seed=cfg.seed + start_update)

    for update in range(start_update, total_updates + 1):
        obs, ep_returns, ep_lengths, ep_costs = _collect_rollout(
            cfg, env, agent, buffer, obs
        )
        global_step += batch_size
        agent.global_step = global_step
        agent.set_lr_progress(1.0 - (update - 1) / total_updates)
        row = tracker.record_rollout(
            update=update,
            global_step=global_step,
            ep_returns=ep_returns,
            ep_lengths=ep_lengths,
            ep_costs=ep_costs,
            update_metrics=agent.update(buffer, agent.get_value(obs)),
        )
        is_last_update: bool = update >= total_updates

        if update % 10 == 0 or is_last_update:
            logger.info(
                "Update %d/%d | Step %d | Return: %.1f | Cost: %.1f (Viol: %.0f%%) "
                "| Length: %.1f | KL: %.4f",
                update,
                total_updates,
                global_step,
                row["mean_ep_return"],
                row["mean_ep_cost"],
                row["violation_rate"],
                row["mean_ep_length"],
                row.get("approx_kl", 0.0)
            )

        if global_step >= next_eval_step or is_last_update:
            step_eval_df: pl.DataFrame = evaluate(
                cfg, norm_obs_env, agent, agent.device
            ).with_columns(pl.lit(global_step).alias("global_step"))

            if tracker.record_eval(step_eval_df):
                _save_agent_and_stats(
                    cfg.best_ckpt_path,
                    cfg.best_env_stats_path,
                    norm_obs_env,
                    agent,
                )

            next_eval_step = (
                (global_step // cfg.eval_every_steps) + 1
            ) * cfg.eval_every_steps

        if update % cfg.save_every == 0 or is_last_update:
            _save_checkpoint(cfg, norm_obs_env, agent, tracker)

    return tracker.to_dataframes()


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
        cfg.env, device=device, training=False
    )
    eval_norm_obs.obs_rms = train_norm_obs.obs_rms

    eval_obs, _ = eval_env.reset(seed=cfg.seed + cfg.eval_seed_offset)
    eval_returns: list[float] = []
    eval_lengths: list[int] = []
    eval_costs: list[float] = []

    while len(eval_returns) < cfg.eval_episodes:
        eval_action, _, _ = agent.get_action(eval_obs, deterministic=True)
        eval_obs, _, _, _, eval_info = eval_env.step(eval_action)

        _record_episode_stats(eval_info, eval_returns, eval_lengths, eval_costs)

    eval_env.close()
    return pl.DataFrame({
        "episode": list(range(1, len(eval_returns) + 1)),
        "return": eval_returns,
        "cost": eval_costs,
        "violation": [c > cfg.env.cost_limit for c in eval_costs],
        "length": eval_lengths,
    })


def render_eval(
    cfg: TrainConfig,
    train_norm_obs: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    device: torch.device,
) -> None:
    """Render deterministic evaluation episodes in MuJoCo's interactive viewer.

    Args:
        cfg: Training configuration dataclass specifying environment and episodes.
        train_norm_obs: Training observation normalizer providing frozen stats.
        agent: Trained PPO agent to evaluate.
        device: Target PyTorch device for environment tensors.

    """
    env = gym.make(cfg.env.env_id, render_mode="human")
    obs_mean: np.ndarray = train_norm_obs.obs_rms.mean
    obs_var: np.ndarray = train_norm_obs.obs_rms.var
    eps: float = cfg.env.norm_eps
    obs_clip: float = cfg.env.obs_clip

    for ep in range(cfg.render_episodes):
        obs, _ = env.reset(seed=cfg.seed + cfg.render_seed_offset + ep)
        done: bool = False
        while not done:
            norm_obs: np.ndarray = np.clip(
                (obs - obs_mean) / np.sqrt(obs_var + eps), -obs_clip, obs_clip
            )
            obs_tensor: torch.Tensor = torch.tensor(
                norm_obs, dtype=torch.float32, device=device
            ).unsqueeze(0)
            action, _, _ = agent.get_action(obs_tensor, deterministic=True)
            np_action: np.ndarray = action.squeeze(0).cpu().numpy()

            obs, _, terminated, truncated, _ = env.step(np_action)
            done = bool(terminated or truncated)

    env.close()
