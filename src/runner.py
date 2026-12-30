# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""On-policy training, evaluation, and checkpoint utilities."""

import json
import logging
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import polars as pl
import torch

from .buffers import RolloutBuffer, Transition
from .configs import AgentConfig, ExperimentConfig, PPOConfig, PPOLagConfig
from .ppo import PPO
from .ppo_lag import PPOLag
from .wrappers import make_env

if TYPE_CHECKING:
    from pathlib import Path

    from .wrappers import TorchVecEnvWrapper

logger: logging.Logger = logging.getLogger(__name__)

_AGENT_REGISTRY: dict[type[AgentConfig], type[PPO]] = {
    PPOConfig: PPO,
    PPOLagConfig: PPOLag,
}


@dataclass(slots=True)
class _RolloutStats:
    """Episode returns, lengths, and costs collected during a single rollout.

    Attributes:
        returns: Completed episode returns.
        lengths: Completed episode lengths.
        costs: Completed episode cumulative costs.

    """

    returns: list[float] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)
    costs: list[float] = field(default_factory=list)


@dataclass(slots=True)
class _MetricsTracker:
    """Track rolling episode statistics and per-update training/evaluation logs.

    Attributes:
        seed: Root seed associated with the tracked run.
        cost_limit: Episodic cost budget threshold for computing violation rate.
        window_size: Maximum number of recent episodes retained for rolling means.
        train_metrics: List of per-update training metric dictionaries.
        eval_metrics: List of periodic deterministic evaluation DataFrames.
        recent_returns: Bounded deque storing the most recent episode returns.
        recent_lengths: Bounded deque storing the most recent episode lengths.
        recent_costs: Bounded deque storing the most recent episode costs.
        best_eval_return: Highest mean deterministic evaluation return recorded so far.
        best_eval_feasible: Whether a constraint-satisfying checkpoint has been seen.

    """

    seed: int
    cost_limit: float
    window_size: int
    train_metrics: list[dict[str, float | int]] = field(default_factory=list)
    eval_metrics: list[pl.DataFrame] = field(default_factory=list)
    recent_returns: deque[float] = field(init=False)
    recent_lengths: deque[int] = field(init=False)
    recent_costs: deque[float] = field(init=False)
    best_eval_return: float = float("-inf")
    best_eval_feasible: bool = False

    def __post_init__(self) -> None:
        """Initialize bounded deques using configured window_size."""
        self.recent_returns = deque(maxlen=self.window_size)
        self.recent_lengths = deque(maxlen=self.window_size)
        self.recent_costs = deque(maxlen=self.window_size)

    def record_rollout(
        self,
        update: int,
        global_step: int,
        stats: _RolloutStats,
        update_metrics: dict[str, float],
    ) -> dict[str, float | int]:
        """Update rolling episode stats and append a training metrics row.

        Args:
            update: Current policy update index.
            global_step: Total environment interaction steps completed so far.
            stats: Episode returns, lengths, and costs from the rollout.
            update_metrics: Dictionary of scalar loss and diagnostic metrics.

        Returns:
            Dictionary representing the newly recorded training metrics row.

        """
        self.recent_returns.extend(stats.returns)
        self.recent_lengths.extend(stats.lengths)
        self.recent_costs.extend(stats.costs)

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
        cost_ratio: float = (
            mean_cost / self.cost_limit if self.cost_limit > 0 else float("nan")
        )

        row: dict[str, float | int] = {
            "seed": self.seed,
            "update": update,
            "global_step": global_step,
            "mean_ep_return": mean_return,
            "mean_ep_length": mean_length,
            "mean_ep_cost": mean_cost,
            "violation_rate": violation_rate,
            "cost_ratio": cost_ratio,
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
        costs: list[float] = eval_df["cost"].to_list()
        if not returns:
            return False

        mean_return: float = sum(returns) / len(returns)
        mean_cost: float = sum(costs) / len(costs)

        if not (0.0 < self.cost_limit < float("inf")):
            if mean_return > self.best_eval_return:
                self.best_eval_return = mean_return
                return True
            return False

        is_feasible: bool = mean_cost <= self.cost_limit
        if is_feasible:
            if not self.best_eval_feasible or mean_return > self.best_eval_return:
                self.best_eval_feasible = True
                self.best_eval_return = mean_return
                return True
        elif not self.best_eval_feasible and -mean_cost > self.best_eval_return:
            self.best_eval_return = -mean_cost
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
    cfg: ExperimentConfig,
    norm_obs_env: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    tracker: _MetricsTracker,
) -> tuple[int, int]:
    """Load checkpoint, environment stats, and prior metrics to resume training.

    Args:
        cfg: Top-level experiment configuration dataclass.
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
            pl.col("return").mean().alias("mean_return"),
            pl.col("cost").mean().alias("mean_cost"),
        )
        if not grouped.is_empty():
            feasible_df: pl.DataFrame = grouped.filter(
                pl.col("mean_cost") <= cfg.env.cost_limit
            )
            if not feasible_df.is_empty():
                tracker.best_eval_feasible = True
                tracker.best_eval_return = float(
                    feasible_df.select(pl.col("mean_return").max()).item()
                )
            elif 0.0 < cfg.env.cost_limit < float("inf"):
                tracker.best_eval_return = -float(
                    grouped.select(pl.col("mean_cost").min()).item()
                )
            else:
                tracker.best_eval_return = float(
                    grouped.select(pl.col("mean_return").max()).item()
                )

    start_update = int(prev_df["update"][-1]) + 1
    global_step = int(prev_df["global_step"][-1])
    logger.info("Resumed from update %d (step %d)", start_update - 1, global_step)
    return start_update, global_step


def _record_episode_stats(info: dict[str, Any], stats: _RolloutStats) -> None:
    """Append completed episode returns and lengths from a step info dict.

    Args:
        info: Step info dictionary returned by the vectorized environment.
        stats: Rollout statistics accumulator to append completed episodes to.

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
        stats.returns.append(float(ep_ret))
        stats.lengths.append(int(ep_len))
        stats.costs.append(float(ep_cost))


def _collect_rollout(
    cfg: ExperimentConfig,
    env: TorchVecEnvWrapper,
    agent: PPO,
    buffer: RolloutBuffer,
    obs: torch.Tensor,
) -> tuple[torch.Tensor, _RolloutStats]:
    """Collect one buffer of rollout transitions and record episode statistics.

    Args:
        cfg: Top-level experiment configuration dataclass.
        env: PyTorch-wrapped vectorized training environment.
        agent: PPO agent selecting actions and estimating state values.
        buffer: Pre-allocated rollout storage buffer to populate.
        obs: Initial observation tensor for the rollout.

    Returns:
        Tuple of the final observation tensor, episode returns, episode lengths,
            and episode costs.

    """
    buffer.reset()
    stats = _RolloutStats()

    for _ in range(cfg.train.buffer_size):
        action, log_prob, value = agent.get_action(obs)
        cost_value: torch.Tensor | None = agent.get_cost_value(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        final_value: torch.Tensor = agent.get_value(next_obs)
        final_cost_value: torch.Tensor | None = agent.get_cost_value(next_obs)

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
                cost=info.get("cost"),
                cost_value=cost_value,
                final_cost_value=final_cost_value,
            )
        )

        _record_episode_stats(info, stats)
        obs = next_obs

    return obs, stats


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
        env_stats_path,
    )


def load_checkpoint(
    cfg: ExperimentConfig,
    norm_obs_env: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    *,
    best: bool = True,
) -> None:
    """Load saved agent weights and observation normalization statistics.

    Args:
        cfg: Top-level experiment configuration dataclass.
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
        env_stats: dict[str, torch.Tensor] = torch.load(stats_path, weights_only=True)
        norm_obs_env.obs_rms.mean = env_stats["obs_mean"].numpy()
        norm_obs_env.obs_rms.var = env_stats["obs_var"].numpy()
        norm_obs_env.obs_rms.count = float(env_stats["obs_count"])


def _save_checkpoint(
    cfg: ExperimentConfig,
    norm_obs_env: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    tracker: _MetricsTracker,
) -> None:
    """Persist agent weights, observation normalization stats, and metrics.

    Args:
        cfg: Top-level experiment configuration dataclass.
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
    cfg: ExperimentConfig,
    env: TorchVecEnvWrapper,
    norm_obs_env: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    buffer: RolloutBuffer,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Run PPO training with optional checkpoint resume and Polars logging.

    Args:
        cfg: Top-level experiment configuration dataclass.
        env: PyTorch-wrapped vectorized training environment.
        norm_obs_env: Observation normalization wrapper for saving/restoring stats.
        agent: PPO agent instance to train.
        buffer: Pre-allocated rollout storage buffer.

    Returns:
        Tuple of per-update training metrics DataFrame and periodic evaluation
            metrics DataFrame.

    """
    tracker = _MetricsTracker(
        seed=cfg.train.seed,
        cost_limit=cfg.env.cost_limit,
        window_size=cfg.train.metrics_window,
    )
    start_update, global_step = (
        _resume_training(cfg, norm_obs_env, agent, tracker)
        if cfg.train.resume
        else (1, 0)
    )

    next_eval_step: int = (
        (global_step // cfg.train.eval_every_steps) + 1
    ) * cfg.train.eval_every_steps
    batch_size: int = cfg.train.buffer_size * cfg.env.num_envs
    total_updates: int = (cfg.train.total_timesteps + batch_size - 1) // batch_size
    cfg.run_dir.mkdir(parents=True, exist_ok=True)

    obs, _ = env.reset(seed=cfg.phase_seed("train", start_update))

    for update in range(start_update, total_updates + 1):
        obs, stats = _collect_rollout(cfg, env, agent, buffer, obs)
        global_step += batch_size
        agent.global_step = global_step
        agent.set_lr_progress(1.0 - (update - 1) / total_updates)

        rollout_cost: float = (
            sum(stats.costs) / len(stats.costs) if stats.costs else float("nan")
        )
        update_metrics: dict[str, float] = agent.update(
                buffer,
                agent.get_value(obs),
                last_cost_value=agent.get_cost_value(obs),
                rollout_cost=rollout_cost,
            )

        row = tracker.record_rollout(
            update=update,
            global_step=global_step,
            stats=stats,
            update_metrics=update_metrics,
        )
        is_last_update: bool = update >= total_updates

        if update % cfg.train.log_every == 0 or is_last_update:
            lam_str: str = (
                f" | Lambda: {row['lagrangian_multiplier']:.2f}"
                if "lagrangian_multiplier" in row
                else ""
            )
            logger.info(
                "Update %d/%d | Step %d | Return: %.1f "
                "| Cost: %.1f (Viol: %.0f%% | Budget: %.0f%%) "
                "| Length: %.1f | KL: %.4f%s",
                update,
                total_updates,
                global_step,
                row["mean_ep_return"],
                row["mean_ep_cost"],
                row["violation_rate"] * 100.0,
                row["cost_ratio"] * 100.0,
                row["mean_ep_length"],
                row.get("approx_kl", 0.0),
                lam_str,
            )

        if global_step >= next_eval_step or is_last_update:
            step_eval_df: pl.DataFrame = evaluate(
                cfg, norm_obs_env, agent, agent.device
            ).with_columns(
                pl.lit(cfg.train.seed).alias("seed"),
                pl.lit(global_step).alias("global_step"),
            )

            if tracker.record_eval(step_eval_df):
                _save_agent_and_stats(
                    cfg.best_ckpt_path,
                    cfg.best_env_stats_path,
                    norm_obs_env,
                    agent,
                )

            next_eval_step = (
                (global_step // cfg.train.eval_every_steps) + 1
            ) * cfg.train.eval_every_steps

        if update % cfg.train.save_every == 0 or is_last_update:
            _save_checkpoint(cfg, norm_obs_env, agent, tracker)

    return tracker.to_dataframes()


def evaluate(
    cfg: ExperimentConfig,
    train_norm_obs: gym.wrappers.vector.NormalizeObservation,
    agent: PPO,
    device: torch.device,
    *,
    test: bool = False,
) -> pl.DataFrame:
    """Run deterministic policy evaluation using frozen observation statistics.

    Args:
        cfg: Top-level experiment configuration dataclass.
        train_norm_obs: Training observation normalizer providing frozen stats.
        agent: Trained PPO agent to evaluate.
        device: Target PyTorch device for environment tensors.
        test: Whether to run final test evaluation instead of periodic validation.

    Returns:
        Polars DataFrame containing per-episode evaluation returns and lengths.

    """
    eval_env, eval_norm_obs = make_env(cfg.env, device=device, training=False)
    eval_norm_obs.obs_rms = train_norm_obs.obs_rms

    phase: str = "test" if test else "eval"
    num_episodes: int = cfg.train.test_episodes if test else cfg.train.eval_episodes
    eval_obs, _ = eval_env.reset(seed=cfg.phase_seed(phase))
    eval_stats = _RolloutStats()

    while len(eval_stats.returns) < num_episodes:
        eval_action, _, _ = agent.get_action(eval_obs, deterministic=True)
        eval_obs, _, _, _, eval_info = eval_env.step(eval_action)

        _record_episode_stats(eval_info, eval_stats)

    eval_env.close()
    return pl.DataFrame({
        "episode": list(range(1, len(eval_stats.returns) + 1)),
        "return": eval_stats.returns,
        "cost": eval_stats.costs,
        "violation": [c > cfg.env.cost_limit for c in eval_stats.costs],
        "cost_ratio": [
            c / cfg.env.cost_limit if cfg.env.cost_limit > 0 else float("nan")
            for c in eval_stats.costs
        ],
        "length": eval_stats.lengths,
    })


def render_eval(
    cfg: ExperimentConfig,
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

    for ep in range(cfg.train.render_episodes):
        obs, _ = env.reset(seed=cfg.phase_seed("render", ep))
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


def seed_everything(seed: int) -> None:
    """Seed PyTorch (CPU & CUDA) RNGs for reproducibility.

    Args:
        seed: Non-negative 31-bit integer seed.

    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(mode=True, warn_only=True)


def save_run_manifest(cfg: ExperimentConfig, master_seed: int | None) -> None:
    """Save exact resolved seeds and config so runs are reproducible standalone.

    Args:
        cfg: Experiment configuration for the current run.
        master_seed: Master seed used to sample this run's root seed, if any.

    """
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "config_hash": cfg.config_hash,
        "master_seed": master_seed,
        "root_seed": cfg.train.seed,
        "resolved_seeds": {
            "pytorch": cfg.phase_seed("train"),
            "train_env_reset_update_1": cfg.phase_seed("train", 1),
            "eval_env_reset": cfg.phase_seed("eval"),
            "test_env_reset": cfg.phase_seed("test"),
            "render_env_resets": [
                cfg.phase_seed("render", ep) for ep in range(cfg.train.render_episodes)
            ],
        },
        "versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "gymnasium": gym.__version__,
            "polars": pl.__version__,
        },
        "config": asdict(cfg),
    }
    cfg.manifest_path.write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )


def run_single(
    cfg: ExperimentConfig | None = None,
) -> tuple[
    ExperimentConfig,
    gym.wrappers.vector.NormalizeObservation,
    PPO,
]:
    """Initialize components and run training for a single seed configuration.

    Args:
        cfg: Experiment configuration for the current run.

    Returns:
        Tuple of experiment configuration, observation normalizer, and trained agent.

    Raises:
        ValueError: If environment observation or action spaces lack shapes.

    """
    exp_cfg: ExperimentConfig = ExperimentConfig() if cfg is None else cfg
    seed_everything(exp_cfg.phase_seed("train"))
    device: torch.device = torch.device(exp_cfg.device)

    env, norm_obs_env = make_env(exp_cfg.env, device=device)

    obs_shape: tuple[int, ...] | None = env.single_observation_space.shape
    action_shape: tuple[int, ...] | None = env.single_action_space.shape
    if obs_shape is None or action_shape is None:
        msg = "Environment spaces must have defined shapes."
        raise ValueError(msg)

    state_dim: int = obs_shape[0]
    action_dim: int = action_shape[0]

    agent_cls: type[PPO] = _AGENT_REGISTRY[type(exp_cfg.agent)]
    agent: PPO = agent_cls(
        state_dim=state_dim,
        action_dim=action_dim,
        device=device,
        cfg=exp_cfg.agent,
        cost_limit=exp_cfg.env.cost_limit,
    )
    buffer: RolloutBuffer = RolloutBuffer(
        buffer_size=exp_cfg.train.buffer_size,
        state_dim=state_dim,
        action_dim=action_dim,
        device=device,
        num_envs=exp_cfg.env.num_envs,
    )

    train(exp_cfg, env, norm_obs_env, agent, buffer)
    env.close()
    return exp_cfg, norm_obs_env, agent


def run_suite(
    base_cfg: ExperimentConfig,
    seeds: list[int],
    *,
    master_seed: int | None = None,
    render_last: bool = False,
    overwrite: bool = False,
) -> pl.DataFrame:
    """Execute a multi-seed experiment suite for a given configuration.

    Args:
        base_cfg: Experiment configuration for the current run.
        seeds: List of seeds to run the experiment with.
        master_seed: Master seed used to sample this run's root seed.
        render_last: Whether to render the last run or not.
        overwrite: Whether to delete existing run artifacts and rerun from scratch.

    Returns:
        Concatenated Polars DataFrame of test episode metrics across all seeds.

    """
    all_test_metrics: list[pl.DataFrame] = []
    last_run: (
        tuple[ExperimentConfig, gym.wrappers.vector.NormalizeObservation, PPO] | None
    ) = None

    for seed in seeds:
        seed_cfg = replace(base_cfg, train=replace(base_cfg.train, seed=seed))

        if overwrite and seed_cfg.run_dir.exists():
            logger.info(
                "[%s | %s] Overwriting existing run for seed %d",
                seed_cfg.algo_name,
                seed_cfg.config_hash,
                seed,
            )
            for file in seed_cfg.run_dir.iterdir():
                file.unlink()
            seed_cfg.run_dir.rmdir()

        if seed_cfg.test_metrics_path.exists():
            logger.info(
                "[%s | %s] Skipping completed seed %d",
                seed_cfg.algo_name,
                seed_cfg.config_hash,
                seed,
            )
            # noinspection PyTypeChecker
            existing_df: pl.DataFrame = pl.read_parquet(
                source=seed_cfg.test_metrics_path
            )
            all_test_metrics.append(existing_df)
            continue

        if seed_cfg.ckpt_path.exists() and seed_cfg.metrics_path.exists():
            seed_cfg = replace(seed_cfg, train=replace(seed_cfg.train, resume=True))

        logger.info(
            "[%s | %s] Running seed %d",
            seed_cfg.algo_name,
            seed_cfg.config_hash,
            seed,
        )

        save_run_manifest(seed_cfg, master_seed=master_seed)
        run_cfg, run_norm_obs_env, run_agent = run_single(seed_cfg)

        load_checkpoint(run_cfg, run_norm_obs_env, run_agent)
        test_metrics: pl.DataFrame = evaluate(
            run_cfg, run_norm_obs_env, run_agent, run_agent.device, test=True
        ).with_columns(
            pl.lit(seed).alias("seed"),
            pl.lit(run_agent.global_step).alias("global_step"),
        )
        # noinspection PyTypeChecker
        test_metrics.write_parquet(run_cfg.test_metrics_path)
        all_test_metrics.append(test_metrics)
        last_run = (run_cfg, run_norm_obs_env, run_agent)

    summary_df: pl.DataFrame = pl.concat(all_test_metrics)
    logger.info(
        "[%s | %s] Summary across %d seeds:\n%s",
        base_cfg.algo_name,
        base_cfg.config_hash,
        len(seeds),
        summary_df.describe(),
    )

    if render_last and last_run is not None:
        render_eval(*last_run, last_run[2].device)

    return summary_df
