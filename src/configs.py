# Copyright (c) 2026 Adrian Valentin Josef Seidl
"""Centralized configuration dataclasses for RL experiments."""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np


@dataclass(frozen=True, slots=True)
class EnvConfig:
    """Safety, normalization, and vectorization configuration for an environment.

    Attributes:
        env_id: Gymnasium environment identifier.
        num_envs: Number of parallel vectorized environments during training.
        eval_num_envs: Number of parallel environments during evaluation.
        gamma: Discount factor used for running return variance normalization.
        obs_clip: Symmetric clipping bound for normalized observations.
        reward_clip: Symmetric clipping bound for normalized rewards.
        norm_eps: Numerical stability epsilon for observation/reward normalizers.
        velocity_limit: Optional forward x-velocity threshold for cost emission.
        cost_limit: Episodic cost budget threshold used to measure violations.

    """

    env_id: str = "Hopper-v5"
    num_envs: int = 16
    eval_num_envs: int = 1
    gamma: float = 0.99
    obs_clip: float = 10.0
    reward_clip: float = 10.0
    norm_eps: float = 1e-8
    velocity_limit: float | None = 0.7402
    cost_limit: float = 25.0


@dataclass(frozen=True, slots=True)
class MLPConfig:
    """Architecture and initialization configuration for an MLP backbone.

    Attributes:
        hidden_dims: Width of each hidden layer.
        hidden_std: Orthogonal weight gain for hidden layers.
        output_std: Orthogonal weight gain for output layer.

    """

    hidden_dims: tuple[int, ...] = (256, 256)
    hidden_std: float = 2**0.5
    output_std: float = 1.0


@dataclass(frozen=True, slots=True)
class ActorConfig(MLPConfig):
    """Architecture and distribution configuration for a Gaussian actor.

    Attributes:
        output_std: Orthogonal weight gain for the actor mean output layer.
        init_log_std: Initial value for the learnable log standard deviation.
        log_std_bounds: Minimum and maximum clipping bounds for log standard deviation.

    """

    output_std: float = 0.01
    init_log_std: float = -0.5
    log_std_bounds: tuple[float, float] = (-5.0, 0.0)


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Base hyperparameter configuration shared across RL agents.

    Attributes:
        lr: Base learning rate for network optimizers.
        adam_eps: Numerical stability epsilon for Adam optimizers.

    """

    algo_name: ClassVar[str] = "agent"
    lr: float = 3e-4
    adam_eps: float = 1e-5


@dataclass(frozen=True, slots=True)
class PPOConfig(AgentConfig):
    """Configuration for PPO agent.

    actor: Architecture and distribution configuration for the actor network.
    critic: Architecture and initialization configuration for the critic network.
    gamma: Discount factor for future rewards.
    gae_lambda: Smoothing parameter for Generalized Advantage Estimation (GAE).
    advantage_eps: Numerical stability epsilon for advantage normalization.
    anneal_lr: Whether to linearly anneal the learning rate to zero over training.
    update_epochs: Number of passes over the rollout buffer per update.
    minibatch_size: Number of transitions per gradient update minibatch.
    max_grad_norm: Maximum L2 norm for gradient clipping.
    clip_epsilon: Surrogate objective clipping threshold.
    log_ratio_clip: Symmetric clamp bound for policy log-probability ratios.
    entropy_coef: Weight of the policy entropy bonus in the actor loss.
    target_kl: Optional KL divergence threshold for early-stopping update epochs.

    """

    algo_name: ClassVar[str] = "ppo"

    actor: ActorConfig = field(default_factory=ActorConfig)
    critic: MLPConfig = field(default_factory=MLPConfig)

    gamma: float = 0.99
    gae_lambda: float = 0.95
    advantage_eps: float = 1e-8

    anneal_lr: bool = True
    update_epochs: int = 10
    minibatch_size: int = 256
    max_grad_norm: float = 0.5

    clip_epsilon: float = 0.2
    log_ratio_clip: float = 20.0
    entropy_coef: float = 0.0
    target_kl: float | None = 0.03


@dataclass(frozen=True, slots=True)
class LagrangianConfig:
    """PID controller configuration for adaptive Lagrange multiplier updates.

    Attributes:
        kp: Proportional gain reacting to immediate constraint violation error.
        ki: Integral gain accumulating cumulative constraint violation error.
        kd: Derivative gain damping positive cost-rate spikes.
        init_lambda: Initial Lagrange multiplier value.
        max_lambda: Optional upper bound clamping the Lagrange multiplier.

    """

    kp: float = 0.1
    ki: float = 0.01
    kd: float = 0.01
    init_lambda: float = 0.0
    max_lambda: float | None = 100.0


@dataclass(frozen=True, slots=True)
class PPOLagConfig(PPOConfig):
    """Configuration for PID-Lagrangian PPO (CPPO-PID / PPO-Lag) agent.

    Attributes:
        cost_critic: Architecture and initialization configuration for the cost critic.
        cost_gamma: Discount factor for future costs.
        cost_gae_lambda: Smoothing parameter for cost Generalized Advantage Estimation.
        cost_lr: Initial Adam learning rate for the cost critic optimizer.
        lagrangian: PID controller hyperparameters for the Lagrange multiplier.

    """

    algo_name: ClassVar[str] = "ppo_lag"

    cost_critic: MLPConfig = field(default_factory=MLPConfig)
    cost_gamma: float = 0.99
    cost_gae_lambda: float = 0.95
    cost_lr: float = 3e-4
    lagrangian: LagrangianConfig = field(default_factory=LagrangianConfig)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Configuration for PPO training and evaluation.

    Attributes:
        buffer_size: Number of rollout steps per environment before each update.
        total_timesteps: Total environment interaction steps across training.
        log_every: Update interval for logging training progress.
        metrics_window: Sliding window size for rolling episode statistics.
        save_every: Update interval for saving checkpoints and metrics.
        eval_every_steps: Timestep interval for periodic deterministic evaluation.
        eval_episodes: Number of episodes used during deterministic evaluation.
        test_episodes: Number of episodes used during final test evaluation.
        render_episodes: Number of episodes rendered in interactive evaluation.
        seed: Root random seed deterministically split across train/eval/render/test.
        resume: Whether to resume training from an existing checkpoint.
        run_root: Root directory for storing run outputs.

    """

    buffer_size: int = 128
    total_timesteps: int = 1_000_000
    log_every: int = 10
    metrics_window: int = 20
    save_every: int = 25
    eval_every_steps: int = 20_000
    eval_episodes: int = 10
    test_episodes: int = 20
    render_episodes: int = 3
    seed: int = 42
    resume: bool = False
    run_root: Path = Path("runs")


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Top-level configuration composing environment, agent, and run settings.

    Attributes:
        env: Environment safety, normalization, and vectorization configuration.
        agent: PPO agent network and optimization hyperparameters.
        train: Training loop, checkpointing, and evaluation settings.
        device: Target compute device string ("cpu" or "cuda").

    """

    env: EnvConfig = field(default_factory=EnvConfig)
    agent: AgentConfig = field(default_factory=PPOConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    device: str = "cpu"

    @property
    def algo_name(self) -> str:
        """The algorithm identifier for the configured agent."""
        return self.agent.algo_name

    @staticmethod
    def sample_seeds(num_seeds: int, master_seed: int = 2026) -> list[int]:
        """Deterministically sample N independent 31-bit seeds from a master seed.

        Args:
            num_seeds: Number of seeds to sample.
            master_seed: Master seed controlling the reproducible seed sequence.

        Returns:
            List of non-negative 31-bit integer seeds.

        Raises:
            ValueError: If num_seeds < 1 or master_seed < 0.

        """
        if num_seeds < 1:
            msg = f"num_seeds must be >= 1, got {num_seeds}."
            raise ValueError(msg)
        children = np.random.SeedSequence(master_seed).spawn(num_seeds)
        return [
            int(child.generate_state(1, dtype=np.uint32)[0] & 0x7FFF_FFFF)
            for child in children
        ]

    def phase_seed(self, phase: str, index: int = 0) -> int:
        """Derive a deterministic, statistically independent 31-bit seed for a phase.

        Args:
            phase: Execution phase ("train", "eval", "render", or "test").
            index: Optional sub-index within the phase (e.g., update or episode).

        Returns:
            Deterministic non-negative integer seed for Gymnasium environments.

        Raises:
            ValueError: If phase is unknown or index is negative.

        """
        phases: tuple[str, ...] = ("train", "eval", "render", "test")
        if phase not in phases:
            msg = f"Phase '{phase}' is not supported. Expected one of {phases}."
            raise ValueError(msg)
        if index < 0:
            msg = f"Index '{index}' is not supported. Expected positive integer."
            raise ValueError(msg)

        seq = np.random.SeedSequence((self.train.seed, phases.index(phase), index))
        return int(seq.generate_state(1, dtype=np.uint32)[0] & 0x7FFF_FFFF)

    @property
    def config_hash(self) -> str:
        """Short SHA-256 hash of experiment-defining hyperparameters.

        Returns:
            8-character lowercase hexadecimal digest.

        """
        ignored_train_keys: set[str] = {
            "seed",
            "resume",
            "run_root",
            "log_every",
            "save_every",
            "render_episodes",
        }
        payload: dict[str, object] = {
            "algo_name": self.algo_name,
            "env": asdict(self.env),
            "agent": asdict(self.agent),
            "train": {
                k: v
                for k, v in asdict(self.train).items()
                if k not in ignored_train_keys
            },
        }
        raw: str = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:8]

    @property
    def run_dir(self) -> Path:
        """Directory storing checkpoints, environment stats, and metrics.

        Returns:
            Path to the environment-specific run directory.

        """
        return (
            self.train.run_root
            / self.env.env_id.lower()
            / self.algo_name
            / self.config_hash
            / f"seed_{self.train.seed}"
        )

    @property
    def ckpt_path(self) -> Path:
        """Path to the serialized agent checkpoint.

        Returns:
            Path to the PyTorch checkpoint file.

        """
        return self.run_dir / "agent.pt"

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
        return self.run_dir / "best_agent.pt"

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
        return self.run_dir / "metrics.parquet"

    @property
    def eval_metrics_path(self) -> Path:
        """Path to the periodic deterministic evaluation Parquet log.

        Returns:
            Path to the Polars Parquet evaluation metrics file.

        """
        return self.run_dir / "eval_metrics.parquet"

    @property
    def test_metrics_path(self) -> Path:
        """Path to the final deterministic test evaluation Parquet log.

        Returns:
            Path to the Polars Parquet test metrics file.

        """
        return self.run_dir / "test_metrics.parquet"

    @property
    def manifest_path(self) -> Path:
        """Path to the human-readable JSON reproducibility manifest.

        Returns:
            Path to the JSON run manifest file.

        """
        return self.run_dir / "manifest.json"
