# Project Context: Master's Thesis Safe RL

## 1. Current Status & Milestone
- **Current Focus (Milestone 2 → Milestone 3):** The modular `src/` package, multi-seed experiment runner (`runner.py`), unconstrained **PPO** baseline, and **CPPO-PID (`PPOLag`)** online Safe RL baseline are implemented and verified. Next up: running full multi-seed velocity-constrained benchmarks on `Hopper-v5` and `Ant-v5`, generating offline replay datasets, and implementing offline-to-online Safe RL algorithms (**CSPO**, **COX-Q**, **CCAC**).
- **Visual & Evaluation Goal:**
  1. Multi-seed learning & safety curves (episodic return, episodic cost, violation rate, cost ratio, and Lagrange multiplier λ over timesteps) from Polars `.parquet` logs (`metrics.parquet`, `eval_metrics.parquet`, `test_metrics.parquet`).
  2. Interactive deterministic policy inspection via `render_eval` (`render_mode="human"` with frozen `NormalizeObservation` statistics).
- **Algorithm Status:**
  - [x] **PPO** (Unconstrained baseline — complete)
  - [x] **CPPO-PID / `PPOLag`** (PID-Lagrangian PPO online Safe RL baseline — complete)
  - [ ] **CSPO** (Constrained-Sensitive Policy Optimization)
  - [ ] **COX-Q** (Constrained Offline-to-Online Q-learning)
  - [ ] **CCAC** (Constrained Conservative Actor-Critic)

## 2. Current Folder & File Structure
```text
safe-rl-offline-online/
├── src/
│   ├── __init__.py       # Public package exports
│   ├── base.py           # Abstract BaseAgent with weights_only=True checkpointing
│   ├── buffers.py        # Pre-allocated RolloutBuffer with reward & cost GAE
│   ├── configs.py        # Frozen dataclasses, config hashing & SeedSequence splits
│   ├── networks.py       # MLP (LayerNorm + SiLU), GaussianActor, and ValueNetwork
│   ├── ppo.py            # Proximal Policy Optimization (PPO) agent
│   ├── ppo_lag.py        # PID-Lagrangian PPO (CPPO-PID / PPO-Lag) agent
│   ├── runner.py         # Multi-seed training, evaluation, rendering & Parquet logging
│   └── wrappers.py       # VelocityCostWrapper & TorchVecEnvWrapper for Gymnasium
├── runs/                 # Auto-generated artifacts: <env>/<algo>/<config_hash>/seed_<n>/
├── main.ipynb            # Interactive experimentation, suite execution & plotting
├── pyproject.toml        # Strict Ruff linting and formatting configuration (select = ["ALL"])
├── README.md             # Project overview, architecture & roadmap
└── CONTEXT.md            # This status and architecture file
```

## 3. Established Architecture & Design Decisions
- **Tech Stack & Quality:** Python 3.14+, PyTorch (CPU & CUDA), `gymnasium[mujoco]`, Polars, strict **Ruff** (`select = ["ALL"]`, `preview = true`), Google-style docstrings.
- **Reproducibility & Experiment Management (`configs.py`, `runner.py`):**
  - Immutable `@dataclass(frozen=True, slots=True)` configs (`EnvConfig`, `PPOConfig`, `PPOLagConfig`, `LagrangianConfig`, `TrainConfig`, `ExperimentConfig`).
  - Statistically independent 31-bit seeds derived via `np.random.SeedSequence` across `train`, `eval`, `render`, and `test` phases, logged to `manifest.json`.
  - Fault-tolerant `run_suite` with automatic checkpoint resume (`agent.pt`, `env_stats.pt`) and constraint-aware best-checkpoint selection (`best_agent.pt`, `best_env_stats.pt` prioritizing `mean_cost <= cost_limit`).
- **Environments & Cost Signal (`wrappers.py`):**
  - `Hopper-v5` & `Ant-v5` vectorized environments with binary step cost ($c_t \in \{0, 1\}$) emitted by `VelocityCostWrapper` (`x_velocity > velocity_limit`, e.g., `0.7402` on Hopper with `cost_limit = 25.0`).
  - Observations are normalized via `NormalizeObservation` (and clipped to `[-obs_clip, obs_clip]`); **costs are never scaled or normalized**.
  - `TorchVecEnvWrapper` handles Gymnasium v1.0+ `AutoresetMode.NEXT_STEP` via `info["valid_mask"]` so dummy autoreset transitions are excluded from advantage normalization and minibatch updates.
- **Networks (`networks.py`):**
  - Separate `MLP` backbones (`hidden_dims=(256, 256)`, orthogonal initialization, `LayerNorm`, `SiLU`) for actor, reward critic, and cost critic to prevent gradient interference.
  - On-policy (`PPO`, `PPOLag`, `CSPO`): Unbounded `GaussianActor` (`output_std=0.01`, clamped `log_std`); `RolloutBuffer` stores **unclipped** actions for exact `log_prob` evaluation while `TorchVecEnvWrapper` clamps actions sent to the environment.
  - Off-policy (`COX-Q`, `CCAC`): Will add `SquashedGaussianActor` (`tanh` + Jacobian log-det correction) and Q-critics.
- **PID-Lagrangian Control (`ppo_lag.py`):**
  - Dual multiplier $\lambda \ge 0$ updated via PID control (`kp`, `ki` with `[0, max_lambda]` anti-windup, one-sided `kd` derivative on cost spikes).
  - Reward advantages are standardized (`mean=0, std=1`); cost advantages are zero-centered only (`mean=0`) and combined via $(A_r - \lambda A_c) / (1 + \lambda)$.
- **Logging (`runner.py`):**
  - Per-update training metrics and periodic/final deterministic evaluation episodes are persisted as Polars `.parquet` files (`metrics.parquet`, `eval_metrics.parquet`, `test_metrics.parquet`).

## 4. Current Questions & Next Design Steps
- **Offline Dataset Collection:** What is the cleanest schema and storage format (e.g., `.pt` or `.parquet` / `.npz` trajectories with `obs`, `action`, `reward`, `cost`, `next_obs`, `terminated`, `truncated`) to export replay datasets from trained `PPO` / `PPOLag` policies for offline-to-online training?
- **CSPO & Off-Policy Integration:** How should `CSPO` (Constrained-Sensitive Policy Optimization) and `COX-Q` / `CCAC` (off-policy replay buffer + twin Q-critics + twin cost Q-critics) plug into `_AGENT_REGISTRY` and `runner.py` with minimal changes to the existing evaluation and logging pipeline?
