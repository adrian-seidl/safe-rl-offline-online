# Safe RL: Offline-to-Online Continuous Control

A modular, strictly typed PyTorch implementation of continuous-control Deep Reinforcement Learning and Safe Reinforcement Learning algorithms. The codebase progresses from an unconstrained **PPO** baseline and a **CPPO-PID (PID-Lagrangian PPO)** online Safe RL baseline to offline-to-online Safe RL (**PPO → CPPO-PID → CSPO → COX-Q → CCAC**) on **Hopper** and **Ant** velocity tasks.

> **Status:** Active development (Master's Thesis). Core agent abstractions, centralized configurations, neural network architectures, dual-stream rollout storage, velocity-cost and PyTorch Gymnasium wrappers, reproducible multi-seed training/evaluation pipelines, unconstrained **PPO**, and **CPPO-PID** are complete; offline-to-online Safe RL algorithms (**CSPO**, **COX-Q**, **CCAC**) are in progress.

---

## Project Structure

```text
safe-rl-offline-online/
├── src/
│   ├── __init__.py       # Package exports
│   ├── base.py           # Abstract BaseAgent with standardized checkpointing
│   ├── buffers.py        # Vectorized RolloutBuffer with reward & cost GAE
│   ├── configs.py        # Frozen dataclasses & deterministic SeedSequence configs
│   ├── networks.py       # MLP backbone (LayerNorm + SiLU), GaussianActor, and ValueNetwork
│   ├── ppo.py            # Proximal Policy Optimization (PPO) agent
│   ├── ppo_lag.py        # PID-Lagrangian PPO (CPPO-PID / PPO-Lag) agent
│   ├── runner.py         # Multi-seed training, evaluation, rendering, and Parquet logging
│   └── wrappers.py       # VelocityCostWrapper and TorchVecEnvWrapper for Gymnasium
├── main.ipynb            # Interactive experimentation and training runs
├── pyproject.toml        # Strict Ruff linting and formatting configuration
└── README.md
```

---

## Implemented Components

* **`BaseAgent` (`src/base.py`):** Abstract base class providing standardized, device-aware checkpoint serialization (`save` and safe `weights_only=True` `load`) across network and optimizer states.
* **`Configs` (`src/configs.py`):** Immutable (`frozen=True, slots=True`) hyperparameter dataclasses (`EnvConfig`, `PPOConfig`, `PPOLagConfig`, `LagrangianConfig`, `TrainConfig`, `ExperimentConfig`) with config hashing and statistically independent `SeedSequence` splits across training, validation, rendering, and test phases.
* **`MLP`, `GaussianActor`, & `ValueNetwork` (`src/networks.py`):** Orthogonal-initialized MLP backbones with `LayerNorm` and `SiLU` activations, a diagonal Gaussian policy with bounded `log_std` and `rsample()`, and scalar state/cost value critics.
* **`RolloutBuffer` (`src/buffers.py`):** Pre-allocated, device-resident rollout buffer supporting parallel vectorized environments, `NEXT_STEP` autoreset masking, separate reward and cost Generalized Advantage Estimation (GAE) with truncation bootstrapping, and shuffled minibatch iteration.
* **`PPO` (`src/ppo.py`):** Clipped surrogate Proximal Policy Optimization agent with linear learning-rate annealing, gradient norm clipping, Schulman approximate KL early stopping, and full training-state checkpointing.
* **`PPOLag` (`src/ppo_lag.py`):** Constrained PPO agent using a PID-controlled Lagrange multiplier ($\lambda$) with integral anti-windup, one-sided derivative damping, dual reward/cost critics, and $(A_r - \lambda A_c) / (1 + \lambda)$ advantage scaling.
* **`Environment Wrappers` (`src/wrappers.py`):** `VelocityCostWrapper` for binary forward x-velocity cost emission and `TorchVecEnvWrapper` bridging Gymnasium vector environments and PyTorch tensors with action clamping and autoreset masks.
* **`Runner & Logging` (`src/runner.py`):** Fault-tolerant single-seed and multi-seed suite execution with automatic checkpoint resume, constraint-aware best-model selection, deterministic evaluation/rendering, JSON reproducibility manifests, and Polars Parquet metrics logging.

---

## Setup & Installation

Requires **Python 3.14+** and a CUDA-capable GPU (optional; automatically falls back to CPU).

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd safe-rl-offline-online
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install torch gymnasium[mujoco] polars ruff
   ```

---

## Code Quality & Linting

This project enforces strict static typing and formatting using **Ruff** (`select = ["ALL"]` with `preview = true`):

```bash
ruff format --check .
ruff check --preview .
```

---

## Roadmap

- [x] Project scaffolding and strict Ruff configuration
- [x] Modular `src/` package with `BaseAgent`, `Configs`, `MLP`, `GaussianActor`, `ValueNetwork`, `RolloutBuffer`, and Gymnasium wrappers
- [x] Reproducible multi-seed `runner.py` pipeline with Polars Parquet logging and JSON manifests
- [x] **PPO** (Proximal Policy Optimization — unconstrained baseline)
- [x] **CPPO-PID / PPO-Lag** (PID-Lagrangian PPO — online Safe RL baseline)
- [ ] **CSPO** (Constrained-Sensitive Policy Optimization)
- [ ] **COX-Q** (Constrained Offline-to-Online Q-learning)
- [ ] **CCAC** (Constrained Conservative Actor-Critic)
- [ ] Final benchmark evaluation on **Hopper** and **Ant** velocity environments (reward/cost curves & rollouts)

---

## License

Copyright (@) 2026 Adrian Valentin Josef Seidl. All rights reserved.
