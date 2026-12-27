# Safe RL: Offline-to-Online Continuous Control

A modular, strictly typed PyTorch implementation of continuous-control Deep Reinforcement Learning and Safe Reinforcement Learning algorithms. The codebase progresses from an unconstrained **PPO** baseline to constrained and offline-to-online Safe RL (**PPO → FOCOPS → CSPO → COX-Q → CCAC**) on **Hopper** and **Ant** velocity tasks.

> **Status:** Active development (Master's Thesis). Core agent abstractions, neural network architectures, vectorized rollout storage, PyTorch Gymnasium wrappers, and the unconstrained **PPO** baseline are complete; Safe RL algorithms and velocity-constrained Hopper/Ant benchmarks are in progress.

---

## Project Structure

```text
safe-rl-offline-online/
├── src/
│   ├── __init__.py       # Package exports
│   ├── base.py           # Abstract BaseAgent with standardized checkpointing
│   ├── buffers.py        # Vectorized RolloutBuffer with GAE computation
│   ├── networks.py       # MLP backbone, GaussianActor, and ValueNetwork
│   ├── ppo.py            # Proximal Policy Optimization (PPO) agent & config
│   └── wrappers.py       # TorchVecEnvWrapper bridging Gymnasium and PyTorch
├── main.ipynb            # Interactive experimentation and training runs
├── pyproject.toml        # Strict Ruff linting and formatting configuration
└── README.md
```

---

## Implemented Components

* **`BaseAgent` (`src/base.py`):** Abstract base class providing standardized, device-aware checkpoint serialization (`save` and safe `weights_only=True` `load`) across network and optimizer states.
* **`MLP` (`src/networks.py`):** Reusable two-hidden-layer multilayer perceptron with orthogonal weight initialization and `SiLU` activations.
* **`GaussianActor` (`src/networks.py`):** Diagonal Gaussian policy network supporting reparameterized sampling (`rsample`), deterministic evaluation, and log-probability/entropy computation.
* **`ValueNetwork` (`src/networks.py`):** State-value critic network estimating $V(s)$.
* **`RolloutBuffer` (`src/buffers.py`):** Pre-allocated, device-resident rollout buffer supporting parallel environments, Generalized Advantage Estimation (GAE) with proper `terminated` vs. `truncated` bootstrapping, and shuffled minibatch iteration.
* **`PPO` (`src/ppo.py`):** Clipped surrogate Proximal Policy Optimization agent with gradient norm clipping, optional KL early stopping, and full training-state checkpointing.
* **`TorchVecEnvWrapper` (`src/wrappers.py`):** Gymnasium `VectorWrapper` handling tensor conversions, action-space clipping, and `final_obs` extraction on episode truncation.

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
- [x] Modular `src/` package with `BaseAgent`, `MLP`, `GaussianActor`, `ValueNetwork`, `RolloutBuffer`, and `TorchVecEnvWrapper`
- [x] **PPO** (Proximal Policy Optimization — unconstrained baseline)
- [ ] Unconstrained PPO validation and Polars logging pipeline on `Hopper` and `Ant`
- [ ] **FOCOPS** (First Order Constrained Optimization in Policy Space)
- [ ] **CSPO** (Constrained Safe Policy Optimization)
- [ ] **COX-Q** (Constrained Offline-to-Online Q-learning)
- [ ] **CCAC** (Constrained Conservative Actor-Critic)
- [ ] Final evaluation on **Hopper** and **Ant** velocity environments (reward/cost curves & rollouts)

---

## License

Copyright (@) 2026 Adrian Valentin Josef Seidl. All rights reserved.
