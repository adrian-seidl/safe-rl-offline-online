# Safe RL: Offline-to-Online Continuous Control

A modular, strictly typed PyTorch implementation of continuous-control Deep Reinforcement Learning and Safe Reinforcement Learning algorithms. The codebase progresses from an unconstrained **PPO** baseline to constrained and offline-to-online Safe RL (**PPO → FOCOPS → CSPO → COX-Q → CCAC**) on **Hopper** and **Ant** velocity tasks.

> **Status:** Active development (Master's Thesis). Core neural network architectures (`BaseNetwork`, `MLP`, `Actor`, `Critic`) and strict linting/typing infrastructure are complete; rollout storage, the PPO baseline, Safe RL algorithms, and velocity-constrained Hopper/Ant benchmarks are in progress.

---

## Project Structure

```text
safe-rl-offline-online/
├── src/
│   ├── __init__.py       # Package exports
│   └── networks.py       # BaseNetwork, MLP backbone, Actor, and Critic architectures
├── main.ipynb            # Interactive experimentation and smoke tests
├── pyproject.toml        # Strict Ruff linting and formatting configuration
└── README.md
```

---

## Implemented Components

* **`BaseNetwork` (`src/networks.py`):** Base `nn.Module` providing device-aware checkpoint serialization (`save` and safe `weights_only=True` `load`).
* **`MLP` (`src/networks.py`):** Reusable two-hidden-layer multilayer perceptron with `SiLU` activations.
* **`Actor` (`src/networks.py`):** Continuous policy network mapping states to bounded actions in `[-max_action, max_action]` via `tanh` scaling.
* **`Critic` (`src/networks.py`):** Value network estimating `Q(s, a)` over concatenated state-action inputs.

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
- [x] Modular `src/` package with `BaseNetwork`, `MLP`, `Actor`, and `Critic` architectures
- [ ] Rollout buffer and **PPO** (Proximal Policy Optimization — unconstrained baseline, validated on `Hopper`)
- [ ] **FOCOPS** (First Order Constrained Optimization in Policy Space)
- [ ] **CSPO** (Constrained Safe Policy Optimization)
- [ ] **COX-Q** (Constrained Offline-to-Online Q-learning)
- [ ] **CCAC** (Constrained Conservative Actor-Critic)
- [ ] Final evaluation on **Hopper** and **Ant** velocity environments (reward/cost curves & rollouts)

---

## License

Copyright (@) 2026 Adrian Valentin Josef Seidl. All rights reserved.
