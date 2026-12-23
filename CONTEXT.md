# Project Context: Master's Thesis Safe RL

## 1. Current Status & Milestone
- **Current Focus (Milestone 1):** Minimal **PPO smoke test** in `main.ipynb` on `Hopper-v5` (or `Ant-v5`) to get the end-to-end pipeline (Environment → Policy → Update → Logging → Visualization) running and verify that the agent learns.
- **Visual Goal:** 
  1. Learning curve plot (episode reward & episode length over timesteps) directly from the Polars log.
  2. Visual inspection of the trained agent (MuJoCo `render_mode="rgb_array"` + `RecordVideo` or inline video in the notebook).
- **Next Step after Smoke Test:** Integrate `VelocityCostWrapper` and extract stable building blocks (`envs.py`, `networks.py`) following an emergent design approach before starting FOCOPS.
- **Algorithm Status:**
  - [ ] **PPO (In Progress – Smoke Test)**
  - [ ] FOCOPS
  - [ ] CSPO
  - [ ] COX-Q
  - [ ] CCAC

## 2. Current Folder & File Structure (Emergent Design Status)
```text
.
├── main.ipynb        # Current home for everything: PPO smoke test, networks, rollout, logging & plots
└── CONTEXT.md        # This status and architecture file
```
*(No extracted `.py` modules yet; slicing happens once PPO visibly learns in the smoke test.)*

## 3. Established Architecture & Design Decisions
- **Tech Stack & Quality:** Python 3.14.11, PyTorch (CUDA 3.15), `gymnasium[mujoco]`, Polars, strict **Ruff** linter rules, **GitHub Copilot** in the editor.
- **Environments:** `Hopper` & `Ant` (`gymnasium[mujoco]`). Standard reward first during the smoke test; afterward binary cost signal ($c_t \in \{0, 1\}$) via `info["cost"]` (Hopper: $|v_x| > v_{\text{limit}}$, Ant: $\sqrt{v_x^2 + v_y^2} > v_{\text{limit}}$).
- **Normalization:** Observations are normalized (`NormalizeObservation`), **costs are never scaled or normalized**.
- **Networks (Modular):** Separation of `MLPBackbone` and heads (`GaussianPolicy`, `ValueHead`). Separate backbones for actor and critic (default to prevent gradient interference later in Safe RL).
- **Action Handling:** 
  - On-Policy (PPO, FOCOPS, CSPO): Unbounded `GaussianPolicy` + `ClipAction` wrapper; rollout buffer stores **unclipped** actions for exact `log_prob` computation.
  - Off-Policy (COX-Q, CCAC): Later `SquashedGaussianPolicy` (`tanh` + Jacobian correction).
- **Logging:** Polars `DataFrame` for episode metrics (collect in Python lists during rollouts, convert to `pl.DataFrame` at the end of an episode/batch).

## 4. Current Questions for the Sparring Partner (for the First Chat)
- Which lean **component breakdown inside `main.ipynb`** (classes/functions with type hints) is ideal for the PPO smoke test so extracting into `.py` files later is painless?
- Which state-of-the-art functions from `gymnasium` / `torch` / `polars` help for **fast visual feedback** (rendering/video + metric plots) in the notebook?