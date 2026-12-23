# GitHub Copilot Instructions — Safe RL Master's Thesis

## Tech Stack & Standards
- **Python:** 3.14.11 — always use modern built-in generics (`list[...]`, `dict[...]`, `tuple[...]`) and union syntax (`X | None`). Never import `List`, `Dict`, `Tuple`, or `Optional` from `typing`.
- **Libraries:** PyTorch (CUDA), `gymnasium[mujoco]`, and `polars` (never use `pandas`).
- **Linter:** Strict **Ruff** compliance — include explicit parameter and return type annotations on all functions/methods, write concise Google-style docstrings, avoid magic numbers, and keep imports cleanly sorted.

## Architecture & Safe RL Rules
- **Project Context & Workflow:** Always respect the current milestone, folder structure, and emergent design / incremental refactoring status documented in `CONTEXT.md`.
- **Modularity (Composition over Inheritance):** Build small, composable PyTorch modules (`MLPBackbone`, `GaussianPolicy`, `SquashedGaussianPolicy`, `ValueHead`, `QValueHead`). Keep actor and critic backbones separate by default.
- **Action & Cost Handling:**
  - Never normalize or scale cost signals (`info["cost"]`).
  - For on-policy algorithms (PPO, FOCOPS, CSPO), store **unclipped** actions in rollout buffers so `log_prob` calculations remain mathematically exact.

## Git Conventions
- Use **Conventional Commits** (`feat:`, `fix:`, `refactor:`, `docs:`, `chore:`) with concise, imperative descriptions (e.g., `refactor: extract MLPBackbone into networks.py`).
