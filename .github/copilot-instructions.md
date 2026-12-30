# GitHub Copilot Instructions — Safe RL Master's Thesis

## Tech Stack & Standards
- **Python:** 3.14+ — always use modern built-in generics (`list[...]`, `dict[...]`, `tuple[...]`) and union syntax (`X | None`). Never import `List`, `Dict`, `Tuple`, or `Optional` from `typing`. Use `@override` from `typing` when overriding superclass methods.
- **Libraries:** PyTorch (CPU & CUDA), `gymnasium[mujoco]`, and `polars` (never use `pandas`).
- **Linter & Type Checking:** Strict **Ruff** compliance (`select = ["ALL"]`, `preview = true`) — include explicit parameter and return type annotations on all functions/methods, write concise Google-style docstrings (with `Attributes:` on all classes/dataclasses), avoid magic numbers, respect Ruff complexity limits (`max-args = 5`, `max-locals = 15`), and keep imports cleanly sorted.

## Architecture & Safe RL Rules
- **Project Context & Workflow:** Always respect the current milestone, folder structure, and architectural decisions documented in `CONTEXT.md`.
- **Modularity & Configs:**
  - Keep hyperparameters in immutable `@dataclass(frozen=True, slots=True)` configs in `src/configs.py`, and derive deterministic RNG seeds exclusively via `ExperimentConfig.phase_seed` / `sample_seeds` (`np.random.SeedSequence`).
  - Build small, composable PyTorch modules in `src/networks.py` (`MLP`, `GaussianActor`, `ValueNetwork`, and future `SquashedGaussianActor` / `QNetwork`). Keep actor, reward critic, and cost critic backbones separate by default.
  - Inherit agents from `BaseAgent` (`src/base.py`) and register new agent/config pairs in `_AGENT_REGISTRY` (`src/runner.py`). Ensure `state_dict()` only stores tensors and Python primitives compatible with `torch.load(..., weights_only=True)`.
- **Environment, Action & Cost Handling:**
  - Never normalize or scale cost signals (`info["cost"]`, `cost_advantages`).
  - Respect Gymnasium v1.0+ `AutoresetMode.NEXT_STEP`: filter out dummy post-termination transitions using `info["valid_mask"]` in `RolloutBuffer` during advantage normalization and minibatch sampling.
  - For on-policy algorithms (`PPO`, `PPOLag`, `CSPO`), store **unclipped** actions in `RolloutBuffer` so `log_prob` calculations remain mathematically exact while `TorchVecEnvWrapper` clamps actions sent to the environment.

## Git Conventions
- Use **Conventional Commits** (`feat:`, `fix:`, `refactor:`, `docs:`, `chore:`) with concise, imperative descriptions (e.g., `feat: add CSPO agent and config`).
