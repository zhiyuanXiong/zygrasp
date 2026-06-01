# Agent Instructions

- After experimental runs, smoke tests, installs, build attempts, or diagnostics, remove temporary artifacts created by the agent before ending the turn.
- Temporary artifacts include `.tmp`, `tmp`, `temp`, smoke-test files, pip unpack/cache folders, and build caches such as `build`, `dist`, `*.egg-info`, and `__pycache__` when they were created by the agent.
- Do not delete source code, scripts, documentation, checkpoints, datasets, or user-created files unless the user explicitly asks.
- Before any recursive delete, verify the resolved absolute target path is inside this workspace.
