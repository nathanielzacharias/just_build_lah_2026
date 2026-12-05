# AI Coding Agent Instructions

This repository is a **Python 3.11+** project. All code, tests, and tooling must follow Pythonic best practices, clean architecture, and thorough documentation.

## Core Principles

1. **Language & Layout**:
   - Write all source code in Python 3.11+ inside `src/just_build_lah_2026/`.
   - Place all tests in `tests/` mirroring the `src/` module structure.
   - Manage dependencies, metadata, and tool configuration in `pyproject.toml`.

2. **Pythonic Style**:
   - Prefer idiomatic Python: comprehensions, generator expressions, `pathlib.Path`, `dataclasses`, context managers (`with`), `enumerate`/`zip`, and EAFP (`try`/`except`) over verbose boilerplate.
   - Keep functions small, single-purpose, and shallowly nested using early returns.
   - Avoid unnecessary wrapper classes when a module-level function or `dataclass` is cleaner.
   - Add complete type annotations (`from __future__ import annotations` when helpful) on all functions, methods, and public variables.

3. **Docstrings & Comments**:
   - Write **Google-style docstrings** for every module, class, and public function/method (including `Args:`, `Returns:`, and `Raises:` where applicable).
   - Write concise inline comments to explain **why** a non-obvious decision, invariant, or workaround exists—never restate *what* the code already says.
   - Preserve existing unrelated comments and docstrings when editing files.

4. **Testing & Verification**:
   - Write `pytest` unit tests for every new feature or bug fix.
   - Before finishing any task, run and pass all quality checks:
     - `ruff check .`
     - `ruff format --check .`
     - `mypy src tests`
     - `pytest`

5. **Git Hygiene**:
   - Keep commits focused and descriptive.
   - Never commit `.venv/`, `__pycache__/`, `.env`, or tool caches.
