---
description: Pythonic coding, docstring, and commenting standards for this repository.
---

# Python Style & Documentation Rules

- **Target version**: Python 3.11+ (`requires-python = ">=3.11"`).
- **Formatting & Linting**: Follow `ruff` rules configured in `pyproject.toml` (100-char line length, Google docstring convention `D`, `UP`, `B`, `SIM`, `I`).
- **Type Checking**: Code must pass `mypy --strict` (`strict = true` in `pyproject.toml`).
- **Docstrings**: Every module, public class, and public function/method must have a clear Google-style docstring.
- **Comments**: Explain non-obvious *why* (edge cases, invariants, ordering constraints), not *what*.
- **Standard Library First**: Prefer `pathlib`, `dataclasses`, `functools`, `itertools`, and `collections.abc` before adding third-party dependencies.
