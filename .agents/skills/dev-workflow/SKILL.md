---
name: dev-workflow
description: Standard agentic development workflow for implementing features, fixing bugs, and verifying Python code quality.
---

# Agentic Development Workflow

Follow this sequence for every code change in `just_build_lah_2026`:

1. **Understand & Locate**:
   - Inspect relevant files under `src/just_build_lah_2026/` and `tests/`.
   - Check `pyproject.toml` before introducing any new dependency.

2. **Plan**:
   - Break the change into small, testable units.
   - Design clean function signatures with explicit type hints.

3. **Implement**:
   - Write idiomatic Python 3.11+ code.
   - Add Google-style docstrings on all new modules, classes, and functions.
   - Add concise comments explaining *why* for any non-obvious logic.

4. **Test & Verify**:
   - Add or update `pytest` tests in `tests/`.
   - Run the full local verification suite:
     ```bash
     ruff check .
     ruff format --check .
     mypy src tests
     pytest
     ```

5. **Finalize**:
   - Review `git diff` to ensure no unintended changes, dead code, or leftover debug statements.
   - Commit with a clear, concise message.
