# Just Build Lah 2026

A Python 3.11+ project structured for clean, Pythonic development and agentic coding workflows.

## Getting Started

### Prerequisites

- Python 3.11 or higher

### Setup

```bash
python -m venv .venv
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# On macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
```

### Run

```bash
python -m just_build_lah_2026.main
```

### Quality Checks

```bash
ruff check .
ruff format --check .
mypy src tests
pytest
```

## Project Structure

```text
just_build_lah_2026/
├── .agents/              # Antigravity agent rules and skills
├── .github/workflows/    # GitHub Actions CI
├── src/
│   └── just_build_lah_2026/
│       ├── __init__.py
│       └── main.py
├── tests/
│   ├── __init__.py
│   └── test_main.py
├── AGENTS.md             # Primary instructions for AI coding agents
├── GEMINI.md             # Antigravity root rules pointer
├── pyproject.toml        # Project metadata, dependencies, and tool config
└── README.md
```

## Agentic Workflow

This repository includes `AGENTS.md`, `GEMINI.md`, and `.agents/` configurations so AI coding agents automatically follow Pythonic conventions, Google-style docstrings, type safety, and test-driven verification.
