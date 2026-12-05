# AI Coding Agent Instructions

project: just_build_lah_2026
runtime: Python 3.11+ (src/ layout, pyproject.toml)
domain: 5V EDFET NMOS parameter extraction for BSIM-BULK v107.2+ (SPICE LEVEL=70)
checkpoint: docs/CHECKPOINT.md

## Code & Style Standards

- Write idiomatic Python 3.11+: comprehensions, `pathlib.Path`, `dataclasses`, context managers, EAFP, shallow nesting with early returns.
- Enforce strict typing (`mypy --strict`, `from __future__ import annotations`, `numpy.typing.NDArray[np.float64]`).
- Write Google-style docstrings on every module, class, and public function (`Args:`, `Returns:`, `Raises:`).
- Write inline comments only for non-obvious *why* (device physics invariants, numerical guards, SPICE unit conversions).

## Domain Architecture

- **Input**: ProPlus `.dat` (single-die, multi-die, or multi-file) -> per-bias wafer median + die spread.
- **Extraction (IdVg-lin)**: 2-step bounded TRF (`scipy.optimize.least_squares`):
  1. `VTH0`, `NFACTOR` pre-fit (subthreshold / `gm`-max).
  2. Mobility (`U0`, `UA`, `UB`, `UC`) + resistance (`RDSW`, `PRWG`, `PRWB`) fit (strong inversion).
- **Backends**: Dual evaluators behind `ModelEvaluator` protocol — `OpenVAF + ngspice (>= 40)` (pre-compiled `.osdi` in Cloud Run `Dockerfile`, runtime auto-detect) and analytical `Python surrogate`.
- **UI**: Streamlit + Plotly (`Id-Vg` lin/log, `gm-Vg`, `Id-Vd`, `%` residuals, backend toggle, editable bounds, `.model` download).

## Quality Gates (Mandatory Before Commit)

1. `ruff check .`
2. `ruff format --check .`
3. `mypy src tests`
4. `pytest`

Never commit `.venv/`, caches, `.env`, or secrets.
