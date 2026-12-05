# Just Build Lah 2026

 What I Built — MOSFET Parameter Extraction (BSIM-BULK 107.2+)

  Who It's For: Semiconductor device modelling and PDK engineers at foundries (e.g.,
  GlobalFoundries) who spend hours manually tuning compact model parameters to match
  silicon characterization data.

  What It Does: A stateless, browser-based Python application deployed on Google
  Cloud Run that parses multi-die ProPlus .dat IV characterization files (or pre-
  loaded 5V, 8V, 12V, and 16V Power PDK HV MOSFET wafer datasets), computes the per-
  bias wafer median, runs an automated iterative multi-stage nonlinear regression
  (IdVg-lin -> gm-Vgs -> Id-Vd, capped at n <= 3) using 3 switchable semiconductor
  fitting objectives (Floored Relative, Log10 Decade, and BSIMProPlus-style Hybrid
  Log+Linear/gm-Weighted), and exports a ready-to-simulate BSIM-BULK (Berkeley
  v107.2+) SPICE .model / .lib card. It supports dual evaluation backends (OpenVAF +
  ngspice OSDI with runtime auto-detection and a vectorized Python BSIM-BULK
  surrogate), interactive Plotly curves (Id-Vg lin/log, gm-Vg, Id-Vd, % Residual
  Error, Convergence History), extracted Device FoMs (Vth, gm_max, SS, Ion/Ioff), a
  Parameter Delta table with bound-hit flags, and a cross-platform Shift+Enter fit
  hotkey.

  How Gemini Powers It (✦ Smooth Residual): Pure numerical least-squares fits often
  leave C¹ discontinuities (kinks in d(err%)/dVgs) in the residual percentage error
  curve, which degrade SPICE Newton-Raphson convergence and RF/analog distortion
  accuracy. Using the official google-genai SDK (with GEMINI_API_KEY securely bound
  via Google Cloud Secret Manager and dynamic model discovery defaulting to gemini-
  3.5-flash-lite), the app sends the fitted ~15 BSIM-BULK parameters and residual
  derivative profile to Gemini to deliberately make physically bounded parameter
  tradeoffs for a C¹-smooth, kink-free residual curve—overlaying the Gemini-tuned
  model in purple alongside the original TRF fit without ever mutating or spoiling
  the baseline extraction.

  How It Was Built: Architected contracts-first (contracts.py) and built with an
  Antigravity /swarm of parallel domain workers (data-io, physics, web-ui) + an
  automated verifier gating ruff (with C901 complexity <= 10), mypy --strict (33
  files), and pytest (40 passing unit tests), deployed continuously to Cloud Run via
  gcloud run deploy --source ..

  • Live Cloud Run App: https://bsim-bulk-extractor-574317841163.asia-southeast1.
  run.app

## Architecture

ProPlus `.dat` -> `io/proplus_parser.py` (multi-die -> wafer median) -> `extraction/pipeline.py` (2-step SciPy TRF) <-> `model/` (`OpenVAF + ngspice` | `Python surrogate`) -> `web/app.py` (Streamlit + Plotly) -> `.model` export

## Layout

just_build_lah_2026/
  .agents/
    rules/ python-style.md bsim-bulk.md
    skills/dev-workflow/ SKILL.md
  .github/workflows/ ci.yml
  docs/ CHECKPOINT.md
  src/just_build_lah_2026/
    io/ proplus_parser.py
    model/ bsim_bulk.py
    extraction/ pipeline.py
    web/ app.py
  tests/ test_main.py test_extraction.py
  Dockerfile .dockerignore pyproject.toml AGENTS.md GEMINI.md

## Local Setup & QA

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

ruff check .
ruff format --check .
mypy src tests
pytest
```

## Deploy to Google Cloud Run (No Local Docker)

```powershell
gcloud run deploy bsim-bulk-extractor `
  --source . `
  --region asia-southeast1 `
  --allow-unauthenticated
```
