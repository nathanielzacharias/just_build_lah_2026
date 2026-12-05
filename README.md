# Just Build Lah 2026

Browser-based Python 3.11+ application for automated BSIM-BULK (Berkeley v107.2+) compact model parameter extraction from ProPlus semiconductor parameter analyzer `.dat` files, targeting a 5V EDFET NMOS demo on Google Cloud Run.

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
