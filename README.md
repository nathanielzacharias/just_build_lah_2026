# Just Build Lah 2026

Browser-based Python 3.11+ application for parsing ProPlus semiconductor parameter analyzer `.dat` files, running automated nonlinear regression parameter extraction, and generating BSIM-BULK (Berkeley v107.2+) SPICE modelcards. Deployed on Google Cloud Run.

## Architecture

`ProPlus .dat -> io/proplus_parser.py -> extraction/pipeline.py (SciPy TRF) <-> model/bsim_bulk.py -> web/app.py (Streamlit + Plotly) -> .model download`

## Layout

```text
just_build_lah_2026/
  .agents/
    rules/ python-style.md bsim-bulk.md
    skills/dev-workflow/ SKILL.md
  .github/workflows/ ci.yml
  src/just_build_lah_2026/
    io/ proplus_parser.py
    model/ bsim_bulk.py
    extraction/ pipeline.py
    web/ app.py
  tests/ test_main.py test_extraction.py
  Dockerfile .dockerignore pyproject.toml AGENTS.md GEMINI.md
```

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

## Deploy to Google Cloud Run (No Local Docker Required)

Cloud Run builds directly from `Dockerfile` via Cloud Build:

```powershell
gcloud run deploy bsim-bulk-extractor `
  --source . `
  --region asia-southeast1 `
  --allow-unauthenticated
```
