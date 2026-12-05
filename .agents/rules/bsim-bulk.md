---
description: Domain rules for 5V EDFET NMOS, ProPlus .dat parsing, BSIM-BULK 107.2+ extraction, dual backends, and Cloud Run.
---

# BSIM-BULK 107.2+ & Extraction Domain Rules

- **Compact Model**: Berkeley BSIM-BULK v107.2+ (`LEVEL=70`, `VERSION=107.2`), 5V EDFET NMOS starting modelcard from literature.
- **SI Units**: Store `width_m`, `length_m` (m), biases (V), `ids` (A), `temp_c` (C); convert explicitly at SPICE/evaluator boundaries.
- **Multi-Die Wafer Median**: ProPlus `.dat` parser must retain per-die sweeps and compute per-bias median across dies for regression while exposing die spread for plotting.
- **2-Step IdVg-Linear Extraction**:
  1. Pre-fit `VTH0`, `NFACTOR` on subthreshold / `gm`-max using log-current or floored relative residuals (`max(|Ids|, 1e-12)`).
  2. Fit mobility (`U0`, `UA`, `UB`, `UC`) and series resistance (`RDSW`, `PRWG`, `PRWB`) in strong inversion with physical bounds via `scipy.optimize.least_squares(..., method="trf")`.
- **Dual Backends**:
  - `OpenVAF + ngspice (>= 40)`: Compile `bsimbulk.va -> bsimbulk.osdi` in `Dockerfile` at Cloud Build time; auto-detect binary at runtime and fall back gracefully to Python surrogate on Windows dev.
  - `Python surrogate`: Vectorized NumPy DC IV equations (`Id`, `gm`) matching `ModelEvaluator` signature.
- **Cloud Run**: Stateless Streamlit container (`PORT=8080`, `gcloud run deploy --source .`); no persistent local disk state.
- **Secrets**: Manage all Cloud Run secrets via Google Cloud Secret Manager (`--set-secrets`), never plain `--set-env-vars` or committed files.
