# Project Checkpoint — 5V EDFET BSIM-BULK 107.2+ Extractor

status: design_locked
target_model: BSIM-BULK (Berkeley v107.2+, SPICE LEVEL=70)
target_device: 5V EDFET NMOS
deploy_target: Google Cloud Run (stateless container, no local Docker)

## Locked-In Decisions

1. **Data & Geometry**: Data-driven from online literature search for a generic 5V EDFET NMOS starting modelcard and IV characterization data. Fallback: synthesize multi-die wafer IV data (realistic die-to-die `VTH0`, `U0`, `RDSW` variation) and compute per-bias wafer median.
2. **ProPlus `.dat` Parser**: Support single-die, multi-die, and multi-file upload. Compute per-bias wafer median while retaining individual die curves for spread visualization.
3. **IdVg-Linear Extraction (2-Step TRF)**:
   - Step 1: Pre-fit `VTH0`, `NFACTOR` on subthreshold / `gm`-max.
   - Step 2: Fit mobility (`U0`, `UA`, `UB`, `UC`) + series resistance (`RDSW`, `PRWG`, `PRWB`) in strong inversion.
4. **Dual Simulation Backends**:
   - `OpenVAF + ngspice (>= 40)`: Pre-compile BSIM-BULK 107.2+ `.osdi` inside `Dockerfile` at Cloud Build time; auto-detect at runtime with graceful fallback to Python surrogate on Windows dev.
   - `Python surrogate`: Analytical BSIM-BULK-aligned DC IV equations (`Id`, `gm`) for fast iteration and fallback.
   - Explicit browser UI toggle between backends.
5. **Browser Dashboard (Streamlit + Plotly)**:
   - Curves: `Id-Vg` (linear + log), `gm-Vg`, `Id-Vd` family, `%` residual error.
   - Overlays: Die spread, wafer median, initial modelcard, fitted modelcard.
   - Controls: Backend toggle, editable parameter bounds, `.lib`/`.model` download.

## Data & Control Flow

ProPlus .dat(s) -> io/proplus_parser.py -> wafer median + die spread
wafer median -> extraction/pipeline.py (2-step SciPy TRF) <-> backends (OpenVAF+ngspice | Python surrogate)
fitted BsimBulkModelCard -> web/app.py (Plotly overlays + .model export)

## Next Milestones

1. Literature search: 5V EDFET NMOS BSIM-BULK 107.2+ starting modelcard + public IV data (or wafer-median synthesizer).
2. Implement multi-die ProPlus `.dat` parser + median aggregator.
3. Implement dual backends (`ngspice` OSDI runner + analytical Python surrogate) and `Dockerfile` OpenVAF build stage.
4. Implement 2-step IdVg-lin extraction (`VTH0`/`NFACTOR` -> mobility + resistance).
5. Build Streamlit + Plotly 5V EDFET characterization dashboard and deploy to Cloud Run.
