---
description: Domain rules for ProPlus .dat parsing, BSIM-BULK 107.2+ compact modeling, and Cloud Run deployment.
---

# BSIM-BULK 107.2+ & Extraction Domain Rules

- **Target Compact Model**: Berkeley BSIM-BULK v107.2 or newer (SPICE `LEVEL=70`, `VERSION=107.2`).
- **Units**: Store geometry in SI meters (`width_m`, `length_m`), voltages in volts, currents in amperes, and temperatures in Celsius; convert explicitly at the SPICE/evaluator boundary.
- **Extraction Weighting**: Never fit subthreshold `Id-Vg` with unweighted linear residuals; use log-current or floored relative residuals (`max(|Ids|, 1e-12)`) so subthreshold slope (`NFACTOR`, `CIT`) and threshold (`VTH0`) converge cleanly alongside strong-inversion mobility (`U0`, `UA`, `UB`, `RDSW`) and saturation (`VSAT`, `PCLM`, `ETA0`).
- **Physical Bounds**: Enforce bounded optimization (`scipy.optimize.least_squares(..., method="trf")`) using physical parameter ranges to avoid non-physical local minima.
- **Deployment Target**: Stateless Streamlit container on Google Cloud Run (`PORT=8080`, deployed via `gcloud run deploy --source .`); do not rely on persistent local disk state.
