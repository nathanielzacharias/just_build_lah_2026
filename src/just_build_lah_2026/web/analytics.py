"""Streamlit UI panels for Device FoMs, Parameter Delta Table, and BSIM-BULK Physics LaTeX."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from just_build_lah_2026.contracts import BsimBulkModelCard, DeviceSweep
from just_build_lah_2026.extraction.foms import extract_device_foms


def render_physics_reference() -> None:
    """Render collapsible LaTeX reference panel for BSIM-BULK 107.2+ DC equations."""
    with st.expander("BSIM-BULK 107.2+ Physical Equations Reference", expanded=False):
        st.markdown("**1. Drain Current & Mobility Degradation (`U0`, `UA`, `UB`, `UC`)**")
        st.latex(
            r"I_d = \mu_{\mathrm{eff}}\, C_{\mathrm{ox}} \frac{W}{L}"
            r"\left(V_{\mathrm{ov}} - \frac{V_{\mathrm{ds,eff}}}{2}\right) V_{\mathrm{ds,eff}}"
            r"\left(1 + \lambda_{\mathrm{PCLM}} V_{\mathrm{ds}}\right)"
        )
        st.latex(
            r"\mu_{\mathrm{eff}} = \frac{U_0}{1 + U_A E_{\mathrm{eff}} + U_B E_{\mathrm{eff}}^2"
            r" + U_C V_{\mathrm{bs}}}"
        )
        st.markdown("**2. Bias-Dependent Series Resistance (`RDSW`, `PRWG`, `PRWB`)**")
        st.latex(
            r"R_{\mathrm{ds}} = \frac{R_{\mathrm{DSW}}}{W}"
            r"\left(1 + P_{\mathrm{RWG}} V_{\mathrm{ov}}"
            r" + P_{\mathrm{RWB}} V_{\mathrm{bs}}\right)^{-1},\quad"
            r"I_{d,\mathrm{ext}} = \frac{I_d}{1 + R_{\mathrm{ds}} I_d / V_{\mathrm{ds}}}"
        )
        st.markdown("**3. Subthreshold Swing & DIBL (`VTH0`, `NFACTOR`, `ETA0`)**")
        st.latex(
            r"V_{\mathrm{th}} = V_{\mathrm{TH0}} - \eta_0 V_{\mathrm{ds}},\quad"
            r"S = \ln(10)\, n V_T \approx 60\,(1 + N_{\mathrm{FACTOR}})\;\mathrm{mV/dec}"
        )


def render_device_foms(sweep: DeviceSweep) -> None:
    """Display extracted MOSFET DC Figures of Merit (FoMs) for the wafer median sweep."""
    foms = extract_device_foms(sweep)
    st.subheader("Extracted Device Figures of Merit (Wafer Median)")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Vth (max-gm)", f"{foms.vth_max_gm_v:.3f} V")
    c2.metric("Vth (const-I)", f"{foms.vth_const_i_v:.3f} V")
    c3.metric("gm_max", f"{foms.gm_max_s * 1e3:.3f} mS")
    ss_txt = (
        f"{foms.ss_mv_per_dec:.1f} mV/dec" if foms.ss_mv_per_dec == foms.ss_mv_per_dec else "N/A"
    )
    c4.metric("Subthreshold Swing", ss_txt)
    c5.metric("Ion / Ioff", f"{foms.ion_ioff_ratio:.2e}")


def render_param_delta_table(
    initial_card: BsimBulkModelCard,
    fitted_card: BsimBulkModelCard,
    bounds: dict[str, tuple[float, float]],
) -> None:
    """Render Initial vs. Fitted parameter table with % delta and bound-hit flags."""
    rows: list[dict[str, str]] = []
    for name, init_val in initial_card.params.items():
        if name not in fitted_card.params:
            continue
        fit_val = fitted_card.params[name]
        pct = ((fit_val - init_val) / abs(init_val) * 100.0) if abs(init_val) > 1e-15 else 0.0
        flag = ""
        if name in bounds:
            lo, hi = bounds[name]
            span = max(abs(hi - lo), 1e-12)
            if abs(fit_val - lo) <= 1e-3 * span:
                flag = "LOW BOUND"
            elif abs(fit_val - hi) <= 1e-3 * span:
                flag = "HIGH BOUND"
        rows.append(
            {
                "Parameter": name,
                "Initial": f"{init_val:.4g}",
                "Fitted": f"{fit_val:.4g}",
                "Delta (%)": f"{pct:+.2f}%",
                "Bound Flag": flag,
            }
        )
    st.subheader("Parameter Delta Table (Initial vs. Fitted)")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
