"""Streamlit UI styling, right equations pane, single-line FoMs card, and delta table."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from just_build_lah_2026.contracts import BsimBulkModelCard, DeviceSweep, ExtractionResult
from just_build_lah_2026.extraction.foms import extract_device_foms
from just_build_lah_2026.extraction.multi_stage import OBJECTIVE_FORMULAS, ObjectiveName


def inject_global_theme_css() -> None:
    """Inject IBM Plex Sans typography, compact top padding, FoM card, and 1.5s flash CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp, button, input, select, textarea {
            font-family: 'IBM Plex Sans', sans-serif !important;
        }
        html { scroll-behavior: smooth; }
        .block-container {
            padding-top: 1.0rem !important;
            padding-bottom: 1.5rem !important;
        }
        .sidebar-title {
            font-size: 1.15rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            margin: 0 0 0.35rem 0;
            color: #0f172a;
        }
        .eq-pane {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 0.75rem 0.85rem;
        }
        .eq-pane .katex { font-size: 0.82em !important; }
        .eq-pane-title {
            font-size: 0.82rem;
            font-weight: 600;
            color: #334155;
            margin-bottom: 0.35rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .fom-card {
            display: flex;
            flex-wrap: nowrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 0.55rem 0.9rem;
            margin: 0.45rem 0 0.6rem 0;
            overflow: hidden;
        }
        .fom-item { display: flex; flex-direction: column; min-width: 0; }
        .fom-label { font-size: 0.70rem; font-weight: 500; color: #64748b; white-space: nowrap; }
        .fom-val { font-size: 0.92rem; font-weight: 600; color: #0f172a; white-space: nowrap; }
        @media (max-width: 900px) {
            .fom-card { display: none !important; }
        }
        @keyframes convergeFlash {
            0%   { background-color: rgba(34, 197, 94, 0.35); border-color: #22c55e; }
            65%  { background-color: rgba(34, 197, 94, 0.22); border-color: #4ade80; }
            100% { background-color: transparent; border-color: #cbd5e1; }
        }
        .status-pill {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            border: 1px solid #cbd5e1;
            font-size: 0.80rem;
            font-weight: 600;
            color: #0f172a;
        }
        .status-converged {
            color: #166534;
            animation: convergeFlash 1.5s ease-out forwards;
        }
        .jump-row { display: flex; justify-content: flex-end; margin: 0.35rem 0; }
        .jump-btn {
            display: inline-block;
            padding: 0.3rem 0.75rem;
            border-radius: 6px;
            border: 1px solid #cbd5e1;
            background: #f8fafc;
            color: #1e293b !important;
            text-decoration: none !important;
            font-size: 0.80rem;
            font-weight: 600;
        }
        .jump-btn:hover { background: #e2e8f0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_equations_pane(objective: ObjectiveName) -> None:
    """Render right-hand pane with compact, equals-aligned LaTeX equations."""
    obj_title, obj_latex = OBJECTIVE_FORMULAS[objective]
    st.markdown("<div class='eq-pane'>", unsafe_allow_html=True)
    st.markdown(f"<div class='eq-pane-title'>Objective: {obj_title}</div>", unsafe_allow_html=True)
    st.latex(r"\begin{aligned}" + obj_latex.replace("=", "&=", 1) + r"\end{aligned}")
    st.markdown(
        "<div class='eq-pane-title' style='margin-top:0.6rem;'>BSIM-BULK 107.2+ Core DC</div>",
        unsafe_allow_html=True,
    )
    st.latex(
        r"""\begin{aligned}
        I_d &= \mu_{\mathrm{eff}} C_{\mathrm{ox}} \frac{W}{L}
               \!\left(V_{\mathrm{ov}} - \tfrac{V_{\mathrm{ds,eff}}}{2}\right)
               V_{\mathrm{ds,eff}}\,(1 + \lambda V_{\mathrm{ds}}) \\
        \mu_{\mathrm{eff}} &= \frac{U_0}{1 + U_A E_{\mathrm{eff}}
               + U_B E_{\mathrm{eff}}^2 + U_C V_{\mathrm{bs}}} \\
        R_{\mathrm{ds}} &= \frac{R_{\mathrm{DSW}}}{W}
               \!\left(1 + P_{\mathrm{RWG}} V_{\mathrm{ov}}
               + P_{\mathrm{RWB}} V_{\mathrm{bs}}\right)^{-1} \\
        V_{\mathrm{th}} &= V_{\mathrm{TH0}} - \eta_0 V_{\mathrm{ds}}
        \end{aligned}"""
    )
    st.markdown("</div>", unsafe_allow_html=True)


def render_fom_and_status_card(
    sweep: DeviceSweep,
    result: ExtractionResult | None,
    *,
    flash_id: int = 0,
) -> None:
    """Render single-line responsive FoM card + 1.5s gentle green Converged flash."""
    foms = extract_device_foms(sweep)
    ss_txt = (
        f"{foms.ss_mv_per_dec:.1f} mV/dec" if foms.ss_mv_per_dec == foms.ss_mv_per_dec else "N/A"
    )
    rms_txt = f"{result.rms_rel_error_pct:.2f}%" if result is not None else "—"
    if result is None:
        status_html = "<span class='status-pill'>Ready</span>"
    elif result.converged:
        # Unique inline animation-name suffix forces CSS 1.5s flash to replay on each fit.
        status_html = (
            f"<span class='status-pill status-converged' data-fit='{flash_id}'>Converged</span>"
        )
    else:
        status_html = "<span class='status-pill'>Not Converged</span>"

    st.markdown(
        f"""
        <div class="fom-card">
          <div class="fom-item"><span class="fom-label">Vth (max-gm)</span>
            <span class="fom-val">{foms.vth_max_gm_v:.3f} V</span></div>
          <div class="fom-item"><span class="fom-label">Vth (const-I)</span>
            <span class="fom-val">{foms.vth_const_i_v:.3f} V</span></div>
          <div class="fom-item"><span class="fom-label">gm_max</span>
            <span class="fom-val">{foms.gm_max_s * 1e3:.3f} mS</span></div>
          <div class="fom-item"><span class="fom-label">SS</span>
            <span class="fom-val">{ss_txt}</span></div>
          <div class="fom-item"><span class="fom-label">Ion / Ioff</span>
            <span class="fom-val">{foms.ion_ioff_ratio:.2e}</span></div>
          <div class="fom-item"><span class="fom-label">RMS Error</span>
            <span class="fom-val">{rms_txt}</span></div>
          <div class="fom-item"><span class="fom-label">Status</span>
            <span>{status_html}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
