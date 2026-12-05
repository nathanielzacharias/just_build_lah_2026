"""Streamlit dashboard for 5V EDFET BSIM-BULK 107.2+ parameter extraction."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from just_build_lah_2026.contracts import (
    DEFAULT_PARAM_BOUNDS,
    BsimBulkModelCard,
    DeviceSweep,
    ExtractionResult,
    FloatArray,
    ModelEvaluator,
    WaferDataset,
)
from just_build_lah_2026.data.hv_flavours import (
    HV_FLAVOURS,
    get_flavour_initial_card,
    synthesize_hv_flavour_suite,
)
from just_build_lah_2026.extraction.gemini_tuner import (
    GeminiTuneResult,
    list_available_gemini_models,
    tune_smooth_residual_with_gemini,
)
from just_build_lah_2026.extraction.multi_stage import (
    OBJECTIVE_FORMULAS,
    MultiStageExtractionResult,
    ObjectiveName,
    run_iterative_extraction,
)
from just_build_lah_2026.web.analytics import (
    inject_global_theme_css,
    render_equations_pane,
    render_fom_and_status_card,
    render_param_delta_table,
)
from just_build_lah_2026.web.plots import (
    add_gemini_overlay,
    build_convergence_figure,
    build_gm_vg_figure,
    build_idvd_figure,
    build_idvg_figure,
    build_residual_figure,
    compute_gm,
    compute_percent_residual,
)

_EDITABLE_PARAMS: tuple[str, ...] = (
    "VTH0",
    "NFACTOR",
    "U0",
    "UA",
    "UB",
    "UC",
    "RDSW",
    "PRWG",
    "PRWB",
)


def _try_import_attr(module_name: str, *attr_names: str) -> Any | None:
    """Safely import the first available attribute from a sibling module."""
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        return None
    for attr in attr_names:
        if hasattr(mod, attr):
            return getattr(mod, attr)
    return None


def _fallback_evaluate(card: BsimBulkModelCard, sweep: DeviceSweep) -> FloatArray:
    """Lightweight analytical NMOS DC fallback when sibling backends are unavailable."""
    vth = float(card.params.get("VTH0", 0.72))
    nfactor = max(float(card.params.get("NFACTOR", 0.6)), 0.05)
    u0 = max(float(card.params.get("U0", 0.038)), 1e-4)
    ua = float(card.params.get("UA", 0.45))
    rdsw = max(float(card.params.get("RDSW", 350.0)), 0.0)
    cox = 3.9 * 8.854e-12 / max(float(card.params.get("TOX", 1.2e-8)), 1e-9)

    vt = 0.02585
    n_slope = 1.0 + nfactor
    vov = n_slope * vt * np.log1p(np.exp(np.clip((sweep.vgs - vth) / (n_slope * vt), -40.0, 40.0)))
    vds_eff = np.minimum(sweep.vds, vov)
    mu_eff = u0 / (1.0 + np.maximum(ua, 0.0) * 0.1 * vov)
    beta = mu_eff * cox * (sweep.width_m / max(sweep.length_m, 1e-9))
    ids_intr = beta * (vov - 0.5 * vds_eff) * vds_eff
    r_tot = (rdsw * 1e-6) / max(sweep.width_m, 1e-9)
    ids = ids_intr / (1.0 + r_tot * np.maximum(ids_intr / np.maximum(sweep.vds, 1e-6), 0.0))
    return np.asarray(ids, dtype=np.float64)


def _load_initial_modelcard() -> BsimBulkModelCard:
    """Load the 5V EDFET starting modelcard from literature data or default contract."""
    loader = _try_import_attr(
        "just_build_lah_2026.data.literature",
        "get_edfet_5v_modelcard",
        "get_starting_modelcard",
        "default_edfet_modelcard",
    )
    if callable(loader):
        card = loader()
        if isinstance(card, BsimBulkModelCard):
            return card.clone()
    return BsimBulkModelCard()


def _build_fallback_wafer_datasets() -> tuple[WaferDataset, WaferDataset]:
    """Synthesize minimal 5V EDFET Id-Vg linear and Id-Vd datasets for standalone mode."""
    rng = np.random.default_rng(42)
    base_card = _load_initial_modelcard()
    vgs_lin = np.linspace(0.0, 5.0, 101, dtype=np.float64)
    vds_lin = np.full_like(vgs_lin, 0.05)
    vbs_lin = np.zeros_like(vgs_lin)

    lin_dies: list[DeviceSweep] = []
    for i in range(9):
        card = base_card.clone()
        card.params["VTH0"] += float(rng.normal(0.0, 0.035))
        card.params["U0"] *= float(1.0 + rng.normal(0.0, 0.04))
        card.params["RDSW"] *= float(1.0 + rng.normal(0.0, 0.06))
        template = DeviceSweep(
            sweep_name=f"IdVg_lin_die{i + 1:02d}",
            vgs=vgs_lin,
            vds=vds_lin,
            vbs=vbs_lin,
            ids=np.zeros_like(vgs_lin),
            width_m=10e-6,
            length_m=0.5e-6,
            die_id=f"die_{i + 1:02d}",
            sweep_type="idvg_lin",
        )
        ids = _fallback_evaluate(card, template)
        lin_dies.append(
            DeviceSweep(
                sweep_name=template.sweep_name,
                vgs=vgs_lin,
                vds=vds_lin,
                vbs=vbs_lin,
                ids=ids,
                width_m=template.width_m,
                length_m=template.length_m,
                die_id=template.die_id,
                sweep_type="idvg_lin",
            )
        )
    med_ids_lin = np.median(np.vstack([d.ids for d in lin_dies]), axis=0)
    idvg_ds = WaferDataset(
        die_sweeps=lin_dies,
        median_sweep=DeviceSweep(
            sweep_name="IdVg_lin_wafer_median",
            vgs=vgs_lin,
            vds=vds_lin,
            vbs=vbs_lin,
            ids=med_ids_lin,
            width_m=10e-6,
            length_m=0.5e-6,
            die_id="wafer_median",
            sweep_type="idvg_lin",
        ),
        source_description="Built-in synthetic 5V EDFET 9-die wafer (Id-Vg linear)",
    )

    vds_grid = np.linspace(0.0, 5.0, 51, dtype=np.float64)
    vgs_steps = np.array([1.5, 2.5, 3.5, 5.0], dtype=np.float64)
    vgs_vd = np.repeat(vgs_steps, vds_grid.size)
    vds_vd = np.tile(vds_grid, vgs_steps.size)
    vbs_vd = np.zeros_like(vds_vd)
    vd_dies: list[DeviceSweep] = []
    for i in range(9):
        card = base_card.clone()
        card.params["VTH0"] += float(rng.normal(0.0, 0.035))
        card.params["U0"] *= float(1.0 + rng.normal(0.0, 0.04))
        template = DeviceSweep(
            sweep_name=f"IdVd_die{i + 1:02d}",
            vgs=vgs_vd,
            vds=vds_vd,
            vbs=vbs_vd,
            ids=np.zeros_like(vds_vd),
            width_m=10e-6,
            length_m=0.5e-6,
            die_id=f"die_{i + 1:02d}",
            sweep_type="idvd",
        )
        ids = _fallback_evaluate(card, template)
        vd_dies.append(
            DeviceSweep(
                sweep_name=template.sweep_name,
                vgs=vgs_vd,
                vds=vds_vd,
                vbs=vbs_vd,
                ids=ids,
                width_m=template.width_m,
                length_m=template.length_m,
                die_id=template.die_id,
                sweep_type="idvd",
            )
        )
    med_ids_vd = np.median(np.vstack([d.ids for d in vd_dies]), axis=0)
    idvd_ds = WaferDataset(
        die_sweeps=vd_dies,
        median_sweep=DeviceSweep(
            sweep_name="IdVd_wafer_median",
            vgs=vgs_vd,
            vds=vds_vd,
            vbs=vbs_vd,
            ids=med_ids_vd,
            width_m=10e-6,
            length_m=0.5e-6,
            die_id="wafer_median",
            sweep_type="idvd",
        ),
        source_description="Built-in synthetic 5V EDFET 9-die wafer (Id-Vd family)",
    )
    return idvg_ds, idvd_ds


def _load_builtin_datasets() -> tuple[WaferDataset, WaferDataset]:
    """Load built-in 5V EDFET wafer datasets from ``data.synth_wafer`` or fallback."""
    synth_fn = _try_import_attr(
        "just_build_lah_2026.data.synth_wafer",
        "synthesize_edfet_wafer_datasets",
        "generate_edfet_wafer_datasets",
        "build_edfet_wafer_datasets",
    )
    if callable(synth_fn):
        result = synth_fn()
        if isinstance(result, dict):
            idvg = result.get("idvg_lin")
            idvd = result.get("idvd")
            if isinstance(idvg, WaferDataset) and isinstance(idvd, WaferDataset):
                return idvg, idvd
    return _build_fallback_wafer_datasets()


def _aggregate_sweeps_to_dataset(sweeps: list[DeviceSweep], source_desc: str) -> WaferDataset:
    """Aggregate parsed sweeps into a ``WaferDataset`` with per-bias median."""
    ref = sweeps[0]
    aligned = [s for s in sweeps if s.ids.shape == ref.ids.shape]
    median_ids = np.median(np.vstack([s.ids for s in aligned]), axis=0)
    median_sweep = DeviceSweep(
        sweep_name=f"{ref.sweep_name}_median",
        vgs=ref.vgs,
        vds=ref.vds,
        vbs=ref.vbs,
        ids=np.asarray(median_ids, dtype=np.float64),
        width_m=ref.width_m,
        length_m=ref.length_m,
        temp_c=ref.temp_c,
        die_id="wafer_median",
        sweep_type=ref.sweep_type,
        metadata=dict(ref.metadata),
    )
    return WaferDataset(
        die_sweeps=aligned,
        median_sweep=median_sweep,
        source_description=source_desc,
    )


def _parse_uploaded_files(uploaded_files: list[Any]) -> tuple[WaferDataset | None, str | None]:
    """Parse one or more uploaded ProPlus ``.dat`` files into a ``WaferDataset``."""
    parse_fn = _try_import_attr("just_build_lah_2026.io.proplus_parser", "parse_proplus_dat")
    if not callable(parse_fn):
        return None, "ProPlus parser module is unavailable."

    all_sweeps: list[DeviceSweep] = []
    for file_obj in uploaded_files:
        raw_text = file_obj.getvalue().decode("utf-8", errors="replace")
        try:
            parsed = parse_fn(raw_text, source_name=file_obj.name)
        except ValueError as exc:
            return None, f"Failed to parse {file_obj.name}: {exc}"
        all_sweeps.extend(parsed)

    if not all_sweeps:
        return None, "No valid sweeps found in uploaded files."
    names = ", ".join(f.name for f in uploaded_files)
    return _aggregate_sweeps_to_dataset(all_sweeps, f"Uploaded ProPlus .dat: {names}"), None


def _get_backend_evaluator(use_ngspice: bool) -> tuple[ModelEvaluator, str]:
    """Resolve the selected simulation backend and return ``(evaluator, label)``."""
    if use_ngspice:
        ng_eval = _try_import_attr(
            "just_build_lah_2026.backends.ngspice_osdi",
            "evaluate_ngspice_osdi",
            "NgspiceOsdiEvaluator",
        )
        if callable(ng_eval):
            evaluator = ng_eval() if isinstance(ng_eval, type) else ng_eval
            return evaluator, "OpenVAF + ngspice (OSDI)"

    surr_eval = _try_import_attr(
        "just_build_lah_2026.backends.surrogate",
        "evaluate_surrogate",
        "SurrogateEvaluator",
    )
    if callable(surr_eval):
        evaluator = surr_eval() if isinstance(surr_eval, type) else surr_eval
        return evaluator, "Python BSIM-BULK Surrogate"

    return _fallback_evaluate, "Built-in Analytical Fallback"


def _check_ngspice_available() -> bool:
    """Return True if the OpenVAF+ngspice OSDI backend is available at runtime."""
    check_fn = _try_import_attr(
        "just_build_lah_2026.backends.ngspice_osdi",
        "is_ngspice_osdi_available",
    )
    return bool(check_fn()) if callable(check_fn) else False


def _render_bounds_editor() -> dict[str, tuple[float, float]]:
    """Render sidebar inputs for editable extraction parameter bounds."""
    bounds: dict[str, tuple[float, float]] = dict(DEFAULT_PARAM_BOUNDS)
    with st.sidebar.expander("Editable Parameter Bounds", expanded=False):
        for param in _EDITABLE_PARAMS:
            lo_default, hi_default = DEFAULT_PARAM_BOUNDS[param]
            col_lo, col_hi = st.columns(2)
            lo = col_lo.number_input(
                f"{param} min",
                value=float(lo_default),
                format="%.4g",
                key=f"bound_lo_{param}",
            )
            hi = col_hi.number_input(
                f"{param} max",
                value=float(hi_default),
                format="%.4g",
                key=f"bound_hi_{param}",
            )
            bounds[param] = (min(lo, hi), max(lo, hi))
    return bounds


def _run_extraction(
    sweep: DeviceSweep,
    initial_card: BsimBulkModelCard,
    evaluator: ModelEvaluator,
    bounds: dict[str, tuple[float, float]],
) -> ExtractionResult:
    """Invoke the 2-step IdVg-linear extractor or return a clear fallback result."""
    extractor: Callable[..., Any] | None = _try_import_attr(
        "just_build_lah_2026.extraction.idvg_linear",
        "extract_idvg_linear",
    )
    if callable(extractor):
        raw_result = extractor(
            sweep=sweep,
            initial_card=initial_card,
            evaluator=evaluator,
            bounds=bounds,
        )
        if isinstance(raw_result, ExtractionResult):
            return raw_result
        final_res = getattr(raw_result, "final_result", None)
        if isinstance(final_res, ExtractionResult):
            return final_res
    return ExtractionResult(
        modelcard=initial_card.clone(),
        rms_rel_error_pct=0.0,
        n_evaluations=0,
        converged=False,
        message="2-step IdVg-linear extractor module not yet installed; showing initial modelcard.",
    )


def _render_plot_tabs(
    idvg_ds: WaferDataset,
    idvd_ds: WaferDataset | None,
    init_idvg: FloatArray,
    fit_idvg: FloatArray | None,
    init_idvd: FloatArray | None,
    fit_idvd: FloatArray | None,
    gemini_idvg: FloatArray | None = None,
) -> None:
    """Render the interactive Plotly characterization tabs with optional Gemini overlay."""
    tab_lin, tab_log, tab_gm, tab_idvd, tab_res = st.tabs(
        ["Id-Vg (Linear)", "Id-Vg (Log)", "gm-Vg", "Id-Vd Family", "% Residual Error"]
    )
    med = idvg_ds.median_sweep
    with tab_lin:
        fig_lin = build_idvg_figure(idvg_ds, init_idvg, fit_idvg, log_scale=False)
        if gemini_idvg is not None:
            add_gemini_overlay(fig_lin, med.vgs, gemini_idvg, log_scale=False)
        st.plotly_chart(fig_lin, use_container_width=True)
    with tab_log:
        fig_log = build_idvg_figure(idvg_ds, init_idvg, fit_idvg, log_scale=True)
        if gemini_idvg is not None:
            add_gemini_overlay(fig_log, med.vgs, gemini_idvg, log_scale=True)
        st.plotly_chart(fig_log, use_container_width=True)
    with tab_gm:
        fig_gm = build_gm_vg_figure(idvg_ds, init_idvg, fit_idvg)
        if gemini_idvg is not None:
            add_gemini_overlay(fig_gm, med.vgs, compute_gm(med.vgs, gemini_idvg))
        st.plotly_chart(fig_gm, use_container_width=True)
    with tab_idvd:
        if idvd_ds is not None:
            st.plotly_chart(
                build_idvd_figure(idvd_ds, init_idvd, fit_idvd),
                use_container_width=True,
            )
        else:
            st.info("No Id-Vd family dataset loaded for the current upload.")
    with tab_res:
        fig_res = build_residual_figure(med.vgs, med.ids, init_idvg, fit_idvg)
        if gemini_idvg is not None:
            add_gemini_overlay(
                fig_res,
                med.vgs,
                compute_percent_residual(med.ids, gemini_idvg),
                name="Gemini smooth error (%)",
            )
        st.plotly_chart(fig_res, use_container_width=True)


def _inject_fit_hotkey() -> None:
    """Bind Shift+Enter (cross-platform, non-clashing) to click the primary Run Fitting button."""
    components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;
            if (doc.__bsimFitHotkeyBound) return;
            doc.__bsimFitHotkeyBound = true;
            doc.addEventListener("keydown", function(e) {
                if (e.shiftKey && e.key === "Enter" && !e.ctrlKey && !e.metaKey && !e.altKey) {
                    const tag = (e.target && e.target.tagName)
                        ? e.target.tagName.toUpperCase() : "";
                    if (tag === "INPUT" || tag === "TEXTAREA") return;
                    const btns = Array.from(doc.querySelectorAll("button"));
                    const fitBtn = btns.find(
                        b => b.innerText && b.innerText.includes("Run Fitting")
                    );
                    if (fitBtn) {
                        e.preventDefault();
                        fitBtn.click();
                    }
                }
            });
        })();
        </script>
        """,
        height=0,
    )


def _render_sidebar_settings() -> tuple[list[Any], list[str], int, dict[str, tuple[float, float]]]:
    """Render lean sidebar: compact title, ProPlus upload, stage toggles, iterations, bounds."""
    st.sidebar.markdown(
        "<div class='sidebar-title'>MOSFET Parameter Extraction</div>",
        unsafe_allow_html=True,
    )
    uploaded_files = st.sidebar.file_uploader(
        "Upload ProPlus .dat file(s)",
        type=["dat", "txt", "csv"],
        accept_multiple_files=True,
    )
    st.sidebar.subheader("Extraction Stages")
    stages: list[str] = []
    if st.sidebar.checkbox("Stage 1: IdVg-lin (VTH0/NFACTOR + Mobility/RDSW)", value=True):
        stages.append("idvg_lin")
    if st.sidebar.checkbox("Stage 2: gm-Vgs polish (UA/UB/RDSW/PRWG)", value=True):
        stages.append("gm_vgs")
    if st.sidebar.checkbox("Stage 3: Id-Vd sat (VSAT/PCLM/ETA0)", value=True):
        stages.append("idvd")
    max_iters = int(st.sidebar.slider("Max Iterations (n)", min_value=1, max_value=3, value=2))
    bounds = _render_bounds_editor()
    return list(uploaded_files or []), stages, max_iters, bounds


def _render_sidebar_downloads(
    active_card: BsimBulkModelCard,
    gemini_card: BsimBulkModelCard | None = None,
) -> str:
    """Render .lib, .model, and optional Gemini-tuned download buttons in sidebar footer."""
    spice_text = active_card.to_spice_modelcard()
    st.sidebar.divider()
    st.sidebar.caption("Export BSIM-BULK 107.2+ Modelcard")
    c_lib, c_mod = st.sidebar.columns(2)
    c_lib.download_button(
        label=".lib",
        data=spice_text,
        file_name=f"{active_card.model_name}.lib",
        mime="text/plain",
        use_container_width=True,
    )
    c_mod.download_button(
        label=".model",
        data=spice_text,
        file_name=f"{active_card.model_name}.model",
        mime="text/plain",
        use_container_width=True,
    )
    if gemini_card is not None:
        st.sidebar.download_button(
            label="Download Gemini Smooth .model",
            data=gemini_card.to_spice_modelcard(),
            file_name=f"{gemini_card.model_name}.model",
            mime="text/plain",
            use_container_width=True,
        )
    return spice_text


_GEMINI_SPARKLE_SVG = (
    "<svg width='16' height='16' viewBox='0 0 28 28' fill='none' "
    "xmlns='http://www.w3.org/2000/svg' style='vertical-align:middle;margin-right:4px;'>"
    "<defs><linearGradient id='gemGrad' x1='0%' y1='0%' x2='100%' y2='100%'>"
    "<stop offset='0%' stop-color='#4285F4'/>"
    "<stop offset='50%' stop-color='#9B72CB'/>"
    "<stop offset='100%' stop-color='#D96570'/>"
    "</linearGradient></defs>"
    "<path d='M14 0C14 7.732 20.268 14 28 14C20.268 14 14 20.268 14 28"
    "C14 20.268 7.732 14 0 14C7.732 14 14 7.732 14 0Z' fill='url(#gemGrad)'/>"
    "</svg>"
)


def _render_top_bar(
    ngspice_ready: bool,
    has_fitted: bool,
) -> tuple[str, bool, ObjectiveName, bool, bool, bool]:
    """Render top bar with HV flavour, backend, objective, Run Fitting, and Gemini Tune button."""
    c_dev, c_eng, c_obj, c_eq, c_btn, c_gem = st.columns([2.0, 1.3, 1.8, 0.8, 1.3, 1.4])
    flavour_keys = list(HV_FLAVOURS.keys())
    flavour_key = c_dev.selectbox(
        "Power PDK HV Flavour",
        options=flavour_keys,
        format_func=lambda k: HV_FLAVOURS[k].label,
    )
    backend_options = ["Python Surrogate", "OpenVAF + ngspice (OSDI)"]
    backend_choice = c_eng.selectbox(
        "Simulation Backend",
        options=backend_options,
        index=1 if ngspice_ready else 0,
        help="OpenVAF+ngspice runs compiled BSIM-BULK 107.2+ OSDI when available.",
    )
    obj_keys: list[ObjectiveName] = ["floored_relative", "log10_decade", "hybrid_log_gm"]
    objective = c_obj.selectbox(
        "Fitting Objective",
        options=obj_keys,
        format_func=lambda k: OBJECTIVE_FORMULAS[k][0],
    )
    c_eq.markdown("<div style='height: 30px;'></div>", unsafe_allow_html=True)
    show_eq = c_eq.toggle("Equations", value=True)
    c_btn.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    run_clicked = c_btn.button(
        "Run Fitting [Shift+Enter]",
        type="primary",
        use_container_width=True,
    )
    c_gem.markdown(
        f"<div style='height: 28px; display:flex; align-items:flex-end; "
        f"justify-content:flex-end; font-size:0.72rem; font-weight:600; color:#475569;'>"
        f"{_GEMINI_SPARKLE_SVG}Google Gemini</div>",
        unsafe_allow_html=True,
    )
    gemini_clicked = c_gem.button(
        "✦ Smooth Residual",
        disabled=not has_fitted,
        help="Send fitted params to Gemini API for C1-smooth, kink-free residual % error.",
        use_container_width=True,
    )
    use_ngspice = backend_choice == "OpenVAF + ngspice (OSDI)" and ngspice_ready
    return flavour_key, use_ngspice, objective, show_eq, run_clicked, gemini_clicked


def _handle_gemini_tune(
    gemini_clicked: bool,
    fitted_card: BsimBulkModelCard | None,
    sweep: DeviceSweep,
    evaluator: ModelEvaluator,
    bounds: dict[str, tuple[float, float]],
    gemini_model: str,
) -> BsimBulkModelCard | None:
    """Run Gemini smooth-residual tuning when clicked and render status/error banners."""
    if gemini_clicked and fitted_card is not None:
        with st.status(
            f"Calling {gemini_model} for C1-smooth residual tuning...", expanded=False
        ) as status:
            g_res = tune_smooth_residual_with_gemini(
                fitted_card,
                sweep,
                evaluator,
                bounds=bounds,
                model_name=gemini_model,
            )
            st.session_state["gemini_result"] = g_res
            if g_res.ok:
                status.update(
                    label=f"Gemini ({gemini_model}) smooth tuning complete", state="complete"
                )
            else:
                status.update(label=f"Gemini error: {g_res.error_type}", state="error")

    gemini_res: GeminiTuneResult | None = st.session_state.get("gemini_result")
    if gemini_res is None:
        return None
    if not gemini_res.ok:
        st.error(
            f"Gemini Smooth-Tune failed [{gemini_res.error_type}]: {gemini_res.error_message} "
            "(Existing TRF-fitted model preserved.)"
        )
        return None
    st.info(
        f"Gemini ({gemini_res.model_used}) smooth-residual tradeoff: {gemini_res.rationale} "
        f"| Kink score: {gemini_res.kink_before:.2f} -> {gemini_res.kink_after:.2f}"
    )
    return gemini_res.tuned_card


def render_app() -> None:
    """Render the plot-first HV MOSFET BSIM-BULK 107.2+ parameter extraction dashboard."""
    st.set_page_config(page_title="MOSFET Parameter Extraction", layout="wide")
    inject_global_theme_css()
    _inject_fit_hotkey()
    st.markdown("<div id='top-plot'></div>", unsafe_allow_html=True)

    uploaded_files, stages, max_iters, bounds = _render_sidebar_settings()
    if "gemini_models" not in st.session_state:
        st.session_state["gemini_models"] = list_available_gemini_models()
    gemini_model = st.sidebar.selectbox(
        "Gemini Smooth-Tune Model",
        options=st.session_state["gemini_models"],
    )
    ngspice_ready = _check_ngspice_available()
    has_fitted = st.session_state.get("multi_result") is not None
    flavour_key, use_ngspice, objective, show_eq, run_clicked, gemini_clicked = _render_top_bar(
        ngspice_ready, has_fitted
    )
    evaluator, backend_label = _get_backend_evaluator(use_ngspice)

    if st.session_state.get("active_flavour") != flavour_key:
        st.session_state["active_flavour"] = flavour_key
        st.session_state.pop("multi_result", None)
        st.session_state.pop("gemini_result", None)

    idvd_ds: WaferDataset | None = None
    if uploaded_files:
        parsed_ds, err = _parse_uploaded_files(uploaded_files)
        if err is not None or parsed_ds is None:
            st.error(err or "Unable to parse uploaded files.")
            return
        idvg_ds = parsed_ds
        initial_card = _load_initial_modelcard()
    else:
        idvg_ds, idvd_ds = synthesize_hv_flavour_suite(flavour_key)
        initial_card = get_flavour_initial_card(flavour_key)

    if run_clicked and stages:
        with st.spinner(f"Running {max_iters}-iter extraction via {backend_label}..."):
            st.session_state["multi_result"] = run_iterative_extraction(
                idvg_ds.median_sweep,
                initial_card,
                evaluator,
                idvd_sweep=idvd_ds.median_sweep if idvd_ds is not None else None,
                stages=stages,
                max_iterations=max_iters,
                objective=objective,
                bounds=bounds,
            )
            st.session_state.pop("gemini_result", None)
            st.session_state["fit_flash_id"] = int(st.session_state.get("fit_flash_id", 0)) + 1

    multi_res: MultiStageExtractionResult | None = st.session_state.get("multi_result")
    result: ExtractionResult | None = multi_res.final_result if multi_res is not None else None
    fitted_card = result.modelcard if result is not None else None

    gemini_card = _handle_gemini_tune(
        gemini_clicked, fitted_card, idvg_ds.median_sweep, evaluator, bounds, gemini_model
    )

    active_card = fitted_card or initial_card
    spice_text = _render_sidebar_downloads(active_card, gemini_card)

    init_idvg = evaluator(initial_card, idvg_ds.median_sweep)
    fit_idvg = evaluator(fitted_card, idvg_ds.median_sweep) if fitted_card is not None else None
    gem_idvg = evaluator(gemini_card, idvg_ds.median_sweep) if gemini_card is not None else None
    init_idvd = evaluator(initial_card, idvd_ds.median_sweep) if idvd_ds is not None else None
    fit_idvd = (
        evaluator(fitted_card, idvd_ds.median_sweep)
        if (idvd_ds is not None and fitted_card is not None)
        else None
    )

    if show_eq:
        col_plot, col_eq = st.columns([0.72, 0.28], gap="medium")
        with col_plot:
            _render_plot_tabs(idvg_ds, idvd_ds, init_idvg, fit_idvg, init_idvd, fit_idvd, gem_idvg)
        with col_eq:
            render_equations_pane(objective)
    else:
        _render_plot_tabs(idvg_ds, idvd_ds, init_idvg, fit_idvg, init_idvd, fit_idvd, gem_idvg)

    flash_id = int(st.session_state.get("fit_flash_id", 0))
    render_fom_and_status_card(idvg_ds.median_sweep, result, flash_id=flash_id)
    st.markdown(
        "<div class='jump-row'><a class='jump-btn' href='#details-section'>"
        "↓ Details, History &amp; Modelcard</a></div>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("<div id='details-section'></div>", unsafe_allow_html=True)
    if multi_res is not None and fitted_card is not None:
        if multi_res.history:
            labels = [f"Iter {h.iteration}: {h.stage}" for h in multi_res.history]
            rms_vals = [h.rms_rel_error_pct for h in multi_res.history]
            st.plotly_chart(build_convergence_figure(labels, rms_vals), use_container_width=True)
        render_param_delta_table(initial_card, fitted_card, bounds)

    st.subheader("BSIM-BULK 107.2+ Modelcard Viewer")
    st.code(spice_text, language="spice")
    st.markdown(
        "<div class='jump-row'><a class='jump-btn' href='#top-plot'>↑ Back to Plot</a></div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    render_app()
