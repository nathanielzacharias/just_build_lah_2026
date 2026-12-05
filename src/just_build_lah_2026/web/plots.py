"""Plotly figure builders for 5V EDFET BSIM-BULK 107.2+ characterization."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from just_build_lah_2026.contracts import FloatArray, WaferDataset

_DIE_COLOR = "rgba(148, 163, 184, 0.35)"
_MEDIAN_COLOR = "#1d4ed8"
_INITIAL_COLOR = "#f59e0b"
_FITTED_COLOR = "#10b981"
_GEMINI_COLOR = "#7c3aed"
_LOG_FLOOR_A = 1e-15


def _safe_log_current(ids: FloatArray) -> FloatArray:
    """Return strictly positive current magnitudes suitable for log-scale plotting."""
    return np.maximum(np.abs(ids), _LOG_FLOOR_A)


def compute_gm(vgs: FloatArray, ids: FloatArray) -> FloatArray:
    """Compute transconductance ``gm = dIds/dVgs`` (S) via numerical gradient.

    Args:
        vgs: Gate-to-source voltage array in volts.
        ids: Drain current array in amperes.

    Returns:
        Transconductance array in Siemens with the same shape as ``vgs``.
    """
    if vgs.size < 2:
        return np.zeros_like(vgs, dtype=np.float64)
    order = np.argsort(vgs, kind="mergesort")
    vgs_sorted = vgs[order]
    ids_sorted = ids[order]
    gm_sorted = np.gradient(ids_sorted, vgs_sorted)
    gm = np.empty_like(gm_sorted, dtype=np.float64)
    gm[order] = gm_sorted
    return gm


def compute_percent_residual(
    measured_ids: FloatArray,
    simulated_ids: FloatArray,
    floor_a: float = 1e-12,
) -> FloatArray:
    """Compute signed percentage residual ``100 * (sim - meas) / max(|meas|, floor)``.

    Args:
        measured_ids: Measured drain current array in amperes.
        simulated_ids: Simulated drain current array in amperes.
        floor_a: Denominator floor in amperes to prevent division by zero.

    Returns:
        Percentage residual error array.
    """
    denom = np.maximum(np.abs(measured_ids), floor_a)
    return np.asarray(100.0 * (simulated_ids - measured_ids) / denom, dtype=np.float64)


def _add_die_spread_traces(
    fig: go.Figure,
    dataset: WaferDataset,
    *,
    y_transform: str,
) -> None:
    """Add translucent die-to-die spread traces to a Plotly figure."""
    for idx, die in enumerate(dataset.die_sweeps):
        y_vals = (
            _safe_log_current(die.ids)
            if y_transform == "log"
            else compute_gm(die.vgs, die.ids)
            if y_transform == "gm"
            else die.ids
        )
        fig.add_trace(
            go.Scatter(
                x=die.vgs,
                y=y_vals,
                mode="lines",
                name="Die spread",
                legendgroup="die_spread",
                showlegend=(idx == 0),
                line={"color": _DIE_COLOR, "width": 1},
                hoverinfo="skip",
            )
        )


def build_idvg_figure(
    dataset: WaferDataset,
    initial_ids: FloatArray | None = None,
    fitted_ids: FloatArray | None = None,
    *,
    log_scale: bool = False,
    title: str | None = None,
) -> go.Figure:
    """Build an ``Id-Vg`` Plotly figure (linear or log scale) with wafer overlays.

    Args:
        dataset: Multi-die wafer dataset containing die sweeps and wafer median.
        initial_ids: Optional simulated current array for the initial modelcard.
        fitted_ids: Optional simulated current array for the fitted modelcard.
        log_scale: If True, plot ``|Ids|`` on a logarithmic Y-axis.
        title: Optional plot title override.

    Returns:
        Configured ``plotly.graph_objects.Figure``.
    """
    fig = go.Figure()
    median = dataset.median_sweep
    _add_die_spread_traces(fig, dataset, y_transform="log" if log_scale else "linear")

    y_med = _safe_log_current(median.ids) if log_scale else median.ids
    fig.add_trace(
        go.Scatter(
            x=median.vgs,
            y=y_med,
            mode="markers",
            name="Wafer median",
            marker={"color": _MEDIAN_COLOR, "size": 6},
        )
    )
    if initial_ids is not None:
        y_init = _safe_log_current(initial_ids) if log_scale else initial_ids
        fig.add_trace(
            go.Scatter(
                x=median.vgs,
                y=y_init,
                mode="lines",
                name="Initial model",
                line={"color": _INITIAL_COLOR, "width": 2, "dash": "dash"},
            )
        )
    if fitted_ids is not None:
        y_fit = _safe_log_current(fitted_ids) if log_scale else fitted_ids
        fig.add_trace(
            go.Scatter(
                x=median.vgs,
                y=y_fit,
                mode="lines",
                name="Fitted model",
                line={"color": _FITTED_COLOR, "width": 2.5},
            )
        )

    default_title = "Id-Vg (Log Scale)" if log_scale else "Id-Vg (Linear Scale)"
    fig.update_layout(
        title=title or default_title,
        xaxis_title="Vgs (V)",
        yaxis_title="|Ids| (A)" if log_scale else "Ids (A)",
        yaxis_type="log" if log_scale else "linear",
        template="plotly_white",
        font={"family": "IBM Plex Sans, sans-serif"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    return fig


def build_gm_vg_figure(
    dataset: WaferDataset,
    initial_ids: FloatArray | None = None,
    fitted_ids: FloatArray | None = None,
    *,
    title: str | None = None,
) -> go.Figure:
    """Build a transconductance ``gm-Vg`` Plotly figure with wafer overlays.

    Args:
        dataset: Multi-die wafer dataset containing die sweeps and wafer median.
        initial_ids: Optional simulated current array for the initial modelcard.
        fitted_ids: Optional simulated current array for the fitted modelcard.
        title: Optional plot title override.

    Returns:
        Configured ``plotly.graph_objects.Figure``.
    """
    fig = go.Figure()
    median = dataset.median_sweep
    _add_die_spread_traces(fig, dataset, y_transform="gm")

    fig.add_trace(
        go.Scatter(
            x=median.vgs,
            y=compute_gm(median.vgs, median.ids),
            mode="markers",
            name="Wafer median gm",
            marker={"color": _MEDIAN_COLOR, "size": 6},
        )
    )
    if initial_ids is not None:
        fig.add_trace(
            go.Scatter(
                x=median.vgs,
                y=compute_gm(median.vgs, initial_ids),
                mode="lines",
                name="Initial model gm",
                line={"color": _INITIAL_COLOR, "width": 2, "dash": "dash"},
            )
        )
    if fitted_ids is not None:
        fig.add_trace(
            go.Scatter(
                x=median.vgs,
                y=compute_gm(median.vgs, fitted_ids),
                mode="lines",
                name="Fitted model gm",
                line={"color": _FITTED_COLOR, "width": 2.5},
            )
        )

    fig.update_layout(
        title=title or "Transconductance gm-Vg",
        xaxis_title="Vgs (V)",
        yaxis_title="gm (S)",
        template="plotly_white",
        font={"family": "IBM Plex Sans, sans-serif"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    return fig


def _add_idvd_series(
    fig: go.Figure,
    vds: FloatArray,
    vgs: FloatArray,
    ids: FloatArray,
    *,
    name: str,
    legendgroup: str,
    mode: str,
    color: str,
    dash: str | None = None,
    width: float = 2.0,
) -> None:
    """Add grouped ``Id-Vd`` family curves split by unique rounded ``Vgs`` steps."""
    vgs_rounded = np.round(vgs, 3)
    unique_vgs = np.unique(vgs_rounded)
    for idx, vg_val in enumerate(unique_vgs):
        mask = vgs_rounded == vg_val
        order = np.argsort(vds[mask], kind="mergesort")
        trace_kwargs: dict[str, object] = {
            "x": vds[mask][order],
            "y": ids[mask][order],
            "mode": mode,
            "name": name,
            "legendgroup": legendgroup,
            "showlegend": idx == 0,
            "hovertemplate": f"Vgs={vg_val:.2f}V<br>Vds=%{{x:.3f}}V<br>Ids=%{{y:.3e}}A",
        }
        if mode == "markers":
            trace_kwargs["marker"] = {"color": color, "size": 5}
        else:
            line_cfg: dict[str, object] = {"color": color, "width": width}
            if dash is not None:
                line_cfg["dash"] = dash
            trace_kwargs["line"] = line_cfg
        fig.add_trace(go.Scatter(**trace_kwargs))


def build_idvd_figure(
    dataset: WaferDataset,
    initial_ids: FloatArray | None = None,
    fitted_ids: FloatArray | None = None,
    *,
    title: str | None = None,
) -> go.Figure:
    """Build an ``Id-Vd`` output family Plotly figure with wafer overlays.

    Args:
        dataset: Multi-die wafer dataset containing ``Id-Vd`` sweeps.
        initial_ids: Optional simulated current array for the initial modelcard.
        fitted_ids: Optional simulated current array for the fitted modelcard.
        title: Optional plot title override.

    Returns:
        Configured ``plotly.graph_objects.Figure``.
    """
    fig = go.Figure()
    median = dataset.median_sweep

    for idx, die in enumerate(dataset.die_sweeps):
        _add_idvd_series(
            fig,
            die.vds,
            die.vgs,
            die.ids,
            name="Die spread",
            legendgroup="die_spread",
            mode="lines",
            color=_DIE_COLOR,
            width=1.0,
        )
        if idx > 0:
            for trace in fig.data[-len(np.unique(np.round(die.vgs, 3))) :]:
                trace.showlegend = False

    _add_idvd_series(
        fig,
        median.vds,
        median.vgs,
        median.ids,
        name="Wafer median",
        legendgroup="median",
        mode="markers",
        color=_MEDIAN_COLOR,
    )
    if initial_ids is not None:
        _add_idvd_series(
            fig,
            median.vds,
            median.vgs,
            initial_ids,
            name="Initial model",
            legendgroup="initial",
            mode="lines",
            color=_INITIAL_COLOR,
            dash="dash",
            width=2.0,
        )
    if fitted_ids is not None:
        _add_idvd_series(
            fig,
            median.vds,
            median.vgs,
            fitted_ids,
            name="Fitted model",
            legendgroup="fitted",
            mode="lines",
            color=_FITTED_COLOR,
            width=2.5,
        )

    fig.update_layout(
        title=title or "Output Characteristics Id-Vd Family",
        xaxis_title="Vds (V)",
        yaxis_title="Ids (A)",
        template="plotly_white",
        font={"family": "IBM Plex Sans, sans-serif"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    return fig


def build_residual_figure(
    x_values: FloatArray,
    measured_ids: FloatArray,
    initial_ids: FloatArray | None = None,
    fitted_ids: FloatArray | None = None,
    *,
    x_label: str = "Vgs (V)",
    title: str | None = None,
) -> go.Figure:
    """Build a percentage residual error Plotly figure for initial vs. fitted models.

    Args:
        x_values: Horizontal axis bias values (typically ``Vgs`` or ``Vds``).
        measured_ids: Wafer median measured drain current array in amperes.
        initial_ids: Optional simulated current array for the initial modelcard.
        fitted_ids: Optional simulated current array for the fitted modelcard.
        x_label: Axis label for ``x_values``.
        title: Optional plot title override.

    Returns:
        Configured ``plotly.graph_objects.Figure``.
    """
    fig = go.Figure()
    if initial_ids is not None:
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=compute_percent_residual(measured_ids, initial_ids),
                mode="lines+markers",
                name="Initial model error (%)",
                line={"color": _INITIAL_COLOR, "width": 1.5, "dash": "dash"},
                marker={"size": 4},
            )
        )
    if fitted_ids is not None:
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=compute_percent_residual(measured_ids, fitted_ids),
                mode="lines+markers",
                name="Fitted model error (%)",
                line={"color": _FITTED_COLOR, "width": 2.0},
                marker={"size": 5},
            )
        )

    fig.add_hline(y=0.0, line_dash="dot", line_color="#64748b", line_width=1)
    fig.update_layout(
        title=title or "Percentage Residual Error",
        xaxis_title=x_label,
        yaxis_title="Residual Error (%)",
        template="plotly_white",
        font={"family": "IBM Plex Sans, sans-serif"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    return fig


def build_convergence_figure(
    steps: list[str],
    rms_values: list[float],
    *,
    title: str = "Iterative Extraction Convergence History",
) -> go.Figure:
    """Build a Plotly line chart of RMS relative error across stages and iterations.

    Args:
        steps: Labels for each stage execution (e.g., ``"Iter 1: idvg_lin"``).
        rms_values: RMS relative error (%) after each stage.
        title: Plot title.

    Returns:
        Configured ``plotly.graph_objects.Figure``.
    """
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=rms_values,
            mode="lines+markers",
            name="RMS Relative Error (%)",
            line={"color": _FITTED_COLOR, "width": 2.5},
            marker={"size": 8},
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Extraction Stage",
        yaxis_title="RMS Relative Error (%)",
        template="plotly_white",
        font={"family": "IBM Plex Sans, sans-serif"},
    )
    return fig


def add_gemini_overlay(
    fig: go.Figure,
    x_values: FloatArray,
    y_values: FloatArray,
    *,
    name: str = "Gemini smooth-tuned",
    log_scale: bool = False,
) -> go.Figure:
    """Overlay a purple Gemini smooth-residual trace onto an existing Plotly figure."""
    y_plot = _safe_log_current(y_values) if log_scale else y_values
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=y_plot,
            mode="lines",
            name=name,
            legendgroup="gemini",
            line={"color": _GEMINI_COLOR, "width": 2.4, "dash": "dashdot"},
        )
    )
    return fig
