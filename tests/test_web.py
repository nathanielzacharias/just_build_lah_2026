"""Unit tests for Plotly characterization figure builders in ``web/plots.py``."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from just_build_lah_2026.contracts import DeviceSweep, FloatArray, WaferDataset
from just_build_lah_2026.web.plots import (
    build_gm_vg_figure,
    build_idvd_figure,
    build_idvg_figure,
    build_residual_figure,
    compute_gm,
    compute_percent_residual,
)


def _make_idvg_dataset() -> WaferDataset:
    """Create a synthetic 3-die Id-Vg wafer dataset for testing."""
    vgs = np.linspace(0.0, 5.0, 26, dtype=np.float64)
    vds = np.full_like(vgs, 0.05)
    vbs = np.zeros_like(vgs)
    dies: list[DeviceSweep] = []
    for idx, scale in enumerate((0.95, 1.0, 1.05)):
        ids = scale * 1e-4 * np.maximum(vgs - 0.7, 0.0) ** 1.5
        dies.append(
            DeviceSweep(
                sweep_name=f"idvg_die_{idx}",
                vgs=vgs,
                vds=vds,
                vbs=vbs,
                ids=ids,
                width_m=10e-6,
                length_m=0.5e-6,
                die_id=f"die_{idx}",
                sweep_type="idvg_lin",
            )
        )
    med_ids = np.median(np.vstack([d.ids for d in dies]), axis=0)
    median = DeviceSweep(
        sweep_name="idvg_median",
        vgs=vgs,
        vds=vds,
        vbs=vbs,
        ids=med_ids,
        width_m=10e-6,
        length_m=0.5e-6,
        die_id="wafer_median",
        sweep_type="idvg_lin",
    )
    return WaferDataset(die_sweeps=dies, median_sweep=median, source_description="unit-test")


def _make_idvd_dataset() -> WaferDataset:
    """Create a synthetic 2-die Id-Vd family wafer dataset for testing."""
    vds_grid = np.linspace(0.0, 5.0, 11, dtype=np.float64)
    vgs_steps = np.array([2.0, 4.0], dtype=np.float64)
    vgs = np.repeat(vgs_steps, vds_grid.size)
    vds = np.tile(vds_grid, vgs_steps.size)
    vbs = np.zeros_like(vds)
    dies: list[DeviceSweep] = []
    for idx, scale in enumerate((0.97, 1.03)):
        ids = scale * 1e-4 * np.maximum(vgs - 0.7, 0.0) * np.tanh(vds)
        dies.append(
            DeviceSweep(
                sweep_name=f"idvd_die_{idx}",
                vgs=vgs,
                vds=vds,
                vbs=vbs,
                ids=ids,
                width_m=10e-6,
                length_m=0.5e-6,
                die_id=f"die_{idx}",
                sweep_type="idvd",
            )
        )
    med_ids = np.median(np.vstack([d.ids for d in dies]), axis=0)
    median = DeviceSweep(
        sweep_name="idvd_median",
        vgs=vgs,
        vds=vds,
        vbs=vbs,
        ids=med_ids,
        width_m=10e-6,
        length_m=0.5e-6,
        die_id="wafer_median",
        sweep_type="idvd",
    )
    return WaferDataset(die_sweeps=dies, median_sweep=median, source_description="unit-test")


def test_compute_gm_linear_ramp() -> None:
    """``compute_gm`` should recover exact constant slope on a linear ramp."""
    vgs: FloatArray = np.linspace(0.0, 5.0, 11, dtype=np.float64)
    ids: FloatArray = 2.5e-4 * vgs
    gm = compute_gm(vgs, ids)
    assert np.allclose(gm, 2.5e-4)


def test_compute_percent_residual_floor() -> None:
    """``compute_percent_residual`` should handle zero measured current via floor."""
    meas: FloatArray = np.array([0.0, 1e-3], dtype=np.float64)
    sim: FloatArray = np.array([0.0, 1.1e-3], dtype=np.float64)
    res = compute_percent_residual(meas, sim)
    assert res[0] == 0.0
    assert np.isclose(res[1], 10.0)


def test_build_idvg_figure_linear_and_log() -> None:
    """``build_idvg_figure`` should include die spread, median, initial, and fitted traces."""
    ds = _make_idvg_dataset()
    init_ids = ds.median_sweep.ids * 0.9
    fit_ids = ds.median_sweep.ids * 1.01

    fig_lin = build_idvg_figure(ds, init_ids, fit_ids, log_scale=False)
    assert isinstance(fig_lin, go.Figure)
    assert len(fig_lin.data) == len(ds.die_sweeps) + 3
    assert fig_lin.layout.yaxis.type == "linear"

    fig_log = build_idvg_figure(ds, init_ids, fit_ids, log_scale=True)
    assert fig_log.layout.yaxis.type == "log"
    for trace in fig_log.data:
        assert np.all(np.asarray(trace.y, dtype=np.float64) > 0.0)


def test_build_gm_vg_figure() -> None:
    """``build_gm_vg_figure`` should build traces for all dies plus median and models."""
    ds = _make_idvg_dataset()
    fig = build_gm_vg_figure(ds, ds.median_sweep.ids * 0.9, ds.median_sweep.ids)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == len(ds.die_sweeps) + 3
    assert fig.layout.yaxis.title.text == "gm (S)"


def test_build_idvd_figure() -> None:
    """``build_idvd_figure`` should plot grouped Vgs curves for dies, median, and models."""
    ds = _make_idvd_dataset()
    fig = build_idvd_figure(ds, ds.median_sweep.ids * 0.92, ds.median_sweep.ids)
    assert isinstance(fig, go.Figure)
    # 2 Vgs steps x (2 dies + 1 median + 1 initial + 1 fitted) = 10 traces
    assert len(fig.data) == 10
    assert fig.layout.xaxis.title.text == "Vds (V)"


def test_build_residual_figure() -> None:
    """``build_residual_figure`` should plot initial and fitted percentage residuals."""
    ds = _make_idvg_dataset()
    fig = build_residual_figure(
        ds.median_sweep.vgs,
        ds.median_sweep.ids,
        ds.median_sweep.ids * 0.9,
        ds.median_sweep.ids * 1.02,
    )
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2
    assert fig.layout.yaxis.title.text == "Residual Error (%)"
