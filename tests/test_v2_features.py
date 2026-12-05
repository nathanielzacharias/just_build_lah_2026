"""Unit tests for v2 features: 3 objectives, iterative multi-stage extraction, FoMs, convergence."""

from __future__ import annotations

import numpy as np

from just_build_lah_2026.backends.surrogate import evaluate_surrogate
from just_build_lah_2026.contracts import BsimBulkModelCard, DeviceSweep
from just_build_lah_2026.extraction.foms import extract_device_foms
from just_build_lah_2026.extraction.multi_stage import (
    ObjectiveName,
    compute_objective_residuals,
    run_iterative_extraction,
)
from just_build_lah_2026.web.plots import build_convergence_figure


def _make_synthetic_idvg() -> tuple[DeviceSweep, BsimBulkModelCard]:
    """Generate a synthetic 5V EDFET Id-Vg linear sweep from the surrogate."""
    truth = BsimBulkModelCard()
    vgs = np.linspace(0.0, 5.0, 41, dtype=np.float64)
    vds = np.full_like(vgs, 0.1)
    vbs = np.zeros_like(vgs)
    dummy = DeviceSweep("idvg_lin", vgs, vds, vbs, np.zeros_like(vgs), 10e-6, 0.6e-6)
    ids = evaluate_surrogate(truth, dummy)
    return DeviceSweep("idvg_lin", vgs, vds, vbs, ids, 10e-6, 0.6e-6), truth


def test_extract_device_foms_returns_physical_values() -> None:
    """Verify extracted Vth, gm_max, SS, and Ion/Ioff are physically reasonable."""
    sweep, _ = _make_synthetic_idvg()
    foms = extract_device_foms(sweep)

    assert 0.3 < foms.vth_max_gm_v < 1.5
    assert 0.3 < foms.vth_const_i_v < 1.5
    assert foms.gm_max_s > 0.0
    assert foms.ion_ioff_ratio > 1e3


def test_all_three_objective_residuals_shapes() -> None:
    """Verify all 3 fitting objective equations return finite 1-D residual arrays."""
    sweep, card = _make_synthetic_idvg()
    sim = evaluate_surrogate(card, sweep) * 1.05
    objectives: list[ObjectiveName] = ["floored_relative", "log10_decade", "hybrid_log_gm"]
    for obj in objectives:
        res = compute_objective_residuals(sim, sweep.ids, sweep.vgs, obj)
        assert np.all(np.isfinite(res))
        assert res.size >= sweep.ids.size


def test_iterative_multi_stage_respects_cap_and_improves_fit() -> None:
    """Verify iterative loop caps at n<=3 and reduces RMS error across stages."""
    sweep, truth = _make_synthetic_idvg()
    init = truth.clone()
    init.params["VTH0"] = truth.params["VTH0"] + 0.12
    init.params["U0"] = truth.params["U0"] * 0.8

    res = run_iterative_extraction(
        sweep,
        init,
        evaluate_surrogate,
        stages=["idvg_lin", "gm_vgs"],
        max_iterations=5,  # must be clamped to 3
        objective="hybrid_log_gm",
    )

    assert 1 <= res.iterations_completed <= 3
    assert len(res.history) >= 2
    assert res.final_result.rms_rel_error_pct < 2.0


def test_build_convergence_figure() -> None:
    """Verify convergence history figure renders with expected trace."""
    fig = build_convergence_figure(["Iter 1: idvg_lin", "Iter 1: gm_vgs"], [4.2, 0.8])
    assert len(fig.data) == 1
