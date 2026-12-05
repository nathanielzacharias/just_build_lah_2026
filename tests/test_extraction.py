"""Unit tests for ProPlus parser, BSIM-BULK modelcard, and extraction pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from just_build_lah_2026.extraction.pipeline import run_extraction
from just_build_lah_2026.io.proplus_parser import DeviceSweep, FloatArray, parse_proplus_dat
from just_build_lah_2026.model.bsim_bulk import BsimBulkModelCard


def test_parse_proplus_dat_extracts_rows_and_metadata() -> None:
    """Verify parser reads header metadata and 4-column IV rows."""
    sample = """
    # W = 10e-6
    # L = 1e-6
    # temp = 27.0
    Vgs Vds Vbs Ids
    0.0 0.05 0.0 1e-12
    0.5 0.05 0.0 1e-7
    1.0 0.05 0.0 1e-4
    """
    sweeps = parse_proplus_dat(sample, source_name="nmos_idvg.dat")

    assert len(sweeps) == 1
    sweep = sweeps[0]
    assert sweep.sweep_name == "nmos_idvg"
    assert sweep.width_m == pytest.approx(10e-6)
    assert sweep.length_m == pytest.approx(1e-6)
    assert sweep.temp_c == pytest.approx(27.0)
    assert len(sweep.ids) == 3


def test_parse_proplus_dat_raises_on_empty_input() -> None:
    """Verify parser raises ValueError when no numeric IV rows exist."""
    with pytest.raises(ValueError, match="No valid numeric IV rows"):
        parse_proplus_dat("# header only\nVgs Vds Vbs Ids\n")


def test_bsim_bulk_modelcard_serialization() -> None:
    """Verify SPICE .model output includes BSIM-BULK 107.2 header and parameters."""
    card = BsimBulkModelCard(model_name="nch_demo", device_type="nmos", version="107.2")
    spice = card.to_spice_modelcard()

    assert ".model nch_demo nmos (" in spice
    assert "VERSION = 107.2" in spice
    assert "LEVEL   = 70" in spice
    assert "VTH0" in spice


def test_run_extraction_converges_on_synthetic_evaluator() -> None:
    """Verify TRF least-squares pipeline recovers ground-truth VTH0 and U0."""
    vgs = np.linspace(0.5, 1.2, 15, dtype=np.float64)
    vds = np.full_like(vgs, 0.05)
    vbs = np.zeros_like(vgs)

    def toy_evaluator(card: BsimBulkModelCard, sweep: DeviceSweep) -> FloatArray:
        vov = np.maximum(sweep.vgs - card.params["VTH0"], 1e-6)
        return np.asarray(card.params["U0"] * vov * sweep.vds, dtype=np.float64)

    truth_card = BsimBulkModelCard()
    truth_card.params["VTH0"] = 0.42
    truth_card.params["U0"] = 0.055
    dummy_sweep = DeviceSweep("syn", vgs, vds, vbs, np.zeros_like(vgs), 1e-6, 1e-6)
    measured = DeviceSweep("syn", vgs, vds, vbs, toy_evaluator(truth_card, dummy_sweep), 1e-6, 1e-6)

    init_card = BsimBulkModelCard()
    init_card.params["VTH0"] = 0.30
    init_card.params["U0"] = 0.030

    result = run_extraction(
        [measured],
        init_card,
        param_names=["VTH0", "U0"],
        evaluator=toy_evaluator,
    )

    assert result.converged
    assert result.rms_rel_error_pct < 1e-3
    assert result.modelcard.params["VTH0"] == pytest.approx(0.42, abs=1e-4)
    assert result.modelcard.params["U0"] == pytest.approx(0.055, abs=1e-4)
