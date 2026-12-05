"""Unit tests for literature modelcards, synthetic wafer data, and ProPlus .dat parser."""

from __future__ import annotations

import numpy as np
import pytest

from just_build_lah_2026.contracts import BsimBulkModelCard, DeviceSweep
from just_build_lah_2026.data import (
    LITERATURE_CITATIONS,
    WaferSynthesisConfig,
    get_starting_5v_edfet_modelcard,
    get_target_5v_edfet_modelcard,
    synthesize_full_wafer_suite,
    synthesize_wafer_dataset,
)
from just_build_lah_2026.io.proplus_parser import (
    classify_sweep,
    compute_wafer_median,
    load_wafer_dataset,
    parse_proplus_dat,
    parse_proplus_files,
)


def test_literature_modelcards_and_citations() -> None:
    """Verify starting/target 5V EDFET modelcards and literature citations."""
    start = get_starting_5v_edfet_modelcard()
    target = get_target_5v_edfet_modelcard()

    assert start.level == 70
    assert start.version == "107.2"
    assert start.device_type == "nmos"
    assert start.params["TOX"] > 1.0e-8
    assert start.params["VTH0"] != target.params["VTH0"]
    assert ".model nch_5v_edfet nmos" in start.to_spice_modelcard()
    assert len(LITERATURE_CITATIONS) >= 2
    assert any("bsim.berkeley.edu" in c.url for c in LITERATURE_CITATIONS)


def test_synthesize_wafer_dataset_and_median() -> None:
    """Verify synthetic multi-die wafer spread, per-bias median, and determinism."""
    cfg = WaferSynthesisConfig(n_dies=7, seed=42)
    wafer = synthesize_wafer_dataset("idvg_lin", config=cfg)

    assert len(wafer.die_sweeps) == 7
    assert wafer.median_sweep.die_id == "median"
    assert wafer.median_sweep.sweep_type == "idvg_lin"
    assert wafer.median_sweep.ids.size == 51

    # Verify per-bias median matches numpy median across all dies.
    stacked = np.vstack([s.ids for s in wafer.die_sweeps])
    np.testing.assert_allclose(wafer.median_sweep.ids, np.median(stacked, axis=0))

    # Verify realistic die-to-die spread exists at Vgs = 5V.
    assert float(np.std(stacked[:, -1])) > 0.0

    # Deterministic with same seed.
    wafer_repeat = synthesize_wafer_dataset("idvg_lin", config=cfg)
    np.testing.assert_allclose(wafer.median_sweep.ids, wafer_repeat.median_sweep.ids)


def test_synthesize_full_wafer_suite_and_custom_evaluator() -> None:
    """Verify full wafer suite generation and custom evaluator injection."""

    def dummy_eval(card: BsimBulkModelCard, sweep: DeviceSweep) -> np.ndarray:
        return np.full_like(sweep.vgs, card.params["VTH0"] * 1.0e-3, dtype=np.float64)

    suite = synthesize_full_wafer_suite(
        config=WaferSynthesisConfig(n_dies=3, noise_rel_sigma=0.0, noise_floor_a=0.0, seed=7),
        evaluator=dummy_eval,
    )
    assert set(suite.keys()) == {"idvg_lin", "idvg_sat", "idvd"}
    assert suite["idvd"].median_sweep.ids.size == 5 * 26


def test_parse_single_die_proplus_dat() -> None:
    """Verify single-die ProPlus .dat parsing and sweep classification."""
    text = """
    # W = 10e-6
    # L = 0.6e-6
    # temp = 25.0
    Vgs Vds Vbs Ids
    0.0 0.05 0.0 1e-12
    2.5 0.05 0.0 5e-5
    5.0 0.05 0.0 2e-4
    """
    sweeps = parse_proplus_dat(text, source_name="idvg_lin_die1.dat")
    assert len(sweeps) == 1
    s = sweeps[0]
    assert s.width_m == pytest.approx(10e-6)
    assert s.length_m == pytest.approx(0.6e-6)
    assert s.sweep_type == "idvg_lin"
    assert s.ids.size == 3


def test_parse_multi_die_single_file_proplus_dat() -> None:
    """Verify multi-die single-file parsing and wafer median computation."""
    text = """
    # W=10e-6
    # L=0.6e-6
    # die=die_01
    0.0, 5.0, 0.0, 1e-11
    5.0, 5.0, 0.0, 1.0e-3
    # die=die_02
    0.0, 5.0, 0.0, 2e-11
    5.0, 5.0, 0.0, 1.2e-3
    [die_03]
    0.0, 5.0, 0.0, 3e-11
    5.0, 5.0, 0.0, 1.5e-3
    """
    sweeps = parse_proplus_dat(text, source_name="wafer_sat.dat")
    assert len(sweeps) == 3
    assert [s.die_id for s in sweeps] == ["die_01", "die_02", "die_03"]
    assert all(s.sweep_type == "idvg_sat" for s in sweeps)

    wafer = compute_wafer_median(sweeps)
    assert len(wafer.die_sweeps) == 3
    np.testing.assert_allclose(wafer.median_sweep.ids, np.array([2e-11, 1.2e-3]))


def test_parse_multi_file_and_load_wafer_dataset() -> None:
    """Verify multi-file ProPlus .dat loading into a WaferDataset."""
    files = {
        "site_a.dat": "# W=10e-6\n# L=0.6e-6\n1.0 0.0 0.0 1e-12\n1.0 5.0 0.0 1.0e-4\n",
        "site_b.dat": "# W=10e-6\n# L=0.6e-6\n1.0 0.0 0.0 2e-12\n1.0 5.0 0.0 3.0e-4\n",
        "site_c.dat": "# W=10e-6\n# L=0.6e-6\n1.0 0.0 0.0 4e-12\n1.0 5.0 0.0 2.0e-4\n",
    }
    sweeps = parse_proplus_files(files)
    assert [s.die_id for s in sweeps] == ["site_a", "site_b", "site_c"]

    wafer = load_wafer_dataset(files, source_description="3-file upload")
    assert wafer.source_description == "3-file upload"
    assert wafer.median_sweep.sweep_type == "idvd"
    np.testing.assert_allclose(wafer.median_sweep.ids, np.array([2e-12, 2.0e-4]))


def test_parser_and_median_error_cases() -> None:
    """Verify error handling for empty inputs and mismatched bias grids."""
    with pytest.raises(ValueError, match="No valid numeric IV rows"):
        parse_proplus_dat("# only comments\nVgs Vds Vbs Ids\n")

    with pytest.raises(ValueError, match="empty sweep list"):
        compute_wafer_median([])

    s1 = parse_proplus_dat("0.0 0.05 0.0 1e-9\n1.0 0.05 0.0 2e-9\n")[0]
    s2 = parse_proplus_dat("0.0 0.05 0.0 1e-9\n")[0]
    with pytest.raises(ValueError, match="Bias grid length mismatch"):
        compute_wafer_median([s1, s2])

    empty = np.array([], dtype=np.float64)
    assert classify_sweep(empty, empty) == "unknown"
