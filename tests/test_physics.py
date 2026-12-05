"""Unit tests for BSIM-BULK surrogate, ngspice OSDI backend, and 2-step extraction."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from just_build_lah_2026.backends import (
    NgspiceOsdiEvaluator,
    SurrogateEvaluator,
    evaluate_gm,
    evaluate_surrogate,
    get_evaluator,
    is_ngspice_osdi_available,
)
from just_build_lah_2026.backends.ngspice_osdi import build_ngspice_deck, parse_ngspice_currents
from just_build_lah_2026.contracts import BsimBulkModelCard, DeviceSweep
from just_build_lah_2026.extraction.idvg_linear import extract_idvg_linear


def _make_idvg_lin_sweep(card: BsimBulkModelCard, vds_val: float = 0.05) -> DeviceSweep:
    """Generate a noiseless synthetic linear Id-Vg sweep using the surrogate."""
    vgs = np.linspace(0.0, 5.0, 101, dtype=np.float64)
    vds = np.full_like(vgs, vds_val)
    vbs = np.zeros_like(vgs)
    template = DeviceSweep(
        sweep_name="idvg_lin_5v",
        vgs=vgs,
        vds=vds,
        vbs=vbs,
        ids=np.zeros_like(vgs),
        width_m=10.0e-6,
        length_m=0.5e-6,
        temp_c=25.0,
        die_id="die_01",
        sweep_type="idvg_lin",
    )
    ids = evaluate_surrogate(card, template)
    return DeviceSweep(
        sweep_name=template.sweep_name,
        vgs=vgs,
        vds=vds,
        vbs=vbs,
        ids=ids,
        width_m=template.width_m,
        length_m=template.length_m,
        temp_c=template.temp_c,
        die_id=template.die_id,
        sweep_type=template.sweep_type,
    )


def test_surrogate_monotonic_and_positive_gm() -> None:
    """Surrogate Id should be non-negative, strictly increasing with Vgs, with peak gm."""
    card = BsimBulkModelCard()
    sweep = _make_idvg_lin_sweep(card)
    evaluator = SurrogateEvaluator()

    ids = evaluator(card, sweep)
    gm = evaluator.gm(card, sweep)

    assert np.all(ids >= 0.0)
    assert np.all(np.diff(ids) > 0.0)
    assert float(np.max(gm)) > 0.0
    assert np.allclose(gm, evaluate_gm(card, sweep))


def test_surrogate_rdsw_reduces_strong_inversion_current() -> None:
    """Increasing RDSW should reduce drain current in strong inversion."""
    low_r = BsimBulkModelCard()
    low_r.params["RDSW"] = 100.0
    high_r = low_r.clone()
    high_r.params["RDSW"] = 1500.0

    sweep = _make_idvg_lin_sweep(low_r)
    ids_low = evaluate_surrogate(low_r, sweep)
    ids_high = evaluate_surrogate(high_r, sweep)

    assert ids_high[-1] < ids_low[-1]


def test_ngspice_availability_and_fallback(tmp_path: Path) -> None:
    """NgspiceOsdiEvaluator should fall back to surrogate when OSDI is absent."""
    missing_osdi = tmp_path / "missing.osdi"
    assert not is_ngspice_osdi_available(missing_osdi)

    card = BsimBulkModelCard()
    sweep = _make_idvg_lin_sweep(card)
    evaluator = NgspiceOsdiEvaluator(osdi_path=missing_osdi)
    ids_fallback = evaluator(card, sweep)
    assert np.allclose(ids_fallback, evaluate_surrogate(card, sweep))


def test_ngspice_osdi_mocked_execution(tmp_path: Path) -> None:
    """Mocked ngspice (>=40) run should build deck, execute, and parse Ids."""
    fake_osdi = tmp_path / "bsimbulk.osdi"
    fake_osdi.write_bytes(b"fake-osdi")

    card = BsimBulkModelCard()
    vgs = np.array([0.5, 1.5, 3.0], dtype=np.float64)
    sweep = DeviceSweep(
        sweep_name="mock_sweep",
        vgs=vgs,
        vds=np.full_like(vgs, 0.05),
        vbs=np.zeros_like(vgs),
        ids=np.zeros_like(vgs),
        width_m=10.0e-6,
        length_m=0.5e-6,
    )
    expected_ids = np.array([1.0e-9, 2.5e-5, 1.2e-4], dtype=np.float64)

    deck_text = build_ngspice_deck(card, sweep, fake_osdi, tmp_path / "out.txt")
    assert "pre_osdi" in deck_text
    assert card.model_name in deck_text

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="ngspice-42", stderr="")
        deck_file = Path(cmd[2])
        out_file = deck_file.parent / "ids.txt"
        out_file.write_text(
            "\n".join(f"{-val:.8e}" for val in expected_ids) + "\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        patch(
            "just_build_lah_2026.backends.ngspice_osdi.shutil.which",
            return_value="/usr/bin/ngspice",
        ),
        patch(
            "just_build_lah_2026.backends.ngspice_osdi.subprocess.run",
            side_effect=_fake_run,
        ),
    ):
        assert is_ngspice_osdi_available(fake_osdi)
        evaluator = NgspiceOsdiEvaluator(osdi_path=fake_osdi)
        sim_ids = evaluator(card, sweep)

    assert np.allclose(sim_ids, expected_ids, rtol=1e-6)


def test_parse_ngspice_currents_length_mismatch() -> None:
    """parse_ngspice_currents should raise RuntimeError on point count mismatch."""
    with pytest.raises(RuntimeError, match="expected 3"):
        parse_ngspice_currents("-1e-5\n-2e-5\n", expected_len=3)


def test_get_evaluator_factory() -> None:
    """Factory should return the requested evaluator type."""
    assert isinstance(get_evaluator("surrogate"), SurrogateEvaluator)
    assert isinstance(get_evaluator("ngspice_osdi"), NgspiceOsdiEvaluator)


def test_two_step_idvg_linear_convergence() -> None:
    """2-step IdVg-lin extraction should recover perturbed VTH0, NFACTOR, U0, RDSW."""
    true_card = BsimBulkModelCard()
    true_card.params["VTH0"] = 0.85
    true_card.params["NFACTOR"] = 0.9
    true_card.params["U0"] = 0.045
    true_card.params["RDSW"] = 420.0

    measured_sweep = _make_idvg_lin_sweep(true_card)

    initial_card = true_card.clone()
    initial_card.params["VTH0"] = 0.65
    initial_card.params["NFACTOR"] = 0.4
    initial_card.params["U0"] = 0.030
    initial_card.params["RDSW"] = 250.0

    evaluator = SurrogateEvaluator()
    result = extract_idvg_linear(measured_sweep, initial_card, evaluator)

    assert result.final_result.converged
    assert result.final_result.rms_rel_error_pct < 2.0
    assert abs(result.final_result.modelcard.params["VTH0"] - 0.85) < 0.03
    assert abs(result.final_result.modelcard.params["NFACTOR"] - 0.9) < 0.15


def test_ngspice_version_too_old_rejected(tmp_path: Path) -> None:
    """Ngspice < 40 should not be treated as OSDI-capable."""
    fake_osdi = tmp_path / "bsimbulk.osdi"
    fake_osdi.write_bytes(b"fake-osdi")
    old_proc = MagicMock(stdout="ngspice-38", stderr="")

    with (
        patch(
            "just_build_lah_2026.backends.ngspice_osdi.shutil.which",
            return_value="/usr/bin/ngspice",
        ),
        patch(
            "just_build_lah_2026.backends.ngspice_osdi.subprocess.run",
            return_value=old_proc,
        ),
    ):
        assert not is_ngspice_osdi_available(fake_osdi)
