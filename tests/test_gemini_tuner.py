"""Unit tests for Gemini smooth-residual parameter tuner."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from just_build_lah_2026.backends.surrogate import evaluate_surrogate
from just_build_lah_2026.contracts import BsimBulkModelCard, DeviceSweep
from just_build_lah_2026.extraction.gemini_tuner import (
    compute_residual_kink_score,
    tune_smooth_residual_with_gemini,
)


def _make_sweep() -> tuple[DeviceSweep, BsimBulkModelCard]:
    card = BsimBulkModelCard()
    vgs = np.linspace(0.0, 5.0, 31, dtype=np.float64)
    vds = np.full_like(vgs, 0.1)
    vbs = np.zeros_like(vgs)
    dummy = DeviceSweep("idvg_lin", vgs, vds, vbs, np.zeros_like(vgs), 10e-6, 0.6e-6)
    ids = evaluate_surrogate(card, dummy)
    return DeviceSweep("idvg_lin", vgs, vds, vbs, ids, 10e-6, 0.6e-6), card


class _FakeClient:
    def __init__(self, response_text: str | None = None, error: Exception | None = None) -> None:
        self._text = response_text
        self._error = error
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **_kwargs: Any) -> Any:
        if self._error is not None:
            raise self._error
        return SimpleNamespace(text=self._text)


def test_gemini_tuner_returns_separate_card_and_preserves_original() -> None:
    """Verify Gemini tuner returns a clamped separate card without mutating fitted_card."""
    sweep, fitted = _make_sweep()
    orig_vth0 = fitted.params["VTH0"]
    payload = json.dumps(
        {
            "params": {"VTH0": orig_vth0 + 0.02, "U0": 99.0},  # U0 out of bounds -> clamped
            "rationale": "Smoothed transition around Vth.",
        }
    )
    res = tune_smooth_residual_with_gemini(
        fitted,
        sweep,
        evaluate_surrogate,
        model_name="gemini-4-neon-medium",
        client_override=_FakeClient(response_text=payload),
    )

    assert res.ok
    assert res.tuned_card is not None
    assert fitted.params["VTH0"] == pytest.approx(orig_vth0)  # original untouched
    assert res.tuned_card.params["VTH0"] == pytest.approx(orig_vth0 + 0.02)
    assert res.tuned_card.params["U0"] <= 0.12  # clamped to DEFAULT_PARAM_BOUNDS
    assert res.kink_after is not None


def test_gemini_tuner_reports_typed_error_without_spoiling_fit() -> None:
    """Verify API errors are classified cleanly and do not raise or mutate fitted_card."""
    sweep, fitted = _make_sweep()
    res = tune_smooth_residual_with_gemini(
        fitted,
        sweep,
        evaluate_surrogate,
        model_name="gemini-4-neon-medium",
        client_override=_FakeClient(error=RuntimeError("404 NOT_FOUND: model not found")),
    )

    assert not res.ok
    assert res.tuned_card is None
    assert res.error_type == "ModelNotFoundError"


def test_kink_score_is_finite() -> None:
    """Verify kink score computes finite non-negative curvature metric."""
    sweep, card = _make_sweep()
    sim = evaluate_surrogate(card, sweep) * 1.02
    score = compute_residual_kink_score(sweep.vgs, sweep.ids, sim)
    assert score >= 0.0
    assert np.isfinite(score)
