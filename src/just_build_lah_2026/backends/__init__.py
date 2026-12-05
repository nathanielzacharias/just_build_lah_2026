"""Simulation backends for BSIM-BULK 107.2+ evaluation."""

from __future__ import annotations

from typing import Literal

from just_build_lah_2026.backends.ngspice_osdi import (
    NgspiceOsdiEvaluator,
    is_ngspice_osdi_available,
)
from just_build_lah_2026.backends.surrogate import (
    SurrogateEvaluator,
    evaluate_gm,
    evaluate_surrogate,
)
from just_build_lah_2026.contracts import ModelEvaluator

BackendName = Literal["surrogate", "ngspice_osdi"]

__all__ = [
    "BackendName",
    "NgspiceOsdiEvaluator",
    "SurrogateEvaluator",
    "evaluate_gm",
    "evaluate_surrogate",
    "get_evaluator",
    "is_ngspice_osdi_available",
]


def get_evaluator(backend: BackendName = "surrogate") -> ModelEvaluator:
    """Return a ``ModelEvaluator`` instance for the requested backend.

    Args:
        backend: Either ``"surrogate"`` (vectorized NumPy) or ``"ngspice_osdi"``
            (OpenVAF + ngspice with graceful fallback to surrogate).

    Returns:
        Configured ``ModelEvaluator`` instance.
    """
    if backend == "ngspice_osdi":
        return NgspiceOsdiEvaluator()
    return SurrogateEvaluator()
