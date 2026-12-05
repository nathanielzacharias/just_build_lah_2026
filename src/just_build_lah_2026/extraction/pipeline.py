"""Parameter extraction pipeline for BSIM-BULK 107.2+ compact models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from just_build_lah_2026.io.proplus_parser import DeviceSweep
from just_build_lah_2026.model.bsim_bulk import DEFAULT_PARAM_BOUNDS, BsimBulkModelCard

FloatArray = NDArray[np.float64]
ModelEvaluator = Callable[[BsimBulkModelCard, DeviceSweep], FloatArray]


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Outcome of a nonlinear regression extraction run.

    Attributes:
        modelcard: Fitted BSIM-BULK modelcard.
        rms_rel_error_pct: Root-mean-square relative current error in percent.
        n_evaluations: Number of residual evaluations performed by the optimizer.
        converged: Whether the optimizer terminated with a success status.
        message: Optimizer termination summary.
    """

    modelcard: BsimBulkModelCard
    rms_rel_error_pct: float
    n_evaluations: int
    converged: bool
    message: str


def run_extraction(
    sweeps: list[DeviceSweep],
    initial_card: BsimBulkModelCard,
    param_names: list[str],
    evaluator: ModelEvaluator,
    *,
    bounds: dict[str, tuple[float, float]] | None = None,
    current_floor_a: float = 1e-12,
) -> ExtractionResult:
    """Fit selected BSIM-BULK parameters against measured sweeps via TRF least squares.

    Uses relative residuals normalized by ``max(|Ids|, current_floor_a)`` so subthreshold
    and strong-inversion regimes contribute balanced weight without division-by-zero.

    Args:
        sweeps: Measured device sweeps to fit simultaneously.
        initial_card: Starting BSIM-BULK modelcard.
        param_names: Ordered list of parameter keys in ``initial_card.params`` to optimize.
        evaluator: Callable computing modeled drain current ``Ids`` for a card and sweep.
        bounds: Optional per-parameter ``(lower, upper)`` overrides.
        current_floor_a: Minimum current denominator in amperes to guard near-zero points.

    Returns:
        ``ExtractionResult`` containing the optimized modelcard and fit metrics.

    Raises:
        ValueError: If ``sweeps`` or ``param_names`` is empty.
    """
    if not sweeps:
        raise ValueError("At least one DeviceSweep is required for extraction.")
    if not param_names:
        raise ValueError("At least one parameter name must be specified for optimization.")

    active_bounds = {**DEFAULT_PARAM_BOUNDS, **(bounds or {})}
    x0 = np.array([initial_card.params[name] for name in param_names], dtype=np.float64)
    lower = np.array([active_bounds.get(name, (-np.inf, np.inf))[0] for name in param_names])
    upper = np.array([active_bounds.get(name, (-np.inf, np.inf))[1] for name in param_names])

    working_card = BsimBulkModelCard(
        model_name=initial_card.model_name,
        device_type=initial_card.device_type,
        version=initial_card.version,
        level=initial_card.level,
        params=dict(initial_card.params),
    )

    def residuals(x: FloatArray) -> FloatArray:
        for name, val in zip(param_names, x, strict=True):
            working_card.params[name] = float(val)
        diffs: list[FloatArray] = []
        for sweep in sweeps:
            sim_ids = evaluator(working_card, sweep)
            denom = np.maximum(np.abs(sweep.ids), current_floor_a)
            diffs.append((sim_ids - sweep.ids) / denom)
        return np.concatenate(diffs)

    opt = least_squares(residuals, x0=x0, bounds=(lower, upper), method="trf")
    for name, val in zip(param_names, opt.x, strict=True):
        working_card.params[name] = float(val)

    final_res = residuals(opt.x)
    rms_pct = float(np.sqrt(np.mean(final_res**2)) * 100.0)

    return ExtractionResult(
        modelcard=working_card,
        rms_rel_error_pct=rms_pct,
        n_evaluations=int(opt.nfev),
        converged=bool(opt.success),
        message=str(opt.message),
    )
