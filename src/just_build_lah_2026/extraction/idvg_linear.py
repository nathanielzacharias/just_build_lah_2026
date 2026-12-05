"""Two-step IdVg-linear extraction for 5V EDFET NMOS BSIM-BULK 107.2+."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from just_build_lah_2026.contracts import (
    BsimBulkModelCard,
    DeviceSweep,
    ExtractionResult,
    ModelEvaluator,
)
from just_build_lah_2026.extraction.pipeline import run_extraction

STEP1_PARAMS: list[str] = ["VTH0", "NFACTOR"]
STEP2_PARAMS: list[str] = ["U0", "UA", "UB", "UC", "RDSW", "PRWG", "PRWB"]


@dataclass(frozen=True, slots=True)
class TwoStepExtractionResult:
    """Combined result of 2-step IdVg-linear parameter extraction.

    Attributes:
        step1: Subthreshold / gm-max fit result (``VTH0``, ``NFACTOR``).
        step2: Strong-inversion mobility + series resistance fit result.
        final_result: Overall fit summary evaluated across the full IdVg sweep.
        vgs_gm_max: Gate voltage at peak transconductance ``gm`` in volts.
    """

    step1: ExtractionResult
    step2: ExtractionResult
    final_result: ExtractionResult
    vgs_gm_max: float


def _slice_sweep(sweep: DeviceSweep, mask: NDArray[np.bool_], suffix: str) -> DeviceSweep:
    """Return a subset ``DeviceSweep`` filtered by a boolean bias mask."""
    return DeviceSweep(
        sweep_name=f"{sweep.sweep_name}_{suffix}",
        vgs=sweep.vgs[mask],
        vds=sweep.vds[mask],
        vbs=sweep.vbs[mask],
        ids=sweep.ids[mask],
        width_m=sweep.width_m,
        length_m=sweep.length_m,
        temp_c=sweep.temp_c,
        die_id=sweep.die_id,
        sweep_type=sweep.sweep_type,
        metadata=sweep.metadata,
    )


def _find_vgs_gm_max(sweep: DeviceSweep) -> float:
    """Estimate gate voltage at maximum transconductance ``gm = dIds/dVgs``."""
    order = np.argsort(sweep.vgs)
    vgs_sorted = sweep.vgs[order]
    ids_sorted = sweep.ids[order]
    if len(vgs_sorted) < 3:
        return float(np.median(vgs_sorted))
    gm = np.gradient(ids_sorted, vgs_sorted)
    peak_idx = int(np.argmax(np.abs(gm)))
    return float(vgs_sorted[peak_idx])


def _select_step1_mask(sweep: DeviceSweep, vgs_gm_max: float) -> NDArray[np.bool_]:
    """Select subthreshold and near-threshold points up to ``vgs_gm_max + 0.15 V``."""
    mask = sweep.vgs <= (vgs_gm_max + 0.15)
    if int(np.sum(mask)) < 4:
        return np.ones(len(sweep.vgs), dtype=np.bool_)
    return np.asarray(mask, dtype=np.bool_)


def _select_step2_mask(sweep: DeviceSweep, vth_est: float) -> NDArray[np.bool_]:
    """Select strong-inversion points above ``vth_est + 0.10 V``."""
    mask = sweep.vgs >= (vth_est + 0.10)
    if int(np.sum(mask)) < 4:
        return np.ones(len(sweep.vgs), dtype=np.bool_)
    return np.asarray(mask, dtype=np.bool_)


def extract_idvg_linear(
    sweep: DeviceSweep,
    initial_card: BsimBulkModelCard,
    evaluator: ModelEvaluator,
    *,
    bounds: dict[str, tuple[float, float]] | None = None,
    current_floor_a: float = 1.0e-12,
    step1_params: list[str] | None = None,
    step2_params: list[str] | None = None,
) -> TwoStepExtractionResult:
    """Run 2-step IdVg-linear parameter extraction via bounded TRF.

    Step 1 fits ``VTH0`` and ``NFACTOR`` on the subthreshold and ``gm``-max
    region. Step 2 holds Step 1 parameters fixed and fits mobility
    (``U0``, ``UA``, ``UB``, ``UC``) and series resistance
    (``RDSW``, ``PRWG``, ``PRWB``) in strong inversion.

    Args:
        sweep: Measured linear-region ``Id-Vg`` sweep.
        initial_card: Starting BSIM-BULK 107.2+ modelcard.
        evaluator: Simulation backend implementing ``ModelEvaluator``.
        bounds: Optional per-parameter ``(lower, upper)`` overrides.
        current_floor_a: Minimum current denominator in amperes.
        step1_params: Optional override for Step 1 parameter names.
        step2_params: Optional override for Step 2 parameter names.

    Returns:
        ``TwoStepExtractionResult`` with per-step and full-sweep fit metrics.

    Raises:
        ValueError: If ``sweep`` has fewer than 3 bias points.
    """
    if len(sweep.vgs) < 3:
        raise ValueError("IdVg-linear extraction requires at least 3 bias points.")

    vgs_gm_max = _find_vgs_gm_max(sweep)
    s1_names = list(step1_params) if step1_params is not None else list(STEP1_PARAMS)
    s2_names = list(step2_params) if step2_params is not None else list(STEP2_PARAMS)

    s1_sweep = _slice_sweep(sweep, _select_step1_mask(sweep, vgs_gm_max), "step1_subth")
    step1_res = run_extraction(
        sweeps=[s1_sweep],
        initial_card=initial_card,
        param_names=s1_names,
        evaluator=evaluator,
        bounds=bounds,
        current_floor_a=current_floor_a,
    )

    vth_est = step1_res.modelcard.params.get("VTH0", vgs_gm_max)
    s2_sweep = _slice_sweep(sweep, _select_step2_mask(sweep, vth_est), "step2_strong_inv")
    step2_res = run_extraction(
        sweeps=[s2_sweep],
        initial_card=step1_res.modelcard,
        param_names=s2_names,
        evaluator=evaluator,
        bounds=bounds,
        current_floor_a=current_floor_a,
    )

    final_card = step2_res.modelcard.clone()
    total_evals = step1_res.n_evaluations + step2_res.n_evaluations
    sim_full = evaluator(final_card, sweep)
    denom = np.maximum(np.abs(sweep.ids), current_floor_a)
    full_rms_pct = float(np.sqrt(np.mean(((sim_full - sweep.ids) / denom) ** 2)) * 100.0)

    if full_rms_pct > 1.0:
        polish_res = run_extraction(
            sweeps=[sweep],
            initial_card=final_card,
            param_names=s1_names + s2_names,
            evaluator=evaluator,
            bounds=bounds,
            current_floor_a=current_floor_a,
        )
        total_evals += polish_res.n_evaluations
        if polish_res.rms_rel_error_pct < full_rms_pct:
            final_card = polish_res.modelcard.clone()
            full_rms_pct = polish_res.rms_rel_error_pct

    final_result = ExtractionResult(
        modelcard=final_card,
        rms_rel_error_pct=full_rms_pct,
        n_evaluations=total_evals,
        converged=step1_res.converged and step2_res.converged,
        message=f"Step1: {step1_res.message} | Step2: {step2_res.message}",
    )
    return TwoStepExtractionResult(
        step1=step1_res,
        step2=step2_res,
        final_result=final_result,
        vgs_gm_max=vgs_gm_max,
    )
