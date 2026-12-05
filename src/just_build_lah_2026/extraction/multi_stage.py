"""Iterative multi-stage extraction (IdVg-lin, gm-Vgs, Id-Vd) with 3 objective equations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import least_squares

from just_build_lah_2026.contracts import (
    DEFAULT_PARAM_BOUNDS,
    BsimBulkModelCard,
    DeviceSweep,
    ExtractionResult,
    FloatArray,
    ModelEvaluator,
)

ObjectiveName = Literal["floored_relative", "log10_decade", "hybrid_log_gm"]

OBJECTIVE_FORMULAS: dict[ObjectiveName, tuple[str, str]] = {
    "floored_relative": (
        "Floored Relative Error",
        r"r_i = \frac{I_{\mathrm{sim},i} - I_{\mathrm{meas},i}}"
        r"{\max(|I_{\mathrm{meas},i}|, I_{\mathrm{floor}})}",
    ),
    "log10_decade": (
        "Log10 Decade Error (Subthreshold-Accurate)",
        r"r_i = \log_{10}\!\left(\max(|I_{\mathrm{sim},i}|, I_{\mathrm{floor}})\right)"
        r" - \log_{10}\!\left(\max(|I_{\mathrm{meas},i}|, I_{\mathrm{floor}})\right)",
    ),
    "hybrid_log_gm": (
        "Hybrid Log + Linear / gm-Weighted (BSIMProPlus-Style)",
        r"r = \left[\;0.5\,\Delta\log_{10}(I_d),\;\;"
        r"0.5\,\frac{\Delta I_d}{\max(|I_d|, I_{\mathrm{floor}})},\;\;"
        r"0.3\,\frac{\Delta g_m}{\max(|g_m|, g_{m,\mathrm{floor}})}\;\right]",
    ),
}

STAGE_PARAMS: dict[str, list[str]] = {
    "idvg_lin": ["VTH0", "NFACTOR", "U0", "UA", "UB", "UC", "RDSW", "PRWG", "PRWB"],
    "gm_vgs": ["UA", "UB", "RDSW", "PRWG"],
    "idvd": ["VSAT", "PCLM", "ETA0"],
}


@dataclass(frozen=True, slots=True)
class IterationRecord:
    """Single stage convergence snapshot inside the iterative extraction loop."""

    iteration: int
    stage: str
    rms_rel_error_pct: float
    n_evaluations: int


@dataclass(frozen=True, slots=True)
class MultiStageExtractionResult:
    """Full outcome of the iterative multi-stage extraction workflow."""

    final_result: ExtractionResult
    history: list[IterationRecord]
    objective: ObjectiveName
    stages_run: list[str]
    iterations_completed: int


def compute_objective_residuals(
    sim_ids: FloatArray,
    meas_ids: FloatArray,
    vgs: FloatArray,
    objective: ObjectiveName,
    *,
    current_floor_a: float = 1e-12,
) -> FloatArray:
    """Compute weighted residual vector according to the selected objective equation.

    Args:
        sim_ids: Simulated drain current array (A).
        meas_ids: Measured drain current array (A).
        vgs: Gate-to-source voltage array (V) for ``gm`` weighting.
        objective: Selected residual formulation.
        current_floor_a: Numerical floor in amperes to prevent division/log singularities.

    Returns:
        1-D residual array for ``scipy.optimize.least_squares``.
    """
    denom = np.maximum(np.abs(meas_ids), current_floor_a)
    rel_res = (sim_ids - meas_ids) / denom
    if objective == "floored_relative":
        return np.asarray(rel_res, dtype=np.float64)

    log_sim = np.log10(np.maximum(np.abs(sim_ids), current_floor_a))
    log_meas = np.log10(denom)
    log_res = log_sim - log_meas
    if objective == "log10_decade":
        return np.asarray(log_res, dtype=np.float64)

    # Hybrid BSIMProPlus-style: log + relative + gm-weighted residuals
    order = np.argsort(vgs)
    vgs_s = vgs[order]
    if vgs_s.size >= 3 and float(np.ptp(vgs_s)) > 1e-6:
        gm_sim = np.gradient(sim_ids[order], vgs_s)
        gm_meas = np.gradient(meas_ids[order], vgs_s)
        gm_floor = max(float(np.max(np.abs(gm_meas))) * 1e-3, 1e-12)
        gm_res = (gm_sim - gm_meas) / np.maximum(np.abs(gm_meas), gm_floor)
        return np.asarray(
            np.concatenate([0.5 * log_res, 0.5 * rel_res, 0.3 * gm_res]),
            dtype=np.float64,
        )
    return np.asarray(np.concatenate([0.5 * log_res, 0.5 * rel_res]), dtype=np.float64)


def _fit_single_stage(
    sweep: DeviceSweep,
    card: BsimBulkModelCard,
    param_names: list[str],
    evaluator: ModelEvaluator,
    objective: ObjectiveName,
    bounds: dict[str, tuple[float, float]],
    *,
    gm_only: bool = False,
) -> tuple[BsimBulkModelCard, float, int, bool, str]:
    """Run bounded TRF least-squares for one extraction stage."""
    active_names = [p for p in param_names if p in card.params]
    working = card.clone()
    x0 = np.array([working.params[p] for p in active_names], dtype=np.float64)
    lower = np.array([bounds.get(p, (-np.inf, np.inf))[0] for p in active_names], dtype=np.float64)
    upper = np.array([bounds.get(p, (-np.inf, np.inf))[1] for p in active_names], dtype=np.float64)
    x0 = np.clip(x0, lower, upper)

    order = np.argsort(sweep.vgs)
    vgs_s = sweep.vgs[order]
    gm_meas = np.gradient(sweep.ids[order], vgs_s) if (gm_only and vgs_s.size >= 3) else None
    gm_floor = max(float(np.max(np.abs(gm_meas))) * 1e-3, 1e-12) if gm_meas is not None else 1e-12

    def residuals(x: FloatArray) -> FloatArray:
        for name, val in zip(active_names, x, strict=True):
            working.params[name] = float(val)
        sim_ids = evaluator(working, sweep)
        if gm_only and gm_meas is not None:
            gm_sim = np.gradient(sim_ids[order], vgs_s)
            return np.asarray(
                (gm_sim - gm_meas) / np.maximum(np.abs(gm_meas), gm_floor),
                dtype=np.float64,
            )
        return compute_objective_residuals(sim_ids, sweep.ids, sweep.vgs, objective)

    opt = least_squares(residuals, x0=x0, bounds=(lower, upper), method="trf", max_nfev=120)
    for name, val in zip(active_names, opt.x, strict=True):
        working.params[name] = float(val)

    sim_final = evaluator(working, sweep)
    rel = (sim_final - sweep.ids) / np.maximum(np.abs(sweep.ids), 1e-12)
    rms_pct = float(np.sqrt(np.mean(rel**2)) * 100.0)
    return working, rms_pct, int(opt.nfev), bool(opt.success), str(opt.message)


def run_iterative_extraction(
    idvg_sweep: DeviceSweep,
    initial_card: BsimBulkModelCard,
    evaluator: ModelEvaluator,
    *,
    idvd_sweep: DeviceSweep | None = None,
    stages: list[str] | None = None,
    max_iterations: int = 3,
    objective: ObjectiveName = "floored_relative",
    bounds: dict[str, tuple[float, float]] | None = None,
    target_rms_pct: float = 0.5,
) -> MultiStageExtractionResult:
    """Run an iterative multi-stage extraction loop (capped at ``n <= 3``).

    Cycles through enabled stages (``idvg_lin`` -> ``gm_vgs`` -> ``idvd``) up to
    ``max_iterations`` (clamped to ``[1, 3]``), stopping early when RMS error drops
    below ``target_rms_pct``.

    Args:
        idvg_sweep: Wafer median ``Id-Vg`` linear sweep.
        initial_card: Starting BSIM-BULK 107.2+ modelcard.
        evaluator: Active backend (``OpenVAF+ngspice`` or ``Python surrogate``).
        idvd_sweep: Optional wafer median ``Id-Vd`` family sweep for saturation stage.
        stages: Ordered subset of ``["idvg_lin", "gm_vgs", "idvd"]``.
        max_iterations: Maximum outer cycles (clamped to 1..3).
        objective: Residual objective equation key.
        bounds: Optional per-parameter ``(lower, upper)`` overrides.
        target_rms_pct: Early-stopping RMS relative error threshold (%).

    Returns:
        ``MultiStageExtractionResult`` with final ``ExtractionResult`` and convergence log.
    """
    n_iters = max(1, min(3, int(max_iterations)))
    selected = stages or ["idvg_lin", "gm_vgs", "idvd"]
    active_bounds = {**DEFAULT_PARAM_BOUNDS, **(bounds or {})}

    card = initial_card.clone()
    history: list[IterationRecord] = []
    total_evals = 0
    last_rms = 0.0
    last_conv = True
    last_msg = "Completed"
    iters_done = 0

    for it in range(1, n_iters + 1):
        iters_done = it
        for stage in selected:
            if stage == "idvd" and idvd_sweep is None:
                continue
            target_sweep = (
                idvd_sweep if (stage == "idvd" and idvd_sweep is not None) else idvg_sweep
            )
            card, rms_pct, nfev, conv, msg = _fit_single_stage(
                target_sweep,
                card,
                STAGE_PARAMS[stage],
                evaluator,
                objective,
                active_bounds,
                gm_only=(stage == "gm_vgs"),
            )
            total_evals += nfev
            last_rms, last_conv, last_msg = rms_pct, conv, msg
            history.append(
                IterationRecord(
                    iteration=it,
                    stage=stage,
                    rms_rel_error_pct=rms_pct,
                    n_evaluations=nfev,
                )
            )
        if history and last_rms <= target_rms_pct:
            break

    final_result = ExtractionResult(
        modelcard=card,
        rms_rel_error_pct=last_rms,
        n_evaluations=total_evals,
        converged=last_conv,
        message=f"{iters_done} iter(s), {objective}: {last_msg}",
    )
    return MultiStageExtractionResult(
        final_result=final_result,
        history=history,
        objective=objective,
        stages_run=list(selected),
        iterations_completed=iters_done,
    )
