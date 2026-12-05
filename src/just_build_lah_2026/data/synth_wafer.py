"""Multi-die synthetic 5V EDFET wafer IV data generator with per-bias median."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from just_build_lah_2026.contracts import (
    BsimBulkModelCard,
    DeviceSweep,
    FloatArray,
    ModelEvaluator,
    SweepType,
    WaferDataset,
)
from just_build_lah_2026.data.literature import (
    DEFAULT_5V_EDFET_LENGTH_M,
    DEFAULT_5V_EDFET_TEMP_C,
    DEFAULT_5V_EDFET_WIDTH_M,
    get_target_5v_edfet_modelcard,
)

__all__ = [
    "WaferSynthesisConfig",
    "synthesize_full_wafer_suite",
    "synthesize_wafer_dataset",
]

_EPS_OX: float = 3.9 * 8.854187817e-12
_Q_E: float = 1.602176634e-19
_K_B: float = 1.380649e-23


@dataclass(frozen=True, slots=True)
class WaferSynthesisConfig:
    """Configuration for multi-die 5V EDFET wafer IV synthesis.

    Attributes:
        n_dies: Number of dies to synthesize across the wafer.
        width_m: Drawn channel width in meters.
        length_m: Drawn channel length in meters.
        temp_c: Measurement temperature in degrees Celsius.
        vth0_sigma: Die-to-die standard deviation of ``VTH0`` in volts.
        u0_rel_sigma: Die-to-die relative standard deviation of ``U0``.
        rdsw_rel_sigma: Die-to-die relative standard deviation of ``RDSW``.
        noise_rel_sigma: Relative multiplicative measurement noise sigma.
        noise_floor_a: Additive instrument current noise floor in amperes.
        seed: Random number generator seed for reproducibility.
    """

    n_dies: int = 9
    width_m: float = DEFAULT_5V_EDFET_WIDTH_M
    length_m: float = DEFAULT_5V_EDFET_LENGTH_M
    temp_c: float = DEFAULT_5V_EDFET_TEMP_C
    vth0_sigma: float = 0.025
    u0_rel_sigma: float = 0.04
    rdsw_rel_sigma: float = 0.08
    noise_rel_sigma: float = 0.003
    noise_floor_a: float = 1.0e-12
    seed: int = 2026


def _analytical_bsim_bulk_iv(card: BsimBulkModelCard, sweep: DeviceSweep) -> FloatArray:
    """Self-contained analytical BSIM-BULK-aligned DC IV surrogate for synthesis."""
    p = card.params
    tox = max(p.get("TOX", 1.25e-8), 1.0e-9)
    vth0 = p.get("VTH0", 0.72)
    nfactor = max(p.get("NFACTOR", 0.6), 0.0)
    cit = max(p.get("CIT", 0.0), 0.0)
    u0 = max(p.get("U0", 0.038), 1.0e-4)
    ua = max(p.get("UA", 0.45), 0.0)
    ub = max(p.get("UB", 0.35), 0.0)
    uc = p.get("UC", 0.05)
    rdsw = max(p.get("RDSW", 350.0), 0.0)
    prwg = p.get("PRWG", 0.05)
    prwb = p.get("PRWB", 0.0)
    vsat = max(p.get("VSAT", 1.0e5), 1.0e4)
    eta0 = max(p.get("ETA0", 0.04), 0.0)
    pclm = max(p.get("PCLM", 0.05), 1.0e-4)

    cox = _EPS_OX / tox
    temp_k = sweep.temp_c + 273.15
    vt = _K_B * temp_k / _Q_E
    sub_slope_n = 1.0 + nfactor + cit / cox

    vgs = np.asarray(sweep.vgs, dtype=np.float64)
    vds = np.asarray(sweep.vds, dtype=np.float64)
    vbs = np.asarray(sweep.vbs, dtype=np.float64)

    # Threshold voltage with DIBL and simple body effect.
    vth = vth0 - eta0 * vds - 0.15 * vbs
    arg = np.clip((vgs - vth) / (sub_slope_n * vt), -60.0, 60.0)
    vgsteff = sub_slope_n * vt * np.log1p(np.exp(arg))

    # Vertical-field mobility degradation.
    e_eff = (vgsteff + 2.0 * vth0) / (6.0 * tox * 1.0e8)
    mob_denom = 1.0 + (ua + uc * vbs) * e_eff + ub * (e_eff**2)
    mu_eff = u0 / np.maximum(mob_denom, 0.2)

    # Velocity saturation and smooth Vds clamping.
    esat = 2.0 * vsat / mu_eff
    vdsat = (esat * sweep.length_m * vgsteff) / (esat * sweep.length_m + vgsteff + 1.0e-9)
    vds_pos = np.maximum(vds, 0.0)
    vdsat_safe = np.maximum(vdsat, 1.0e-3)
    vdseff = vds / np.power(1.0 + np.power(vds_pos / vdsat_safe, 4.0), 0.25)

    # Intrinsic drain current with channel-length modulation.
    beta = mu_eff * cox * (sweep.width_m / sweep.length_m)
    clm = 1.0 + pclm * np.maximum(vds - vdseff, 0.0) / (sweep.length_m * 1.0e6 + 1.0)
    vel_denom = 1.0 + vdseff / (esat * sweep.length_m)
    ids_int = beta * (vgsteff * vdseff - 0.5 * vdseff**2) * clm / vel_denom

    # Series resistance (RDSW in ohm*um).
    width_um = max(sweep.width_m * 1.0e6, 1.0e-3)
    rds_factor = np.maximum(1.0 + prwg * vgsteff + prwb * vbs, 0.1)
    r_ds = (rdsw / width_um) * rds_factor
    ids = ids_int / (1.0 + r_ds * ids_int / np.maximum(vdseff, 1.0e-3))

    return np.asarray(np.maximum(ids, 1.0e-15), dtype=np.float64)


def _build_bias_grid(sweep_type: SweepType) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return ``(vgs, vds, vbs)`` arrays for the requested 5V EDFET sweep type."""
    if sweep_type == "idvg_lin":
        vgs = np.linspace(0.0, 5.0, 51, dtype=np.float64)
        vds = np.full_like(vgs, 0.05)
        vbs = np.zeros_like(vgs)
        return vgs, vds, vbs
    if sweep_type == "idvg_sat":
        vgs = np.linspace(0.0, 5.0, 51, dtype=np.float64)
        vds = np.full_like(vgs, 5.0)
        vbs = np.zeros_like(vgs)
        return vgs, vds, vbs
    if sweep_type == "idvd":
        vgs_steps = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
        vds_grid = np.linspace(0.0, 5.0, 26, dtype=np.float64)
        vgs = np.repeat(vgs_steps, vds_grid.size)
        vds = np.tile(vds_grid, vgs_steps.size)
        vbs = np.zeros_like(vgs)
        return vgs, vds, vbs
    raise ValueError(f"Unsupported sweep_type for synthesis: '{sweep_type}'.")


def synthesize_wafer_dataset(
    sweep_type: SweepType = "idvg_lin",
    *,
    base_card: BsimBulkModelCard | None = None,
    config: WaferSynthesisConfig | None = None,
    evaluator: ModelEvaluator | None = None,
) -> WaferDataset:
    """Synthesize multi-die 5V EDFET wafer IV data and compute per-bias median.

    Args:
        sweep_type: Target sweep regime (``"idvg_lin"``, ``"idvg_sat"``, or ``"idvd"``).
        base_card: Nominal wafer-center BSIM-BULK modelcard. Defaults to
            :func:`get_target_5v_edfet_modelcard`.
        config: Wafer synthesis configuration (die count, spread, noise, seed).
        evaluator: Optional ``ModelEvaluator`` backend; falls back to the built-in
            analytical BSIM-BULK surrogate when omitted.

    Returns:
        ``WaferDataset`` containing all individual die sweeps and their per-bias median.
    """
    cfg = config or WaferSynthesisConfig()
    if cfg.n_dies < 1:
        raise ValueError("n_dies must be at least 1.")

    nominal = (base_card or get_target_5v_edfet_modelcard()).clone()
    eval_fn: ModelEvaluator = evaluator or _analytical_bsim_bulk_iv
    rng = np.random.default_rng(cfg.seed)

    vgs, vds, vbs = _build_bias_grid(sweep_type)
    die_sweeps: list[DeviceSweep] = []

    for idx in range(cfg.n_dies):
        die_card = nominal.clone()
        die_card.params["VTH0"] = float(
            np.clip(nominal.params["VTH0"] + rng.normal(0.0, cfg.vth0_sigma), 0.15, 1.45)
        )
        die_card.params["U0"] = float(
            np.clip(
                nominal.params["U0"] * (1.0 + rng.normal(0.0, cfg.u0_rel_sigma)),
                0.005,
                0.12,
            )
        )
        die_card.params["RDSW"] = float(
            np.clip(
                nominal.params["RDSW"] * (1.0 + rng.normal(0.0, cfg.rdsw_rel_sigma)),
                10.0,
                5000.0,
            )
        )

        die_id = f"die_{idx + 1:02d}"
        template = DeviceSweep(
            sweep_name=f"{sweep_type}_{die_id}",
            vgs=vgs,
            vds=vds,
            vbs=vbs,
            ids=np.zeros_like(vgs),
            width_m=cfg.width_m,
            length_m=cfg.length_m,
            temp_c=cfg.temp_c,
            die_id=die_id,
            sweep_type=sweep_type,
        )
        clean_ids = eval_fn(die_card, template)
        rel_noise = rng.normal(0.0, cfg.noise_rel_sigma, size=clean_ids.shape)
        floor_noise = np.abs(rng.normal(0.0, cfg.noise_floor_a, size=clean_ids.shape))
        noisy_ids = np.maximum(clean_ids * (1.0 + rel_noise) + floor_noise, 1.0e-15)

        die_sweeps.append(
            DeviceSweep(
                sweep_name=template.sweep_name,
                vgs=vgs.copy(),
                vds=vds.copy(),
                vbs=vbs.copy(),
                ids=np.asarray(noisy_ids, dtype=np.float64),
                width_m=cfg.width_m,
                length_m=cfg.length_m,
                temp_c=cfg.temp_c,
                die_id=die_id,
                sweep_type=sweep_type,
                metadata={
                    "source": "synthetic_5v_edfet",
                    "die_vth0": f"{die_card.params['VTH0']:.4f}",
                    "die_u0": f"{die_card.params['U0']:.5f}",
                    "die_rdsw": f"{die_card.params['RDSW']:.1f}",
                },
            )
        )

    median_ids = np.median(np.vstack([s.ids for s in die_sweeps]), axis=0).astype(np.float64)
    median_sweep = DeviceSweep(
        sweep_name=f"{sweep_type}_wafer_median",
        vgs=vgs.copy(),
        vds=vds.copy(),
        vbs=vbs.copy(),
        ids=median_ids,
        width_m=cfg.width_m,
        length_m=cfg.length_m,
        temp_c=cfg.temp_c,
        die_id="median",
        sweep_type=sweep_type,
        metadata={"source": "synthetic_5v_edfet_median", "n_dies": str(cfg.n_dies)},
    )

    return WaferDataset(
        die_sweeps=die_sweeps,
        median_sweep=median_sweep,
        source_description=f"Synthetic 5V EDFET wafer ({cfg.n_dies} dies, {sweep_type})",
    )


def synthesize_full_wafer_suite(
    *,
    base_card: BsimBulkModelCard | None = None,
    config: WaferSynthesisConfig | None = None,
    evaluator: ModelEvaluator | None = None,
) -> dict[SweepType, WaferDataset]:
    """Synthesize ``idvg_lin``, ``idvg_sat``, and ``idvd`` wafer datasets."""
    cfg = config or WaferSynthesisConfig()
    suite: dict[SweepType, WaferDataset] = {}
    sweep_types: tuple[SweepType, ...] = ("idvg_lin", "idvg_sat", "idvd")
    for offset, sweep_type in enumerate(sweep_types):
        sub_cfg = WaferSynthesisConfig(
            n_dies=cfg.n_dies,
            width_m=cfg.width_m,
            length_m=cfg.length_m,
            temp_c=cfg.temp_c,
            vth0_sigma=cfg.vth0_sigma,
            u0_rel_sigma=cfg.u0_rel_sigma,
            rdsw_rel_sigma=cfg.rdsw_rel_sigma,
            noise_rel_sigma=cfg.noise_rel_sigma,
            noise_floor_a=cfg.noise_floor_a,
            seed=cfg.seed + offset,
        )
        suite[sweep_type] = synthesize_wafer_dataset(
            sweep_type,
            base_card=base_card,
            config=sub_cfg,
            evaluator=evaluator,
        )
    return suite
