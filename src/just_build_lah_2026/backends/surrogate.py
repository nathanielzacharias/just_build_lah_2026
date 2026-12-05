"""Vectorized NumPy BSIM-BULK-aligned DC IV surrogate for 5V EDFET NMOS."""

from __future__ import annotations

import numpy as np

from just_build_lah_2026.contracts import BsimBulkModelCard, DeviceSweep, FloatArray

EPS_0 = 8.854187817e-12
EPS_OX = 3.9 * EPS_0
EPS_SI = 11.7 * EPS_0
Q_E = 1.602176634e-19
K_B = 1.380649e-23
NI_SI = 1.45e16


def _compute_surface_params(
    card: BsimBulkModelCard, temp_c: float
) -> tuple[float, float, float, float, float]:
    """Compute thermal voltage, Cox, phi_s, gamma, and subthreshold slope factor n."""
    temp_k = temp_c + 273.15
    vt = K_B * temp_k / Q_E
    tox = max(card.params.get("TOX", 1.2e-8), 1.0e-10)
    ndep = max(card.params.get("NDEP", 1.2e23), 1.0e20)
    nfactor = card.params.get("NFACTOR", 0.6)
    cit = card.params.get("CIT", 0.0)

    cox = EPS_OX / tox
    phi_s = 2.0 * vt * float(np.log(ndep / NI_SI))
    cdep = float(np.sqrt(Q_E * EPS_SI * ndep / (2.0 * phi_s)))
    gamma = float(np.sqrt(2.0 * Q_E * EPS_SI * ndep) / cox)
    n_slope = max(1.0, 1.0 + (nfactor * cdep + cit) / cox)
    return vt, cox, phi_s, gamma, n_slope


def evaluate_surrogate(card: BsimBulkModelCard, sweep: DeviceSweep) -> FloatArray:
    """Evaluate BSIM-BULK-aligned analytical DC drain current ``Ids`` (A).

    Supports core 5V EDFET NMOS DC parameters: ``VTH0``, ``NFACTOR``, ``CIT``,
    ``U0``, ``UA``, ``UB``, ``UC``, ``RDSW``, ``PRWG``, ``PRWB``, ``VSAT``,
    ``ETA0``, and ``PCLM``.

    Args:
        card: BSIM-BULK modelcard containing device parameters.
        sweep: Bias sweep and geometry specification.

    Returns:
        Simulated drain current array ``Ids`` in amperes.
    """
    sign = 1.0 if card.device_type == "nmos" else -1.0
    vgs = sign * np.asarray(sweep.vgs, dtype=np.float64)
    vds = sign * np.asarray(sweep.vds, dtype=np.float64)
    vbs = sign * np.asarray(sweep.vbs, dtype=np.float64)

    vt, cox, phi_s, gamma, n_slope = _compute_surface_params(card, sweep.temp_c)
    p = card.params

    vth0 = p.get("VTH0", 0.72)
    u0 = max(p.get("U0", 0.038), 1.0e-5)
    ua = p.get("UA", 0.45)
    ub = p.get("UB", 0.35)
    uc = p.get("UC", 0.05)
    rdsw = max(p.get("RDSW", 350.0), 0.0)
    prwg = p.get("PRWG", 0.05)
    prwb = p.get("PRWB", 0.0)
    vsat = max(p.get("VSAT", 1.0e5), 1.0e3)
    eta0 = p.get("ETA0", 0.04)
    pclm = max(p.get("PCLM", 0.05), 0.0)
    tox = max(p.get("TOX", 1.2e-8), 1.0e-10)

    sqrt_phi_vb = np.sqrt(np.maximum(phi_s - vbs, 0.1))
    sqrt_phi_0 = float(np.sqrt(phi_s))
    vth = vth0 + gamma * (sqrt_phi_vb - sqrt_phi_0) - eta0 * np.maximum(vds, 0.0)

    vgsteff = n_slope * vt * np.logaddexp(0.0, (vgs - vth) / (n_slope * vt))

    e_eff = (vgsteff + 2.0 * abs(vth0)) / (6.0 * tox) * 1.0e-8
    mob_deg = np.maximum(0.0, (ua * e_eff + ub * e_eff**2) * (1.0 + uc * vbs))
    mu_eff = u0 / np.maximum(1.0 + mob_deg, 0.1)

    e_sat = 2.0 * vsat / np.maximum(mu_eff, 1.0e-6)
    esat_l = e_sat * sweep.length_m
    vov_sat = vgsteff + 2.0 * vt
    vdsat = (esat_l * vov_sat) / (esat_l + vov_sat)

    vds_pos = np.maximum(vds, 0.0)
    delta = 0.02
    diff = vdsat - vds_pos - delta
    vds_eff = np.maximum(0.0, vdsat - 0.5 * (diff + np.sqrt(diff**2 + 4.0 * delta * vdsat)))

    beta = mu_eff * cox * (sweep.width_m / sweep.length_m)
    clm = 1.0 + pclm * np.maximum(vds_pos - vds_eff, 0.0)
    ids_int = (
        beta
        * vgsteff
        * vds_eff
        * (1.0 - 0.5 * vds_eff / vov_sat)
        * clm
        / (1.0 + vds_eff / (esat_l + 1.0e-9))
    )

    width_um = max(sweep.width_m * 1.0e6, 1.0e-3)
    rds_bias = np.maximum(0.1, 1.0 + prwg * vgsteff + prwb * (sqrt_phi_vb - sqrt_phi_0))
    r_ds = (rdsw / width_um) * rds_bias

    g_ch = np.where(vds_pos > 1.0e-12, ids_int / np.maximum(vds_pos, 1.0e-12), 0.0)
    ids_mag = np.where(vds_pos > 0.0, ids_int / (1.0 + r_ds * g_ch), 0.0)
    return np.asarray(sign * ids_mag, dtype=np.float64)


def evaluate_gm(card: BsimBulkModelCard, sweep: DeviceSweep, dvg: float = 1.0e-4) -> FloatArray:
    """Compute transconductance ``gm = dIds/dVgs`` (S) via central finite difference.

    Args:
        card: BSIM-BULK modelcard containing device parameters.
        sweep: Bias sweep and geometry specification.
        dvg: Gate voltage perturbation step in volts.

    Returns:
        Transconductance array ``gm`` in siemens.
    """
    sweep_plus = DeviceSweep(
        sweep_name=sweep.sweep_name,
        vgs=sweep.vgs + dvg,
        vds=sweep.vds,
        vbs=sweep.vbs,
        ids=sweep.ids,
        width_m=sweep.width_m,
        length_m=sweep.length_m,
        temp_c=sweep.temp_c,
        die_id=sweep.die_id,
        sweep_type=sweep.sweep_type,
        metadata=sweep.metadata,
    )
    sweep_minus = DeviceSweep(
        sweep_name=sweep.sweep_name,
        vgs=sweep.vgs - dvg,
        vds=sweep.vds,
        vbs=sweep.vbs,
        ids=sweep.ids,
        width_m=sweep.width_m,
        length_m=sweep.length_m,
        temp_c=sweep.temp_c,
        die_id=sweep.die_id,
        sweep_type=sweep.sweep_type,
        metadata=sweep.metadata,
    )
    ids_plus = evaluate_surrogate(card, sweep_plus)
    ids_minus = evaluate_surrogate(card, sweep_minus)
    return np.asarray((ids_plus - ids_minus) / (2.0 * dvg), dtype=np.float64)


class SurrogateEvaluator:
    """Vectorized NumPy BSIM-BULK surrogate implementing ``ModelEvaluator``."""

    def __call__(self, card: BsimBulkModelCard, sweep: DeviceSweep) -> FloatArray:
        """Simulate drain current ``Ids`` (A) for the given modelcard and bias sweep."""
        return evaluate_surrogate(card, sweep)

    def gm(self, card: BsimBulkModelCard, sweep: DeviceSweep, dvg: float = 1.0e-4) -> FloatArray:
        """Compute transconductance ``gm = dIds/dVgs`` (S) for the given sweep."""
        return evaluate_gm(card, sweep, dvg=dvg)
