"""Device Figure-of-Merit (FoM) extraction for 5V EDFET NMOS Id-Vg sweeps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from just_build_lah_2026.contracts import DeviceSweep


@dataclass(frozen=True, slots=True)
class DeviceFoMs:
    """Standard MOSFET DC figures of merit extracted from an Id-Vg linear sweep.

    Attributes:
        vth_max_gm_v: Linear-extrapolated threshold voltage at peak ``gm`` (V).
        vth_const_i_v: Constant-current threshold voltage at ``100 nA * (W/L)`` (V).
        gm_max_s: Peak transconductance ``max(dId/dVgs)`` (S).
        ss_mv_per_dec: Minimum subthreshold swing (mV/dec).
        ion_ioff_ratio: Ratio of maximum to minimum drain current.
    """

    vth_max_gm_v: float
    vth_const_i_v: float
    gm_max_s: float
    ss_mv_per_dec: float
    ion_ioff_ratio: float


def extract_device_foms(sweep: DeviceSweep) -> DeviceFoMs:
    """Compute MOSFET DC figures of merit from an ``Id-Vg`` sweep.

    Args:
        sweep: Measured or simulated ``DeviceSweep`` with monotonic or unsorted ``vgs``.

    Returns:
        ``DeviceFoMs`` containing ``Vth_lin`` (max-gm & const-I), ``gm_max``, ``SS``,
        and ``Ion/Ioff``.
    """
    order = np.argsort(sweep.vgs)
    vgs = sweep.vgs[order]
    ids = np.maximum(np.abs(sweep.ids[order]), 1e-15)
    vds_mean = float(np.mean(np.abs(sweep.vds)))

    gm = np.gradient(ids, vgs)
    idx_max = int(np.argmax(gm))
    gm_max = float(gm[idx_max])

    # Max-gm linear extrapolation: Vth = Vgs(gm_max) - Ids(gm_max)/gm_max - Vds/2
    if gm_max > 0.0:
        vth_max_gm = float(vgs[idx_max] - ids[idx_max] / gm_max - 0.5 * vds_mean)
    else:
        vth_max_gm = float(vgs[idx_max])

    # Constant-current Vth at target = 100 nA * (W / L)
    w_over_l = sweep.width_m / max(sweep.length_m, 1e-12)
    i_target = 1e-7 * w_over_l
    log_ids = np.log10(ids)
    vth_const_i = float(np.interp(np.log10(i_target), log_ids, vgs))

    # Subthreshold swing SS = dVgs / d(log10(Ids)) in mV/dec below Vth_const_i
    sub_mask = vgs <= vth_const_i
    if int(np.sum(sub_mask)) >= 3:
        dlog_dv = np.gradient(log_ids[sub_mask], vgs[sub_mask])
        pos_slopes = dlog_dv[dlog_dv > 1e-3]
        ss_mv_dec = float(1000.0 / np.max(pos_slopes)) if pos_slopes.size > 0 else float("nan")
    else:
        ss_mv_dec = float("nan")

    ion_ioff = float(np.max(ids) / max(float(np.min(ids)), 1e-15))

    return DeviceFoMs(
        vth_max_gm_v=vth_max_gm,
        vth_const_i_v=vth_const_i,
        gm_max_s=gm_max,
        ss_mv_per_dec=ss_mv_dec,
        ion_ioff_ratio=ion_ioff,
    )
