"""Power PDK High-Voltage (HV) NMOS flavours (5V, 8V, 12V, 16V) and wafer synthesis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from just_build_lah_2026.backends.surrogate import evaluate_surrogate
from just_build_lah_2026.contracts import BsimBulkModelCard, DeviceSweep, WaferDataset
from just_build_lah_2026.io.proplus_parser import compute_wafer_median


@dataclass(frozen=True, slots=True)
class HvDeviceFlavour:
    """Specification for a Power PDK HV MOSFET flavour."""

    key: str
    label: str
    vdd_v: float
    vds_lin_v: float
    width_m: float
    length_m: float
    description: str
    initial_params: dict[str, float]
    target_params: dict[str, float]


HV_FLAVOURS: dict[str, HvDeviceFlavour] = {
    "5v_edfet": HvDeviceFlavour(
        key="5v_edfet",
        label="5V EDFET NMOS (12nm TOX, L=0.6um)",
        vdd_v=5.0,
        vds_lin_v=0.1,
        width_m=10.0e-6,
        length_m=0.6e-6,
        description="5V Extended-Drain IO/Analog NMOS (typical 0.18um BCD/Power PDK).",
        initial_params={
            "TOX": 1.2e-8,
            "NDEP": 1.2e23,
            "VTH0": 0.65,
            "NFACTOR": 0.55,
            "CIT": 0.0,
            "U0": 0.044,
            "UA": 0.35,
            "UB": 0.25,
            "UC": 0.04,
            "RDSW": 280.0,
            "PRWG": 0.03,
            "PRWB": 0.0,
            "VSAT": 1.1e5,
            "ETA0": 0.04,
            "PCLM": 0.05,
        },
        target_params={
            "TOX": 1.2e-8,
            "NDEP": 1.2e23,
            "VTH0": 0.74,
            "NFACTOR": 0.62,
            "CIT": 0.0,
            "U0": 0.038,
            "UA": 0.48,
            "UB": 0.36,
            "UC": 0.05,
            "RDSW": 360.0,
            "PRWG": 0.05,
            "PRWB": 0.0,
            "VSAT": 9.8e4,
            "ETA0": 0.045,
            "PCLM": 0.055,
        },
    ),
    "8v_denmos": HvDeviceFlavour(
        key="8v_denmos",
        label="8V Drain-Extended NMOS (22nm TOX, L=0.9um)",
        vdd_v=8.0,
        vds_lin_v=0.1,
        width_m=10.0e-6,
        length_m=0.9e-6,
        description="8V Drain-Extended NMOS for PMIC gate-drivers and mid-voltage switches.",
        initial_params={
            "TOX": 2.2e-8,
            "NDEP": 9.5e22,
            "VTH0": 0.78,
            "NFACTOR": 0.60,
            "CIT": 0.0,
            "U0": 0.042,
            "UA": 0.32,
            "UB": 0.22,
            "UC": 0.04,
            "RDSW": 520.0,
            "PRWG": 0.03,
            "PRWB": 0.0,
            "VSAT": 1.05e5,
            "ETA0": 0.035,
            "PCLM": 0.045,
        },
        target_params={
            "TOX": 2.2e-8,
            "NDEP": 9.5e22,
            "VTH0": 0.88,
            "NFACTOR": 0.68,
            "CIT": 0.0,
            "U0": 0.035,
            "UA": 0.44,
            "UB": 0.30,
            "UC": 0.05,
            "RDSW": 680.0,
            "PRWG": 0.045,
            "PRWB": 0.0,
            "VSAT": 9.2e4,
            "ETA0": 0.04,
            "PCLM": 0.05,
        },
    ),
    "12v_ldmos": HvDeviceFlavour(
        key="12v_ldmos",
        label="12V HV LDMOS (35nm TOX, L=1.4um)",
        vdd_v=12.0,
        vds_lin_v=0.1,
        width_m=20.0e-6,
        length_m=1.4e-6,
        description="12V Lateral DMOS for buck/boost DC-DC converters and automotive loads.",
        initial_params={
            "TOX": 3.5e-8,
            "NDEP": 7.5e22,
            "VTH0": 0.95,
            "NFACTOR": 0.65,
            "CIT": 0.0,
            "U0": 0.039,
            "UA": 0.28,
            "UB": 0.20,
            "UC": 0.03,
            "RDSW": 950.0,
            "PRWG": 0.025,
            "PRWB": 0.0,
            "VSAT": 1.0e5,
            "ETA0": 0.03,
            "PCLM": 0.04,
        },
        target_params={
            "TOX": 3.5e-8,
            "NDEP": 7.5e22,
            "VTH0": 1.08,
            "NFACTOR": 0.74,
            "CIT": 0.0,
            "U0": 0.033,
            "UA": 0.40,
            "UB": 0.28,
            "UC": 0.04,
            "RDSW": 1220.0,
            "PRWG": 0.04,
            "PRWB": 0.0,
            "VSAT": 8.8e4,
            "ETA0": 0.035,
            "PCLM": 0.045,
        },
    ),
    "16v_ldmos": HvDeviceFlavour(
        key="16v_ldmos",
        label="16V Power LDMOS (48nm TOX, L=2.0um)",
        vdd_v=16.0,
        vds_lin_v=0.1,
        width_m=20.0e-6,
        length_m=2.0e-6,
        description="16V High-Voltage Power LDMOS with extended drift resistance (RDSW).",
        initial_params={
            "TOX": 4.8e-8,
            "NDEP": 6.0e22,
            "VTH0": 1.12,
            "NFACTOR": 0.70,
            "CIT": 0.0,
            "U0": 0.036,
            "UA": 0.26,
            "UB": 0.18,
            "UC": 0.03,
            "RDSW": 1450.0,
            "PRWG": 0.02,
            "PRWB": 0.0,
            "VSAT": 9.5e4,
            "ETA0": 0.025,
            "PCLM": 0.035,
        },
        target_params={
            "TOX": 4.8e-8,
            "NDEP": 6.0e22,
            "VTH0": 1.26,
            "NFACTOR": 0.80,
            "CIT": 0.0,
            "U0": 0.030,
            "UA": 0.36,
            "UB": 0.25,
            "UC": 0.04,
            "RDSW": 1850.0,
            "PRWG": 0.035,
            "PRWB": 0.0,
            "VSAT": 8.4e4,
            "ETA0": 0.03,
            "PCLM": 0.04,
        },
    ),
}


def get_flavour_initial_card(flavour_key: str) -> BsimBulkModelCard:
    """Return the starting BSIM-BULK 107.2+ modelcard for a given HV flavour."""
    flv = HV_FLAVOURS[flavour_key]
    return BsimBulkModelCard(
        model_name=f"nch_{flv.key}",
        device_type="nmos",
        version="107.2",
        level=70,
        params=dict(flv.initial_params),
    )


def synthesize_hv_flavour_suite(
    flavour_key: str,
    *,
    n_dies: int = 7,
    seed: int = 42,
) -> tuple[WaferDataset, WaferDataset]:
    """Synthesize multi-die Id-Vg linear and Id-Vd wafer datasets for an HV flavour.

    Args:
        flavour_key: Key in ``HV_FLAVOURS`` (e.g., ``"5v_edfet"``, ``"12v_ldmos"``).
        n_dies: Number of dies to synthesize across the wafer.
        seed: Random seed for reproducible die-to-die process spread.

    Returns:
        Tuple of ``(idvg_lin_dataset, idvd_dataset)``.
    """
    flv = HV_FLAVOURS[flavour_key]
    rng = np.random.default_rng(seed)

    vgs_lin = np.linspace(0.0, flv.vdd_v, 51, dtype=np.float64)
    vds_lin = np.full_like(vgs_lin, flv.vds_lin_v)
    vbs_lin = np.zeros_like(vgs_lin)

    vgs_steps = np.linspace(0.35 * flv.vdd_v, flv.vdd_v, 4, dtype=np.float64)
    vds_grid = np.linspace(0.0, flv.vdd_v, 26, dtype=np.float64)
    vgs_idvd = np.repeat(vgs_steps, vds_grid.size)
    vds_idvd = np.tile(vds_grid, vgs_steps.size)
    vbs_idvd = np.zeros_like(vgs_idvd)

    idvg_dies: list[DeviceSweep] = []
    idvd_dies: list[DeviceSweep] = []

    for i in range(1, n_dies + 1):
        die_card = BsimBulkModelCard(
            model_name=f"nch_{flv.key}_die{i:02d}",
            params=dict(flv.target_params),
        )
        die_card.params["VTH0"] += float(rng.normal(0.0, 0.025))
        die_card.params["U0"] *= float(1.0 + rng.normal(0.0, 0.035))
        die_card.params["RDSW"] *= float(1.0 + rng.normal(0.0, 0.05))

        dummy_lin = DeviceSweep(
            f"{flv.key}_idvg_die{i:02d}",
            vgs_lin,
            vds_lin,
            vbs_lin,
            np.zeros_like(vgs_lin),
            flv.width_m,
            flv.length_m,
            die_id=f"die_{i:02d}",
            sweep_type="idvg_lin",
        )
        ids_lin = evaluate_surrogate(die_card, dummy_lin)
        idvg_dies.append(
            DeviceSweep(
                dummy_lin.sweep_name,
                vgs_lin,
                vds_lin,
                vbs_lin,
                ids_lin,
                flv.width_m,
                flv.length_m,
                die_id=f"die_{i:02d}",
                sweep_type="idvg_lin",
            )
        )

        dummy_vd = DeviceSweep(
            f"{flv.key}_idvd_die{i:02d}",
            vgs_idvd,
            vds_idvd,
            vbs_idvd,
            np.zeros_like(vgs_idvd),
            flv.width_m,
            flv.length_m,
            die_id=f"die_{i:02d}",
            sweep_type="idvd",
        )
        ids_vd = evaluate_surrogate(die_card, dummy_vd)
        idvd_dies.append(
            DeviceSweep(
                dummy_vd.sweep_name,
                vgs_idvd,
                vds_idvd,
                vbs_idvd,
                ids_vd,
                flv.width_m,
                flv.length_m,
                die_id=f"die_{i:02d}",
                sweep_type="idvd",
            )
        )

    desc = f"{flv.label} — {n_dies}-die synthetic wafer ({flv.description})"
    return (
        compute_wafer_median(idvg_dies, source_description=desc),
        compute_wafer_median(idvd_dies, source_description=desc),
    )
