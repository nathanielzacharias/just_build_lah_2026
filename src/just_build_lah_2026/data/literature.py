"""Literature references and generic 5V EDFET NMOS BSIM-BULK 107.2+ modelcards."""

from __future__ import annotations

from dataclasses import dataclass

from just_build_lah_2026.contracts import BsimBulkModelCard

__all__ = [
    "DEFAULT_5V_EDFET_LENGTH_M",
    "DEFAULT_5V_EDFET_TEMP_C",
    "DEFAULT_5V_EDFET_WIDTH_M",
    "LITERATURE_CITATIONS",
    "LiteratureCitation",
    "get_starting_5v_edfet_modelcard",
    "get_target_5v_edfet_modelcard",
]

DEFAULT_5V_EDFET_WIDTH_M: float = 10.0e-6
DEFAULT_5V_EDFET_LENGTH_M: float = 0.6e-6
DEFAULT_5V_EDFET_TEMP_C: float = 25.0


@dataclass(frozen=True, slots=True)
class LiteratureCitation:
    """Bibliographic reference for BSIM-BULK 107.2+ and 5V EDFET modeling."""

    key: str
    title: str
    authors: str
    source: str
    url: str
    notes: str = ""


LITERATURE_CITATIONS: tuple[LiteratureCitation, ...] = (
    LiteratureCitation(
        key="bsim_bulk_107_2",
        title="BSIM-BULK 107.2.1 Technical Manual",
        authors="BSIM Group, Department of EECS, UC Berkeley",
        source="Compact Model Coalition (CMC) Standard",
        url="https://bsim.berkeley.edu/models/bsimbulk/",
        notes=(
            "Official BSIM-BULK v107.2+ equations, SI parameter units "
            "(U0 in m^2/Vs, TOX in m), and SPICE LEVEL=70 conventions."
        ),
    ),
    LiteratureCitation(
        key="gf180mcu_pdk",
        title="GlobalFoundries 180nm MCU Open-Source PDK (5V/6V Thick-Oxide & HV Devices)",
        authors="GlobalFoundries & Google Open-Source Silicon",
        source="GitHub Open-Source PDK",
        url="https://github.com/google/gf180mcu-pdk",
        notes=(
            "Reference thick-oxide 5V/6V NMOS geometry and electrical ranges "
            "(TOX ~12-15 nm, VTH0 ~0.65-0.85 V, elevated RDSW)."
        ),
    ),
    LiteratureCitation(
        key="sky130_pdk",
        title="SkyWater 130nm Open-Source PDK (High-Voltage / Extended-Drain Documentation)",
        authors="SkyWater Technology & Google",
        source="GitHub Open-Source PDK",
        url="https://github.com/google/skywater-pdk",
        notes=(
            "Public reference for thick-oxide HV NMOS characterization; raw silicon "
            "5V EDFET wafer IV datasets are typically NDA-restricted, motivating "
            "synthetic multi-die fallback."
        ),
    ),
)


def get_starting_5v_edfet_modelcard() -> BsimBulkModelCard:
    """Return a generic 5V EDFET NMOS BSIM-BULK 107.2 starting modelcard.

    Parameter values reflect a typical thick-oxide (~12.5 nm) 5V extended-drain
    NMOS device in SI units consistent with BSIM-BULK 107.2+ (``U0`` in
    ``m^2/(V*s)``, ``TOX`` in ``m``, ``RDSW`` in ``ohm*um``).
    """
    return BsimBulkModelCard(
        model_name="nch_5v_edfet",
        device_type="nmos",
        version="107.2",
        level=70,
        params={
            "TOX": 1.25e-8,
            "NDEP": 1.2e23,
            "VTH0": 0.72,
            "NFACTOR": 0.6,
            "CIT": 1.0e-4,
            "U0": 0.038,
            "UA": 0.45,
            "UB": 0.35,
            "UC": 0.05,
            "RDSW": 350.0,
            "PRWG": 0.05,
            "PRWB": 0.0,
            "VSAT": 1.0e5,
            "ETA0": 0.04,
            "PCLM": 0.05,
        },
    )


def get_target_5v_edfet_modelcard() -> BsimBulkModelCard:
    """Return a perturbed 5V EDFET NMOS modelcard for synthetic wafer generation.

    Used as the nominal wafer-center "silicon truth" when public 5V EDFET IV
    measurements are unavailable, providing a realistic offset from the
    starting modelcard for extraction benchmarking.
    """
    card = get_starting_5v_edfet_modelcard()
    card.model_name = "nch_5v_edfet_wafer_nominal"
    card.params.update(
        {
            "VTH0": 0.78,
            "NFACTOR": 0.75,
            "U0": 0.034,
            "UA": 0.55,
            "UB": 0.42,
            "RDSW": 460.0,
            "PRWG": 0.08,
            "ETA0": 0.05,
            "PCLM": 0.07,
        }
    )
    return card
