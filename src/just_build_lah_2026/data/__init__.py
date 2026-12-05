"""Literature modelcards and synthetic multi-die wafer data for 5V EDFET NMOS."""

from just_build_lah_2026.data.literature import (
    DEFAULT_5V_EDFET_LENGTH_M,
    DEFAULT_5V_EDFET_TEMP_C,
    DEFAULT_5V_EDFET_WIDTH_M,
    LITERATURE_CITATIONS,
    LiteratureCitation,
    get_starting_5v_edfet_modelcard,
    get_target_5v_edfet_modelcard,
)
from just_build_lah_2026.data.synth_wafer import (
    WaferSynthesisConfig,
    synthesize_full_wafer_suite,
    synthesize_wafer_dataset,
)

__all__ = [
    "DEFAULT_5V_EDFET_LENGTH_M",
    "DEFAULT_5V_EDFET_TEMP_C",
    "DEFAULT_5V_EDFET_WIDTH_M",
    "LITERATURE_CITATIONS",
    "LiteratureCitation",
    "WaferSynthesisConfig",
    "get_starting_5v_edfet_modelcard",
    "get_target_5v_edfet_modelcard",
    "synthesize_full_wafer_suite",
    "synthesize_wafer_dataset",
]
