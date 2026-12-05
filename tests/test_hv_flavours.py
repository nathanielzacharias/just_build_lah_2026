"""Unit tests for Power PDK HV MOSFET flavours (5V, 8V, 12V, 16V)."""

from __future__ import annotations

import numpy as np
import pytest

from just_build_lah_2026.data.hv_flavours import (
    HV_FLAVOURS,
    get_flavour_initial_card,
    synthesize_hv_flavour_suite,
)


@pytest.mark.parametrize("flavour_key", list(HV_FLAVOURS.keys()))
def test_hv_flavour_synthesis_and_scaling(flavour_key: str) -> None:
    """Verify each HV flavour generates valid multi-die Id-Vg and Id-Vd suites."""
    flv = HV_FLAVOURS[flavour_key]
    card = get_flavour_initial_card(flavour_key)
    idvg_ds, idvd_ds = synthesize_hv_flavour_suite(flavour_key, n_dies=5, seed=7)

    assert card.model_name == f"nch_{flavour_key}"
    assert len(idvg_ds.die_sweeps) == 5
    assert len(idvd_ds.die_sweeps) == 5
    assert float(np.max(idvg_ds.median_sweep.vgs)) == pytest.approx(flv.vdd_v)
    assert float(np.max(idvd_ds.median_sweep.vds)) == pytest.approx(flv.vdd_v)
    assert np.all(idvg_ds.median_sweep.ids > 0.0)
