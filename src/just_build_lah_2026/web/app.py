"""Streamlit web application for ProPlus ``.dat`` BSIM-BULK 107.2+ extraction."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from just_build_lah_2026.io.proplus_parser import parse_proplus_dat
from just_build_lah_2026.model.bsim_bulk import BsimBulkModelCard


def render_app() -> None:
    """Render the interactive BSIM-BULK parameter extraction dashboard."""
    st.set_page_config(page_title="BSIM-BULK 107.2+ Extractor", layout="wide")
    st.title("BSIM-BULK 107.2+ Parameter Extraction Demo")
    st.caption("Upload a ProPlus `.dat` IV file -> inspect sweeps -> extract SPICE modelcard.")

    uploaded = st.file_uploader("Upload ProPlus .dat file", type=["dat", "txt", "csv"])
    if uploaded is None:
        st.info("Upload a ProPlus `.dat` measurement file to begin.")
        return

    raw_text = uploaded.getvalue().decode("utf-8", errors="replace")
    try:
        sweeps = parse_proplus_dat(raw_text, source_name=uploaded.name)
    except ValueError as exc:
        st.error(str(exc))
        return

    sweep = sweeps[0]
    st.subheader(f"Parsed Sweep: {sweep.sweep_name} ({len(sweep.ids)} points)")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sweep.vgs,
            y=sweep.ids,
            mode="markers",
            name="Measured Ids",
        )
    )
    fig.update_layout(
        xaxis_title="Vgs (V)",
        yaxis_title="Ids (A)",
        yaxis_type="log",
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

    card = BsimBulkModelCard()
    st.subheader("BSIM-BULK 107.2 Modelcard Preview")
    spice_text = card.to_spice_modelcard()
    st.code(spice_text, language="spice")
    st.download_button(
        label="Download .model card",
        data=spice_text,
        file_name=f"{card.model_name}.lib",
        mime="text/plain",
    )


if __name__ == "__main__":
    render_app()
