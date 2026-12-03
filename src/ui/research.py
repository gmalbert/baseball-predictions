"""Verified forward research evidence, separate from active-model claims."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from src.pipelines.releases import current_release


def render_forward_report(root: Path) -> None:
    st.subheader("Forward research evidence")
    reports = Path(
        os.environ.get("BASEBALL_EVALUATION_ROOT", str(root / "data" / "evaluation" / "reports"))
    )
    try:
        release = current_release(reports)
        rows = release.read_table("models.parquet")
        if (
            release.metadata.get("feature_set_version") != "team_form_asof_v1"
            or release.metadata.get("validation_definition")
            != "chronological_fit_calibration_selection_final_test"
        ):
            raise ValueError("Unsupported evaluation definition")
    except FileNotFoundError:
        st.info(
            "Forward evaluation is unavailable until timestamped decision and result archives are supplied."
        )
        return
    except (OSError, ValueError, KeyError):
        st.error("The research evaluation release could not be verified.")
        return
    st.caption(
        f"Research release {release.release_id} · Published {release.metadata['as_of_time']}"
    )
    st.warning(
        "These challenger scores are research evidence. Model promotion and the complete-season "
        "coverage gate remain pending. Profitability requires matching execution and settlement records."
    )
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        "Spread and totals binary scores exclude pushes and missing offered contracts. "
        "Their probabilities are conditional on a non-push outcome and cannot price a full market."
    )
    st.download_button(
        "Download research metrics",
        rows.to_csv(index=False),
        file_name=f"research-{release.release_id}.csv",
        mime="text/csv",
    )
