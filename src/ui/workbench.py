"""Shared native decision board; no models, provider calls or odds-name joins."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import streamlit as st

from src.api.decision_view import DecisionView
from src.pipelines.releases import current_release
from src.ui.components import baseball_date, local_time


def render_decision_board(root: Path, *, key: str) -> None:
    st.subheader("Decision board")
    day = st.date_input("Baseball date", value=baseball_date(), key=f"{key}_date")
    gold_root = Path(os.environ.get("BASEBALL_GOLD_ROOT", str(root / "data" / "gold")))
    try:
        view = DecisionView(current_release(gold_root))
    except FileNotFoundError:
        st.info("Awaiting a published forecast release. No verified decisions are available yet.")
        return
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        st.error("The published forecast release could not be verified. Decisions are unavailable.")
        return
    if view.target_date != day.isoformat():
        st.info(
            f"No published release for {day}. Latest available baseball date: {view.target_date}."
        )
        return
    now = datetime.now(UTC)
    frame = view.opportunities(as_of=now)
    published = view.release.metadata.get("as_of_time")
    if published:
        st.caption(f"Forecast published {local_time(datetime.fromisoformat(published))}")
    with st.container(horizontal=True):
        st.metric("Scheduled games", len(view.games), border=True, width=220)
        st.metric("Published decisions", len(frame), border=True, width=220)
        st.metric(
            "Currently eligible", int(frame.currently_actionable.sum()), border=True, width=220
        )
    if frame.empty:
        distributions = view.release.read_table("game_distributions.parquet")
        if not distributions.empty and distributions.status.eq("blocked").all():
            st.warning(
                "Matchup forecasts are blocked because required model inputs are unavailable."
            )
        else:
            st.info(
                "This release has no policy decisions. Research forecasts do not qualify as opportunities."
            )
        return
    with st.container(horizontal=True):
        books = st.multiselect("Books", sorted(frame.bookmaker_id.unique()), key=f"{key}_books")
        markets = st.multiselect("Markets", sorted(frame.market_id.unique()), key=f"{key}_markets")
        include_passes = st.toggle("Include passed decisions", value=True, key=f"{key}_passes")
    selected = frame.copy()
    if books:
        selected = selected[selected.bookmaker_id.isin(books)]
    if markets:
        selected = selected[selected.market_id.isin(markets)]
    if not include_passes:
        selected = selected[selected.currently_actionable]
    selected = selected.sort_values(["currently_actionable", "expected_value"], ascending=False)
    st.caption(
        "Published action records the policy decision at its original time. Current status also checks "
        "quote freshness. Probability edge and estimated EV are distinct measures."
    )
    columns = [
        "game_id",
        "market_id",
        "selection",
        "point",
        "bookmaker_id",
        "price_decimal",
        "probability",
        "probability_low",
        "probability_high",
        "expected_value",
        "current_status",
        "reason_codes",
    ]
    display = selected[columns].copy()
    # Decimal point objects have an explicit float presentation; receipts retain exact values.
    display["point"] = display.point.map(lambda value: float(value) if value is not None else None)
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "game_id": "Game",
            "market_id": "Market",
            "selection": "Selection",
            "point": "Line",
            "bookmaker_id": "Book",
            "price_decimal": st.column_config.NumberColumn("Price", format="%.3f"),
            "probability": st.column_config.NumberColumn("Win probability", format="percent"),
            "probability_low": st.column_config.NumberColumn("Lower estimate", format="percent"),
            "probability_high": st.column_config.NumberColumn("Upper estimate", format="percent"),
            "expected_value": st.column_config.NumberColumn(
                "Estimated EV / stake", format="percent"
            ),
            "current_status": "Current status",
            "reason_codes": "Why pass",
        },
    )
    st.download_button(
        "Download decisions CSV",
        selected[view.export_frame().columns].to_csv(index=False),
        file_name=f"decisions-{day}.csv",
        mime="text/csv",
        key=f"{key}_csv",
    )
    if selected.empty:
        st.info("No decisions match these filters.")
        return
    ident = st.selectbox("Inspect a decision", selected.decision_id.tolist(), key=f"{key}_receipt")
    receipt = view.receipt(ident)
    with st.expander("Decision receipt"):
        p, d = receipt["prediction"], receipt["decision"]
        st.write(f"{d['selection']} · {d['market_id']} · {d['action']}")
        st.caption(f"Model: {p['model_run_id']} · Quote time: {receipt['quote']['observed_at']}")
        st.json(receipt)
        st.download_button(
            "Download receipt JSON",
            json.dumps(receipt, indent=2),
            file_name=f"receipt-{ident}.json",
            mime="application/json",
            key=f"{key}_json",
        )
