# 16 design enhancements

Design goal: a calm, compact scorebook that makes the forecast, price, uncertainty, and data age understandable together. Preserve Betting Cleanup's navy identity. These snippets are independent Streamlit 1.61.1 integration examples; `row`, `rows`, and callback inputs must come from the canonical read service. See [assessment](01-current-site-assessment.md).

## D01 — A native, consistent visual theme

**Priority P1 · Effort S · Replace conflicting CSS.** Move styling to `.streamlit/config.toml`; remove corresponding hardcoded rules in `predictions.py` when implementing. Use warm neutral surfaces and teal emphasis instead of many saturated action colors. This is a proposal to merge into the existing configuration, not replace unrelated server settings.

```toml
[theme]
base = "light"
primaryColor = "#006B64"
backgroundColor = "#FAFAF7"
secondaryBackgroundColor = "#EEF2F4"
textColor = "#152536"
font = "sans-serif"

[theme.sidebar]
backgroundColor = "#08264A"
secondaryBackgroundColor = "#173B61"
textColor = "#F4F7FA"
primaryColor = "#7CE0D3"
```

**Acceptance:** check actual computed contrast, focus states, widget states, and charts. Color choices are a starting palette, not an accessibility certification. Inspiration: [WCAG quick reference](https://www.w3.org/WAI/WCAG22/quickref/).

## D02 — A trustworthy header instead of model-score trophies

**Priority P1 · Effort S · Revise Home.** Lead with available opportunities and source health. Put AUC/accuracy in Models with model run and evaluation dates, so users do not associate unrelated scores with the current recommendation. Depends on B01/B12.

```python
import streamlit as st

def render_slate_header(day, opportunities, model_run, updated_label):
    st.title("Today's baseball board")
    st.caption(f"{day:%A, %B %d} · model {model_run} · {updated_label}")
    with st.container(horizontal=True):
        st.metric("Eligible markets", len(opportunities), border=True)
        st.metric("Games", opportunities["game_id"].nunique(), border=True)
```

**Acceptance:** header shows the active release/version; empty odds do not produce a positive opportunity count. Inspect desktop and phone widths for wrapping and truncation.

## D03 — Compact game cards that wrap naturally

**Priority P1 · Effort M · Revise Home/Today.** Reduce nested three-market grids to a main decision line and optional details. Native horizontal containers can wrap; reserve fixed columns for comparisons. Avoid repeating the full statistical argument on every card.

```python
import streamlit as st

def game_card(row):
    with st.container(border=True):
        st.subheader(row["matchup"])
        st.caption(f'{row["start_label"]} · {row["lineup_status"]}')
        with st.container(horizontal=True):
            st.metric("Model probability", f'{row["probability"]:.1%}')
            st.metric("Decimal price", f'{row["price_decimal"]:.2f}')
        with st.expander("Decision details"):
            st.write(row["reason_labels"])
```

**Acceptance:** no horizontal overflow at 390 pixels; users can identify side, point, book, eligibility, and time without opening details. The production card must include those fields even where this layout kernel abbreviates them.

## D04 — A table view for serious slate scanning

**Priority P1 · Effort S · Add Home mode.** Offer Cards/Table selection, sorting, readable formats, and nontechnical column labels. Use data-frame row selection to navigate, retaining the receipt ID. Inspired by odds screens and Savant's dense research tables.

```python
import streamlit as st

def slate_table(rows):
    frame = rows.assign(edge_pp=100 * rows["edge"])
    return st.dataframe(frame, hide_index=True, on_select="rerun",
        selection_mode="single-row", key="slate_rows", column_config={
            "probability": st.column_config.NumberColumn("Model", format="percent"),
            "edge_pp": st.column_config.NumberColumn("Edge (pp)", format="%.1f"),
            "price_decimal": st.column_config.NumberColumn("Price", format="%.2f"),
        })
```

**Acceptance:** sort/filter preserve stable decision IDs, probabilities use the right units, and hidden internal fields do not remove essential book/line information. Validate percent-format support in the installed version.

## D05 — Probability intervals next to break-even

**Priority P1 · Effort M · Add decision detail plot.** Show model estimate and interval on the same probability axis as the quote's break-even value. Label the interval's construction and coverage; do not imply a bootstrap interval is a calibrated guarantee. Depends on M14.

```python
import plotly.graph_objects as go

def probability_interval(p, low, high, break_even):
    if not 0 <= low <= p <= high <= 1:
        raise ValueError("Invalid probability interval")
    fig = go.Figure(go.Scatter(x=[p], y=["Selection"], mode="markers",
        error_x={"type": "data", "array": [high-p], "arrayminus": [p-low]}))
    fig.add_vline(x=break_even, line_dash="dash", annotation_text="Break-even")
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    return fig
```

**Acceptance:** estimate/interval/price all correspond to the same selection and snapshot; missing intervals render as unavailable. Retain a textual equivalent for keyboard/screen-reader access.

## D06 — Visible, consistent filter controls

**Priority P1 · Effort S · Shared UI component.** Put a date selector, market segments, and eligibility toggle above the slate. Use visible options for small categories; keep long book/team lists in dropdowns. Apply cheap filters outside cached loading.

```python
import streamlit as st

def slate_filters(rows):
    market = st.segmented_control("Market", ["All", "Moneyline", "Run line", "Total"],
                                  default="All", key="slate_market")
    eligible_only = st.toggle("Eligible only", value=True, key="slate_eligible")
    filtered = rows if market == "All" else rows.loc[rows["market_label"] == market]
    return filtered.loc[filtered["action"] == "bet"] if eligible_only else filtered
```

**Acceptance:** same filter terminology across pages; changing filters never changes stored predictions or invokes retraining. “Eligible” is the decision policy result, not an arbitrary displayed edge threshold.

## D07 — Accessible, explicit status vocabulary

**Priority P1 · Effort S · Replace HTML badges.** Use labels plus icons and colors: Eligible, Wait for lineup, Price stale, Research only, No edge. Avoid relying on green/red or emoji alone. Reuse canonical reason mapping.

```python
import streamlit as st

def decision_badge(action, reasons):
    if action == "bet":
        st.badge("Eligible", icon=":material/check_circle:", color="green")
    elif "stale_quote" in reasons:
        st.badge("Price stale", icon=":material/schedule:", color="orange")
    else:
        st.badge("Pass", icon=":material/info:", color="gray")
        st.caption(", ".join(reasons) or "No actionable recommendation")
```

**Acceptance:** readable without color, keyboard focus visible, and humanized reasons consistent with the receipt. Test against [WCAG](https://www.w3.org/WAI/WCAG22/quickref/) rather than assuming native widgets settle every issue.

## D08 — Honest empty, unavailable, and loading states

**Priority P1 · Effort S · All pages.** Separate “no games scheduled” from “schedule unavailable,” “no quotes,” and “no eligible opportunities.” The deployed homepage currently combines no-games and API-failure explanations. Give users a useful next action and last successful refresh.

```python
import streamlit as st

def schedule_state(games, health):
    if health["schedule_status"] != "ok":
        st.warning("Schedule feed unavailable. Showing the last verified update.")
        st.caption(health["last_success_label"])
    elif not games:
        st.info("No games scheduled for this date. Choose another date.")
    else:
        return True
    return False
```

**Acceptance:** simulated provider failure has a different state from a valid empty response; any cached games are visibly dated. Loading should reserve space rather than flash old recommendations as current.

## D09 — Navigation organized around user goals

**Priority P2 · Effort S · Extend current navigation.** Group daily work, research, and review; retain existing destinations and stable URLs. Put the prop calculator within daily work and model diagnostics within research. This replaces the navigation declaration, not a second simultaneous navigation instance.

```python
import streamlit as st

def grouped_navigation(home):
    nav = st.navigation({
        "Daily workspace": [st.Page(home, title="Board", default=True),
            st.Page("pages/1_Today.py", title="Game detail"),
            st.Page("pages/6_Pick_6.py", title="Player props")],
        "Research": [st.Page("pages/2_Stats.py", title="Stats"),
            st.Page("pages/3_Matchup_Analysis.py", title="Matchups"),
            st.Page("pages/4_Models.py", title="Models")],
        "Review": [st.Page("pages/5_Performance.py", title="Performance"),
            st.Page("pages/7_Info.py", title="Methodology")],
    })
    nav.run()
```

**Acceptance:** preserved deep links resolve after migration, navigation is keyboard accessible, and global filters retain their meanings across groups.

## D10 — Shareable, validated view state

**Priority P2 · Effort M · Extend Today links.** Encode game ID, selected date, market, and public snapshot in the URL. Keep private journal IDs behind authorization. Refreshing a detail view should not silently show a different game.

```python
from datetime import date
import streamlit as st

def read_view_state():
    raw = st.query_params.get("date")
    selected_date = date.fromisoformat(raw) if raw else None
    game_id = st.query_params.get("game")
    if game_id is not None and (not game_id.isdigit() or len(game_id) > 12):
        raise ValueError("Invalid game ID")
    return selected_date, game_id
```

**Acceptance:** catch malformed inputs into a friendly invalid-link state, validate IDs against the selected date, and authorize any nonpublic resources server-side. No arbitrary file path or SQL identifier in query parameters.

## D11 — Consistent team identity and scorebook rhythm

**Priority P2 · Effort S · Shared card headers.** Use team names, home/away roles, starter labels, and a restrained mark. Color is orientation, not a prediction. Use local licensed logos only after confirming asset rights; this kernel uses text.

```python
import streamlit as st

def matchup_heading(away_name, home_name, away_starter, home_starter):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.write(f"**{away_name}** at **{home_name}**")
        st.caption("Away → Home")
    st.caption(f"Starters: {away_starter or 'Unconfirmed'} / "
               f"{home_starter or 'Unconfirmed'}")
```

**Acceptance:** both full team identities survive mobile wrapping; “TBD” never looks like a verified starter. Check duplicate-city and multiword names explicitly.

## D12 — Progressive disclosure that also saves work

**Priority P1 · Effort M · Models/Stats/Pick 6.** Hidden Streamlit tab bodies still run unless gated. Render only the selected analysis, and isolate live sections with fragments. Use forms for expensive scenario inputs. This is a functional design improvement, not just fewer charts.

```python
import streamlit as st

def research_sections(render_overview, render_diagnostics):
    view = st.segmented_control("Research view", ["Overview", "Diagnostics"],
                                default="Overview", key="research_view")
    if view == "Diagnostics":
        render_diagnostics()
    else:
        render_overview()
```

**Acceptance:** instrument callbacks to prove unselected diagnostics do not run; target warm filter changes below one second as a goal, then measure. Avoid doing simulation inside every chart control rerun.

## D13 — Correct local dates and explicit time labels

**Priority P1 · Effort S · Home/Today/shared components.** Home uses the host's date and a fixed four-hour offset for start times. Use the configured timezone for baseball day and display start time, observation time, and data age distinctly. The deployed date differed from the initial client context during a review that crossed midnight; that observation alone does not prove a date defect. The hardcoded offset remains wrong outside daylight-saving time.

```python
from datetime import datetime
from zoneinfo import ZoneInfo
import streamlit as st
from src.ui.components import local_time

def date_and_time(start_at, timezone_name="America/New_York"):
    local_day = datetime.now(ZoneInfo(timezone_name)).date()
    selected = st.date_input("Baseball date", value=local_day, key="baseball_date")
    return selected, local_time(start_at, timezone_name)
```

**Acceptance:** test DST boundaries, midnight UTC, doubleheaders, and users viewing an archived date. Fetch schedule for selected date rather than today's host date.

## D14 — Comparisons with consistent scales and sample sizes

**Priority P2 · Effort M · Stats/Matchup.** Align two-player/team charts on one scale, show sample count and qualifier, and expose actual-versus-expected differences. Radar charts can conceal units; use aligned bars or small multiples for most metrics.

```python
import plotly.express as px

def compare_skill_metrics(metrics):
    # Input: player, metric, percentile, sample_size; percentiles use 0–100.
    fig = px.bar(metrics, x="percentile", y="metric", color="player",
                 barmode="group", orientation="h", hover_data=["sample_size"])
    fig.update_xaxes(range=[0, 100], title="League percentile")
    return fig
```

**Acceptance:** direction of “better” is documented for pitching statistics, low samples are flagged, and equal scales are used across views. Inspiration: [Savant expected statistics](https://baseballsavant.mlb.com/leaderboard/expected_statistics).

## D15 — An OCR review screen before prop analysis

**Priority P1 · Effort M · Pick 6.** After screenshot parsing, show editable player/prop/line fields, candidate match IDs, and unresolved cells. Require an explicit review step before optimizer use. Existing OCR is useful but name/number confusion needs visible correction.

```python
import streamlit as st

def review_ocr(parsed):
    edited = st.data_editor(parsed, hide_index=True, key="ocr_review",
        disabled=["raw_text"], column_config={
            "line": st.column_config.NumberColumn("Posted line", min_value=0.0),
            "player_id": st.column_config.TextColumn("Confirmed player ID"),
        })
    ready = edited["player_id"].notna().all() and edited["line"].notna().all()
    confirmed = st.checkbox("I checked players, markets, and lines", key="ocr_checked")
    return edited if ready and confirmed else None
```

**Acceptance:** changing any parsed row resets confirmation through a content fingerprint; IDs must match known registry entries and prop types before acceptance. The simple kernel shows the layout, not complete verification logic.

## D16 — Explain terms at the moment of use

**Priority P2 · Effort S · Shared metrics and methodology.** Distinguish model probability, quoted break-even, no-vig market estimate, edge in percentage points, and expected return. Use short native help text; support deeper explanation from Info.

```python
import streamlit as st

def explained_edge(model_p, decimal_price):
    if not 0 <= model_p <= 1 or decimal_price <= 1:
        raise ValueError("Invalid probability or price")
    edge_pp = 100 * (model_p - 1 / decimal_price)
    st.metric("Edge (percentage points)", f"{edge_pp:+.1f}",
        help="Model probability minus this quote's break-even probability. "
             "This is not the same as expected return or a no-vig market estimate.")
```

**Acceptance:** beginner comprehension sessions can correctly explain edge versus EV. For markets with pushes, use conditional probability or the full push-aware EV calculation rather than this binary kernel.
