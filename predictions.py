"""Entry point for the release-backed baseball decision workspace."""

from pathlib import Path

import streamlit as st

from page_utils import add_betting_oracle_footer, init_session_state
from src.ui.workbench import render_decision_board

ROOT = Path(__file__).parent.resolve()
st.set_page_config(
    page_title="Betting Cleanup - MLB Predictions",
    page_icon=":material/sports_baseball:",
    layout="wide",
    initial_sidebar_state="expanded",
)
init_session_state()
logo = ROOT / "data_files" / "logo.png"
if logo.exists():
    st.logo(str(logo))


def home_page() -> None:
    st.title("Betting Cleanup")
    st.caption("Baseball forecasts, price comparisons and auditable decisions")
    render_decision_board(ROOT, key="home")
    st.divider()
    with st.container(horizontal=True):
        st.page_link(
            "pages/1_Today.py",
            label="Schedule and matchup context",
            icon=":material/calendar_today:",
        )
        st.page_link(
            "pages/2_Stats.py", label="Player and team research", icon=":material/query_stats:"
        )
        st.page_link(
            "pages/5_Performance.py", label="Review performance", icon=":material/monitoring:"
        )
    add_betting_oracle_footer()


pg = st.navigation(
    {
        "Decisions": [
            st.Page(home_page, title="Home", icon=":material/home:", default=True),
            st.Page("pages/1_Today.py", title="Today", icon=":material/calendar_today:"),
            st.Page("pages/6_Pick_6.py", title="Pick 6", icon=":material/confirmation_number:"),
        ],
        "Research": [
            st.Page("pages/2_Stats.py", title="Stats", icon=":material/query_stats:"),
            st.Page(
                "pages/3_Matchup_Analysis.py",
                title="Matchup analysis",
                icon=":material/compare_arrows:",
            ),
            st.Page("pages/4_Models.py", title="Models", icon=":material/model_training:"),
        ],
        "Review": [
            st.Page("pages/5_Performance.py", title="Performance", icon=":material/monitoring:"),
            st.Page("pages/7_Info.py", title="About", icon=":material/info:"),
        ],
    }
)
pg.run()
