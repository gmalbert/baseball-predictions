"""Bitemporal team-form features from result facts available at a decision.

Unlike season-summary joins, late corrections only affect decisions after
their availability time. Providers must supply real availability timestamps;
this module never infers them from scheduled game dates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _aware_times(series: pd.Series, name: str) -> pd.Series:
    for value in series:
        if pd.isna(value) or pd.Timestamp(value).tzinfo is None:
            raise ValueError(f"{name} requires nonmissing timezone-aware timestamps")
    return pd.to_datetime(series, utc=True)


def point_in_time_team_form(
    games: pd.DataFrame,
    results: pd.DataFrame,
    *,
    prior_games: float = 10,
    prior_runs: float = 4.5,
) -> pd.DataFrame:
    """Build rows and per-side source watermarks without consulting future facts.

    Games: game_id, home_team_id, away_team_id, decided_at.
    Result revisions: game_id, team_id, event_time (completion), available_at,
    runs_for, runs_against. Every revision identifies a completed team-game.
    Fixed priors are explicit configuration; no learned global imputation.
    """
    required_games = {"game_id", "home_team_id", "away_team_id", "decided_at"}
    required_results = {
        "game_id",
        "team_id",
        "event_time",
        "available_at",
        "runs_for",
        "runs_against",
    }
    for frame, required in ((games, required_games), (results, required_results)):
        if missing := required - set(frame):
            raise KeyError(f"Missing point-in-time fields: {sorted(missing)}")
    if not np.isfinite([prior_games, prior_runs]).all() or prior_games <= 0 or prior_runs <= 0:
        raise ValueError("Priors must be positive")
    if games.game_id.isna().any() or games.game_id.duplicated().any():
        raise ValueError("Each target game requires a unique nonmissing ID")
    targets = games.copy()
    targets["decided_at"] = _aware_times(targets.decided_at, "decided_at")
    history = results.copy()
    for name in ("available_at", "event_time"):
        history[name] = _aware_times(history[name], name)
    if (history.available_at < history.event_time).any():
        raise ValueError("Result availability precedes game completion")
    if history.duplicated(["game_id", "team_id", "available_at"]).any():
        raise ValueError("Ambiguous simultaneous result revisions")
    for name in ("runs_for", "runs_against"):
        history[name] = pd.to_numeric(history[name], errors="raise")
        if (
            not np.isfinite(history[name]).all()
            or (history[name] < 0).any()
            or (history[name] % 1 != 0).any()
        ):
            raise ValueError("Runs must be finite nonnegative integers")
    rows = []
    for game in targets.to_dict("records"):
        cutoff = game["decided_at"]
        row = {"game_id": game["game_id"], "decided_at": cutoff}
        watermarks = []
        lineage = {}
        for side in ("home", "away"):
            eligible = (
                history[
                    (history.team_id == game[f"{side}_team_id"])
                    & (history.available_at <= cutoff)
                    & (history.event_time < cutoff)
                    & (history.game_id != game["game_id"])
                ]
                .sort_values("available_at")
                .drop_duplicates(["game_id", "team_id"], keep="last")
            )
            n = len(eligible)
            rs = (eligible.runs_for.sum() + prior_games * prior_runs) / (n + prior_games)
            ra = (eligible.runs_against.sum() + prior_games * prior_runs) / (n + prior_games)
            wins = (eligible.runs_for > eligible.runs_against).sum()
            row.update(
                {
                    f"{side}_history_games": n,
                    f"{side}_RS_G": rs,
                    f"{side}_RA_G": ra,
                    f"{side}_WPct": (wins + prior_games / 2) / (n + prior_games),
                    f"{side}_PythWPct": rs**1.83 / (rs**1.83 + ra**1.83),
                    f"{side}_RD_G": rs - ra,
                    f"{side}_history_status": "observed" if n else "fixed_prior_only",
                }
            )
            watermark = eligible.available_at.max() if n else pd.NaT
            row[f"{side}_source_max_available_at"] = watermark
            if n:
                watermarks.append(watermark)
            lineage[side] = {
                "result_game_ids": sorted(eligible.game_id.astype(str).tolist()),
                "revisions": [
                    {
                        "game_id": record["game_id"],
                        "team_id": record["team_id"],
                        "available_at": record["available_at"].isoformat(),
                        "event_time": record["event_time"].isoformat(),
                        "runs_for": record["runs_for"],
                        "runs_against": record["runs_against"],
                    }
                    for record in eligible.sort_values("game_id").to_dict("records")
                ],
                "source_max_available_at": watermark.isoformat() if n else None,
                "prior_games": prior_games,
                "prior_runs": prior_runs,
            }
        row["feature_max_available_at"] = max(watermarks) if watermarks else pd.NaT
        row["feature_lineage"] = lineage
        row["WPct_diff"] = row["home_WPct"] - row["away_WPct"]
        row["PythWPct_diff"] = row["home_PythWPct"] - row["away_PythWPct"]
        row["RS_advantage"] = row["home_RS_G"] - row["away_RS_G"]
        row["RA_advantage"] = row["away_RA_G"] - row["home_RA_G"]
        rows.append(row)
    return pd.DataFrame(rows)
