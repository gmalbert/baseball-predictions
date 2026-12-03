"""Training inputs from timestamped archives, with offered-contract labels.

Outcome rows are labels only. No full-season aggregates, final weather,
actual starter assignments, or invented source availability enter the design.
This compact team-form benchmark is not a replacement for a learned PA model.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd

from src.contracts.domain import Quote, Selection
from src.features.team_history import _aware_times, point_in_time_team_form

TEAM_FORM_FEATURES = [
    "home_WPct",
    "away_WPct",
    "WPct_diff",
    "home_PythWPct",
    "away_PythWPct",
    "PythWPct_diff",
    "home_RS_G",
    "home_RA_G",
    "away_RS_G",
    "away_RA_G",
    "home_RD_G",
    "away_RD_G",
    "RS_advantage",
    "RA_advantage",
]


def build_point_in_time_matrix(
    games: pd.DataFrame,
    result_facts: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    quotes: list[Quote] | None = None,
    min_year: int = 2020,
    max_year: int = date.today().year,
    ruleset_id: str = "mlb_full_game_v1",
    max_quote_age_seconds: int = 180,
) -> pd.DataFrame:
    """One archived decision cutoff per game; absent lines yield absent targets.

    ``games`` supplies canonical IDs and real ``decided_at`` timestamps.
    ``outcomes`` supplies game_id, home_runs, away_runs, completed_at. Results
    may be after the decision, but appear only in the label columns.
    Book prices are explicit selections; total points never become prices.
    """
    if min_year > max_year or max_quote_age_seconds < 0:
        raise ValueError("Invalid archive year range or quote age")
    required = {"game_id", "home_runs", "away_runs", "completed_at"}
    if missing := required - set(outcomes):
        raise KeyError(f"Outcome archive missing columns: {sorted(missing)}")
    if outcomes.game_id.isna().any() or outcomes.game_id.duplicated().any():
        raise ValueError("Outcome archive requires one final result per game")
    labels = outcomes.loc[:, sorted(required)].copy()
    labels["completed_at"] = _aware_times(labels.completed_at, "completed_at")
    for name in ("home_runs", "away_runs"):
        labels[name] = pd.to_numeric(labels[name], errors="raise")
        if (
            not np.isfinite(labels[name]).all()
            or (labels[name] < 0).any()
            or (labels[name] % 1 != 0).any()
        ):
            raise ValueError("Final runs must be finite nonnegative integers")
    targets = games.copy()
    targets["decided_at"] = _aware_times(targets.decided_at, "decided_at")
    targets = targets[targets.decided_at.dt.year.between(min_year, max_year)]
    if targets.empty:
        raise ValueError("No archived decision cutoffs in the requested years")
    features = point_in_time_team_form(targets, result_facts)
    result = (
        targets[["game_id", "home_team_id", "away_team_id"]]
        .merge(
            features,
            on="game_id",
            validate="one_to_one",
        )
        .merge(labels, on="game_id", how="left", validate="one_to_one")
    )
    if (result.completed_at <= result.decided_at).any():
        raise ValueError("Decision cutoff must precede its target game completion")
    result["gid"] = result.game_id
    result["date"] = result.decided_at
    result["season"] = result.decided_at.dt.year
    result["hometeam"], result["visteam"] = result.home_team_id, result.away_team_id
    result["hruns"], result["vruns"] = result.home_runs, result.away_runs
    result["total_runs"] = result.home_runs + result.away_runs
    result["exp_total"] = result.home_RS_G + result.away_RS_G
    result["home_win"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    completed = (
        result.home_runs.notna() & result.away_runs.notna() & (result.home_runs != result.away_runs)
    )
    result.loc[completed, "home_win"] = (
        result.loc[completed, "home_runs"] > result.loc[completed, "away_runs"]
    ).astype(int)
    result["home_cover"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result["went_over"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result["runline_result"] = "unavailable"
    result["total_result"] = "unavailable"
    result["total_target_basis"] = "posted_full_game_line"
    available_quotes = quotes or []
    if len({quote.quote_id for quote in available_quotes}) != len(available_quotes):
        raise ValueError("Quote archive has repeated identities")
    specs = (
        ("moneyline", "moneyline_full_game", Selection.HOME, None, "home_ml"),
        ("runline", "run_line_full_game", Selection.HOME, "home_point", "home_runline_price"),
        ("total", "total_full_game", Selection.OVER, "total_line", "over_price"),
    )
    for prefix, market, selection, point_column, price_column in specs:
        result[f"{prefix}_quote_id"] = None
        result[f"{prefix}_quote_observed_at"] = None
        result[f"{prefix}_bookmaker_id"] = None
        result[price_column] = np.nan
        if point_column:
            result[point_column] = np.nan
        for index, row in result.iterrows():
            candidates = [
                q
                for q in available_quotes
                if (
                    q.game_id == row.game_id
                    and q.market_id == market
                    and q.selection == selection
                    and q.participant_id is None
                    and q.ruleset_id == ruleset_id
                    and not q.is_suspended
                    and q.is_actionable
                    and not q.is_live
                    and 0
                    <= (row.decided_at - q.observed_at).total_seconds()
                    <= max_quote_age_seconds
                    and ((q.point is None) if point_column is None else (q.point is not None))
                )
            ]
            if not candidates:
                continue
            # Selection-time choice only; outcomes and model probabilities are
            # absent from this ranking. A timestamp tie breaks by stable ID.
            quote = max(candidates, key=lambda q: (q.observed_at, q.quote_id))
            result.at[index, f"{prefix}_quote_id"] = quote.quote_id
            result.at[index, f"{prefix}_quote_observed_at"] = quote.observed_at.isoformat()
            result.at[index, f"{prefix}_bookmaker_id"] = quote.bookmaker_id
            result.at[index, price_column] = (
                quote.price_american if quote.price_american is not None else np.nan
            )
            if point_column:
                result.at[index, point_column] = float(quote.point)
            if prefix == "moneyline" or pd.isna(row.total_runs):
                continue
            difference = (
                (row.home_runs - row.away_runs + float(quote.point))
                if prefix == "runline"
                else row.total_runs - float(quote.point)
            )
            target = "home_cover" if prefix == "runline" else "went_over"
            push = bool(np.isclose(difference, 0, rtol=0, atol=1e-10))
            result.at[index, f"{prefix}_result"] = (
                "push" if push else "win" if difference > 0 else "loss"
            )
            if not push:
                result.at[index, target] = int(difference > 0)
    result["feature_row_hash"] = result.apply(
        lambda row: hashlib.sha256(
            json.dumps(
                {
                    "features": {name: row[name] for name in TEAM_FORM_FEATURES},
                    "lineage": row.feature_lineage,
                },
                sort_keys=True,
                allow_nan=False,
            ).encode()
        ).hexdigest(),
        axis=1,
    )
    result["feature_lineage"] = result.feature_lineage.map(
        lambda value: json.dumps(value, sort_keys=True)
    )
    result["feature_set_version"] = "team_form_asof_v1"
    result["ruleset_id"] = ruleset_id
    result["evaluation_status"] = "forecast_only_without_execution_ledger"
    result.attrs["feature_columns"] = TEAM_FORM_FEATURES
    return result.reset_index(drop=True)
