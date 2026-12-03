"""Export the static React site's data bundle into site/public/data/.

Runs nightly (GitHub Actions) so the SPA at site/ is fully static: every
runtime API call the Streamlit app made (schedule, standings, odds, weather,
umpires, IL, rest days) is frozen here instead.

Usage:
    python scripts/export_static_site_data.py [--skip-live]

--skip-live omits network pulls (schedule/odds/weather) so the export works
fully offline for local development and CI smoke tests.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import warnings
from datetime import UTC
from pathlib import Path
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "public" / "data"
ET = ZoneInfo("America/New_York")


def _jdump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, allow_nan=False, default=str)
    print(f"    -> {path.relative_to(OUT)}")


def _nan(v):
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _to_int(v) -> int:
    if v is None:
        return 0
    try:
        if isinstance(v, float) and math.isnan(v):
            return 0
        return int(v)
    except (TypeError, ValueError):
        return 0


# ── Parquet frames → per-season JSON ──────────────────────────────────────────


def export_stats() -> list[int]:
    """Standings / team stats / leaders, split per season from the precomputed parquets."""
    import pandas as pd

    processed = ROOT / "data_files" / "processed"
    frames = {
        "standings": pd.read_parquet(processed / "standings.parquet"),
        "team_batting": pd.read_parquet(processed / "team_batting.parquet"),
        "team_pitching": pd.read_parquet(processed / "team_pitching.parquet"),
        "batting_leaders": pd.read_parquet(processed / "batting_leaders.parquet"),
        "pitching_leaders": pd.read_parquet(processed / "pitching_leaders.parquet"),
    }
    all_seasons = sorted(
        {int(s) for frame in frames.values() for s in frame["season"].dropna().unique()}
    )
    index = {"seasons": all_seasons, "current_season": dt.date.today().year}
    _jdump(OUT / "stats" / "seasons.json", index)

    for season in all_seasons:
        for name, frame in frames.items():
            yr = frame[frame["season"] == season]
            rows = []
            for _, r in yr.iterrows():
                rows.append({_k: _nan(v) for _k, v in r.items()})
            _jdump(OUT / "stats" / name / f"{season}.json", rows)
    return all_seasons


def export_gamelogs() -> None:
    """Per-season game log 2020+ (retrosheet.load_gameinfo parity: names mapped)."""
    import retrosheet

    max_year = dt.date.today().year
    for season in range(2020, max_year + 1):
        gi = retrosheet.load_gameinfo(season, season)
        rows = []
        for _, g in gi.iterrows():
            rows.append(
                {
                    "date": g["date"].strftime("%Y-%m-%d")
                    if hasattr(g["date"], "strftime")
                    else str(g["date"]),
                    "season": int(season),
                    "visteam": g["visteam"],
                    "hometeam": g["hometeam"],
                    "wteam": g.get("wteam", ""),
                    "lteam": g.get("lteam", ""),
                    "vruns": int(g["vruns"]),
                    "hruns": int(g["hruns"]),
                    "total_runs": int(g["total_runs"]),
                    "run_diff": int(g["run_diff"]),
                    "daynight": _nan(g.get("daynight")),
                    "attendance": _nan(g.get("attendance")),
                    "temp": _nan(g.get("temp")),
                    "windspeed": _nan(g.get("windspeed")),
                }
            )
        _jdump(OUT / "gamelog" / f"{season}.json", rows)


def export_pick6() -> None:
    """Per-season player registries + compact game-log arrays for the Pick 6 engine."""
    import retrosheet

    max_year = dt.date.today().year
    registry_all: list[dict] = []
    seen_ids: set[str] = set()
    # latest season first so per-id dedup keeps the most recent entry
    for season in range(max_year, 2019, -1):
        players = retrosheet.load_players(season, season)
        players["full_name"] = (
            players["first"].astype(str).str.strip() + " " + players["last"].astype(str).str.strip()
        )
        registry = players[["id", "full_name", "team", "season"]].drop_duplicates(
            subset=["id", "season"]
        )
        player_entries = [
            {
                "id": str(r["id"]),
                "full_name": str(r["full_name"]),
                "team": str(r.get("team") or ""),
                "season": int(season),
            }
            for _, r in registry.iterrows()
        ]
        # lightweight all-seasons registry (latest season wins per id)
        for entry in player_entries:
            if entry["id"] not in seen_ids:
                seen_ids.add(entry["id"])
                registry_all.append(entry)

        # Batter rows: [id, yyyymmdd, opp, HA, PA, AB, H, 2B, 3B, HR, RBI, R, K]
        bat = retrosheet.load_batting(season, season)

        def _yyyymmdd(v) -> str:
            s = str(v)
            if hasattr(v, "strftime"):
                return v.strftime("%Y%m%d")
            return s.replace("-", "").split(" ")[0].strip()

        batters = [
            [
                str(r["id"]),
                _yyyymmdd(r["date"]),
                str(r.get("opp") or ""),
                1 if str(r.get("vishome")) == "h" else 0,
                _to_int(r.get("b_pa")),
                _to_int(r.get("b_ab")),
                _to_int(r.get("b_h")),
                _to_int(r.get("b_d")),
                _to_int(r.get("b_t")),
                _to_int(r.get("b_hr")),
                _to_int(r.get("b_rbi")),
                _to_int(r.get("b_r")),
                _to_int(r.get("b_k")),
            ]
            for _, r in bat.iterrows()
        ]

        # Pitcher rows: [id, yyyymmdd, opp, HA, GS, IP_outs, K]
        pit = retrosheet.load_pitching(season, season)
        pitchers = [
            [
                str(r["id"]),
                _yyyymmdd(r["date"]),
                str(r.get("opp") or ""),
                1 if str(r.get("vishome")) == "h" else 0,
                _to_int(r.get("p_gs")),
                _to_int(r.get("p_ipouts")),
                _to_int(r.get("p_k")),
            ]
            for _, r in pit.iterrows()
        ]

        _jdump(
            OUT / "pick6" / f"{season}.json",
            {"players": player_entries, "batters": batters, "pitchers": pitchers},
        )
        del bat, pit

    # already built latest-season-first; keep a stable alphabetical ordering within season order
    registry_all.sort(key=lambda e: (-e["season"], e["full_name"]))
    _jdump(OUT / "pick6" / "registry.json", registry_all)


# ── Live pulls (frozen at export time) ───────────────────────────────────────


def _baseball_date() -> dt.date:
    return dt.datetime.now(ET).date()


def export_today(skip_live: bool) -> None:
    """Schedule + per-game context — parity with pages/1_Today.py detail view."""
    from src.ingestion.live_context import (
        MLB_TO_RETRO,
        fetch_espn_odds,
        fetch_game_umpires,
        fetch_pitcher_stats,
        fetch_pitcher_throw_hand,
        fetch_retrosheet_game_umpires,
        fetch_schedule_state,
        fetch_team_il_players,
        fetch_team_rest_days,
        fetch_team_standings,
        load_game_context_cache,
        lookup_ump_retro_id,
    )
    from src.ingestion.weather import fetch_forecast

    target = _baseball_date()
    state = {"status": "empty", "games": []}
    if not skip_live:
        try:
            state = fetch_schedule_state(target.isoformat())
        except Exception as exc:  # noqa: BLE001
            print(f"    ! schedule pull failed: {exc}")
            state = {"status": "unavailable", "games": []}
    games = state.get("games", []) or []

    ctx_cache = {}
    standings = {}
    espn_odds = []
    if games and not skip_live:
        try:
            ctx_cache = load_game_context_cache()
        except Exception as exc:  # noqa: BLE001
            print(f"    ! context cache failed: {exc}")
        try:
            standings = fetch_team_standings()
        except Exception as exc:  # noqa: BLE001
            print(f"    ! standings failed: {exc}")
        try:
            espn_odds = fetch_espn_odds()
        except Exception as exc:  # noqa: BLE001
            print(f"    ! espn odds failed: {exc}")

    umpire_stats = ctx_cache.get("umpire_stats", {})
    platoon = ctx_cache.get("platoon", {})
    daynight = ctx_cache.get("daynight", {})
    bullpen = ctx_cache.get("bullpen_ip_pg", {})
    park_factors = ctx_cache.get("park_factors", {})
    ump_park_avg = ctx_cache.get("ump_park_avg", {})

    def _team_ctx(full: str, retro: str) -> dict | None:
        rest = None
        il = []
        if not skip_live:
            try:
                rest = fetch_team_rest_days(full)
            except Exception:  # noqa: BLE001
                rest = None
            try:
                il = fetch_team_il_players(full) or []
            except Exception:  # noqa: BLE001
                il = []
        dn = daynight.get(retro, {})
        return {
            "rest": ("N/A" if rest is None else ("Back-to-back" if rest == 0 else f"{rest}d rest")),
            "bullpen_ipg": _nan(bullpen.get(retro)),
            "day_w_pct": _nan(dn.get("day")),
            "night_w_pct": _nan(dn.get("night")),
            "il": sorted(il),
        }

    def _umpire_profile(g: dict, home_retro: str, away_retro: str) -> tuple[dict | None, list]:
        umps = {}
        if not skip_live:
            try:
                umps = fetch_game_umpires(g.get("game_id")) or {}
            except Exception:  # noqa: BLE001
                umps = {}
        game_date = g.get("game_date") or str(g.get("game_datetime", ""))[:10] or None
        if (not umps or not umps.get("home_plate")) and game_date and not skip_live:
            try:
                retro_umps = fetch_retrosheet_game_umpires(home_retro, away_retro, game_date)
                if retro_umps:
                    umps = {
                        "home_plate": umps.get("home_plate") or retro_umps.get("home_plate", ""),
                        "first": umps.get("first") or retro_umps.get("first", ""),
                        "second": umps.get("second") or retro_umps.get("second", ""),
                        "third": umps.get("third") or retro_umps.get("third", ""),
                    }
            except Exception:  # noqa: BLE001
                pass
        plate = umps.get("home_plate", "")
        retro_id = lookup_ump_retro_id(plate, umpire_stats) if plate else None
        plate_data = umpire_stats.get(retro_id, {}) if retro_id else {}
        profile = None
        if plate:
            profile = {
                "name": plate,
                "retro_id": retro_id,
                "avg_runs": _nan(plate_data.get("runs_avg")),
                "games": _nan(plate_data.get("games")),
                "vs_league": _nan(plate_data.get("over_mean")),
                "trend20": _nan(plate_data.get("trend")),
                "matched": bool(plate_data),
            }
        bases = [umps.get("first") or None, umps.get("second") or None, umps.get("third") or None]
        return profile, bases

    def _pitcher_stats(name: str) -> dict | None:
        if skip_live or not name or name == "TBD":
            return None
        try:
            return fetch_pitcher_stats(name)
        except Exception:  # noqa: BLE001
            return None

    def _sp_hand(name: str) -> str | None:
        if skip_live or not name or name == "TBD":
            return None
        try:
            return fetch_pitcher_throw_hand(name)
        except Exception:  # noqa: BLE001
            return None

    records = []
    for g in games:
        away_full = g.get("away_name", "Away")
        home_full = g.get("home_name", "Home")
        away_retro = MLB_TO_RETRO.get(away_full, away_full)
        home_retro = MLB_TO_RETRO.get(home_full, home_full)
        game_date = g.get("game_date") or str(g.get("game_datetime", ""))[:10]

        weather = None
        if not skip_live:
            try:
                weather = fetch_forecast(g.get("venue_name", ""), game_date or "")
            except Exception:  # noqa: BLE001
                weather = None

        plate, bases = _umpire_profile(g, home_retro, away_retro)

        espn = None
        for eo in espn_odds:
            # parity: away_full.split()[-1].lower() in eo["away_team"].lower() or home side…
            eo_away = str(eo.get("away_team", ""))
            eo_home = str(eo.get("home_team", ""))
            if (
                away_full.split()[-1].lower() in eo_away.lower()
                or home_full.split()[-1].lower() in eo_home.lower()
            ):
                espn = {
                    "provider": str(eo.get("provider", "")),
                    "ml_away": str(eo.get("ml_away", "")),
                    "ml_home": str(eo.get("ml_home", "")),
                    "spread_home": str(eo.get("spread_home", "")),
                    "spread_away": str(eo.get("spread_away", "")),
                    "details": str(eo.get("details", "")),
                    "over_under": str(eo.get("over_under", "")),
                    "over_odds": str(eo.get("over_odds", "")),
                    "under_odds": str(eo.get("under_odds", "")),
                }
                break

        rec = {
            "game_id": str(g.get("game_id", "")),
            "away_name": away_full,
            "home_name": home_full,
            "away_probable_pitcher": g.get("away_probable_pitcher") or "TBD",
            "home_probable_pitcher": g.get("home_probable_pitcher") or "TBD",
            "venue_name": g.get("venue_name", ""),
            "status": g.get("status", "Scheduled"),
            "game_datetime": g.get("game_datetime", ""),
            "game_date": g.get("game_date", ""),
            "series_description": g.get("series_description", ""),
            "away_score": _nan(g.get("away_score")),
            "home_score": _nan(g.get("home_score")),
            "context": {
                "park_factor": _nan(park_factors.get(home_retro)),
                "ump_park_avg": _nan(ump_park_avg.get(home_retro)),
                "platoon_away_pct_left": _nan(platoon.get(away_retro, {}).get("pct_left")),
                "platoon_home_pct_left": _nan(platoon.get(home_retro, {}).get("pct_left")),
                "away_sp_hand": _sp_hand(g.get("away_probable_pitcher") or ""),
                "home_sp_hand": _sp_hand(g.get("home_probable_pitcher") or ""),
                "plate_umpire": plate,
                "base_umpires": bases,
                "team_records": {
                    "away": (
                        {
                            "W": int(standings[away_full]["W"]),
                            "L": int(standings[away_full]["L"]),
                            "pct": float(standings[away_full]["pct"]),
                            "streak": str(standings[away_full].get("streak", "—")),
                            "last10": str(standings[away_full].get("L10", "—")),
                        }
                        if standings.get(away_full)
                        else None
                    ),
                    "home": (
                        {
                            "W": int(standings[home_full]["W"]),
                            "L": int(standings[home_full]["L"]),
                            "pct": float(standings[home_full]["pct"]),
                            "streak": str(standings[home_full].get("streak", "—")),
                            "last10": str(standings[home_full].get("L10", "—")),
                        }
                        if standings.get(home_full)
                        else None
                    ),
                },
                "pitcher_stats": {
                    "away": _pitcher_stats(g.get("away_probable_pitcher") or ""),
                    "home": _pitcher_stats(g.get("home_probable_pitcher") or ""),
                },
                "team_context": {
                    "away": _team_ctx(away_full, away_retro),
                    "home": _team_ctx(home_full, home_retro),
                },
                "espn_odds": espn,
                "weather": (
                    {
                        "is_dome": bool(weather.get("is_dome")),
                        "temp_f": _nan(weather.get("temp_f")),
                        "wind_mph": _nan(weather.get("wind_mph")),
                        "wind_dir_deg": _nan(weather.get("wind_dir_deg")),
                        "precip_mm": _nan(weather.get("precip_mm")),
                        "humidity_pct": _nan(weather.get("humidity_pct")),
                        "cloud_cover_pct": _nan(weather.get("cloud_cover_pct")),
                    }
                    if weather
                    else None
                ),
            },
        }
        records.append(rec)

    today = {
        "target_date": target.isoformat(),
        "date_label": target.strftime("%A, %B %d, %Y"),
        "schedule_status": state.get("status", "empty"),
        "games": records,
    }
    _jdump(OUT / "today.json", today)


# ── Odds / weather history / models ──────────────────────────────────────────


def export_odds() -> None:
    from src.ingestion.live_context import load_latest_odds

    has_key = bool(__import__("os").environ.get("ODDS_API_KEY"))
    try:
        df = load_latest_odds()
    except Exception:  # noqa: BLE001
        df = None
    rows = []
    if df is not None and not df.empty:
        for _, r in df.iterrows():
            rows.append({k: _nan(v) for k, v in r.items()})
    fetched_at = ""
    if rows:
        fetched_at = str(rows[-1].get("fetched_at", ""))
    _jdump(
        OUT / "odds" / "latest.json", {"fetched_at": fetched_at, "has_key": has_key, "rows": rows}
    )


def export_weather_history() -> None:
    import pandas as pd

    import retrosheet

    path = ROOT / "data_files" / "processed" / "weather_historical.parquet"
    if not path.exists():
        _jdump(OUT / "weather" / "venue_history.json", {"available": False, "venues": {}})
        return
    wx = pd.read_parquet(path)
    gi = retrosheet.load_gameinfo()[["gid", "hometeam", "season"]]
    merged = wx.merge(gi, on="gid", how="left")
    venues: dict[str, list] = {}
    num_cols = ["temp_f", "wind_mph", "precip_mm", "humidity_pct", "cloud_cover_pct"]
    for team, grp in merged.groupby("hometeam"):
        by_season = (
            grp.groupby("season")
            .agg(games=("gid", "count"), **{c: (c, "mean") for c in num_cols if c in grp.columns})
            .reset_index()
            .sort_values("season", ascending=False)
        )
        venues[str(team)] = [
            {
                "season": int(r["season"]),
                "games": int(r["games"]),
                "temp_f": round(float(r["temp_f"]), 1),
                "wind_mph": round(float(r["wind_mph"]), 1),
                "precip_mm": round(float(r["precip_mm"]), 2),
                "humidity_pct": round(float(r["humidity_pct"]), 1),
                "cloud_cover_pct": round(float(r["cloud_cover_pct"]), 1),
            }
            for _, r in by_season.iterrows()
        ]
    _jdump(OUT / "weather" / "venue_history.json", {"available": True, "venues": venues})


def export_models() -> None:
    import pandas as pd

    processed = ROOT / "data_files" / "processed"

    mc_rank_path = processed / "mc_feature_ranking.csv"
    if mc_rank_path.exists():
        mc = pd.read_csv(mc_rank_path)
        _jdump(
            OUT / "models" / "mc_ranking.json",
            [
                {
                    "feature": str(r["feature"]),
                    "type": str(r.get("type", "")),
                    "top_trial_appearances": int(r.get("top_trial_appearances", 0)),
                    "appearance_rate": float(r["appearance_rate"]),
                }
                for _, r in mc.iterrows()
            ],
        )
    else:
        _jdump(OUT / "models" / "mc_ranking.json", [])

    trials_path = processed / "mc_feature_trials.parquet"
    if trials_path.exists():
        tr = pd.read_parquet(trials_path)
        auc_cols = [c for c in tr.columns if c.endswith("_auc") and c != "mean_auc"]
        long_rows = []
        for target_col in auc_cols:
            target = target_col.replace("_auc", "")
            for v in tr[target_col].dropna():
                long_rows.append({"trial": None, "target": target, "auc": float(v)})
        _jdump(OUT / "models" / "mc_trials.json", long_rows)
    else:
        _jdump(OUT / "models" / "mc_trials.json", [])

    metrics_path = processed / "savant_model_metrics.parquet"
    if metrics_path.exists():
        sm = pd.read_parquet(metrics_path)
        baseline = {"moneyline": 0.6253, "spread": 0.6304, "totals": 0.6157}
        _jdump(
            OUT / "models" / "savant_metrics.json",
            [
                {
                    "model": str(r["model"]),
                    "auc": float(r["roc_auc"]),
                    "baseline": baseline.get(str(r["model"]), 0.0),
                }
                for _, r in sm.iterrows()
            ],
        )
    else:
        _jdump(OUT / "models" / "savant_metrics.json", [])

    # Forward evaluation release (src/ui/research.py parity)
    import os

    reports = Path(
        os.environ.get("BASEBALL_EVALUATION_ROOT", str(ROOT / "data" / "evaluation" / "reports"))
    )
    report = {"available": False, "release_id": "", "as_of_time": "", "columns": [], "rows": []}
    try:
        from src.pipelines.releases import current_release

        release = current_release(reports)
        rows = release.read_table("models.parquet")
        if (
            release.metadata.get("feature_set_version") != "team_form_asof_v1"
            or release.metadata.get("validation_definition")
            != "chronological_fit_calibration_selection_final_test"
        ):
            raise ValueError("Unsupported evaluation definition")
        report = {
            "available": True,
            "release_id": release.release_id,
            "as_of_time": release.metadata["as_of_time"],
            "columns": [str(c) for c in rows.columns],
            "rows": [
                [None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in r]
                for r in rows.itertuples(index=False)
            ],
        }
    except FileNotFoundError:
        pass
    except Exception as exc:  # noqa: BLE001
        print(f"    ! forward report unavailable: {exc}")
    _jdump(OUT / "models" / "forward_report.json", report)


# ── Decision releases ─────────────────────────────────────────────────────────


def export_decisions() -> None:
    import os
    from datetime import datetime

    gold_root = Path(os.environ.get("BASEBALL_GOLD_ROOT", str(ROOT / "data" / "gold")))
    index = {"releases": []}
    try:
        from src.api.decision_view import DecisionView
        from src.pipelines.releases import current_release

        release = current_release(gold_root)
        view = DecisionView(release)
        now = datetime.now(UTC)
        frame = view.opportunities(as_of=now)
        scheduled = len(view.games)
        published = len(frame)
        eligible = int(frame["currently_actionable"].sum()) if published else 0

        distributions = release.read_table("game_distributions.parquet")
        blocked = bool((not distributions.empty) and (distributions["status"] == "blocked").all())

        try:
            export_frame = view.export_frame()
            export_columns = [str(c) for c in export_frame.columns]
            export_rows = [
                [
                    None if v is None or (hasattr(v, "isna") and bool(v.isna())) else str(v)
                    for v in row
                ]
                for row in export_frame.itertuples(index=False, name=None)
            ]
        except Exception:  # noqa: BLE001
            export_columns = []
            export_rows = []

        receipts = {}
        for ident in frame["decision_id"].tolist()[:200]:
            try:
                receipt = view.receipt(ident)
                decision = receipt.get("decision", {})
                prediction = receipt.get("prediction", {})
                receipts[ident] = {
                    "selection": decision.get("selection", ""),
                    "market_id": decision.get("market_id", ""),
                    "action": decision.get("action", ""),
                    "model_run_id": prediction.get("model_run_id", ""),
                    "observed_at": receipt.get("quote", {}).get("observed_at", ""),
                    "receipt_sha256": receipt.get("receipt_sha256", ""),
                    "receipt": receipt,
                }
            except Exception:  # noqa: BLE001
                continue

        rows = []
        for _, r in frame.iterrows():
            point = r.get("point")
            rows.append(
                {
                    "decision_id": str(r["decision_id"]),
                    "game_id": str(r.get("game_id", "")),
                    "game_date": str(r.get("game_date", "")),
                    "market_id": str(r.get("market_id", "")),
                    "selection": str(r.get("selection", "")),
                    "point": float(point) if point is not None else None,
                    "bookmaker_id": str(r.get("bookmaker_id", "")),
                    "price_decimal": float(r.get("price_decimal", 0.0) or 0.0),
                    "probability": float(r.get("probability", 0.0) or 0.0),
                    "probability_low": float(r.get("probability_low", 0.0) or 0.0),
                    "probability_high": float(r.get("probability_high", 0.0) or 0.0),
                    "expected_value": float(r.get("expected_value", 0.0) or 0.0),
                    "action": str(r.get("action", "")),
                    "current_status": str(r.get("current_status", "")),
                    "reason_codes": str(r.get("reason_codes", "")),
                    "currently_actionable": bool(r.get("currently_actionable", False)),
                }
            )

        release_id = getattr(release, "release_id", release.metadata.get("release_id", "current"))
        as_of = release.metadata.get("as_of_time", "")
        target_date = str(view.target_date)

        payload = {
            "available": True,
            "error": "none",
            "release_id": str(release_id),
            "target_date": target_date,
            "as_of_time": str(as_of),
            "scheduled_games": scheduled,
            "published_decisions": published,
            "currently_eligible": eligible,
            "blocked_status": blocked,
            "has_decisions": published > 0,
            "rows": rows,
            "receipts": receipts,
            "export_columns": export_columns,
            "export_rows": export_rows,
        }
        file_name = f"decisions/release-{target_date}.json"
        _jdump(OUT / file_name, payload)
        index["releases"] = [
            {"release_id": str(release_id), "target_date": target_date, "file": file_name}
        ]
    except FileNotFoundError:
        print("    ! no published forecast release yet (exporting empty index)")
    except Exception as exc:  # noqa: BLE001
        print(f"    ! decision export failed: {exc}")
    _jdump(OUT / "decisions" / "index.json", index)


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-live", action="store_true", help="Skip network pulls")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now(UTC)

    print("Exporting seasons/standings/leaders…")
    seasons = export_stats()

    print("Exporting game logs…")
    export_gamelogs()

    print("Exporting Pick 6 game logs…")
    export_pick6()

    print("Exporting decisions…")
    export_decisions()

    print("Exporting models…")
    export_models()

    print("Exporting odds…")
    export_odds()

    print("Exporting weather history…")
    export_weather_history()

    print("Exporting today's schedule + context…")
    export_today(skip_live=args.skip_live)

    from src.ingestion.season import in_season

    manifest = {
        "generated_at": started.isoformat(),
        "season": dt.date.today().year,
        "season_status": "in_season" if in_season() else "off_season",
        "baseball_date": _baseball_date().isoformat(),
        "files": {"seasons": str(seasons[0]) if seasons else ""},
    }
    _jdump(OUT / "manifest.json", manifest)
    print(f"\nExport complete -> {OUT}")


if __name__ == "__main__":
    main()
