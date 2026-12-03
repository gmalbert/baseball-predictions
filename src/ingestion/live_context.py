"""Live data pulls frozen into the static-site export (nightly pipeline).

Streamlit-free port of the data functions the retired dashboard used at
runtime (page_utils.py): schedule, standings, pitcher stats, umpires, IL,
rest days, ESPN odds and the Retrosheet context cache. Every function here
is called once per nightly export, so process-level caching is unnecessary.
"""

from __future__ import annotations

import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
import statsapi

from retrosheet import TEAM_NAMES

ROOT = Path(__file__).resolve().parents[2]

# MLB full team name → Retrosheet short name (page_utils._MLB_TO_RETRO)
MLB_TO_RETRO: dict[str, str] = {
    "Arizona Diamondbacks": "Diamondbacks",
    "Atlanta Braves": "Braves",
    "Baltimore Orioles": "Orioles",
    "Boston Red Sox": "Red Sox",
    "Chicago Cubs": "Cubs",
    "Chicago White Sox": "White Sox",
    "Cincinnati Reds": "Reds",
    "Cleveland Guardians": "Guardians",
    "Colorado Rockies": "Rockies",
    "Detroit Tigers": "Tigers",
    "Houston Astros": "Astros",
    "Kansas City Royals": "Royals",
    "Los Angeles Angels": "Angels",
    "Los Angeles Dodgers": "Dodgers",
    "Miami Marlins": "Marlins",
    "Milwaukee Brewers": "Brewers",
    "Minnesota Twins": "Twins",
    "New York Mets": "Mets",
    "New York Yankees": "Yankees",
    "Oakland Athletics": "Athletics",
    "Sacramento Athletics": "Athletics",
    "Philadelphia Phillies": "Phillies",
    "Pittsburgh Pirates": "Pirates",
    "San Diego Padres": "Padres",
    "Seattle Mariners": "Mariners",
    "San Francisco Giants": "Giants",
    "St. Louis Cardinals": "Cardinals",
    "Tampa Bay Rays": "Rays",
    "Texas Rangers": "Rangers",
    "Toronto Blue Jays": "Blue Jays",
    "Washington Nationals": "Nationals",
}

_CODE_TO_SHORT = {k: v for k, v in TEAM_NAMES.items()}


def fetch_schedule_state(target_date: str) -> dict:
    """Distinguish a valid empty schedule from provider unavailability."""
    try:
        datetime.date.fromisoformat(target_date)
        games = statsapi.schedule(date=target_date)
        games = [g for g in games if g.get("game_type", "R") in ("R", "F", "D", "L", "W", "S")]
        return {
            "status": "available" if games else "empty",
            "games": games,
            "target_date": target_date,
            "source": "MLB Stats API",
        }
    except Exception:
        return {
            "status": "unavailable",
            "games": [],
            "target_date": target_date,
            "source": "MLB Stats API",
        }


def load_latest_odds() -> pd.DataFrame:
    """Most-recent saved Odds API CSV written by the ingestion pipeline."""
    odds_dir = ROOT / "data_files" / "raw" / "odds"
    if not odds_dir.exists():
        return pd.DataFrame()
    files = sorted(odds_dir.glob("odds_*.csv"))
    if not files:
        return pd.DataFrame()
    return pd.read_csv(files[-1])


def load_game_context_cache() -> dict:
    """Per-team context metrics from Retrosheet (park/daynight/umpires/bullpen/platoon)."""
    _retro = ROOT / "data_files" / "retrosheet"
    out: dict = {
        "park_factors": {},
        "ump_park_avg": {},
        "umpire_stats": {},
        "daynight": {},
        "bullpen_ip_pg": {},
        "platoon": {},
    }

    try:
        _gi_raw = pd.read_parquet(_retro / "gameinfo.parquet")
        _gi_raw["vruns"] = pd.to_numeric(_gi_raw["vruns"], errors="coerce")
        _gi_raw["hruns"] = pd.to_numeric(_gi_raw["hruns"], errors="coerce")
        _gi_raw["total_runs"] = _gi_raw["vruns"] + _gi_raw["hruns"]
    except Exception:
        _gi_raw = pd.DataFrame()

    # ── Park factors & day/night from gameinfo.parquet ─────────────────────
    try:
        gi = _gi_raw.copy()
        max_szn = int(gi["season"].max())
        recent = gi[gi["season"] >= max_szn - 2].copy()
        league_rpg = recent["total_runs"].mean()

        park = (
            recent.groupby("hometeam", observed=False)
            .agg(games=("gid", "count"), runs=("total_runs", "sum"))
            .reset_index()
        )
        park = park[park["games"] >= 20]
        park["pf"] = (park["runs"] / park["games"] / league_rpg).round(3)
        park["short"] = park["hometeam"].map(_CODE_TO_SHORT)
        out["park_factors"] = dict(zip(park["short"], park["pf"]))

        if "wteam" in gi.columns and "daynight" in gi.columns:
            dn_rows = []
            for team_col in ("visteam", "hometeam"):
                tmp = gi[["season", team_col, "daynight", "wteam"]].copy()
                tmp.columns = ["season", "team", "dn", "wteam"]
                tmp["won"] = (tmp["wteam"] == tmp["team"]).astype(int)
                dn_rows.append(tmp)
            dn = pd.concat(dn_rows, ignore_index=True)
            dn["dn"] = dn["dn"].fillna("n").str.lower().str.strip()
            dn = dn[dn["season"] >= max_szn - 2]
            grp = (
                dn.groupby(["team", "dn"], observed=False)
                .agg(games=("won", "count"), wins=("won", "sum"))
                .reset_index()
            )
            grp["wpct"] = (grp["wins"] / grp["games"].clip(lower=1)).round(3)
            grp["short"] = grp["team"].map(_CODE_TO_SHORT)
            for _, row in grp.iterrows():
                short = row["short"]
                if not short:
                    continue
                if short not in out["daynight"]:
                    out["daynight"][short] = {}
                out["daynight"][short][row["dn"]] = row["wpct"]
    except Exception:
        pass

    # ── Umpire park averages ────────────────────────────────────────────────
    try:
        _gi_csv_path = _retro / "gameinfo.csv"
        if _gi_csv_path.exists():
            gi_csv = pd.read_csv(
                _gi_csv_path,
                low_memory=False,
                usecols=lambda c: c in {"gid", "hometeam", "vruns", "hruns", "season"},
            )
        else:
            _needed = [
                c for c in ("gid", "hometeam", "vruns", "hruns", "season") if c in _gi_raw.columns
            ]
            gi_csv = _gi_raw[_needed].copy()
        gi_csv["season"] = pd.to_numeric(gi_csv["season"], errors="coerce")
        gi_csv["vruns"] = pd.to_numeric(gi_csv["vruns"], errors="coerce")
        gi_csv["hruns"] = pd.to_numeric(gi_csv["hruns"], errors="coerce")
        gi_csv["total_runs"] = gi_csv["vruns"] + gi_csv["hruns"]
        max_csv_szn = int(gi_csv["season"].dropna().max())
        recent_csv = gi_csv[gi_csv["season"] >= max_csv_szn - 2]
        ump_park = (
            recent_csv.groupby("hometeam", observed=False)["total_runs"]
            .agg(["mean", "count"])
            .reset_index()
        )
        ump_park.columns = ["team", "avg_runs", "games"]
        ump_park = ump_park[ump_park["games"] >= 20]
        ump_park["short"] = ump_park["team"].map(_CODE_TO_SHORT)
        out["ump_park_avg"] = {
            r["short"]: round(r["avg_runs"], 2) for _, r in ump_park.iterrows() if r.get("short")
        }
    except Exception:
        pass

    # ── Per-umpire derived stats ────────────────────────────────────────────
    try:
        gi_ump = _gi_raw.copy()
        if "umphome" in gi_ump.columns:
            gi_ump["vruns"] = pd.to_numeric(gi_ump["vruns"], errors="coerce")
            gi_ump["hruns"] = pd.to_numeric(gi_ump["hruns"], errors="coerce")
            gi_ump["total_runs"] = gi_ump["vruns"] + gi_ump["hruns"]
            gi_ump["date"] = pd.to_datetime(
                gi_ump["date"].astype(str), format="%Y%m%d", errors="coerce"
            )
            gi_ump = gi_ump.sort_values("date").reset_index(drop=True)
            league_ump_mean = float(gi_ump["total_runs"].mean())

            ump_grp = (
                gi_ump.groupby("umphome", observed=False)["total_runs"]
                .agg(runs_avg="mean", games="count")
                .reset_index()
            )
            ump_grp.columns = ["ump_id", "runs_avg", "games"]
            ump_grp["over_mean"] = (ump_grp["runs_avg"] - league_ump_mean).round(2)
            ump_grp["above_avg"] = ump_grp["runs_avg"] > league_ump_mean

            def _ump_trend(grp: pd.DataFrame) -> float:
                vals = grp.sort_values("date")["total_runs"].values
                if len(vals) < 40:
                    return 0.0
                return round(float(vals[-20:].mean() - vals[-40:-20].mean()), 2)

            trends = (
                gi_ump.groupby("umphome", observed=False)
                .apply(_ump_trend, include_groups=False)
                .reset_index()
            )
            trends.columns = ["ump_id", "trend"]
            ump_grp = ump_grp.merge(trends, on="ump_id", how="left")
            ump_grp["trend"] = ump_grp["trend"].fillna(0.0)

            out["umpire_stats"] = {
                r["ump_id"]: {
                    "runs_avg": round(float(r["runs_avg"]), 2),
                    "over_mean": float(r["over_mean"]),
                    "games": int(r["games"]),
                    "above_avg": bool(r["above_avg"]),
                    "trend": float(r["trend"]),
                }
                for _, r in ump_grp.iterrows()
                if pd.notna(r["ump_id"])
            }
    except Exception:
        pass

    # ── Bullpen IP per game from pitching.parquet ───────────────────────────
    try:
        p = pd.read_parquet(_retro / "pitching.parquet")
        p = p[p["p_gs"] != 1.0].copy()  # relief only
        p["season"] = pd.to_numeric(p["date"].astype(str).str[:4], errors="coerce")
        max_p = int(p["season"].dropna().max())
        p = p[p["season"] >= max_p - 1]
        p["ip"] = pd.to_numeric(p["p_ipouts"], errors="coerce").fillna(0) / 3
        bp = (
            p.groupby("team", observed=False)
            .agg(total_ip=("ip", "sum"), total_games=("gid", "nunique"))
            .reset_index()
        )
        bp["ip_pg"] = (bp["total_ip"] / bp["total_games"].clip(lower=1)).round(2)
        bp["short"] = bp["team"].map(_CODE_TO_SHORT)
        out["bullpen_ip_pg"] = {r["short"]: r["ip_pg"] for _, r in bp.iterrows() if r.get("short")}
    except Exception:
        pass

    # ── Platoon (% left-handed batters per team) from allplayers.parquet ───
    try:
        ap = pd.read_parquet(_retro / "allplayers.parquet")
        if "season" in ap.columns and "bat" in ap.columns and "team" in ap.columns:
            max_ap = int(ap["season"].dropna().max())
            ap = ap[ap["season"] >= max_ap - 1]
            plat = (
                ap.groupby("team", observed=False)
                .apply(
                    lambda d: pd.Series(
                        {
                            "pct_left": round((d["bat"] == "L").mean(), 3),
                            "pct_right": round((d["bat"] == "R").mean(), 3),
                        }
                    ),
                    include_groups=False,
                )
                .reset_index()
            )
            plat["short"] = plat["team"].map(_CODE_TO_SHORT)
            out["platoon"] = {
                r["short"]: {"pct_left": r["pct_left"], "pct_right": r["pct_right"]}
                for _, r in plat.iterrows()
                if r.get("short")
            }
    except Exception:
        pass

    return out


def fetch_game_umpires(game_pk: int) -> dict:
    """Umpire crew for a game via the MLB Stats API (1–2h before first pitch)."""
    if not game_pk:
        return {}
    try:
        data = statsapi.get(
            "game",
            {"gamePk": game_pk, "fields": "liveData,boxscore,officials"},
        )
        officials = data.get("liveData", {}).get("boxscore", {}).get("officials", [])
        _type_map = {
            "Home Plate": "home_plate",
            "First Base": "first",
            "Second Base": "second",
            "Third Base": "third",
        }
        result: dict = {}
        for off in officials:
            otype = off.get("officialType", "")
            name = off.get("official", {}).get("fullName", "")
            if otype in _type_map and name:
                result[_type_map[otype]] = name
        return result
    except Exception:
        return {}


def fetch_retrosheet_game_umpires(home_retro: str, away_retro: str, game_date: str) -> dict:
    """Umpire IDs for a game from Retrosheet gameinfo.parquet (short names in)."""
    try:
        if not home_retro or not away_retro or not game_date:
            return {}

        _retro = ROOT / "data_files" / "retrosheet"
        gi = pd.read_parquet(_retro / "gameinfo.parquet")
        if "date" not in gi.columns or "hometeam" not in gi.columns or "visteam" not in gi.columns:
            return {}

        short_to_code = {v: k for k, v in _CODE_TO_SHORT.items()}
        home_code = short_to_code.get(home_retro)
        away_code = short_to_code.get(away_retro)
        if not home_code or not away_code:
            return {}

        gi = gi.copy()
        gi["game_date"] = pd.to_datetime(
            gi["date"].astype(str), format="%Y%m%d", errors="coerce"
        ).dt.date
        target_date = pd.to_datetime(game_date, errors="coerce").date()
        if pd.isna(target_date):
            return {}

        match = gi[
            (gi["hometeam"] == home_code)
            & (gi["visteam"] == away_code)
            & (gi["game_date"] == target_date)
        ]
        if match.empty:
            return {}

        row = match.iloc[0]
        return {
            "home_plate": str(row.get("umphome", "")).strip()
            if not pd.isna(row.get("umphome", ""))
            else "",
            "first": str(row.get("ump1b", "")).strip() if not pd.isna(row.get("ump1b", "")) else "",
            "second": str(row.get("ump2b", "")).strip()
            if not pd.isna(row.get("ump2b", ""))
            else "",
            "third": str(row.get("ump3b", "")).strip() if not pd.isna(row.get("ump3b", "")) else "",
        }
    except Exception:
        return {}


def lookup_ump_retro_id(name: str, ump_stats: dict) -> str | None:
    """Fuzzy-match an umpire's full name to a Retrosheet ump ID (last4f1NNN)."""
    if not name or not ump_stats:
        return None
    if name in ump_stats:
        return name
    parts = name.lower().split()
    if len(parts) < 2:
        return None
    last4 = parts[-1][:4]
    first1 = parts[0][0]
    prefix5 = last4 + first1
    for uid in ump_stats:
        if uid.lower().startswith(prefix5):
            return uid
    for uid in ump_stats:
        if uid.lower().startswith(last4):
            return uid
    return None


def fetch_pitcher_throw_hand(pitcher_name: str) -> str:
    """Pitcher throwing hand: 'L', 'R', or '?' via statsapi."""
    if not pitcher_name or pitcher_name.strip().upper() == "TBD":
        return "?"
    try:
        results = statsapi.lookup_player(pitcher_name)
        if not results:
            return "?"
        data = statsapi.get("people", {"personIds": results[0]["id"]})
        if data and data.get("people"):
            return data["people"][0].get("pitchHand", {}).get("code", "?")
    except Exception:
        pass
    return "?"


def fetch_team_il_players(team_full_name: str) -> list[str]:
    """IL player names for a team via statsapi injured-list roster."""
    try:
        results = statsapi.lookup_team(team_full_name)
        if not results:
            return []
        team_id = results[0]["id"]
        roster = statsapi.get("roster", {"teamId": team_id, "rosterType": "injuredList"})
        return [p["person"]["fullName"] for p in roster.get("roster", [])]
    except Exception:
        return []


def fetch_team_rest_days(team_full_name: str) -> int | None:
    """Days since the team's last game (0 = back-to-back, None = unknown)."""
    try:
        results = statsapi.lookup_team(team_full_name)
        if not results:
            return None
        team_id = results[0]["id"]
        today = datetime.date.today()
        start = (today - datetime.timedelta(days=10)).strftime("%m/%d/%Y")
        end = (today - datetime.timedelta(days=1)).strftime("%m/%d/%Y")
        sched = statsapi.schedule(teamId=team_id, startDate=start, endDate=end) or []
        played = sorted(
            [
                datetime.date.fromisoformat(g["game_date"])
                for g in sched
                if g.get("game_date")
                and g.get("status") not in ("Postponed", "Cancelled", "Suspended")
            ]
        )
        if not played:
            return None
        return (today - played[-1]).days
    except Exception:
        return None


def fetch_team_standings(season: int | None = None) -> dict[str, dict]:
    """Current-season W/L records via the free MLB Stats API (prior-season fallback)."""

    def _parse(raw_standings) -> dict[str, dict]:
        result: dict[str, dict] = {}
        for _div_id, div_data in raw_standings.items():
            for team in div_data.get("teams", []):
                w = team.get("w", 0) or 0
                losses = team.get("l", 0) or 0
                pct = team.get("pct")
                if pct is None or pct == "—" or pct == "":
                    pct = round(w / (w + losses), 3) if (w + losses) > 0 else 0.500
                result[team["name"]] = {
                    "W": w,
                    "L": losses,
                    "pct": pct,
                    "streak": team.get("streak", "—"),
                    "L10": team.get("lastTen", "—"),
                }
        return result

    try:
        cur_season = season or datetime.date.today().year
        result = _parse(statsapi.standings_data(season=cur_season))

        total_wins = sum(int(v["W"]) for v in result.values() if str(v.get("W", "—")).isdigit())
        if total_wins == 0 and season is None:
            prior = _parse(statsapi.standings_data(season=cur_season - 1))
            if prior:
                return prior

        return result
    except Exception:
        return {}


def fetch_pitcher_stats(pitcher_name: str) -> dict:
    """Season pitching stats for a named pitcher via the free MLB Stats API."""
    if not pitcher_name or pitcher_name.strip().upper() == "TBD":
        return {}
    try:
        results = statsapi.lookup_player(pitcher_name)
        if not results:
            return {}
        player_id = results[0]["id"]
        data = statsapi.player_stat_data(player_id, group="pitching", type="season", sportId=1)
        if not data or not data.get("stats"):
            return {}
        s = data["stats"][0]["stats"]
        # Coerce every value to a string so the exported JSON has uniform types.
        return {
            "W-L": f"{s.get('wins', '?')}-{s.get('losses', '?')}",
            "ERA": str(s.get("era", "—")),
            "IP": str(s.get("inningsPitched", "—")),
            "GS": str(s.get("gamesStarted", "—")),
            "K": str(s.get("strikeOuts", "—")),
            "BB": str(s.get("baseOnBalls", "—")),
            "HR": str(s.get("homeRuns", "—")),
            "WHIP": str(s.get("whip", "—")),
            "K/9": str(s.get("strikeoutsPer9Inn", "—")),
        }
    except Exception:
        return {}


def fetch_espn_odds() -> list[dict]:
    """Today's MLB odds from ESPN's public APIs (scoreboard → per-event odds, parallel)."""
    today = datetime.date.today().strftime("%Y%m%d")
    try:
        resp = requests.get(
            f"https://site.api.espn.com/apis/site/v2/sports/baseball/mlb/scoreboard"
            f"?dates={today}&limit=30",
            timeout=10,
        )
        resp.raise_for_status()
        events = resp.json().get("events", [])
    except Exception:
        return []

    def _fetch_one(event: dict) -> dict | None:
        try:
            comp = event["competitions"][0]
            eid = event["id"]
            cid = comp["id"]
            home_name = next(
                (c["team"]["displayName"] for c in comp["competitors"] if c["homeAway"] == "home"),
                "",
            )
            away_name = next(
                (c["team"]["displayName"] for c in comp["competitors"] if c["homeAway"] == "away"),
                "",
            )
            odds_resp = requests.get(
                f"https://sports.core.api.espn.com/v2/sports/baseball/leagues/mlb"
                f"/events/{eid}/competitions/{cid}/odds",
                timeout=10,
            )
            items = odds_resp.json().get("items", [])
            if not items:
                return None
            o = items[0]
            home_odds = o.get("homeTeamOdds", {})
            away_odds = o.get("awayTeamOdds", {})
            spread_h = home_odds.get("current", {}).get("spread", {}).get("american", "—")
            spread_a = away_odds.get("current", {}).get("spread", {}).get("american", "—")
            return {
                "home_team": home_name,
                "away_team": away_name,
                "provider": o.get("provider", {}).get("name", "ESPN"),
                "ml_home": home_odds.get("moneyLine"),
                "ml_away": away_odds.get("moneyLine"),
                "spread_home": spread_h,
                "spread_away": spread_a,
                "details": o.get("details", "—"),
                "over_under": o.get("overUnder"),
                "over_odds": o.get("overOdds", "—"),
                "under_odds": o.get("underOdds", "—"),
            }
        except Exception:
            return None

    result = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(_fetch_one, e): e for e in events}
        for fut in as_completed(futures):
            item = fut.result()
            if item:
                result.append(item)
    return result
