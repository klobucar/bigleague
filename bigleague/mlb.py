"""Async wrappers around the official MLB Stats API (statsapi.mlb.com).

Team ID and abbreviation tables are hand-curated; preserve them verbatim.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import date, timedelta
from typing import Any, Literal, overload

import polars as pl

from bigleague.http import mlb_get

_log = logging.getLogger("bigleague")

TEAM_IDS: dict[str, int] = {
    "ARI": 109,
    "ATL": 144,
    "BAL": 110,
    "BOS": 111,
    "CHC": 112,
    "CHW": 145,
    "CWS": 145,
    "CIN": 113,
    "CLE": 114,
    "COL": 115,
    "DET": 116,
    "HOU": 117,
    "KCR": 118,
    "KC": 118,
    "LAA": 108,
    "LAD": 119,
    "MIA": 146,
    "MIL": 158,
    "MIN": 142,
    "NYM": 121,
    "NYY": 147,
    "OAK": 133,
    "PHI": 143,
    "PIT": 134,
    "SDP": 135,
    "SD": 135,
    "SFG": 137,
    "SF": 137,
    "SEA": 136,
    "STL": 138,
    "TBR": 139,
    "TB": 139,
    "TEX": 140,
    "TOR": 141,
    "WSN": 120,
    "WAS": 120,
}

POS_NAMES: dict[str, str] = {
    "P": "SP/RP",
    "SP": "SP",
    "RP": "RP",
    "C": "C",
    "1B": "1B",
    "2B": "2B",
    "3B": "3B",
    "SS": "SS",
    "LF": "LF",
    "CF": "CF",
    "RF": "RF",
    "OF": "OF",
    "DH": "DH",
}

# Canonical 3-letter abbreviations — preferred when multiple aliases map
# to the same MLB team ID (e.g. SDP/SD both -> 135; canonical is SD,
# which matches Statcast and Baseball Reference usage).
_CANONICAL_ABBRS: frozenset[str] = frozenset(
    {
        "ARI", "ATL", "BAL", "BOS", "CHC", "CWS", "CIN", "CLE", "COL", "DET",
        "HOU", "KC",  "LAA", "LAD", "MIA", "MIL", "MIN", "NYM", "NYY", "OAK",
        "PHI", "PIT", "SD",  "SF",  "SEA", "STL", "TB",  "TEX", "TOR", "WSN",
    }
)  # fmt: skip
_TEAM_ID_TO_ABBR: dict[int, str] = {
    tid: abbr for abbr, tid in TEAM_IDS.items() if abbr in _CANONICAL_ABBRS
}


def _team_id(abbrev: str) -> int:
    tid = TEAM_IDS.get(abbrev.upper())
    if tid is None:
        valid = ", ".join(sorted({k for k in TEAM_IDS if len(k) <= 3}))
        raise ValueError(f"Unknown team abbreviation {abbrev!r}. Valid: {valid}")
    return tid


# ---------------------------------------------------------------------------
# Roster + injuries + transactions
# ---------------------------------------------------------------------------


async def _roster_rows(team: str) -> list[dict[str, str]]:
    """Rows for `roster`; see it for the fields."""
    tid = _team_id(team)
    data = await mlb_get(f"/teams/{tid}/roster", {"rosterType": "active"})
    rows = data.get("roster", [])
    if not rows:
        raise ValueError(f"No active roster data for {team}.")
    return [
        {
            "name": p.get("person", {}).get("fullName", "Unknown"),
            "pos": p.get("position", {}).get("abbreviation", "?"),
            "status": p.get("status", {}).get("description", "Active"),
        }
        for p in rows
    ]


async def _injuries_rows(team: str) -> list[dict[str, str]]:
    """Rows for `injuries`; see it for the fields."""
    tid = _team_id(team)
    data = await mlb_get(f"/teams/{tid}/roster", {"rosterType": "40Man"})
    rows = data.get("roster", [])

    out: list[dict[str, str]] = []
    for p in rows:
        status = p.get("status", {}) or {}
        code = status.get("code", "")
        if not code.startswith("D"):
            continue
        stint = status.get("description", "").replace("Injured ", "").strip()
        injury = (p.get("note") or "").strip()
        if stint and injury:
            note = f"{stint} IL — {injury}"
        elif stint:
            note = f"{stint} IL"
        else:
            note = injury or "—"
        out.append(
            {
                "name": p.get("person", {}).get("fullName", "Unknown"),
                "pos": p.get("position", {}).get("abbreviation", "?"),
                "note": note,
            }
        )
    return out


async def _transactions_rows(team: str, days: int = 7) -> list[dict[str, str]]:
    """Rows for `transactions`; see it for the fields."""
    tid = _team_id(team)
    today = date.today()
    start = today - timedelta(days=days)
    data = await mlb_get(
        "/transactions",
        {
            "teamId": tid,
            "startDate": start.strftime("%Y-%m-%d"),
            "endDate": today.strftime("%Y-%m-%d"),
        },
    )
    txs = data.get("transactions", [])
    if not txs:
        raise ValueError(f"No transactions for {team} in the last {days} days.")
    return [
        {
            "date": t.get("date", "?")[:10],
            "desc": t.get("description", "—"),
        }
        for t in sorted(txs, key=lambda x: x.get("date", ""), reverse=True)
    ]


# ---------------------------------------------------------------------------
# Schedule: live, next, recent
# ---------------------------------------------------------------------------


async def _live_scores_rows(team: str) -> list[dict[str, Any]]:
    """Rows for `live_scores`; see it for the fields."""
    tid = _team_id(team)
    today = date.today().strftime("%Y-%m-%d")
    data = await mlb_get(
        "/schedule",
        {
            "sportId": 1,
            "date": today,
            "teamId": tid,
            "hydrate": "linescore,probablePitcher(note)",
        },
    )
    dates = data.get("dates", [])
    if not dates:
        raise ValueError(f"{team.upper()} has no game today ({today}).")

    games: list[dict[str, Any]] = []
    for game in dates[0].get("games", []):
        status = game.get("status", {}).get("detailedState", "?")
        home = game["teams"]["home"]
        away = game["teams"]["away"]
        linescore = game.get("linescore", {})
        inning = linescore.get("currentInningOrdinal", "")
        inning_h = linescore.get("inningHalf", "")
        outs = linescore.get("outs", 0)
        games.append(
            {
                "game_pk": game.get("gamePk"),
                "home_team": home["team"]["name"],
                "away_team": away["team"]["name"],
                "home_score": home.get("score", 0),
                "away_score": away.get("score", 0),
                "status": status,
                "inning": f"{inning_h} {inning}".strip() if inning else status,
                "outs": outs,
                "start_time": game.get("gameDate"),
            }
        )
    return games


async def next_game(team: str) -> dict[str, str]:
    """Next scheduled game with probable pitchers within 14 days.

    Raises ValueError if no game is scheduled in the next 14 days
    (e.g. the offseason).
    """
    tid = _team_id(team)
    today = date.today()
    end = today + timedelta(days=14)
    data = await mlb_get(
        "/schedule",
        {
            "sportId": 1,
            "startDate": today.strftime("%Y-%m-%d"),
            "endDate": end.strftime("%Y-%m-%d"),
            "teamId": tid,
            "hydrate": "probablePitcher",
        },
    )
    for day in data.get("dates", []):
        for game in day.get("games", []):
            status = game.get("status", {}).get("abstractGameState", "")
            if status not in ("Preview", "Scheduled"):
                continue
            home = game["teams"]["home"]
            away = game["teams"]["away"]
            game_time = game.get("gameDate", "")
            return {
                "date": day["date"],
                "time": game_time[11:16] + " UTC" if len(game_time) > 16 else "TBD",
                "home_team": home["team"]["name"],
                "away_team": away["team"]["name"],
                "home_probable": home.get("probablePitcher", {}).get("fullName", "TBD"),
                "away_probable": away.get("probablePitcher", {}).get("fullName", "TBD"),
            }
    raise ValueError(f"No upcoming games found for {team} in the next 14 days.")


async def _recent_results_rows(
    team: str, n: int = 10, lookback_days: int = 30
) -> list[dict[str, Any]]:
    """Rows for `recent_results`; see it for the fields."""
    tid = _team_id(team)
    today = date.today()
    start = today - timedelta(days=lookback_days)
    data = await mlb_get(
        "/schedule",
        {
            "sportId": 1,
            "teamId": tid,
            "gameType": "R",
            "startDate": start.strftime("%Y-%m-%d"),
            "endDate": today.strftime("%Y-%m-%d"),
        },
    )

    out: list[dict[str, Any]] = []
    for day in data.get("dates", []):
        for game in day.get("games", []):
            status = (game.get("status") or {}).get("abstractGameState", "")
            detailed = (game.get("status") or {}).get("detailedState", "")
            home = (game.get("teams") or {}).get("home") or {}
            away = (game.get("teams") or {}).get("away") or {}
            home_id = (home.get("team") or {}).get("id")
            is_home = home_id == tid
            our = home if is_home else away
            opp = away if is_home else home

            if status == "Final":
                won = bool(our.get("isWinner"))
                result = "W" if won else "L"
                score = f"{our.get('score', 0)}-{opp.get('score', 0)}"
            elif "Postponed" in detailed or "Suspended" in detailed:
                result = "P"
                score = ""
            else:
                continue

            out.append(
                {
                    "date": day.get("date", ""),
                    "is_home": is_home,
                    "result": result,
                    "opponent": (opp.get("team") or {}).get("abbreviation")
                    or (opp.get("team") or {}).get("name", "?"),
                    "score": score,
                }
            )

    out.sort(key=lambda g: g["date"])
    return out[-n:]


async def _schedule_rows(team: str, year: int, game_type: str = "R") -> list[dict[str, Any]]:
    """Rows for `schedule`; see it for the fields."""
    tid = _team_id(team)
    data = await mlb_get(
        "/schedule",
        {"sportId": 1, "teamId": tid, "season": year, "gameType": game_type},
    )

    rows: list[dict[str, Any]] = []
    for day in data.get("dates", []):
        for game in day.get("games", []):
            state = game.get("status") or {}
            abstract = state.get("abstractGameState", "")
            detailed = state.get("detailedState", "")
            home = (game.get("teams") or {}).get("home") or {}
            away = (game.get("teams") or {}).get("away") or {}
            is_home = (home.get("team") or {}).get("id") == tid
            ours, theirs = (home, away) if is_home else (away, home)
            opp_team = theirs.get("team") or {}

            if abstract == "Final":
                our_runs, their_runs = ours.get("score", 0), theirs.get("score", 0)
                won = ours.get("isWinner")
                if won is None:
                    won = our_runs > their_runs
                status = "W" if won else "L"
                score = f"{our_runs}-{their_runs}"
            elif "Postponed" in detailed or "Suspended" in detailed:
                status, score = "P", ""
            else:
                status, score = "S", ""

            rows.append(
                {
                    "date": day.get("date", ""),
                    "start_time": game.get("gameDate", ""),
                    "game_pk": game.get("gamePk"),
                    "is_home": is_home,
                    "opponent": _TEAM_ID_TO_ABBR.get(opp_team.get("id"))
                    or opp_team.get("name", "?"),
                    "status": status,
                    "score": score,
                }
            )

    if not rows:
        raise ValueError(f"No {game_type!r} schedule for {team.upper()} in {year}.")

    rows.sort(key=lambda g: (g["date"], g["start_time"]))
    wins = losses = 0
    for row in rows:
        wins += row["status"] == "W"
        losses += row["status"] == "L"
        row["record"] = f"{wins}-{losses}"
    return rows


# ---------------------------------------------------------------------------
# Players (autocomplete) + standings
# ---------------------------------------------------------------------------


async def _players_rows(season: int) -> list[dict[str, Any]]:
    """Rows for `players`; see it for the fields."""
    data = await mlb_get("/sports/1/players", {"season": season})
    out: list[dict[str, Any]] = []
    for p in data.get("people", []):
        team_id = (p.get("currentTeam") or {}).get("id")
        team_abbr = _TEAM_ID_TO_ABBR.get(team_id, "") if team_id else ""
        out.append(
            {
                "id": p.get("id"),
                # useName is the name the player actually goes by ("Jazz");
                # firstName is the legal name ("Jasrado") and is always
                # populated, so it must be the fallback, not the preference.
                "first": (p.get("useName") or p.get("firstName") or "").strip(),
                "last": (p.get("lastName") or "").strip(),
                "team": team_abbr,
                "position": (p.get("primaryPosition") or {}).get("abbreviation", ""),
            }
        )
    return out


async def _players_multi_season_rows(seasons: list[int]) -> list[dict[str, Any]]:
    """Rows for `players_multi_season`; see it for the fields."""
    results = await asyncio.gather(*(_players_rows(s) for s in seasons), return_exceptions=True)
    combined: list[dict[str, Any]] = []
    for season, result in zip(seasons, results, strict=True):
        if isinstance(result, BaseException):
            if not isinstance(result, Exception):
                raise result  # never swallow cancellation / KeyboardInterrupt
            _log.warning("players(%d) failed: %s", season, result)
            continue
        combined.extend(result)
    return combined


async def _standings_rows(year: int) -> list[dict[str, Any]]:
    """Rows for `standings`; see it for the fields."""
    data = await mlb_get(
        "/standings",
        {
            "leagueId": "103,104",
            "season": year,
            "standingsType": "regularSeason",
            "hydrate": "team,division",
        },
    )
    records = data.get("records", [])
    if not records:
        raise ValueError(f"No standings data for {year}.")

    out: list[dict[str, Any]] = []
    for div_record in records:
        div = (div_record.get("division") or {}).get("nameShort") or (
            div_record.get("division") or {}
        ).get("name", "Unknown")
        teams = [
            {
                "name": (tr.get("team") or {}).get("name", "?"),
                "w": tr.get("wins", 0),
                "l": tr.get("losses", 0),
                "gb": tr.get("gamesBack", "-"),
                "pct": tr.get("winningPercentage", "—"),
            }
            for tr in div_record.get("teamRecords", [])
        ]
        out.append({"division": div, "teams": teams})
    return out


# ---------------------------------------------------------------------------
# Public API: rows as dicts (default) or as a Polars frame (as_frame=True)
# ---------------------------------------------------------------------------

# Frame schemas. Dates come back as `pl.Date`, start times as UTC
# `pl.Datetime`, so frames from different calls join and sort cleanly.
_UTC_DATETIME = pl.Datetime("us", "UTC")
_ROSTER_SCHEMA: dict[str, Any] = {"name": pl.String, "pos": pl.String, "status": pl.String}
_INJURIES_SCHEMA: dict[str, Any] = {"name": pl.String, "pos": pl.String, "note": pl.String}
_TRANSACTIONS_SCHEMA: dict[str, Any] = {"date": pl.Date, "desc": pl.String}
_LIVE_SCORES_SCHEMA: dict[str, Any] = {
    "game_pk": pl.Int64,
    "home_team": pl.String,
    "away_team": pl.String,
    "home_score": pl.Int64,
    "away_score": pl.Int64,
    "status": pl.String,
    "inning": pl.String,
    "outs": pl.Int64,
    "start_time": _UTC_DATETIME,
}
_RECENT_RESULTS_SCHEMA: dict[str, Any] = {
    "date": pl.Date,
    "is_home": pl.Boolean,
    "result": pl.String,
    "opponent": pl.String,
    "score": pl.String,
}
_SCHEDULE_SCHEMA: dict[str, Any] = {
    "date": pl.Date,
    "start_time": _UTC_DATETIME,
    "game_pk": pl.Int64,
    "is_home": pl.Boolean,
    "opponent": pl.String,
    "status": pl.String,
    "score": pl.String,
    "record": pl.String,
}
_PLAYERS_SCHEMA: dict[str, Any] = {
    "id": pl.Int64,
    "first": pl.String,
    "last": pl.String,
    "team": pl.String,
    "position": pl.String,
}
_STANDINGS_SCHEMA: dict[str, Any] = {
    "division": pl.String,
    "name": pl.String,
    "w": pl.Int64,
    "l": pl.Int64,
    "gb": pl.Float64,
    "pct": pl.Float64,
}


def _to_frame(rows: list[dict[str, Any]], schema: dict[str, Any]) -> pl.DataFrame:
    """Build a frame with `schema`, parsing date and timestamp strings.

    Rows are built as strings first for those columns, so an unparseable or
    empty value ("" for a TBD start time) becomes null instead of an error.
    """
    raw = {
        name: (pl.String if dtype == pl.Date or isinstance(dtype, pl.Datetime) else dtype)
        for name, dtype in schema.items()
    }
    df = (
        pl.DataFrame(rows, schema=raw, strict=False, orient="row")
        if rows
        else pl.DataFrame(schema=raw)
    )
    casts = []
    for name, dtype in schema.items():
        if dtype == pl.Date:
            casts.append(pl.col(name).str.to_date("%Y-%m-%d", strict=False))
        elif isinstance(dtype, pl.Datetime):
            casts.append(
                # Drop any fractional seconds so "...:00.123Z" parses rather
                # than silently becoming null under strict=False.
                pl.col(name)
                .str.replace(r"\.\d+Z$", "Z")
                .str.to_datetime(
                    "%Y-%m-%dT%H:%M:%SZ", time_unit="us", time_zone="UTC", strict=False
                )
            )
    return df.with_columns(casts) if casts else df


def _standings_frame(divisions: list[dict[str, Any]]) -> pl.DataFrame:
    """Flatten `standings` into one row per team, with numeric gb and pct.

    A division leader's "-" games back becomes 0.0.
    """
    rows = [
        {
            "division": div["division"],
            "name": team["name"],
            "w": team["w"],
            "l": team["l"],
            "gb": 0.0 if team["gb"] in ("-", "—") else _float_or_none(team["gb"]),
            "pct": _float_or_none(team["pct"]),
        }
        for div in divisions
        for team in div["teams"]
    ]
    return (
        pl.DataFrame(rows, schema=_STANDINGS_SCHEMA, orient="row")
        if rows
        else pl.DataFrame(schema=_STANDINGS_SCHEMA)
    )


def _float_or_none(value: object) -> float | None:
    try:
        return float(str(value).lstrip("+"))
    except ValueError:
        return None


@overload
async def roster(team: str, *, as_frame: Literal[False] = False) -> list[dict[str, str]]: ...
@overload
async def roster(team: str, *, as_frame: Literal[True]) -> pl.DataFrame: ...
@overload
async def roster(team: str, *, as_frame: bool) -> list[dict[str, str]] | pl.DataFrame: ...
async def roster(team: str, *, as_frame: bool = False) -> list[dict[str, str]] | pl.DataFrame:
    """Active 26-man roster: [{name, pos, status}].

    Raises ValueError if the API returns no roster rows for the team.

    With `as_frame=True` the result is a Polars DataFrame with the same fields as columns.
    """
    rows = await _roster_rows(team)
    return _to_frame(rows, _ROSTER_SCHEMA) if as_frame else rows


@overload
async def injuries(team: str, *, as_frame: Literal[False] = False) -> list[dict[str, str]]: ...
@overload
async def injuries(team: str, *, as_frame: Literal[True]) -> pl.DataFrame: ...
@overload
async def injuries(team: str, *, as_frame: bool) -> list[dict[str, str]] | pl.DataFrame: ...
async def injuries(team: str, *, as_frame: bool = False) -> list[dict[str, str]] | pl.DataFrame:
    """Players currently on the IL: [{name, pos, note}].

    The legacy `rosterType=injuries` endpoint was broken silently for
    most of 2025 — it now returns the active roster. Pull the 40-man
    instead and filter on D* status codes (D7/D10/D15/D60).

    With `as_frame=True` the result is a Polars DataFrame with the same fields as columns.
    """
    rows = await _injuries_rows(team)
    return _to_frame(rows, _INJURIES_SCHEMA) if as_frame else rows


@overload
async def transactions(
    team: str, days: int = 7, *, as_frame: Literal[False] = False
) -> list[dict[str, str]]: ...
@overload
async def transactions(team: str, days: int = 7, *, as_frame: Literal[True]) -> pl.DataFrame: ...
@overload
async def transactions(
    team: str, days: int = 7, *, as_frame: bool
) -> list[dict[str, str]] | pl.DataFrame: ...
async def transactions(
    team: str, days: int = 7, *, as_frame: bool = False
) -> list[dict[str, str]] | pl.DataFrame:
    """Recent roster transactions, newest first: [{date, desc}].

    Raises ValueError if the team has no transactions in the window.

    With `as_frame=True` the result is a Polars DataFrame with the same fields as columns
    (dates as `pl.Date`).
    """
    rows = await _transactions_rows(team, days)
    return _to_frame(rows, _TRANSACTIONS_SCHEMA) if as_frame else rows


@overload
async def live_scores(team: str, *, as_frame: Literal[False] = False) -> list[dict[str, Any]]: ...
@overload
async def live_scores(team: str, *, as_frame: Literal[True]) -> pl.DataFrame: ...
@overload
async def live_scores(team: str, *, as_frame: bool) -> list[dict[str, Any]] | pl.DataFrame: ...
async def live_scores(team: str, *, as_frame: bool = False) -> list[dict[str, Any]] | pl.DataFrame:
    """Today's games for a team with linescore details.

    Raises ValueError if the team has no game today (e.g. an off day).

    With `as_frame=True` the result is a Polars DataFrame with the same fields as columns
    (start times as UTC `pl.Datetime`).
    """
    rows = await _live_scores_rows(team)
    return _to_frame(rows, _LIVE_SCORES_SCHEMA) if as_frame else rows


@overload
async def recent_results(
    team: str, n: int = 10, lookback_days: int = 30, *, as_frame: Literal[False] = False
) -> list[dict[str, Any]]: ...
@overload
async def recent_results(
    team: str, n: int = 10, lookback_days: int = 30, *, as_frame: Literal[True]
) -> pl.DataFrame: ...
@overload
async def recent_results(
    team: str, n: int = 10, lookback_days: int = 30, *, as_frame: bool
) -> list[dict[str, Any]] | pl.DataFrame: ...
async def recent_results(
    team: str, n: int = 10, lookback_days: int = 30, *, as_frame: bool = False
) -> list[dict[str, Any]] | pl.DataFrame:
    """Last N completed regular-season games, oldest -> newest.

    `result` is "W"/"L"/"P" — P covers postponed/suspended (kept so the
    caller can render them as a neutral marker rather than dropping).

    With `as_frame=True` the result is a Polars DataFrame with the same fields as columns
    (dates as `pl.Date`).
    """
    rows = await _recent_results_rows(team, n, lookback_days)
    return _to_frame(rows, _RECENT_RESULTS_SCHEMA) if as_frame else rows


@overload
async def schedule(
    team: str, year: int, game_type: str = "R", *, as_frame: Literal[False] = False
) -> list[dict[str, Any]]: ...
@overload
async def schedule(
    team: str, year: int, game_type: str = "R", *, as_frame: Literal[True]
) -> pl.DataFrame: ...
@overload
async def schedule(
    team: str, year: int, game_type: str = "R", *, as_frame: bool
) -> list[dict[str, Any]] | pl.DataFrame: ...
async def schedule(
    team: str, year: int, game_type: str = "R", *, as_frame: bool = False
) -> list[dict[str, Any]] | pl.DataFrame:
    """A team's full-season schedule with results and a running record.

    Games come back in play order (doubleheaders by start time). Each row:

    - `date`, `start_time` (UTC ISO timestamp), `game_pk`
    - `is_home`, `opponent` (canonical abbreviation, or the team name when
      the id is unknown)
    - `status`: "W"/"L" for final games, "P" for postponed or suspended,
      "S" for games not yet played
    - `score`: "ours-theirs" for final games, otherwise ""
    - `record`: the team's "W-L" after that game (carried forward over
      postponed and scheduled rows)

    `game_type` is the MLB Stats API code: "R" regular season (default),
    "S" spring training, "P" postseason.

    Raises ValueError if the API returns no games (e.g. a future season
    whose schedule hasn't been published).

    With `as_frame=True` the result is a Polars DataFrame with the same fields as columns
    (dates as `pl.Date`, start times as UTC `pl.Datetime`).
    """
    rows = await _schedule_rows(team, year, game_type)
    return _to_frame(rows, _SCHEDULE_SCHEMA) if as_frame else rows


@overload
async def players(season: int, *, as_frame: Literal[False] = False) -> list[dict[str, Any]]: ...
@overload
async def players(season: int, *, as_frame: Literal[True]) -> pl.DataFrame: ...
@overload
async def players(season: int, *, as_frame: bool) -> list[dict[str, Any]] | pl.DataFrame: ...
async def players(season: int, *, as_frame: bool = False) -> list[dict[str, Any]] | pl.DataFrame:
    """Full MLB player roster for a season: [{id, first, last, team, position}].

    With `as_frame=True` the result is a Polars DataFrame with the same fields as columns.
    """
    rows = await _players_rows(season)
    return _to_frame(rows, _PLAYERS_SCHEMA) if as_frame else rows


@overload
async def players_multi_season(
    seasons: list[int], *, as_frame: Literal[False] = False
) -> list[dict[str, Any]]: ...
@overload
async def players_multi_season(seasons: list[int], *, as_frame: Literal[True]) -> pl.DataFrame: ...
@overload
async def players_multi_season(
    seasons: list[int], *, as_frame: bool
) -> list[dict[str, Any]] | pl.DataFrame: ...
async def players_multi_season(
    seasons: list[int], *, as_frame: bool = False
) -> list[dict[str, Any]] | pl.DataFrame:
    """Fetch players for multiple seasons concurrently; log per-season failures.

    Results keep the order of `seasons`; a failed season contributes nothing.

    With `as_frame=True` the result is a Polars DataFrame with the same fields as columns.
    """
    rows = await _players_multi_season_rows(seasons)
    return _to_frame(rows, _PLAYERS_SCHEMA) if as_frame else rows


@overload
async def standings(year: int, *, as_frame: Literal[False] = False) -> list[dict[str, Any]]: ...
@overload
async def standings(year: int, *, as_frame: Literal[True]) -> pl.DataFrame: ...
@overload
async def standings(year: int, *, as_frame: bool) -> list[dict[str, Any]] | pl.DataFrame: ...
async def standings(year: int, *, as_frame: bool = False) -> list[dict[str, Any]] | pl.DataFrame:
    """MLB division standings: list of {division, teams: [{name, w, l, gb, pct}]}.

    Raises ValueError if the API has no standings records for the year.

    With `as_frame=True` the result is a flat Polars DataFrame, one row per team:
    `division`, `name`, `w`, `l`, `gb` (float, 0.0 for a division leader) and `pct` (float).
    """
    rows = await _standings_rows(year)
    return _standings_frame(rows) if as_frame else rows
