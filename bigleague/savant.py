"""Async Baseball Savant fetchers — Statcast pitch data + leaderboards.

Pitch-level fetchers split the request into 7-day chunks, run them
concurrently under a 5-permit semaphore (Savant's effective rate
limit), and cache each chunk to parquet. Chunks whose end_date >= today
are NOT cached — they would be served stale until the chunk fully
ages into the past.

Leaderboard endpoints are JSON-ish CSV one-shots; no chunking, no cache.
"""

from __future__ import annotations

import asyncio
import hashlib
import operator
import re
from datetime import date, timedelta
from io import BytesIO
from typing import Literal

import polars as pl

from bigleague.cache import cache
from bigleague.http import savant_get
from bigleague.schema import STATCAST_SCHEMA

_SAVANT_BASE = "https://baseballsavant.mlb.com"
_STATCAST_CSV = f"{_SAVANT_BASE}/statcast_search/csv"
_CHUNK_DAYS = 7

# Map common user-typed abbreviations onto the codes Savant actually uses.
# Savant's team filters are case-insensitive but NOT alias-tolerant for these:
# querying "CHW"/"KCR"/"SDP"/"SFG"/"TBR"/"WSN"/"WAS" returns an empty frame,
# so they must be rewritten to Savant's form. Shared with bigleague.abs, which
# matches the same scheme on its leaderboard team_abbr column.
_TEAM_TO_SAVANT: dict[str, str] = {
    "ARI": "AZ",
    "OAK": "ATH",
    "KCR": "KC",
    "SDP": "SD",
    "SFG": "SF",
    "TBR": "TB",
    "CHW": "CWS",
    "WSN": "WSH",
    "WAS": "WSH",
}


# Shape of a plausible team code. Deliberately NOT a closed allowlist of
# current teams (codes get added/renamed — OAK→ATH), but tight enough that
# the result is safe to embed in a cache filename: unknown values used to
# pass through verbatim, so team="../../tmp/pwn" became a path that escaped
# the cache dir.
_TEAM_CODE_RE = re.compile(r"[A-Z]{2,5}")


def normalize_team(abbr: str) -> str:
    """Normalize a user-typed team abbreviation to the form Savant uses.

    Raises ValueError if the result doesn't look like a team code
    (2-5 ASCII uppercase letters).
    """
    up = abbr.strip().upper()
    code = _TEAM_TO_SAVANT.get(up, up)
    if not _TEAM_CODE_RE.fullmatch(code):
        msg = f"invalid team abbreviation: {abbr!r} (expected 2-5 letters, e.g. 'NYY')"
        raise ValueError(msg)
    return code


# ---------------------------------------------------------------------------
# Pitch-level (chunked + cached + concurrent)
# ---------------------------------------------------------------------------


def _chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Split [start, end] into inclusive 7-day windows."""
    out: list[tuple[date, date]] = []
    cur = start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=_CHUNK_DAYS - 1), end)
        out.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return out


def _player_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Adaptive chunks for single-player queries.

    The historical portion splits on calendar-year boundaries (Jan 1 -
    Dec 31, clipped to [start, end]): a full player-season is ~3k rows,
    so each year-chunk stays comfortably under Savant's ~25k row cap.
    One fat multi-year request would be silently truncated at the cap —
    and then cached, making the data loss sticky. Year boundaries are
    also stable, so historical chunks stay cache-friendly. The right
    edge — anything from today onward — splits off as its own chunk so
    the existing right-edge cache guard keeps it from being persisted.
    """
    today = date.today()
    out: list[tuple[date, date]] = []
    hist_end = min(end, today - timedelta(days=1))
    cur = start
    while cur <= hist_end:
        chunk_end = min(date(cur.year, 12, 31), hist_end)
        out.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    if end >= today:
        out.append((max(start, today), end))
    return out


# Schema fingerprint baked into every cache key. Constraint: schema
# evolution must never mix old and new cached frames — parquet written
# under an older StatcastPitch schema breaks `pl.concat(...,
# how="vertical_relaxed")` with freshly fetched frames when columns are
# added (or silently serves frames missing the new columns). A schema
# change changes the fingerprint, so old cache files simply go stale-unused.
_SCHEMA_FINGERPRINT = hashlib.sha256("|".join(STATCAST_SCHEMA).encode()).hexdigest()[:8]


def _cache_key(prefix: str, scope: str, start: date, end: date) -> str:
    return f"{prefix}_{scope}_{start.isoformat()}_{end.isoformat()}_{_SCHEMA_FINGERPRINT}"


def _parse_csv(body: bytes) -> pl.DataFrame:
    """Parse a Savant CSV into the canonical STATCAST_SCHEMA frame.

    Empty bodies (no pitches in the window) return an empty frame with
    the full schema applied so concat downstream stays type-stable.

    No `try_parse_dates`: every known column already has an explicit dtype
    (`game_date` is `Date` in the schema), and the flag made polars attempt a
    date parse on every string column, which tripled the parse time of a
    full league chunk (~45 ms -> ~16 ms).
    """
    if not body or body.strip() in (b"", b'""'):
        return pl.DataFrame(schema=STATCAST_SCHEMA)
    try:
        return pl.read_csv(
            BytesIO(body),
            schema_overrides=STATCAST_SCHEMA,
            null_values=["", "null", "NA"],
            ignore_errors=True,
        )
    except pl.exceptions.NoDataError:
        return pl.DataFrame(schema=STATCAST_SCHEMA)


async def _fetch_chunk(params: dict[str, str], cache_key: str) -> pl.DataFrame:
    """Fetch one chunk with cache check + opportunistic write-through.

    Cache reads/writes are multi-MB sync parquet I/O — run them in a
    thread so they don't block the event loop.
    """
    cached = await asyncio.to_thread(cache.get, cache_key)
    if cached is not None:
        return cached
    resp = await savant_get(_STATCAST_CSV, params)
    # A full league chunk is ~15 MB of CSV and ~50 ms to parse; on the event
    # loop that would serialize every chunk's parse behind the others'
    # downloads. polars releases the GIL, so parses overlap in threads.
    df = await asyncio.to_thread(_parse_csv, resp.content)

    # Right-edge guard: only cache chunks that are fully historical.
    # `params` carries the chunk's end as `game_date_lt`.
    end_str = params.get("game_date_lt", "")
    try:
        chunk_end = date.fromisoformat(end_str)
    except ValueError:
        chunk_end = date.today()  # be conservative
    if chunk_end < date.today():
        await asyncio.to_thread(cache.set, cache_key, df)
    return df


async def _fetch_many(
    chunks: list[tuple[date, date]],
    base_params: dict[str, str],
    key_prefix: str,
    key_scope: str,
) -> pl.DataFrame:
    coros = []
    for start, end in chunks:
        params = {
            **base_params,
            "game_date_gt": start.isoformat(),
            "game_date_lt": end.isoformat(),
        }
        coros.append(_fetch_chunk(params, _cache_key(key_prefix, key_scope, start, end)))
    frames = await asyncio.gather(*coros)
    non_empty = [f for f in frames if f.height > 0]
    if not non_empty:
        return pl.DataFrame(schema=STATCAST_SCHEMA)
    return pl.concat(non_empty, how="vertical_relaxed")


_BASE_PARAMS: dict[str, str] = {"all": "true", "type": "details"}


async def statcast(
    start: date,
    end: date,
    team: str | None = None,
) -> pl.DataFrame:
    """League-wide pitch data for a date range. Optional team filter."""
    params = dict(_BASE_PARAMS)
    if team:
        # Savant rejects several common aliases (CHW, KCR, SDP, ...) with an
        # empty frame; normalize to its codes so statcast(..., team="CHW")
        # works. Also dedupes the cache scope across "nyy"/"NYY".
        team = normalize_team(team)
        params["team"] = team
    scope = team or "all"
    return await _fetch_many(_chunks(start, end), params, "statcast", scope)


async def statcast_batter(
    player_id: int,
    start: date,
    end: date,
) -> pl.DataFrame:
    # Savant's CSV endpoint silently ignores `player_id`; the actual batter
    # filter is `batters_lookup[]`. Sending the wrong key returns league-wide
    # data capped at ~25k rows per chunk.
    params = {
        **_BASE_PARAMS,
        "batters_lookup[]": str(player_id),
        "player_type": "batter",
    }
    return await _fetch_many(_player_chunks(start, end), params, "batter", str(player_id))


async def statcast_pitcher(
    player_id: int,
    start: date,
    end: date,
) -> pl.DataFrame:
    params = {
        **_BASE_PARAMS,
        "pitchers_lookup[]": str(player_id),
        "player_type": "pitcher",
    }
    return await _fetch_many(_player_chunks(start, end), params, "pitcher", str(player_id))


async def statcast_season(
    player_id: int,
    year: int,
    player_type: Literal["batter", "pitcher"],
) -> pl.DataFrame:
    """Convenience: full season Mar 1 - Nov 30."""
    start = date(year, 3, 1)
    end = date(year, 11, 30)
    if player_type == "pitcher":
        return await statcast_pitcher(player_id, start, end)
    return await statcast_batter(player_id, start, end)


# A game is cached once its last pitch is at least this old. A same-day or
# day-old game may still be in progress (or end after midnight UTC); waiting
# two days keeps a partial game from being cached as the final record.
_GAME_SETTLE_DAYS = 2


async def statcast_game(game_pk: int) -> pl.DataFrame:
    """Every pitch of one game, in the order thrown.

    `game_pk` is MLB's game id, as returned in the `game_pk` field of
    `schedule`, `live_scores` and Statcast frames. Rows are sorted by
    `at_bat_number` then `pitch_number` (Savant returns them newest first).
    An unknown game returns an empty frame with the full schema.

    Finished games are cached like historical Statcast chunks; a game from
    the last two days is always fetched fresh, since it may still be going.
    The check looks at the latest `game_date` in the data, so a suspended
    game that resumes more than two days later is served from the cached
    first part until the cache is cleared.

    Int-likes such as `numpy.int64` are accepted.
    """
    try:
        pk = operator.index(game_pk) if not isinstance(game_pk, bool) else None
    except TypeError:
        pk = None
    if pk is None or pk <= 0:
        raise ValueError(f"game_pk must be a positive integer, got {game_pk!r}")
    game_pk = pk
    key = f"game_{game_pk}_{_SCHEMA_FINGERPRINT}"
    cached = await asyncio.to_thread(cache.get, key)
    if cached is not None:
        return cached

    resp = await savant_get(_STATCAST_CSV, {**_BASE_PARAMS, "game_pk": str(game_pk)})
    df = await asyncio.to_thread(_parse_csv, resp.content)
    if df.is_empty():
        return df
    df = df.sort(["at_bat_number", "pitch_number"])
    last_day = df["game_date"].max()
    if isinstance(last_day, date) and last_day <= date.today() - timedelta(days=_GAME_SETTLE_DAYS):
        await asyncio.to_thread(cache.set, key, df)
    return df


# ---------------------------------------------------------------------------
# Leaderboard endpoints (CSV one-shots, no chunking, no cache)
# ---------------------------------------------------------------------------


async def _csv_leaderboard(path: str, params: dict[str, str]) -> pl.DataFrame:
    resp = await savant_get(f"{_SAVANT_BASE}{path}", params)
    if not resp.content.strip():
        return pl.DataFrame()
    return pl.read_csv(BytesIO(resp.content), infer_schema_length=2000, ignore_errors=True)


def _filter_by_player_id(df: pl.DataFrame, player_id: int) -> pl.DataFrame:
    """Filter a leaderboard frame to one player when the id column exists."""
    if df.is_empty() or "player_id" not in df.columns:
        return df
    return df.filter(pl.col("player_id") == player_id)


async def batter_percentile_ranks(player_id: int, year: int) -> pl.DataFrame:
    """Percentile ranks for a single batter.

    Savant only exposes the full leaderboard CSV; we fetch all batters and
    filter to `player_id` (empty frame if the player isn't on the board).
    """
    df = await _csv_leaderboard(
        "/leaderboard/percentile-rankings",
        {"type": "batter", "year": str(year), "csv": "true"},
    )
    return _filter_by_player_id(df, player_id)


async def pitcher_percentile_ranks(player_id: int, year: int) -> pl.DataFrame:
    """Percentile ranks for a single pitcher (filtered from leaderboard)."""
    df = await _csv_leaderboard(
        "/leaderboard/percentile-rankings",
        {"type": "pitcher", "year": str(year), "csv": "true"},
    )
    return _filter_by_player_id(df, player_id)


# Savant's pitch-code → display name, for the arsenal frame's `pitch_name`.
_PITCH_NAMES: dict[str, str] = {
    "FF": "4-Seam Fastball",
    "SI": "Sinker",
    "FC": "Cutter",
    "SL": "Slider",
    "CH": "Changeup",
    "CU": "Curveball",
    "FS": "Split-Finger",
    "KN": "Knuckleball",
    "ST": "Sweeper",
    "SV": "Slurve",
}

_ARSENAL_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "pitch_type": pl.String,
    "pitch_name": pl.String,
    "avg_speed": pl.Float64,
    "avg_spin": pl.Float64,
    "pitch_usage": pl.Float64,
}


def _to_float(value: object) -> float | None:
    """A leaderboard cell as a float; blank or unparseable cells become None.

    The `n_` board delivers its percentages as strings, with "" for pitches a
    pitcher doesn't throw, so every cell goes through here.
    """
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _player_row(df: pl.DataFrame, player_id: int) -> dict[str, object]:
    """The one row for `player_id` from a wide `pitch-arsenals` board, or {}."""
    if df.is_empty() or "pitcher" not in df.columns:
        return {}
    rows = df.filter(pl.col("pitcher") == player_id)
    return rows.row(0, named=True) if not rows.is_empty() else {}


def _arsenal_frame(
    player_id: int, speed: pl.DataFrame, spin: pl.DataFrame, usage: pl.DataFrame
) -> pl.DataFrame:
    """Reshape the three wide `pitch-arsenals` boards into one row per pitch."""
    speed_row = _player_row(speed, player_id)
    spin_row = _player_row(spin, player_id)
    usage_row = _player_row(usage, player_id)

    # Pitch codes in the order Savant lists them (ff, si, fc, sl, ...), taken
    # from the column names so a pitch Savant adds later is picked up too.
    codes = [col.removesuffix("_avg_speed") for col in speed_row if col.endswith("_avg_speed")]

    rows: list[dict[str, object]] = []
    for code in codes:
        mph = _to_float(speed_row.get(f"{code}_avg_speed"))
        rpm = _to_float(spin_row.get(f"{code}_avg_spin"))
        pct = _to_float(usage_row.get(f"n_{code}"))
        if mph is None and rpm is None and pct is None:
            continue  # a pitch this pitcher doesn't throw
        pitch = code.upper()
        rows.append(
            {
                "pitch_type": pitch,
                "pitch_name": _PITCH_NAMES.get(pitch, pitch),
                "avg_speed": mph,
                "avg_spin": rpm,
                "pitch_usage": pct,
            }
        )
    return pl.DataFrame(rows, schema=_ARSENAL_SCHEMA)


async def pitcher_pitch_arsenal(player_id: int, year: int, min_pitches: int = 10) -> pl.DataFrame:
    """One row per pitch a pitcher throws: velocity, spin and usage.

    Columns: `pitch_type` ("FF", "SL", ...), `pitch_name`, `avg_speed` (mph),
    `avg_spin` (rpm) and `pitch_usage` (percent of pitches). Rows follow
    Savant's pitch order; `stats.parse_pitch_arsenal` turns the frame into a
    usage-sorted list. The frame is empty if the pitcher isn't on the board.

    Savant publishes these on the wide `/leaderboard/pitch-arsenals` board, one
    row per pitcher, with a separate request for each measure, so the three
    are fetched concurrently and pivoted to long form here. `min_pitches`
    (default 10) is Savant's minimum pitch count; keep it low so fringe pitches
    aren't dropped.

    The run-value board this function used to read is now
    `pitcher_pitch_arsenal_stats`.
    """
    base = {"year": str(year), "min": str(min_pitches), "hand": "", "csv": "true"}
    speed, spin, usage = await asyncio.gather(
        *(
            _csv_leaderboard("/leaderboard/pitch-arsenals", {**base, "type": kind})
            for kind in ("avg_speed", "avg_spin", "n_")
        )
    )
    return _arsenal_frame(player_id, speed, spin, usage)


async def pitcher_pitch_arsenal_stats(
    player_id: int, year: int, min_pitches: int = 100
) -> pl.DataFrame:
    """Run-value stats per pitch for one pitcher (filtered from the leaderboard).

    This is Savant's `pitch-arsenal-stats` board: run value, whiff and
    strikeout rates, wOBA and the like, one row per pitch type. It has no
    velocity or spin; use `pitcher_pitch_arsenal` for those. Pitches under
    `min_pitches` (default 100) are left off the board by Savant.
    """
    df = await _csv_leaderboard(
        "/leaderboard/pitch-arsenal-stats",
        {"type": "pitcher", "year": str(year), "min": str(min_pitches), "csv": "true"},
    )
    return _filter_by_player_id(df, player_id)


async def batter_pitch_arsenal(year: int, min_pa: int = 25) -> pl.DataFrame:
    return await _csv_leaderboard(
        "/leaderboard/pitch-arsenal-stats",
        {"type": "batter", "year": str(year), "min": str(min_pa), "csv": "true"},
    )


async def batter_exit_velo(year: int, min_bbe: int = 25) -> pl.DataFrame:
    return await _csv_leaderboard(
        "/leaderboard/statcast",
        {"type": "batter", "year": str(year), "minBBE": str(min_bbe), "csv": "true"},
    )


async def pitcher_exit_velo(year: int, min_bbe: int = 25) -> pl.DataFrame:
    return await _csv_leaderboard(
        "/leaderboard/statcast",
        {"type": "pitcher", "year": str(year), "minBBE": str(min_bbe), "csv": "true"},
    )


async def batter_expected_stats(year: int, min_pa: int = 0) -> pl.DataFrame:
    return await _csv_leaderboard(
        "/leaderboard/expected_statistics",
        {"type": "batter", "year": str(year), "min": str(min_pa), "csv": "true"},
    )


async def pitcher_expected_stats(year: int, min_ip: int = 0) -> pl.DataFrame:
    return await _csv_leaderboard(
        "/leaderboard/expected_statistics",
        {"type": "pitcher", "year": str(year), "min": str(min_ip), "csv": "true"},
    )


async def sprint_speed(year: int, min_opp: int = 10) -> pl.DataFrame:
    """Sprint-speed leaderboard."""
    return await _csv_leaderboard(
        "/leaderboard/sprint_speed",
        {"year": str(year), "min_opp": str(min_opp), "csv": "true"},
    )


running_splits = sprint_speed  # deprecated alias — this always fetched sprint speed


async def pitcher_pitch_movement(year: int, min_p: int = 100) -> pl.DataFrame:
    """Horizontal/vertical movement leaderboard. Default pitch_type=FF."""
    return await _csv_leaderboard(
        "/leaderboard/pitch-movement",
        {
            "year": str(year),
            "team": "",
            "min": str(min_p),
            "pitch_type": "FF",
            "csv": "true",
        },
    )


# Bat tracking started in the second half of 2023; earlier seasons come back
# as a header-only CSV.
_BAT_TRACKING_FIRST_YEAR = 2023

# Savant's bat-tracking CSV quotes a few numeric columns ("78.76"); cast them
# so every measure is a float regardless of how a season's file quotes it.
_BAT_TRACKING_FLOAT_COLS = ("avg_bat_speed", "swing_length")


async def bat_tracking(
    year: int,
    player_type: Literal["batter", "pitcher"] = "batter",
    min_swings: int | Literal["q"] = "q",
) -> pl.DataFrame:
    """Savant's bat-tracking leaderboard: bat speed, swing length and more.

    One row per player. Columns include `player_id` (MLBAM), `name`
    ("Last, First"), `swings_competitive`, `avg_bat_speed` (mph),
    `swing_length` (ft), `hard_swing_rate`, `squared_up_per_swing`,
    `blast_per_swing`, `whiff_per_swing` and `batter_run_value`.

    With `player_type="pitcher"` the same measures describe the swings a
    pitcher allowed. `min_swings` is a minimum competitive-swing count, or
    "q" (the default) for Savant's qualified threshold.

    Bat tracking starts in 2023 (second half), so earlier years raise
    ValueError rather than returning an empty frame.
    """
    if year < _BAT_TRACKING_FIRST_YEAR:
        raise ValueError(
            f"Bat tracking data starts in {_BAT_TRACKING_FIRST_YEAR}; got year={year}."
        )
    if player_type not in ("batter", "pitcher"):
        raise ValueError(f"player_type must be 'batter' or 'pitcher', got {player_type!r}")
    if min_swings != "q" and (
        isinstance(min_swings, bool) or not isinstance(min_swings, int) or min_swings < 0
    ):
        raise ValueError(f"min_swings must be 'q' or a non-negative int, got {min_swings!r}")
    df = await _csv_leaderboard(
        "/leaderboard/bat-tracking",
        {
            "type": player_type,
            "seasonStart": str(year),
            "seasonEnd": str(year),
            "minSwings": str(min_swings),
            "csv": "true",
        },
    )
    if df.is_empty():
        return df
    if "id" in df.columns:
        df = df.rename({"id": "player_id"})
    floats = [c for c in _BAT_TRACKING_FLOAT_COLS if c in df.columns]
    return df.with_columns(pl.col(floats).cast(pl.Float64, strict=False))
