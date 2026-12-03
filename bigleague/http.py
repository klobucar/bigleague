"""Shared async HTTP client + retry helpers used by savant.py and mlb.py.

A single `httpx.AsyncClient` is reused across the process; closing or
recreating it per request would defeat HTTP/2 connection reuse and cost
several hundred ms per call. The client is created lazily so importing
this module from a non-async context is free.

`SAVANT_SEMAPHORE` caps concurrent Savant fetches at 5 — Savant 429s
above that on the bare CSV endpoint, and we'd rather slow ourselves
down than get banned.

Retries back off exponentially with jitter, so the five concurrent chunks
of a big `statcast()` pull that all get throttled at once don't come back
in lockstep and get throttled again. A 429 or 5xx that carries a
`Retry-After` header waits at least as long as the server asks, plus up to
25% spread so those chunks still don't return together (capped at
`MAX_RETRY_AFTER` seconds).
"""

from __future__ import annotations

import asyncio
import contextlib
import random
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

_client: httpx.AsyncClient | None = None
_client_loop: asyncio.AbstractEventLoop | None = None
SAVANT_SEMAPHORE = asyncio.Semaphore(5)

_MLB_BASE = "https://statsapi.mlb.com/api/v1"

_ATTEMPTS = 3
_SAVANT_BASE_DELAY = 0.75
_MLB_BASE_DELAY = 0.5
# Upper bound on a server-requested Retry-After wait. A misbehaving header
# ("retry in an hour") shouldn't hang a call for that long.
MAX_RETRY_AFTER = 60.0


async def get_client() -> httpx.AsyncClient:
    """Return the shared client, recreating it if its event loop changed.

    A cached client's pooled connections are bound to the loop it was
    created on; reusing it across `asyncio.run(...)` calls raises
    `RuntimeError: Event loop is closed` (which the retry helpers don't
    catch). If the stored loop isn't the current running loop — or the
    client is closed — discard it and start fresh.
    """
    global _client, _client_loop
    loop = asyncio.get_running_loop()
    if _client is not None and (_client.is_closed or _client_loop is not loop):
        old, old_loop = _client, _client_loop
        _client = None
        _client_loop = None
        if not old.is_closed and old_loop is not None and not old_loop.is_closed():
            # Best-effort close on the loop that owns the connections; if
            # that loop is gone we just drop the reference.
            with contextlib.suppress(RuntimeError):
                asyncio.run_coroutine_threadsafe(old.aclose(), old_loop)
    if _client is None:
        _client = httpx.AsyncClient(
            # Savant, the MLB Stats API and GitHub raw (the Chadwick register)
            # all speak HTTP/2, so concurrent chunk fetches multiplex over one
            # connection per host instead of opening one each. Needs `h2`
            # (the httpx[http2] extra); servers without it fall back to 1.1.
            http2=True,
            timeout=30.0,
            headers={"User-Agent": _BROWSER_UA},
        )
        _client_loop = loop
    return _client


async def close_client() -> None:
    """Close the shared client. Safe to call multiple times."""
    global _client, _client_loop
    if _client is not None and not _client.is_closed:
        # A client bound to a loop that no longer exists can't be closed
        # cleanly — suppress and drop the reference.
        with contextlib.suppress(RuntimeError):
            await _client.aclose()
    _client = None
    _client_loop = None


def _jitter_factor() -> float:
    """A multiplier in [0.5, 1.5) that spreads retries out. Patched in tests."""
    return 0.5 + random.random()  # noqa: S311 (timing jitter, not crypto)


def _retry_after_spread() -> float:
    """Extra fraction in [0, 0.25) added to a server-requested wait. Patched in tests.

    Only ever lengthens the wait, so we never come back before the server
    asked, but concurrent callers given the same `Retry-After` don't retry in
    lockstep.
    """
    return random.random() * 0.25  # noqa: S311 (timing jitter, not crypto)


def _retry_after(resp: httpx.Response | None) -> float | None:
    """Seconds the server asked us to wait, from `Retry-After`, or None.

    The header is either a number of seconds or an HTTP date. Unparseable or
    negative values are ignored; the wait is capped at MAX_RETRY_AFTER.
    """
    if resp is None:
        return None
    raw = resp.headers.get("Retry-After")
    if not raw:
        return None
    raw = raw.strip()
    try:
        seconds = float(raw)
    except ValueError:
        try:
            when = parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = (when - datetime.now(UTC)).total_seconds()
    if seconds != seconds or seconds < 0:  # NaN or in the past
        return None
    return min(seconds, MAX_RETRY_AFTER)


def _backoff(attempt: int, base: float, resp: httpx.Response | None = None) -> float:
    """How long to sleep before retry number `attempt + 1`.

    A usable `Retry-After` wins over the exponential schedule. It is floored
    at half the base delay, so a `Retry-After: 0` (or a date already past by
    the time we read it) can't burn every attempt in a few milliseconds.
    """
    asked = _retry_after(resp)
    if asked is not None:
        wait = max(asked, base * 0.5) * (1 + _retry_after_spread())
        return min(wait, MAX_RETRY_AFTER)
    return base * (2**attempt) * _jitter_factor()


async def _get_with_retry(
    url: str,
    params: dict[str, Any] | None,
    base_delay: float,
) -> httpx.Response:
    """GET with retries on 429, 5xx and transport errors.

    Other 4xx responses raise immediately (via raise_for_status). The final
    attempt's error, or its non-2xx status, propagates.
    """
    client = await get_client()
    for attempt in range(_ATTEMPTS):
        last_try = attempt == _ATTEMPTS - 1
        try:
            resp = await client.get(url, params=params)
        except httpx.TransportError:
            if last_try:
                raise
            await asyncio.sleep(_backoff(attempt, base_delay))
            continue
        if (resp.status_code == 429 or resp.status_code >= 500) and not last_try:
            await asyncio.sleep(_backoff(attempt, base_delay, resp))
            continue
        resp.raise_for_status()
        return resp
    raise RuntimeError("unreachable")


async def savant_get(url: str, params: dict[str, Any]) -> httpx.Response:
    """GET against baseballsavant.mlb.com with semaphore + retries.

    Retries 429 and 5xx with jittered exponential backoff (3 attempts
    total), honoring `Retry-After`. Transport errors retry too. 4xx (other
    than 429) bubbles up. The semaphore is held across the backoff, so a
    throttled Savant slows every caller, which is what it is asking for.
    """
    async with SAVANT_SEMAPHORE:
        return await _get_with_retry(url, params, _SAVANT_BASE_DELAY)


async def mlb_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """GET a /api/v1 path on statsapi.mlb.com and return parsed JSON.

    Retries 429, 5xx and TransportError with jittered exponential backoff,
    honoring `Retry-After`.
    """
    resp = await _get_with_retry(f"{_MLB_BASE}{path}", params, _MLB_BASE_DELAY)
    data: dict[str, Any] = resp.json()
    return data
