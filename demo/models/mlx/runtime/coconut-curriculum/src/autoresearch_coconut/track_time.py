"""Shared track-local time utilities.

The Coconut curriculum track now uses Asia/Makassar as its primary civil time
for human-facing run ids, logs, and automation metadata. UTC is still emitted
as a shadow timestamp where useful for interchange and duration math.
"""

from __future__ import annotations

from datetime import UTC, datetime
import os
from zoneinfo import ZoneInfo

TRACK_TIMEZONE_NAME = os.environ.get("COCONUT_TRACK_TIMEZONE", "Asia/Makassar")
TRACK_TIMEZONE_LABEL = os.environ.get("COCONUT_TRACK_TIMEZONE_LABEL", "WITA")
TRACK_TIMEZONE = ZoneInfo(TRACK_TIMEZONE_NAME)


def _ensure_aware(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=TRACK_TIMEZONE)
    return dt


def utc_now() -> datetime:
    return datetime.now(UTC)


def local_now() -> datetime:
    return datetime.now(TRACK_TIMEZONE)


def parse_track_timestamp(value: str) -> datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include a timezone designator")
    return parsed


def utc_timestamp(dt: datetime | None = None) -> str:
    current = _ensure_aware(dt or utc_now())
    return current.astimezone(UTC).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def local_timestamp(dt: datetime | None = None) -> str:
    current = _ensure_aware(dt or local_now())
    return current.astimezone(TRACK_TIMEZONE).replace(microsecond=0).isoformat()


def default_run_id(dt: datetime | None = None) -> str:
    current = _ensure_aware(dt or local_now())
    return current.astimezone(TRACK_TIMEZONE).strftime(
        f"%Y%m%dT%H%M%S{TRACK_TIMEZONE_LABEL}"
    )


__all__ = [
    "TRACK_TIMEZONE",
    "TRACK_TIMEZONE_LABEL",
    "TRACK_TIMEZONE_NAME",
    "default_run_id",
    "local_now",
    "local_timestamp",
    "parse_track_timestamp",
    "utc_now",
    "utc_timestamp",
]
