"""时间戳（ADR-0001 I5：统一 UTC ISO8601，秒级，带 Z 后缀）。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

_ISO_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime(_ISO_FORMAT)


def utc_now_iso() -> str:
    return to_iso(utc_now())


def plus_days_iso(days: int) -> str:
    return to_iso(utc_now() + timedelta(days=days))
