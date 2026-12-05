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


def parse_iso(text: str) -> datetime:
    """解析 ``2026-12-05T10:00:00Z``；格式不符抛 ``ValueError``。"""
    return datetime.strptime(text, _ISO_FORMAT).replace(tzinfo=timezone.utc)


def add_days_iso(moment_iso: str, days: int) -> str:
    """在给定时刻上加天数，返回同一格式的文本（保留期计算用）。

    与 ``to_iso`` 一致按秒截断：保留期一律以秒级文本比较，不引入毫秒差异。
    """
    return to_iso(parse_iso(moment_iso) + timedelta(days=days))
