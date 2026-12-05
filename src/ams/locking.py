"""文件锁（说明书 §6.7：同一 Skill 的并发更新用文件锁串行化）。

实现取 ``{skill_dir}/.lock`` 的独占创建（``O_CREAT|O_EXCL``），拿不到就有界重试；
若锁文件存在时间超过 ``stale_after_s``，视为上一个进程崩溃遗留并回收。

为什么不用数据库锁：更新流程跨"读文件 → 调 LLM → 写文件"，一旦在等 LLM 时持有
SQLite 写事务会把整个库堵住；文件锁只锁住这一个 Skill 目录。
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

LOCK_NAME = ".lock"


class LockTimeout(RuntimeError):
    """在超时时间内没能拿到文件锁。"""


@contextmanager
def skill_lock(
    directory: Path,
    *,
    timeout_s: float = 5.0,
    poll_s: float = 0.02,
    stale_after_s: float = 60.0,
) -> Iterator[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / LOCK_NAME
    deadline = time.monotonic() + timeout_s

    while True:
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if _is_stale(lock_path, stale_after_s):
                _safe_unlink(lock_path)
                continue
            if time.monotonic() >= deadline:
                raise LockTimeout(f"等待文件锁超时：{lock_path}")
            time.sleep(poll_s)
            continue
        os.write(descriptor, str(os.getpid()).encode("ascii"))
        os.close(descriptor)
        break

    try:
        yield lock_path
    finally:
        _safe_unlink(lock_path)


def _is_stale(path: Path, stale_after_s: float) -> bool:
    try:
        return (time.time() - path.stat().st_mtime) > stale_after_s
    except OSError:
        return False


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass
