"""异步待办队列（说明书 §10.1、组 A 裁决 A2、§6.8）。

``task_queue`` 表承载所有"标了异步执行"的接口。三条硬规则：

1. **完成即物理删除**——待办队列不是审计历史，不违反 §1.2；
2. 进程重启时 ``replay()`` 把 ``running`` 打回 ``queued``（上一进程没做完的活继续做）；
3. 失败按指数退避重排，连续失败超过上限后由 ``purge_exhausted`` 清理并交给调用方记录，
   不无限堆积、也不静默丢失（ADR I22）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Mapping

from ams.clock import to_iso, utc_now, utc_now_iso
from ams.storage.db import Database

MAX_ATTEMPTS = 5


@dataclass(frozen=True, slots=True)
class Task:
    id: int
    task_type: str
    payload: dict[str, Any]
    attempts: int
    created_at: str
    last_error: str | None = None


class TaskQueue:
    def __init__(self, db: Database, max_attempts: int = MAX_ATTEMPTS) -> None:
        self.db = db
        self.max_attempts = max_attempts

    # ------------------------------------------------------------ 入队

    def enqueue(
        self,
        task_type: str,
        payload: Mapping[str, Any],
        *,
        run_after: str | None = None,
    ) -> int:
        with self.db.transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO task_queue (task_type, payload, run_after, created_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    task_type,
                    json.dumps(dict(payload), ensure_ascii=False),
                    run_after,
                    utc_now_iso(),
                ),
            )
            return int(cursor.lastrowid or 0)

    # ------------------------------------------------------------ 领取

    def claim(self, limit: int = 1) -> list[Task]:
        """取待办任务并置 running；同一事务内完成，避免两个 worker 抢同一条。"""
        if limit <= 0:
            return []
        now = utc_now_iso()
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT id FROM task_queue WHERE status = 'queued' "
                "AND (run_after IS NULL OR run_after <= ?) ORDER BY id LIMIT ?",
                (now, limit),
            ).fetchall()
            ids = [int(row["id"]) for row in rows]
            if not ids:
                return []
            placeholders = ", ".join("?" for _ in ids)
            conn.execute(
                f"UPDATE task_queue SET status = 'running', attempts = attempts + 1 "
                f"WHERE id IN ({placeholders})",
                tuple(ids),
            )
            claimed = conn.execute(
                f"SELECT * FROM task_queue WHERE id IN ({placeholders}) ORDER BY id", tuple(ids)
            ).fetchall()
        return [
            Task(
                id=int(row["id"]),
                task_type=row["task_type"],
                payload=json.loads(row["payload"] or "{}"),
                attempts=int(row["attempts"]),
                created_at=row["created_at"],
                last_error=row["last_error"],
            )
            for row in claimed
        ]

    # ------------------------------------------------------------ 结束 / 重排

    def complete(self, task_id: int) -> None:
        self.db.write("DELETE FROM task_queue WHERE id = ?", (task_id,))

    def fail(self, task_id: int, error: str, *, retry_after_s: int = 60) -> bool:
        """退回 queued 并设置下次可见时间；超过重试上限则留在 running 等清理。"""
        row = self.db.query_one("SELECT attempts FROM task_queue WHERE id = ?", (task_id,))
        if row is None:
            return False
        attempts = int(row["attempts"])
        if attempts >= self.max_attempts:
            self.db.write(
                "UPDATE task_queue SET last_error = ? WHERE id = ?", (error, task_id)
            )
            return False
        run_after = to_iso(utc_now().replace(microsecond=0) + timedelta(seconds=retry_after_s))
        self.db.write(
            "UPDATE task_queue SET status = 'queued', last_error = ?, run_after = ? WHERE id = ?",
            (error, run_after, task_id),
        )
        return True

    def purge_exhausted(self) -> list[Task]:
        """清理超过重试上限的任务，返回被清理记录供调用方写日志。"""
        rows = self.db.query(
            "SELECT * FROM task_queue WHERE status != 'queued' AND attempts >= ? ORDER BY id",
            (self.max_attempts,),
        )
        purged = [
            Task(
                id=int(row["id"]),
                task_type=row["task_type"],
                payload=json.loads(row["payload"] or "{}"),
                attempts=int(row["attempts"]),
                created_at=row["created_at"],
                last_error=row["last_error"],
            )
            for row in rows
        ]
        for task in purged:
            self.complete(task.id)
        return purged

    # ------------------------------------------------------------ 重启恢复

    def replay(self) -> int:
        """把上一进程遗留的 running 任务打回 queued（A2）。"""
        with self.db.transaction() as conn:
            cursor = conn.execute(
                "UPDATE task_queue SET status = 'queued', run_after = NULL WHERE status = 'running'"
            )
            return int(cursor.rowcount or 0)

    def pending_count(self, task_type: str | None = None) -> int:
        """待办任务数；给 ``task_type`` 时只数该类（用于入队的自我限流）。"""
        if task_type is None:
            return int(self.db.scalar("SELECT count(*) FROM task_queue WHERE status = 'queued'") or 0)
        return int(
            self.db.scalar(
                "SELECT count(*) FROM task_queue WHERE status = 'queued' AND task_type = ?",
                (task_type,),
            )
            or 0
        )

    def depth(self) -> dict[str, int]:
        rows = self.db.query("SELECT status, count(*) AS total FROM task_queue GROUP BY status")
        return {row["status"]: int(row["total"]) for row in rows}
