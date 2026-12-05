"""SQLite 存储底座（ADR-0001、说明书 §9.2、§11 #1/#12）。

并发策略（说明书组 B 裁决 B1）：
- ``journal_mode=WAL`` + ``busy_timeout=5000`` + ``synchronous=NORMAL``；
- 所有写事务用 ``BEGIN IMMEDIATE``，避免读事务升级写事务时的死锁；
- ``linked_memory_ids`` 的追加与 ``mention_count`` 的自增在 **单条 SQL** 内完成
  （``json_insert(..., '$[#]', ?)`` + ``mention_count = mention_count + 1``），
  不做先读后写，因此不需要应用层 per-entity 锁；
- ``database is locked`` 有界重试 3 次后抛 StorageUnavailableError。

向量索引：``sqlite-vec`` 可用时维护 ``vec_memories`` / ``vec_entities`` 虚拟表，
扩展不可用时降级为应用层余弦（``ams.storage.vectors``）。
主表的 ``vector`` BLOB 列始终写入，是向量索引的重建来源。

迁移与回滚：``migrations/*.sql`` 前向、``migrations_down/*.sql`` 反向，两侧都用
``PRAGMA user_version`` 计序，因此回滚只是把版本号改小，不需要第二套版本表。
"""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from importlib import resources
from pathlib import Path
from typing import Any, Iterator, Sequence

from ams.config import Config
from ams.errors import SchemaValidationError, StorageUnavailableError

_LOCKED_MARKERS = ("database is locked", "database table is locked", "busy")

MIGRATIONS_DIR = "migrations"
DOWN_MIGRATIONS_DIR = "migrations_down"


class Database:
    """单个 SQLite 数据库文件的连接与迁移管理。"""

    def __init__(self, config: Config, *, max_retries: int = 3, retry_backoff_s: float = 0.05) -> None:
        self.config = config
        self.path = str(config.db_path)
        self._max_retries = max_retries
        self._retry_backoff_s = retry_backoff_s
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self.vec_enabled = False
        self.vector_index_rebuilt = False

    # ---------------------------------------------------------------- 连接

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise StorageUnavailableError("数据库尚未连接，请先调用 open()")
        return self._conn

    def open(self) -> "Database":
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            self.path,
            isolation_level=None,  # 手动管理事务
            check_same_thread=False,
            timeout=5.0,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA foreign_keys = ON")
        self._conn = conn
        self._load_vector_extension()
        self.migrate()
        if self.vec_enabled:
            self.ensure_vector_tables()
        return self

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "Database":
        return self.open()

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _load_vector_extension(self) -> None:
        try:
            import sqlite_vec  # type: ignore[import-not-found]
        except ImportError:
            self.vec_enabled = False
            return
        try:
            self.conn.enable_load_extension(True)
            sqlite_vec.load(self.conn)
        except (sqlite3.Error, AttributeError):
            self.vec_enabled = False
        else:
            self.vec_enabled = True
        finally:
            try:
                self.conn.enable_load_extension(False)
            except sqlite3.Error:
                pass

    # ---------------------------------------------------------------- 事务

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """``BEGIN IMMEDIATE`` 写事务；异常时回滚。"""
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            else:
                self.conn.execute("COMMIT")

    @staticmethod
    def _is_locked(exc: sqlite3.Error) -> bool:
        message = str(exc).lower()
        return any(marker in message for marker in _LOCKED_MARKERS)

    def write(self, sql: str, params: Sequence[Any] = ()) -> int:
        """单语句写入，自带 BEGIN IMMEDIATE 与锁定重试。返回受影响行数。

        约束冲突（IntegrityError）不是存储故障，映射为 SchemaValidationError，
        调用方据此走业务分支（例如 hash 重复即跳过写入）。
        """
        last_error: sqlite3.Error | None = None
        for attempt in range(self._max_retries):
            try:
                with self.transaction() as conn:
                    cursor = conn.execute(sql, params)
                    return cursor.rowcount
            except sqlite3.IntegrityError as exc:
                raise SchemaValidationError(
                    "SQLite 约束冲突", sql=sql, params=list(params), error=str(exc)
                ) from exc
            except sqlite3.Error as exc:
                if not self._is_locked(exc):
                    raise StorageUnavailableError(
                        "SQLite 写入失败", sql=sql, error=str(exc)
                    ) from exc
                last_error = exc
                time.sleep(self._retry_backoff_s * (attempt + 1))
        raise StorageUnavailableError(
            "SQLite 持续锁定，重试耗尽", sql=sql, error=str(last_error)
        )

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def scalar(self, sql: str, params: Sequence[Any] = ()) -> Any:
        row = self.query_one(sql, params)
        return None if row is None else row[0]

    # ---------------------------------------------------------------- 迁移

    def schema_version(self) -> int:
        """当前 schema 版本（``PRAGMA user_version``，与迁移文件序号一一对应）。"""
        return int(self.scalar("PRAGMA user_version") or 0)

    def migrate(self) -> None:
        """按文件名顺序应用 ``migrations/*.sql``，用 ``PRAGMA user_version`` 记录进度。

        ``executescript`` 会先隐式提交，因此不能包在显式事务里；
        脚本自身用 ``IF NOT EXISTS`` 保证可重入。
        """
        applied = self.schema_version()
        with self._lock:
            for version, script in sorted(_migration_scripts().items()):
                if version <= applied:
                    continue
                self.conn.executescript(script)
                self.conn.execute(f"PRAGMA user_version = {version}")

    def rollback(self, target_version: int) -> int:
        """按倒序应用 ``migrations_down/*.sql``，把 schema 回退到 ``target_version``。

        只回退**有 down 脚本**的版本：缺脚本直接报错，不猜"大概能删"。
        版本号只靠 ``PRAGMA user_version`` 改小，不引入第二套版本表或迁移框架。
        """
        current = self.schema_version()
        if target_version < 0 or target_version > current:
            raise SchemaValidationError(
                "回滚目标版本越界", target=target_version, current=current
            )
        down_scripts = _migration_scripts(dirname=DOWN_MIGRATIONS_DIR)
        # 先校验全部 down 脚本齐备再动手：半途失败会把 schema 停在"回滚了一半"的版本上，
        # 比拒绝回滚危险得多。
        missing = [
            version
            for version in range(current, target_version, -1)
            if version not in down_scripts
        ]
        if missing:
            raise SchemaValidationError("缺少 down 迁移脚本，拒绝回滚", versions=missing)
        with self._lock:
            for version in range(current, target_version, -1):
                self.conn.executescript(down_scripts[version])
                self.conn.execute(f"PRAGMA user_version = {version - 1}")
        return self.schema_version()

    # ---------------------------------------------------------------- 向量索引

    def ensure_vector_tables(self) -> None:
        """建/校验 sqlite-vec 索引表。

        - ``tenant_id`` 作 **partition key**：vec0 的 KNN 只允许按分区键过滤（实测 0.1.9
          对普通 aux 列直接报 "illegal WHERE constraint"），正好对应 §4.5.6 的
          "租户硬隔离必须落到查询层"；
        - ``distance_metric=cosine``：distance 即 ``1 - 余弦``，与降级路径口径一致；
        - 维度或表结构变化时重建空表并置 ``vector_index_rebuilt``，由
          ``ams.storage.vec_index.rebuild`` 回填。
        """
        dim = self.config.embedding_dim
        stored = self.scalar("SELECT value FROM schema_meta WHERE key = 'vec_dim'")
        if stored is not None and int(stored) != dim:
            self.vector_index_rebuilt = True

        for table, key in (("vec_memories", "memory_id"), ("vec_entities", "entity_id")):
            row = self.conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = ?", (table,)
            ).fetchone()
            existing_sql = (row["sql"] or "") if row is not None else ""
            if existing_sql and (
                "PARTITION KEY" not in existing_sql or f"FLOAT[{dim}]" not in existing_sql
            ):
                self.conn.execute(f"DROP TABLE IF EXISTS {table}")
                self.vector_index_rebuilt = True
            self.conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS {table} USING vec0("
                f"{key} TEXT PRIMARY KEY, embedding FLOAT[{dim}] distance_metric=cosine, "
                "tenant_id TEXT PARTITION KEY)"
            )

        self.write(
            "INSERT INTO schema_meta(key, value) VALUES ('vec_dim', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(dim),),
        )


def row_field(row: Any, name: str, default: Any = None) -> Any:
    """读 ``sqlite3.Row`` 的一列，列不存在时返回默认值。

    迁移新增的列对"迁移前的行快照"（只含旧列的结果集）不存在，
    这样老数据依然能被读成记录，而不是抛 ``IndexError``。
    """
    try:
        return row[name]
    except (IndexError, KeyError):
        return default


def _migration_scripts(dirname: str = MIGRATIONS_DIR) -> dict[int, str]:
    """按文件名序号读取迁移脚本：``002_forgetting.sql`` → ``{2: sql}``。

    用**文件名前缀**而不是数组下标对齐 up / down 两侧：down 目录允许缺早期版本的
    回滚脚本（老版本没写），下标对齐会把缺脚本错配成"回滚了别的版本"。
    """
    base = resources.files("ams.storage").joinpath(dirname)
    if not base.is_dir():
        return {}
    scripts: dict[int, str] = {}
    for entry in sorted(base.iterdir(), key=lambda item: item.name):
        if not entry.name.endswith(".sql"):
            continue
        prefix = entry.name.split("_", 1)[0]
        if not prefix.isdigit():
            raise SchemaValidationError("迁移脚本缺少序号前缀", file=entry.name)
        version = int(prefix)
        if version in scripts:
            raise SchemaValidationError("迁移脚本序号重复", file=entry.name, version=version)
        scripts[version] = entry.read_text(encoding="utf-8")
    return scripts
