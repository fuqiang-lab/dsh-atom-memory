"""SQLite connection and forward-only migrations.

One file, no external service. Pragmas are set once per connection and are part of
the contract, not a performance afterthought:

* ``journal_mode=WAL`` — readers never block the writer, so a background reflection
  job cannot stall a query.
* ``foreign_keys=ON`` — SQLite defaults it off; without it the ON DELETE CASCADE on
  provenance would silently do nothing.
* ``busy_timeout`` — WAL still allows a single writer, so a second connection waits
  rather than failing instantly.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ams.errors import SchemaError

MIGRATIONS_DIR = Path(__file__).with_name("migrations")

PRAGMAS = (
    "PRAGMA journal_mode=WAL",
    "PRAGMA foreign_keys=ON",
    "PRAGMA busy_timeout=5000",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA temp_store=MEMORY",
)


class Database:
    """Thin wrapper over a SQLite connection with migration support."""

    def __init__(self, connection: sqlite3.Connection, path: Path) -> None:
        self.connection = connection
        self.path = path
        # Nesting depth of Database.transaction(), so an inner unit of work becomes a
        # savepoint instead of a second BEGIN. Level-3 repair runs the edge generator
        # inside one transaction precisely so readers keep seeing the old graph until
        # the swap commits (design §9 "新图原子切换"); without this the generator's own
        # record_edge calls would fail with "cannot start a transaction within a
        # transaction" and the switch would stop being atomic.
        self._depth = 0

    @classmethod
    def open(cls, path: str | Path) -> Database:
        target = Path(path)
        if target.parent and not target.parent.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(target), isolation_level=None)
        connection.row_factory = sqlite3.Row
        for pragma in PRAGMAS:
            connection.execute(pragma)
        return cls(connection, target)

    @classmethod
    def in_memory(cls) -> Database:
        connection = sqlite3.connect(":memory:", isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return cls(connection, Path(":memory:"))

    # ------------------------------------------------------------- migrations

    def migrate(self) -> list[str]:
        """Apply every pending migration in filename order. Returns applied names.

        ``executescript`` implicitly COMMITs before running, which would silently end
        an enclosing transaction. So the script and its version bump are wrapped as
        one explicit script: either both land or neither does.
        """
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        row = self.connection.execute(
            "SELECT value FROM schema_meta WHERE key = 'version'"
        ).fetchone()
        current = int(row["value"]) if row else 0

        applied: list[str] = []
        for number, script in self._pending_migrations(current):
            bump = (
                "INSERT INTO schema_meta (key, value) VALUES ('version', '%d') "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value;" % number
            )
            self.connection.executescript(f"BEGIN IMMEDIATE;\n{script}\n{bump}\nCOMMIT;")
            applied.append(script_path_name(number))
        return applied

    def _pending_migrations(self, current: int) -> Iterator[tuple[int, str]]:
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            prefix = path.name.split("_", 1)[0]
            try:
                number = int(prefix)
            except ValueError as exc:  # pragma: no cover - bad file naming
                raise SchemaError(f"migration {path.name} lacks a numeric prefix") from exc
            if number > current:
                yield number, path.read_text(encoding="utf-8")

    @property
    def version(self) -> int:
        row = self.connection.execute(
            "SELECT value FROM schema_meta WHERE key = 'version'"
        ).fetchone()
        return int(row["value"]) if row else 0

    # ----------------------------------------------------------- transactions

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """All-or-nothing unit of work, nestable.

        A change set touching facts, provenance and edges must land atomically: a
        half-applied correction would leave an invalidated fact with no replacement,
        which is exactly the dangling state the design forbids.

        Nesting uses a savepoint rather than a second ``BEGIN``. Callers are allowed to
        compose atomic operations — a full repair needs one transaction around a
        generator that writes each edge in its own — and SQLite has no nested BEGIN.
        """
        if self._depth:
            name = f"ams_sp_{self._depth}"
            self.connection.execute(f"SAVEPOINT {name}")
            self._depth += 1
            try:
                yield self.connection
            except BaseException:
                self.connection.execute(f"ROLLBACK TO {name}")
                self.connection.execute(f"RELEASE {name}")
                raise
            else:
                self.connection.execute(f"RELEASE {name}")
            finally:
                self._depth -= 1
            return

        self.connection.execute("BEGIN IMMEDIATE")
        self._depth = 1
        try:
            yield self.connection
        except BaseException:
            self.connection.execute("ROLLBACK")
            raise
        else:
            self.connection.execute("COMMIT")
        finally:
            self._depth = 0

    # ----------------------------------------------------------------- utils

    def try_load_vec_extension(self) -> bool:
        """Load sqlite-vec if present. Returns whether it is available."""
        try:
            import sqlite_vec
        except ImportError:
            return False
        try:
            self.connection.enable_load_extension(True)
            sqlite_vec.load(self.connection)
        except (AttributeError, sqlite3.OperationalError):
            return False
        finally:
            try:
                self.connection.enable_load_extension(False)
            except (AttributeError, sqlite3.OperationalError):
                pass
        return True

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def script_path_name(number: int) -> str:
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        if path.name.startswith(f"{number:04d}"):
            return path.name
    return f"{number:04d}"


def latest_version() -> int:
    """Highest migration number on disk.

    Derived from the files rather than hardcoded, so adding a migration cannot leave a
    stale expectation behind in a test.
    """
    numbers = []
    for path in MIGRATIONS_DIR.glob("*.sql"):
        prefix = path.name.split("_", 1)[0]
        if prefix.isdigit():
            numbers.append(int(prefix))
    return max(numbers, default=0)


LATEST_VERSION = latest_version()


def open_database(path: str | Path) -> Database:
    """Open and migrate in one step."""
    database = Database.open(path)
    database.migrate()
    return database