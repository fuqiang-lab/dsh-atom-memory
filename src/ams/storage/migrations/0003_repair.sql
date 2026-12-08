-- 0003_repair.sql — snapshots that make a rebuild reversible (design §9, G5).
--
-- A rebuild is the one operation that rewrites the derived layer wholesale. G5 says it is
-- operator-triggered; §9 says it must be reversible ("回滚 = 状态回退 + 边重连撤销"). Being
-- reversible requires having kept the previous state, so a rebuild writes a snapshot
-- before it touches anything.
--
-- The snapshot stores *rows*, not a copy of the database: edges and the three state axes
-- of facts. Nothing here duplicates the source (L0) or the facts themselves — those are
-- append-only or independent of the rebuild, and copying them would create a second
-- version of the truth.

-- rebuild_log has to record two things it could not before:
--
--   * automatic escalation. §9 escalates repair automatically when a consistency metric
--     crosses its threshold, and logging that as 'operator_confirm' would be a lie about
--     who decided. A new trigger value is needed, and SQLite cannot alter a CHECK
--     constraint in place, so the table is rebuilt.
--   * which rebuild a rollback undoes, so the log reads as a history rather than a list.
CREATE TABLE rebuild_log_v3 (
  id          TEXT PRIMARY KEY,
  trigger     TEXT NOT NULL CHECK (trigger IN
                ('auto_escalation','manual_note','operator_confirm','full_rebuild','rollback')),
  scope       TEXT NOT NULL,
  level       INTEGER NOT NULL CHECK (level BETWEEN 1 AND 3),
  reason      TEXT,
  started_at  TEXT NOT NULL,
  finished_at TEXT,
  result      TEXT,
  parent_id   TEXT
);

INSERT INTO rebuild_log_v3
  (id, trigger, scope, level, reason, started_at, finished_at, result, parent_id)
SELECT id, trigger, scope, level, reason, started_at, finished_at, result, NULL
FROM rebuild_log;

DROP TABLE rebuild_log;
ALTER TABLE rebuild_log_v3 RENAME TO rebuild_log;

CREATE INDEX IF NOT EXISTS ix_rebuild_log_started ON rebuild_log (started_at);
CREATE INDEX IF NOT EXISTS ix_rebuild_log_pending ON rebuild_log (finished_at)
  WHERE finished_at IS NULL;

-- One row per saved object. ``kind`` distinguishes an edge from a fact's state triple so
-- a restore can replay them in order and one restore does not have to guess the schema of
-- the other.
CREATE TABLE IF NOT EXISTS rebuild_snapshots (
  rebuild_id TEXT NOT NULL REFERENCES rebuild_log(id) ON DELETE CASCADE,
  kind       TEXT NOT NULL CHECK (kind IN ('edge','fact_state')),
  seq        INTEGER NOT NULL,
  payload    TEXT NOT NULL CHECK (json_valid(payload)),
  PRIMARY KEY (rebuild_id, kind, seq)
);

-- Restores read one rebuild's snapshot whole; the primary key already serves that, so
-- there is no second index here on purpose.
