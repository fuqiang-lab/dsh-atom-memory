-- 0006_governance_and_qlog.sql — make the remaining design requirements storable.
--
-- Three things §7 and §11 ask for could not be expressed before this migration, and the
-- consequence was not "a missing feature" but "a missing data source": a forget-the-project
-- operation with nowhere to record itself, a query log that §13's online metrics have no
-- table for, and a fourth view kind the CHECK constraint would reject.

-- ------------------------------------------------------------ retrieval audit
-- §11: 查询日志记录查询、召回、扩散、权限过滤、打包、引用.
--
-- One row per query, with the counts the online metrics need and no free-form text beyond
-- the query itself. ``filters`` is the reason a project fence or a visibility rule
-- removed something: without it, "the memory had no answer" and "the fence said no" look
-- identical in the log, which is the one distinction §12 P2 exists to check.
--
-- ``degraded`` is a JSON array of recall paths that produced nothing — a query answered by
-- three of five paths is a different observation from one answered by all five, and only
-- the log can say which happened after the fact.
--
-- ``facts_total`` stays NULL when the caller did not attempt a second, unfiltered search;
-- 0 would mean "the unfiltered query also found nothing", which is a different claim and
-- a much stronger one.
CREATE TABLE IF NOT EXISTS qlog (
  id              INTEGER PRIMARY KEY AUTOINCREMENT,
  at              TEXT NOT NULL,
  query           TEXT NOT NULL,
  project_id      TEXT NOT NULL DEFAULT '',
  depth           INTEGER NOT NULL DEFAULT 0,
  cross_project   INTEGER NOT NULL DEFAULT 0 CHECK (cross_project IN (0,1)),

  recall_sizes    TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(recall_sizes)),
  recall_total    INTEGER NOT NULL DEFAULT 0,
  expanded        INTEGER NOT NULL DEFAULT 0,
  pruned          INTEGER NOT NULL DEFAULT 0,
  dropped_facts   INTEGER NOT NULL DEFAULT 0,
  dropped_for     TEXT NOT NULL DEFAULT '',

  view_due        INTEGER NOT NULL DEFAULT 0,
  view_hit        INTEGER NOT NULL DEFAULT 0 CHECK (view_hit IN (0,1)),

  filters         TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(filters)),
  facts_total     INTEGER,
  facts_visible   INTEGER NOT NULL DEFAULT 0,

  packed_facts    INTEGER NOT NULL DEFAULT 0,
  packed_tokens   INTEGER NOT NULL DEFAULT 0,
  cited_facts     INTEGER NOT NULL DEFAULT 0,

  degraded        TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(degraded)),
  elapsed_ms      REAL NOT NULL DEFAULT 0.0
);

-- Online metrics read the log by time and by project; nothing reads it by query text.
CREATE INDEX IF NOT EXISTS ix_qlog_at ON qlog (at);
CREATE INDEX IF NOT EXISTS ix_qlog_project ON qlog (project_id, at);

-- ------------------------------------------------------ visibility is reversible
-- ``restrict(email, ttl)`` promises a restriction that lifts by itself, and the state
-- machine permits ``restricted -> normal`` (§11 遗忘机制). Storing the reason and the
-- deadline on the fact is what lets that promise be kept: a `forget` never expires, a
-- `restrict` may, and the difference has to survive a restart.
ALTER TABLE facts ADD COLUMN visibility_reason TEXT NOT NULL DEFAULT '';
