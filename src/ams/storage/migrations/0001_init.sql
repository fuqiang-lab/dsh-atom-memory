-- 0001_init.sql — L1/L2/L4 storage for the new design.
--
-- Conventions:
--   * every scope component stores '' rather than NULL, because a NULL column
--     silently disables a UNIQUE index;
--   * all timestamps are UTC ISO-8601 text (``YYYY-MM-DDTHH:MM:SSZ``) so lexicographic
--     ordering equals chronological ordering and no timezone conversion is needed in SQL;
--   * state columns are CHECK-constrained to the enums in ams.models.fact, so an
--     illegal value fails at the store rather than at the next reader.

CREATE TABLE IF NOT EXISTS schema_meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

-- ---------------------------------------------------------------- L1 atomic facts
-- Three independent state axes (design G4). Contradiction is absent by design: it
-- is a relation, not a state. Expiry is absent too: it is valid_to < now.
CREATE TABLE IF NOT EXISTS facts (
  id                TEXT PRIMARY KEY,
  statement         TEXT NOT NULL,
  fact_type         TEXT NOT NULL CHECK (fact_type IN
                      ('progress','plan','blocker','decision','risk','cancelled','discussion')),
  project_id        TEXT NOT NULL DEFAULT '',
  related_projects  TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(related_projects)),

  -- semantic slots (design G6); empty when the extractor produced none
  subject_norm      TEXT NOT NULL DEFAULT '',
  predicate_norm    TEXT NOT NULL DEFAULT '',
  object_norm       TEXT NOT NULL DEFAULT '',

  -- dual-track time; valid_to is the only "expired" mechanism
  valid_from        TEXT,
  valid_to          TEXT,
  observed_at       TEXT,
  recorded_at       TEXT NOT NULL,

  lifecycle         TEXT NOT NULL DEFAULT 'candidate'
                      CHECK (lifecycle IN ('candidate','active','retired')),
  validity          TEXT NOT NULL DEFAULT 'valid'
                      CHECK (validity IN ('valid','superseded','invalidated')),
  visibility        TEXT NOT NULL DEFAULT 'normal'
                      CHECK (visibility IN ('normal','restricted','tombstoned')),

  attributed_to     TEXT NOT NULL
                      CHECK (attributed_to IN ('user','agent','system','external')),
  confidence        REAL NOT NULL DEFAULT 0.0 CHECK (confidence BETWEEN 0.0 AND 1.0),
  extractor_version TEXT NOT NULL DEFAULT '',
  batch_id          TEXT NOT NULL DEFAULT '',
  entity_anchors    TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(entity_anchors)),
  sensitive         INTEGER NOT NULL DEFAULT 0 CHECK (sensitive IN (0,1)),

  dedup_key         TEXT NOT NULL,
  text_hash         TEXT NOT NULL
);

-- Primary dedup key (G6). Scoped by project because the fence is part of identity.
CREATE UNIQUE INDEX IF NOT EXISTS ux_facts_dedup
  ON facts (project_id, dedup_key);

-- Secondary dedup key: catches paraphrases the slot extraction missed.
CREATE INDEX IF NOT EXISTS ix_facts_text_hash
  ON facts (project_id, text_hash);

-- The retrieval preamble: every default query filters on this triple first.
CREATE INDEX IF NOT EXISTS ix_facts_project_state
  ON facts (project_id, lifecycle, validity);

-- Contradiction detection walks backwards from a slot: same subject+predicate.
CREATE INDEX IF NOT EXISTS ix_facts_slot
  ON facts (project_id, subject_norm, predicate_norm);

-- Timeline reconstruction ("where did this get to"), and expiry sweeps if ever needed.
CREATE INDEX IF NOT EXISTS ix_facts_valid_from
  ON facts (project_id, valid_from);

-- ---------------------------------------------------------------- provenance
-- The unit of evidence is (block, char range), not the block: a fact may quote a
-- sentence out of a block, and one fact may cite several blocks (design G1).
CREATE TABLE IF NOT EXISTS fact_sources (
  fact_id       TEXT NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  seq           INTEGER NOT NULL,
  file_path     TEXT NOT NULL,
  block_id      TEXT NOT NULL,
  block_hash    TEXT NOT NULL,
  char_start    INTEGER NOT NULL CHECK (char_start >= 0),
  char_end      INTEGER NOT NULL,
  context_window INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (fact_id, seq),
  CHECK (char_end >= char_start)
);

-- Provenance checks walk from a block to the facts that depend on it, which is
-- exactly the set that must be invalidated when a block hash stops matching (G5).
CREATE INDEX IF NOT EXISTS ix_fact_sources_block
  ON fact_sources (block_id);

-- ---------------------------------------------------------------- L2 relations
-- Edge types are a whitelist; ``contradicts`` lives here rather than in facts.status
-- because a contradiction only exists between two facts.
CREATE TABLE IF NOT EXISTS edges (
  id            TEXT PRIMARY KEY,
  src_fact      TEXT NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  dst_fact      TEXT NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  etype         TEXT NOT NULL CHECK (etype IN
                  ('same_entity','refines','supports','depends_on','before',
                   'contradicts','supersedes','maps_to')),
  confidence    REAL NOT NULL DEFAULT 0.0 CHECK (confidence BETWEEN 0.0 AND 1.0),
  project_id    TEXT NOT NULL DEFAULT '',
  state         TEXT NOT NULL DEFAULT 'active'
                  CHECK (state IN ('active','stale','retired')),
  resolution    TEXT CHECK (resolution IS NULL OR resolution IN
                  ('prefer_src','prefer_dst','coexist')),
  created_by    TEXT NOT NULL CHECK (created_by IN ('extractor','reflector','operator')),
  evidence_ref  TEXT,
  created_at    TEXT NOT NULL,
  CHECK (src_fact <> dst_fact)
);

-- Expansion reads out-edges by type; pruning reads in-edges. Both are hot.
CREATE INDEX IF NOT EXISTS ix_edges_src ON edges (src_fact, etype, state);
CREATE INDEX IF NOT EXISTS ix_edges_dst ON edges (dst_fact, etype, state);
CREATE INDEX IF NOT EXISTS ix_edges_project ON edges (project_id, state);

-- One live edge per (pair, type): re-running the extractor must be idempotent.
CREATE UNIQUE INDEX IF NOT EXISTS ux_edges_pair_type
  ON edges (src_fact, dst_fact, etype) WHERE state = 'active';

-- ``supersedes`` must form a chain, never a cycle, or "resolved" facts never resolve.
CREATE TRIGGER IF NOT EXISTS trg_supersedes_no_self
BEFORE INSERT ON edges
WHEN NEW.etype = 'supersedes' AND NEW.src_fact = NEW.dst_fact
BEGIN
  SELECT RAISE(ABORT, 'supersedes edge cannot be a self-loop');
END;

-- ---------------------------------------------------------------- L4 views
-- Views store evidence *ids* and metadata, never generated prose (design §5).
-- That keeps a view constant-size, makes it impossible for a stale view to serve
-- wrong content, and lets the live path reproduce it exactly.
CREATE TABLE IF NOT EXISTS event_clusters (
  id            TEXT PRIMARY KEY,
  title         TEXT NOT NULL,
  project_id    TEXT NOT NULL DEFAULT '',
  evidence_facts TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(evidence_facts)),
  created_at    TEXT NOT NULL,
  updated_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS views (
  id               TEXT PRIMARY KEY,
  kind             TEXT NOT NULL CHECK (kind IN ('lesson','playbook','progress')),
  project_id       TEXT NOT NULL DEFAULT '',
  status           TEXT NOT NULL DEFAULT 'candidate'
                     CHECK (status IN ('candidate','reference','recommended','default',
                                       'mandatory','invalid','superseded')),
  maturity         INTEGER NOT NULL DEFAULT 0 CHECK (maturity BETWEEN 0 AND 4),
  claim            TEXT NOT NULL,
  evidence_facts   TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(evidence_facts)),
  counter_facts    TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(counter_facts)),
  attribution      TEXT NOT NULL DEFAULT 'correlation'
                     CHECK (attribution IN ('causal','correlation','speculative')),
  occurrences      INTEGER NOT NULL DEFAULT 0 CHECK (occurrences >= 0),
  coverage_start   TEXT,
  coverage_end     TEXT,
  consolidated_at  TEXT,
  version          INTEGER NOT NULL DEFAULT 1,
  created_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_views_kind_project ON views (kind, project_id, status);

-- ---------------------------------------------------------------- LLM cost ledger
-- Isolation of the side LLM is enforced in code; this table makes its cost visible
-- per purpose, which is how "is reflection worth its tokens" gets answered.
CREATE TABLE IF NOT EXISTS llm_calls (
  id             INTEGER PRIMARY KEY AUTOINCREMENT,
  purpose        TEXT NOT NULL,
  model          TEXT NOT NULL,
  prompt_version TEXT NOT NULL DEFAULT '',
  tokens_in      INTEGER NOT NULL DEFAULT 0,
  tokens_out     INTEGER NOT NULL DEFAULT 0,
  cost_usd       REAL NOT NULL DEFAULT 0.0,
  ok             INTEGER NOT NULL DEFAULT 1 CHECK (ok IN (0,1)),
  at             TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_llm_calls_purpose ON llm_calls (purpose, at);

-- ---------------------------------------------------------------- rebuild audit
-- G5: rebuilding is operator-triggered, so every rebuild records who asked and why.
CREATE TABLE IF NOT EXISTS rebuild_log (
  id          TEXT PRIMARY KEY,
  trigger     TEXT NOT NULL CHECK (trigger IN
                ('manual_note','operator_confirm','full_rebuild','rollback')),
  scope       TEXT NOT NULL,
  level       INTEGER NOT NULL CHECK (level BETWEEN 1 AND 3),
  reason      TEXT,
  started_at  TEXT NOT NULL,
  finished_at TEXT,
  result      TEXT
);