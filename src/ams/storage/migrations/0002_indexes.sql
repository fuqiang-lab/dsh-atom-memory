-- 0002_indexes.sql — L3 retrieval indexes.
--
-- Three indexes, each covering what the others cannot:
--   facts_fts     BM25 over the tokenised statement (CJK bigrams, see ams.text)
--   facts_vec     cosine KNN over the statement embedding (sqlite-vec, created at open
--                 time because the dimension is configurable)
--   entity_posts  inverted index from entity anchor to fact, for entity-path recall
--
-- The FTS table stores the *tokenised* text, not the raw statement: FTS5's unicode61
-- tokeniser treats a run of CJK as one token, so raw Chinese is effectively unsearchable.

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
  tokens,
  fact_id UNINDEXED,
  project_id UNINDEXED,
  tokenize = 'unicode61 remove_diacritics 2'
);

-- Entity anchors as a real table rather than a JSON column: entity recall is a range
-- scan over one anchor, and a JSON array forces a full table scan per query.
CREATE TABLE IF NOT EXISTS entity_posts (
  entity_norm  TEXT NOT NULL,
  fact_id      TEXT NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  project_id   TEXT NOT NULL DEFAULT '',
  PRIMARY KEY (entity_norm, fact_id)
);

CREATE INDEX IF NOT EXISTS ix_entity_posts_entity ON entity_posts (entity_norm, project_id);
CREATE INDEX IF NOT EXISTS ix_entity_posts_fact ON entity_posts (fact_id);

-- Index bookkeeping: which facts have been indexed, at which version. A fact written
-- while the indexer was down must be findable by the repair pass, so this is a table
-- and not an in-memory set.
CREATE TABLE IF NOT EXISTS index_state (
  fact_id     TEXT PRIMARY KEY REFERENCES facts(id) ON DELETE CASCADE,
  fts_version INTEGER NOT NULL DEFAULT 0,
  vec_version INTEGER NOT NULL DEFAULT 0,
  updated_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_index_state_fts ON index_state (fts_version);
CREATE INDEX IF NOT EXISTS ix_index_state_vec ON index_state (vec_version);

-- Rebuild audit for the index repair path.
CREATE TABLE IF NOT EXISTS index_rebuilds (
  id          TEXT PRIMARY KEY,
  kind        TEXT NOT NULL CHECK (kind IN ('fts','vec','full')),
  started_at  TEXT NOT NULL,
  finished_at TEXT,
  fact_count  INTEGER NOT NULL DEFAULT 0,
  result      TEXT
);