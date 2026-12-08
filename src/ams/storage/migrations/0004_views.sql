-- 0004_views.sql — make a view reproducible rather than merely stored (§7, invariant 6).
--
-- §7 stores a view as "evidence ids plus version metadata, never the generated prose", so
-- that a view cannot rot into wrong content. That promise only holds if the live path can
-- rebuild the same view from the same facts, and rebuilding needs to know *how* the view
-- was derived. Storing the derivation parameters is what turns a view from a saved answer
-- into a replayable recipe.
ALTER TABLE views ADD COLUMN derivation TEXT NOT NULL DEFAULT '{}'
  CHECK (json_valid(derivation));

-- A view declares when its induction last ran. Serving reads this first, so it needs to
-- be cheap to find the views that are due rather than scanning every row.
CREATE INDEX IF NOT EXISTS ix_views_coverage ON views (kind, project_id, coverage_end);
