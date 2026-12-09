/**
 * Read-only projections of the memory database, for the settings page.
 *
 * The page needs listing, filtering and a graph, none of which the model-facing MCP read tools
 * expose: those answer a *question* (`memory_recall` returns a brief), while a settings page
 * shows the store as it is. So this module opens the same SQLite file the AMS process owns and
 * runs plain SELECTs against it.
 *
 * Two deliberate constraints keep that safe:
 *
 *   - the connection is `readOnly`, so a page can never race AMS into a write;
 *   - nothing here opens the database at import time, and every failure becomes a `problem`
 *     field instead of a rejection, because the page must still render when AMS is down or the
 *     file has not been created yet.
 */

import { existsSync } from 'node:fs';

/** Fact state axes surfaced as separate filters, in the order the vocabulary was designed. */
export const FACT_TYPES = ['progress', 'plan', 'blocker', 'decision', 'risk', 'cancelled', 'discussion'];

/** Edge kinds, as `edges.etype` stores them. */
export const EDGE_TYPES = ['same_entity', 'refines', 'supports', 'depends_on', 'before', 'contradicts', 'supersedes', 'maps_to'];

/** Rows the page shows by default; the page may ask for up to `MAX_LIMIT`. */
export const DEFAULT_LIMIT = 40;

/** Hard ceiling on one page request, so a stray query cannot pull the whole store. */
export const MAX_LIMIT = 500;

function clamp(limit, fallback = DEFAULT_LIMIT) {
  const value = Number(limit);
  if (!Number.isFinite(value) || value <= 0) return fallback;
  return Math.min(Math.floor(value), MAX_LIMIT);
}

/**
 * Open the database, or explain why not.
 *
 * `node:sqlite` loads lazily: an older runtime without it must degrade to a message, not to a
 * failing import of this plugin.
 *
 * @param {string} path
 * @returns {Promise<{db: object, close: () => void} >}
 */
async function open(path) {
  if (!existsSync(path)) {
    const error = new Error(`memory database not found at ${path}`);
    error.code = 'AMS_DB_MISSING';
    throw error;
  }
  let DatabaseSync;
  try {
    ({ DatabaseSync } = await import('node:sqlite'));
  } catch {
    const error = new Error('this Node runtime has no node:sqlite module');
    error.code = 'AMS_SQLITE_UNAVAILABLE';
    throw error;
  }
  const db = new DatabaseSync(path, { readOnly: true });
  return { db, close: () => db.close() };
}

/** Run `work` against the database, closing it whatever happens. */
async function withDb(path, work) {
  const { db, close } = await open(path);
  try {
    return work(db);
  } finally {
    close();
  }
}

/** `WHERE` fragments for the fact filters shared by listing, counting and the graph. */
function factFilter({ project, query, factType, lifecycle } = {}, alias = '') {
  // `alias` lets the listing reuse these clauses against `facts f`, where an
  // unqualified column in a correlated subquery's scope would be ambiguous.
  const col = (name) => (alias ? `${alias}.${name}` : name);
  const clauses = [];
  const params = [];
  if (project) {
    // `related_projects` is a JSON array of further project ids; a fact can be pinned to one
    // project and still be relevant to another, so both columns are matched.
    clauses.push(`(${col('project_id')} = ? OR ${col('related_projects')} LIKE ?)`);
    params.push(project, `%"${project}"%`);
  }
  if (factType) {
    clauses.push(`${col('fact_type')} = ?`);
    params.push(factType);
  }
  if (lifecycle) {
    clauses.push(`${col('lifecycle')} = ?`);
    params.push(lifecycle);
  }
  if (query) {
    const words = String(query).trim().split(/\s+/).filter(Boolean).slice(0, 6);
    for (const word of words) {
      clauses.push(
        `(${col('statement')} LIKE ? OR ${col('subject_norm')} LIKE ? OR ${col('object_norm')} LIKE ?)`,
      );
      const like = `%${word}%`;
      params.push(like, like, like);
    }
  }
  return { where: clauses.length ? `WHERE ${clauses.join(' AND ')}` : '', params };
}

/** One fact row → the shape the page renders. */
function factRow(row) {
  return {
    id: row.id,
    statement: row.statement,
    factType: row.fact_type,
    project: row.project_id,
    relatedProjects: safeJson(row.related_projects, []),
    subject: row.subject_norm,
    predicate: row.predicate_norm,
    object: row.object_norm,
    observedAt: row.observed_at,
    recordedAt: row.recorded_at,
    validFrom: row.valid_from,
    validTo: row.valid_to,
    lifecycle: row.lifecycle,
    validity: row.validity,
    visibility: row.visibility,
    attribution: row.attributed_to,
    confidence: row.confidence,
    extractor: row.extractor_version,
    sensitive: row.sensitive === 1 || row.sensitive === true,
    // Present on list rows only; the detail view reports `edges.length` instead.
    ...(row.edge_count === undefined ? {} : { edgeCount: Number(row.edge_count) }),
  };
}

function safeJson(text, fallback) {
  if (typeof text !== 'string' || !text) return fallback;
  try {
    return JSON.parse(text);
  } catch {
    return fallback;
  }
}

/**
 * Store-wide summary: counts, project list and the store's own health.
 *
 * Everything the page shows in its header comes from here, including the empty state's "no
 * facts yet", which must not be mistaken for "memory is broken".
 *
 * @param {string} path
 * @returns {Promise<object>}
 */
export async function readOverview(path) {
  try {
    return await withDb(path, (db) => {
      const one = (sql, ...params) => db.prepare(sql).get(...params);
      const all = (sql, ...params) => db.prepare(sql).all(...params);

      const totals = one(`SELECT
          COUNT(*) AS facts,
          SUM(CASE WHEN lifecycle = 'active' THEN 1 ELSE 0 END) AS active,
          SUM(CASE WHEN lifecycle = 'candidate' THEN 1 ELSE 0 END) AS candidates,
          SUM(CASE WHEN lifecycle = 'retired' THEN 1 ELSE 0 END) AS retired,
          SUM(CASE WHEN validity = 'superseded' THEN 1 ELSE 0 END) AS superseded,
          SUM(CASE WHEN validity = 'invalidated' THEN 1 ELSE 0 END) AS invalidated,
          SUM(CASE WHEN visibility = 'restricted' THEN 1 ELSE 0 END) AS restricted,
          MAX(recorded_at) AS lastRecordedAt
        FROM facts`) ?? {};

      const projects = all(`SELECT project_id AS project, COUNT(*) AS facts,
          SUM(CASE WHEN lifecycle = 'active' THEN 1 ELSE 0 END) AS active,
          MAX(recorded_at) AS lastRecordedAt
        FROM facts GROUP BY project_id ORDER BY facts DESC`);

      const edgeCount = one(`SELECT COUNT(*) AS edges,
          SUM(CASE WHEN state = 'active' THEN 1 ELSE 0 END) AS active FROM edges`) ?? {};

      const viewCount = one(`SELECT COUNT(*) AS views FROM views`) ?? {};

      const byType = all(`SELECT fact_type AS factType, COUNT(*) AS facts FROM facts GROUP BY fact_type`);

      // `index_state` is written by AMS's own indexing; reading it is how the page can say
      // "the store knows about 12 facts but has only indexed 8" instead of pretending.
      let indexed = null;
      try {
        const row = one(`SELECT COUNT(*) AS entries FROM index_state`);
        if (row && typeof row.entries === 'number') indexed = row.entries;
      } catch {
        indexed = null;
      }

      return {
        path,
        exists: true,
        facts: Number(totals.facts ?? 0),
        active: Number(totals.active ?? 0),
        candidates: Number(totals.candidates ?? 0),
        retired: Number(totals.retired ?? 0),
        superseded: Number(totals.superseded ?? 0),
        invalidated: Number(totals.invalidated ?? 0),
        restricted: Number(totals.restricted ?? 0),
        lastRecordedAt: totals.lastRecordedAt ?? null,
        projects: projects.map((row) => ({
          project: row.project,
          facts: Number(row.facts ?? 0),
          active: Number(row.active ?? 0),
          lastRecordedAt: row.lastRecordedAt ?? null,
        })),
        edges: Number(edgeCount.edges ?? 0),
        activeEdges: Number(edgeCount.active ?? 0),
        views: Number(viewCount.views ?? 0),
        byType: byType.map((row) => ({ factType: row.factType, facts: Number(row.facts ?? 0) })),
        indexed,
      };
    });
  } catch (error) {
    return {
      path,
      exists: existsSync(path),
      problem: error instanceof Error ? error.message : String(error),
      code: error?.code ?? null,
      facts: 0,
      projects: [],
      byType: [],
      edges: 0,
      views: 0,
    };
  }
}

/**
 * One page of facts, newest first.
 *
 * @param {string} path
 * @param {{project?: string, query?: string, factType?: string, lifecycle?: string, offset?: number, limit?: number}} options
 * @returns {Promise<object>}
 */
export async function listFacts(path, options = {}) {
  const limit = clamp(options.limit);
  const offset = Math.max(0, Math.floor(Number(options.offset) || 0));
  const { where, params } = factFilter(options);
  try {
    return await withDb(path, (db) => {
      const total = db.prepare(`SELECT COUNT(*) AS n FROM facts ${where}`).get(...params);
      // The card shows how many relations a fact has before it is opened, so the
      // count has to ride along with the list. The correlated subquery would make an
      // unqualified filter column ambiguous, so the clauses are rebuilt for `f`.
      const aliased = factFilter(options, 'f');
      const rows = db
        .prepare(`SELECT f.*,
            (SELECT COUNT(*) FROM edges e
              WHERE e.src_fact = f.id OR e.dst_fact = f.id) AS edge_count
          FROM facts f ${aliased.where}
          ORDER BY COALESCE(f.observed_at, f.recorded_at) DESC, f.recorded_at DESC
          LIMIT ? OFFSET ?`)
        .all(...aliased.params, limit, offset);
      return {
        path,
        total: Number(total?.n ?? 0),
        offset,
        limit,
        items: rows.map(factRow),
      };
    });
  } catch (error) {
    return { path, total: 0, offset, limit, items: [], problem: error instanceof Error ? error.message : String(error) };
  }
}

/**
 * Everything the page needs about one fact: its sources and its edges.
 *
 * @param {string} path
 * @param {string} id
 * @returns {Promise<object>}
 */
export async function readFact(path, id) {
  if (typeof id !== 'string' || !id) return { path, problem: 'no fact id given' };
  try {
    return await withDb(path, (db) => {
      const row = db.prepare('SELECT * FROM facts WHERE id = ?').get(id);
      if (!row) return { path, id, found: false };
      let sources = [];
      try {
        sources = db
          .prepare(`SELECT seq, file_path, block_id, char_start, char_end, context_window
            FROM fact_sources WHERE fact_id = ? ORDER BY seq`)
          .all(id)
          .map((source) => ({
            seq: source.seq,
            file: source.file_path,
            blockId: source.block_id,
            charStart: source.char_start,
            charEnd: source.char_end,
            context: source.context_window,
          }));
      } catch {
        sources = [];
      }
      const edges = db
        .prepare(`SELECT id, src_fact, dst_fact, etype, confidence, state, project_id, created_at
          FROM edges WHERE src_fact = ? OR dst_fact = ? ORDER BY created_at`)
        .all(id, id)
        .map((edge) => ({
          id: edge.id,
          from: edge.src_fact,
          to: edge.dst_fact,
          etype: edge.etype,
          confidence: edge.confidence,
          state: edge.state,
          project: edge.project_id,
          direction: edge.src_fact === id ? 'out' : 'in',
          peer: edge.src_fact === id ? edge.dst_fact : edge.src_fact,
          peerStatement: null,
        }));
      // One extra query rather than a join: the edge list is short and this keeps the
      // statement text available for the neighbour, which the page shows beside the arrow.
      for (const edge of edges) {
        const peer = db.prepare('SELECT statement, fact_type FROM facts WHERE id = ?').get(edge.peer);
        if (peer) {
          edge.peerStatement = peer.statement;
          edge.peerType = peer.fact_type;
        }
      }
      const entities = db
        .prepare('SELECT entity_norm FROM entity_posts WHERE fact_id = ?')
        .all(id)
        .map((entity) => entity.entity_norm);
      return { path, id, found: true, fact: factRow(row), sources, edges, entities };
    });
  } catch (error) {
    return { path, id, problem: error instanceof Error ? error.message : String(error) };
  }
}

/**
 * Graph payload for one project: nodes are facts, links are edges.
 *
 * The graph is scoped to a project because that is the only fence the store maintains
 * (`edges.project_id` and `facts.project_id` are both written inside it), and a whole-store
 * graph of a mature memory is unreadable rather than informative.
 *
 * @param {string} path
 * @param {{project?: string, lifecycle?: string, etype?: string, limit?: number}} options
 * @returns {Promise<object>}
 */
export async function readGraph(path, options = {}) {
  const limit = clamp(options.limit, 200);
  const lifecycle = options.lifecycle || 'active';
  const { where, params } = factFilter({ project: options.project, lifecycle });
  try {
    return await withDb(path, (db) => {
      const nodes = db
        .prepare(`SELECT id, statement, fact_type, lifecycle, validity, confidence, project_id, observed_at
          FROM facts ${where}
          ORDER BY COALESCE(observed_at, recorded_at) DESC LIMIT ?`)
        .all(...params, limit);
      const ids = new Set(nodes.map((node) => node.id));
      let edges = [];
      if (ids.size) {
        const placeholders = nodes.map(() => '?').join(',');
        const edgeClauses = [`(src_fact IN (${placeholders}) AND dst_fact IN (${placeholders}))`];
        const edgeParams = [...nodes.map((n) => n.id), ...nodes.map((n) => n.id)];
        if (options.etype) {
          edgeClauses.push('etype = ?');
          edgeParams.push(options.etype);
        }
        edges = db
          .prepare(`SELECT id, src_fact, dst_fact, etype, confidence, state FROM edges
            WHERE ${edgeClauses.join(' AND ')}`)
          .all(...edgeParams)
          .filter((edge) => ids.has(edge.src_fact) && ids.has(edge.dst_fact))
          .map((edge) => ({
            id: edge.id,
            source: edge.src_fact,
            target: edge.dst_fact,
            etype: edge.etype,
            confidence: edge.confidence,
            state: edge.state,
          }));
      }
      const isolated = nodes.filter((node) => !edges.some((edge) => edge.source === node.id || edge.target === node.id));
      return {
        path,
        project: options.project ?? null,
        lifecycle,
        nodes: nodes.map((node) => ({
          id: node.id,
          statement: node.statement,
          factType: node.fact_type,
          lifecycle: node.lifecycle,
          validity: node.validity,
          confidence: node.confidence,
          project: node.project_id,
          observedAt: node.observed_at,
        })),
        edges,
        isolated: isolated.length,
        truncated: nodes.length >= limit,
      };
    });
  } catch (error) {
    return { path, nodes: [], edges: [], project: options.project ?? null, problem: error instanceof Error ? error.message : String(error) };
  }
}