/**
 * Project ids.
 *
 * AMS's retrieval fence *is* the project id (invariant 4), so the id a plugin picks is not
 * cosmetic: two sessions that use different ids never see each other's memory, and the failure
 * looks exactly like "the memory is empty".
 *
 * The rule here is the opposite of the obvious one. Deriving the id from the working directory
 * — `dsh-atom-memory-a1b2c3d4` — is *stable* and *wrong*: the memory is about the work, and the
 * same work moves between checkouts, worktrees and clones. The start of every session would be
 * a recall fenced to an id nothing was ever written under. So the default is one memory for the
 * whole profile, and a configured id is how a user who wants separate memories gets them.
 */

import { createHash } from 'node:crypto';
import { basename, resolve } from 'node:path';

/** The default fence: one memory across every project the profile opens. */
export const DEFAULT_PROJECT = 'global';

/** Characters AMS accepts comfortably in a project id. */
const UNSAFE = /[^a-z0-9._-]+/g;

/**
 * A project id from a directory.
 *
 * Not the default, and documented as opt-in: the basename keeps it readable, a short hash of
 * the full path keeps two directories with the same basename apart, and the caller has to ask
 * for it (`scope: 'directory'`) because the fence it creates is not the one most sessions want.
 */
export function projectFromDirectory(directory) {
  if (typeof directory !== 'string' || !directory.trim()) return '';
  const absolute = resolve(directory);
  const name = basename(absolute).toLowerCase().replace(UNSAFE, '-').replace(/^-+|-+$/g, '');
  const digest = createHash('sha256').update(absolute).digest('hex').slice(0, 8);
  return `${name || 'project'}-${digest}`;
}

/**
 * The configured id, normalised rather than rejected: `"  Memory "` is a typo, not a decision
 * to create a second project.
 */
export function normalizeProject(value) {
  if (typeof value !== 'string') return '';
  return value.trim().toLowerCase().replace(UNSAFE, '-').replace(/^-+|-+$/g, '');
}

/**
 * The effective project id for one session.
 *
 * ``scope`` decides where an unset id comes from: ``global`` (the default) uses one memory for
 * everything, ``directory`` derives one per working directory. A configured id always wins,
 * because a user who wrote one down has decided.
 */
export function resolveProject({ configured, scope = 'global', directory = '' } = {}) {
  const declared = normalizeProject(configured);
  if (declared) return declared;
  if (scope === 'directory') return projectFromDirectory(directory);
  return DEFAULT_PROJECT;
}