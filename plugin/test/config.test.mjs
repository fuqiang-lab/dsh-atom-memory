/**
 * Configuration resolution, against the failures that only show up in a real install.
 *
 * The plugin is configured from `cordis.patch.yml` inside a profile, where every value is
 * optional and a missing one must fall back to a working default rather than to `undefined`.
 * The two cases that have actually bitten during development are covered here: a relative
 * database path resolving against a changing working directory, and the side LLM being
 * silently unconfigured (AMS has no default endpoint on purpose — G2).
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { configProblems, resolveConfig, resolveHome } from '../src/config.js';

const HOME = process.platform === 'win32' ? 'C:\\Users\\demo' : '/home/demo';

test('an empty config still produces a complete, usable one', () => {
  const config = resolveConfig({}, { home: HOME });
  assert.equal(config.enabled, true);
  assert.equal(config.server.readWrite, true);
  // A default database, so the plugin does something useful before anyone configures it.
  assert.ok(config.server.db.length > 0);
  // On: a turn record is what makes the next session able to answer "what were we doing", and
  // an opt-in default left the memory holding only what the user explicitly asked to keep.
  assert.equal(config.turns.enabled, true);
  assert.equal(config.turns.extract, true);
  assert.ok(config.turns.waitMs > 0 && config.turns.waitMs < config.turns.timeoutMs);
  assert.equal(config.snapshot.enabled, true);
  assert.equal(config.snapshot.onCompaction, true);
  // The brief has no token budget any more: it is two counts, one per section it bounds.
  assert.ok(config.brief.limit >= 1);
  assert.ok(config.brief.related >= 0);
});

test('a relative database path resolves against home, not the working directory', () => {
  const config = resolveConfig({ server: { db: 'memory/ams.sqlite3' } }, { home: HOME });
  assert.ok(config.server.db.startsWith(HOME), config.server.db);
  assert.ok(config.server.db.endsWith('memory/ams.sqlite3') || config.server.db.endsWith('memory\\ams.sqlite3'));
});

test('the default database is one per user, not one per profile', () => {
  // DSH profiles are separate homes: `home` is `~/.dsh/profiles/<name>` and the account home is
  // `~`. The whole point of the default is that a second profile sees the same memory, so it
  // must land in the shared `~/.dsh/memory`, not inside the profile that happens to be open.
  const profileHome = process.platform === 'win32'
    ? 'C:\\Users\\demo\\.dsh\\profiles\\desktop'
    : '/home/demo/.dsh/profiles/desktop';
  const config = resolveConfig({}, { home: profileHome, userHome: HOME });
  assert.equal(config.server.db, `${HOME}/.dsh/memory/ams.sqlite3`);
  assert.ok(!config.server.db.includes('profiles'), config.server.db);

  // A different profile resolves to the same file: that equality is the requirement.
  const other = resolveConfig({}, { home: `${profileHome}-2`, userHome: HOME });
  assert.equal(other.server.db, config.server.db);
});

test('an explicit database path still wins, and still means the profile home', () => {
  const absolute = process.platform === 'win32' ? 'D:\\data\\ams.sqlite3' : '/data/ams.sqlite3';
  assert.equal(resolveConfig({ server: { db: absolute } }, { home: HOME, userHome: HOME }).server.db, absolute);
  // A user writing a relative path in a profile means "relative to this profile".
  const relative = resolveConfig({ server: { db: 'ams.sqlite3' } }, { home: 'C:\\p', userHome: HOME });
  assert.equal(relative.server.db, 'C:\\p/ams.sqlite3');
});

test('an absolute database path is kept exactly', () => {
  const db = process.platform === 'win32' ? 'D:\\data\\ams.sqlite3' : '/data/ams.sqlite3';
  assert.equal(resolveConfig({ server: { db } }, { home: HOME }).server.db, db);
});

test('the side LLM falls back to the AMS environment, and stays unset otherwise', () => {
  const saved = { ...process.env };
  try {
    delete process.env.AMS_SIDE_LLM_ENDPOINT;
    delete process.env.AMS_SIDE_LLM_MODEL;
    const bare = resolveConfig({}, { home: HOME });
    assert.equal(bare.ams.llmEndpoint, '');
    // An unconfigured side LLM is reported, not guessed at: AMS deliberately has no default.
    assert.ok(
      configProblems(bare).some((problem) => /side LLM/i.test(problem)),
      configProblems(bare).join(' | '),
    );

    process.env.AMS_SIDE_LLM_ENDPOINT = 'http://side/v1';
    process.env.AMS_SIDE_LLM_MODEL = 'summariser';
    const inherited = resolveConfig({}, { home: HOME });
    assert.equal(inherited.ams.llmEndpoint, 'http://side/v1');
    assert.equal(inherited.ams.llmModel, 'summariser');
  } finally {
    process.env = saved;
  }
});

test('an explicit config wins over the environment', () => {
  const saved = { ...process.env };
  try {
    process.env.AMS_SIDE_LLM_ENDPOINT = 'http://from-env/v1';
    const config = resolveConfig({ ams: { llmEndpoint: 'http://from-config/v1' } }, { home: HOME });
    assert.equal(config.ams.llmEndpoint, 'http://from-config/v1');
  } finally {
    process.env = saved;
  }
});

test('numbers out of range are clamped rather than passed through', () => {
  const config = resolveConfig(
    { turns: { maxMessages: 900, maxChars: 1 }, snapshot: { maxMessages: 999 } },
    { home: HOME },
  );
  assert.ok(config.turns.maxMessages <= 40, String(config.turns.maxMessages));
  assert.ok(config.turns.maxChars >= 200, String(config.turns.maxChars));
  assert.ok(config.snapshot.maxMessages <= 100, String(config.snapshot.maxMessages));
});

test('a config written by the previous version still loads', () => {
  // The profile on disk still carries `checkpoint.*` and `brief.tokens`. Unknown keys are ignored
  // on purpose: a newer version's config must not make an older one refuse to load, and the same
  // tolerance has to work in this direction too, or an upgrade would need a migration step.
  const config = resolveConfig(
    {
      brief: { enabled: true, limit: 8, tokens: 1200 },
      checkpoint: { enabled: true, onCompaction: true, onTurn: false, tailMessages: 8, tailChars: 4000 },
      remember: { enabled: true, confirm: true },
    },
    { home: HOME },
  );
  assert.equal(config.brief.enabled, true);
  assert.equal(config.brief.limit, 8);
  assert.equal(config.brief.related, 5, 'the new key falls back to its default');
  assert.equal(config.turns.enabled, true);
  assert.equal(config.snapshot.enabled, true);
  assert.equal(config.remember.enabled, true);
});

test('a project scope other than directory stays global', () => {
  assert.equal(resolveConfig({ project: { scope: 'directory' } }, { home: HOME }).project.scope, 'directory');
  // A typo must not silently switch the fence: global is the safe answer.
  assert.equal(resolveConfig({ project: { scope: 'direktory' } }, { home: HOME }).project.scope, 'global');
});

test('an API key may be given literally or by the name of the variable holding it', () => {
  const saved = { ...process.env };
  try {
    process.env.DGX_CLUSTER_API_KEY = 'sk-from-env-1234567890';
    // A variable name is resolved through the process environment...
    assert.equal(
      resolveConfig({ ams: { llmApiKey: 'DGX_CLUSTER_API_KEY' } }, { home: HOME }).ams.llmApiKey,
      'sk-from-env-1234567890',
    );
    // ...and a literal key is passed through untouched, which is the only option when the Host
    // has scrubbed the variable out of the child environment.
    assert.equal(
      resolveConfig({ ams: { llmApiKey: 'sk-literal-key-abcdefgh' } }, { home: HOME }).ams.llmApiKey,
      'sk-literal-key-abcdefgh',
    );
  } finally {
    process.env = saved;
  }
});
test('DSH_HOME relocates every relative path, so a second install stays isolated', () => {
  const env = { DSH_HOME: 'D:\\iso' };
  const home = resolveHome(env, HOME);
  assert.equal(home, 'D:\\iso');

  // Both consumers of `home` must follow it: the database and the profile.
  const config = resolveConfig({ server: { db: 'memory/ams.sqlite3' } }, { home });
  // `resolvePath` joins with a literal '/', leaving the home separator as the caller wrote it.
  assert.equal(config.server.db, 'D:\\iso/memory/ams.sqlite3');
  assert.ok(!config.server.db.startsWith(HOME), 'the real home leaked into the isolated path');
});

test('a caller with only one home still gets the shared default', () => {
  // `userHome` is new; a caller that does not pass it must not get a pathless database. The
  // default falls back to `home`, which keeps the function total.
  assert.equal(resolveConfig({}, { home: HOME }).server.db, `${HOME}/.dsh/memory/ams.sqlite3`);
});

test('an unset or empty DSH_HOME falls back to the real home', () => {
  // An empty value is the shape a shell produces for `DSH_HOME=`, and resolving against ''
  // would turn every relative path into an absolute path at the filesystem root.
  assert.equal(resolveHome({}, HOME), HOME);
  assert.equal(resolveHome({ DSH_HOME: '' }, HOME), HOME);
  assert.equal(resolveHome({ DSH_HOME: '   ' }, HOME), HOME);
  assert.equal(resolveHome({ DSH_HOME: undefined }, HOME), HOME);
});

test('a non-string DSH_HOME is ignored rather than coerced', () => {
  // A number or object here means something else is writing that name; stringifying it would
  // silently relocate the database to a directory spelled after the value.
  assert.equal(resolveHome({ DSH_HOME: 42 }, HOME), HOME);
  assert.equal(resolveHome({ DSH_HOME: {} }, HOME), HOME);
});