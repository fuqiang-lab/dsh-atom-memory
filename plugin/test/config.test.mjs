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
  assert.equal(config.checkpoint.enabled, true);
  assert.equal(config.checkpoint.onCompaction, true);
  // Off: a checkpoint costs a side-LLM call, and a turn that waits on one is a slow turn.
  assert.equal(config.checkpoint.onTurn, false);
  assert.ok(config.checkpoint.thresholdChars >= 500);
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
  const config = resolveConfig({ checkpoint: { tailMessages: 900, minTurnGap: 0 } }, { home: HOME });
  assert.ok(config.checkpoint.tailMessages <= 40, String(config.checkpoint.tailMessages));
  assert.ok(config.checkpoint.minTurnGap >= 1, String(config.checkpoint.minTurnGap));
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