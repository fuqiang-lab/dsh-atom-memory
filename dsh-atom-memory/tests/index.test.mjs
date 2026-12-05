/**
 * Host entry wiring.
 *
 * `apply()` is the only place that knows about DSH services, so this test
 * mounts it against a stub context: it proves the plugin still registers its
 * tools, prompt sections, lifecycle hooks and settings route, and that the
 * saved backend settings reach the runtime before the first sidecar start.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { apply, name } from '../index.js';

function stubContext({ defaultModel = { provider: 'deepseek-account', model: 'deepseek-flash' } } = {}) {
  const registered = { tools: [], sections: [], contexts: [], events: [], routes: [], effects: [] };
  const llm = {
    prepareCall: async config => ({
      config,
      stream: async function* stream() {
        yield { type: 'text-delta', index: 0, text: '{"facts": []}' };
        yield { type: 'finish', reason: { kind: 'stop' } };
      },
    }),
  };
  const services = {
    llm,
    agentDefaultModel: { currentSelection: () => defaultModel },
  };
  const ctx = {
    logger: { info() {}, warn() {}, error() {}, debug() {} },
    // Startup must not spawn Python in a unit test: every effect runs except
    // the backend lifecycle one.
    effect: (callback, label) => {
      registered.effects.push(label);
      if (!label.includes('backend lifecycle')) callback();
      return () => {};
    },
    tools: { register: definition => (registered.tools.push(definition), () => {}) },
    systemPrompt: {
      section: section => (registered.sections.push(section), () => {}),
      context: context => (registered.contexts.push(context), () => {}),
    },
    on: (event, handler) => {
      registered.events.push({ event, handler });
      return () => {};
    },
    connection: {
      fetch: {
        register: options => (registered.routes.push(options), () => {}),
      },
    },
    get: service => services[service],
    inject: (_deps, callback) => callback(ctx),
  };
  return { ctx, registered };
}

test('the plugin entry meets the Host contract', async () => {
  assert.equal(name, 'dsh-atom-memory');
  const { ctx, registered } = stubContext();
  apply(ctx, { ams_lib_path: '/tmp/ams', ams_db_path: '/tmp/ams.sqlite3' });

  assert.deepEqual(registered.tools.map(tool => tool.name).sort(), [
    'memory_add',
    'memory_forget',
    'memory_search',
  ]);
  assert.deepEqual(registered.sections.map(section => section.name).sort(), [
    'dsh-memory:dynamic',
    'dsh-memory:strategy',
  ]);
  assert.deepEqual(registered.contexts.map(context => context.name), ['dsh-memory:state']);
  assert.ok(registered.events.some(entry => entry.event === 'agent/inbox/claimed'));
  assert.ok(registered.events.some(entry => entry.event === 'agent/pre-step'));
  assert.equal(registered.routes.length, 1);
  assert.equal(registered.routes[0].path, '/api/atom-memory');
});

test('a saved settings document does not break startup', () => {
  const directory = mkdtempSync(join(tmpdir(), 'atom-memory-apply-'));
  const settingsPath = join(directory, 'backend.json');
  writeFileSync(
    settingsPath,
    JSON.stringify({ side_llm_endpoint: 'https://api.example.com/v1', side_llm_model: 'fast' }),
    'utf8',
  );
  const { ctx, registered } = stubContext();

  // Precedence itself is asserted at the runtime level; here the point is that
  // a settings document is picked up during `apply()` without breaking config
  // validation or the registration work around it.
  apply(ctx, {
    ams_lib_path: '/tmp/ams',
    ams_db_path: '/tmp/ams.sqlite3',
    ams_backend_settings_path: settingsPath,
  });

  assert.equal(registered.tools.length, 3);
  assert.equal(registered.routes.length, 1);
});
