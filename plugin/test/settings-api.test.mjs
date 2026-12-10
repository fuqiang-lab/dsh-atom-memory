/**
 * What the settings page may persist, and what it must refuse.
 *
 * `saveSettings` writes straight into the profile row `configEditor.edit` reconciles, so a value
 * it accepts is live on the next activation. That makes this the one place that has to agree with
 * the page about what counts as a credential: `client.js` (`acceptableApiKey`) applies the same
 * rule before the request is sent, and a disagreement in either direction is a configuration the
 * user cannot save — which is exactly what a minimum-length check produced, since keys for the
 * local OpenAI-compatible gateways AMS is pointed at are routinely shorter than eight characters.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { createHostApi } from '../src/settings-api.js';

/** A config editor with the one row this plugin reads, shaped like the Loader's. */
function fakeEditor(row) {
  const entries = [{ options: { id: 'row-1', name: 'dsh-atom-memory' }, row }];
  return {
    edits: [],
    entries: () => entries,
    async edit(entry, updater) {
      this.edits.push(entry.options.id);
      entry.row = updater(entry.row);
    },
  };
}

function harness(row = { ams: {} }) {
  const configEditor = fakeEditor(structuredClone(row));
  const handlers = createHostApi({
    ctx: { configEditor },
    config: {
      enabled: true,
      server: { db: 'memory.sqlite3', readWrite: true },
      ams: { llmEndpoint: '', llmModel: '', llmApiKey: '', sessionLlmEndpoint: '' },
      brief: { enabled: true, limit: 8, tokens: 1200 },
      project: { id: '', scope: 'global' },
    },
    logger: { warn: () => {}, info: () => {} },
    profilePath: 'user.md',
    status: () => null,
  });
  const save = (args) => handlers.get('saveSettings')(args);
  return { configEditor, save, row: () => configEditor.entries()[0].row };
}

test('a short literal key is accepted: local gateways hand those out', async () => {
  const { save, row } = harness();
  assert.deepEqual(await save({ ams: { apiKey: 'dgx123' } }), { saved: true });
  assert.equal(row().ams.llmApiKey, 'dgx123');
});

test('an environment variable name and a long literal key both survive verbatim', async () => {
  const env = harness();
  await env.save({ ams: { apiKey: 'DGX_CLUSTER_API_KEY' } });
  assert.equal(env.row().ams.llmApiKey, 'DGX_CLUSTER_API_KEY');

  const literal = harness();
  await literal.save({ ams: { apiKey: 'sk-ant-api03-abcdefghijklmnop' } });
  assert.equal(literal.row().ams.llmApiKey, 'sk-ant-api03-abcdefghijklmnop');
});

test('a key with embedded whitespace is refused before it can be written', async () => {
  const { save, configEditor, row } = harness();
  const reply = await save({ ams: { apiKey: 'dgx 123' } });
  assert.equal(typeof reply.problem, 'string');
  assert.equal(row().ams.llmApiKey, undefined);
  assert.deepEqual(configEditor.edits, []);
});

test('a blank key is not sent, so the stored one is kept', async () => {
  const { save, row } = harness({ ams: { llmApiKey: 'DGX_CLUSTER_API_KEY' } });
  // The page posts the whole form, but an untouched password field travels as nothing at all.
  await save({ ams: { endpoint: 'http://127.0.0.1:8888/v1', model: 'm' } });
  assert.equal(row().ams.llmApiKey, 'DGX_CLUSTER_API_KEY');
  assert.equal(row().ams.llmEndpoint, 'http://127.0.0.1:8888/v1');
});

test('an endpoint that is not an http(s) URL is refused', async () => {
  const { save, configEditor } = harness();
  const reply = await save({ ams: { endpoint: 'fq-dgx-01:8888/v1' } });
  assert.equal(typeof reply.problem, 'string');
  assert.deepEqual(configEditor.edits, []);
});
