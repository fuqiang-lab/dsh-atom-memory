import test from 'node:test';
import assert from 'node:assert/strict';

import { parseYaml, YamlError } from '../lib/yaml.js';
import { normalizeConfig, ConfigError } from '../lib/config.js';

test('parses nested rules documents', () => {
  const document = parseYaml(`
# comment
rules:
  - id: preference
    label: 显式偏好
    patterns:
      - "我喜欢(.+)"
      - '我不喜欢(.+)'
    min_chars: 4
    enabled: true
`);
  assert.equal(document.rules.length, 1);
  assert.equal(document.rules[0].id, 'preference');
  assert.deepEqual(document.rules[0].patterns, ['我喜欢(.+)', '我不喜欢(.+)']);
  assert.equal(document.rules[0].min_chars, 4);
  assert.equal(document.rules[0].enabled, true);
});

test('keeps # inside quoted strings', () => {
  const document = parseYaml('key: "a # b" # trailing\n');
  assert.equal(document.key, 'a # b');
});

test('rejects tabs and malformed lines with a line number', () => {
  assert.throws(() => parseYaml('a:\n\tb: 1\n'), YamlError);
  assert.throws(() => parseYaml('just a scalar\nsecond line\n'), YamlError);
});

test('normalizes defaults', () => {
  const config = normalizeConfig({}, { packageDir: process.cwd() });
  assert.equal(config.firstTurnPreinject, true);
  assert.equal(config.searchMaxPerSession, 10);
  assert.equal(config.factBufferMaxTurns, 10);
  assert.equal(config.promptVersion, 'v1');
  assert.equal(config.tenantId, 'dsh');
  assert.equal(config.amsEndpoint, 'sidecar');
});

test('clamps and validates numbers', () => {
  assert.throws(() => normalizeConfig({ search_max_per_session: -1 }, { packageDir: process.cwd() }), ConfigError);
  assert.throws(() => normalizeConfig({ graph_max_nodes: 500 }, { packageDir: process.cwd() }), ConfigError);
  assert.throws(() => normalizeConfig({ ams_fallback_mode: 'nope' }, { packageDir: process.cwd() }), ConfigError);
  const config = normalizeConfig({ search_timeout_seconds: 1.5, fact_buffer_idle_minutes: 0 }, { packageDir: process.cwd() });
  assert.equal(config.searchTimeoutSeconds, 1.5);
  assert.equal(config.factBufferIdleMinutes, 0);
});

test('rejects an unsupported endpoint', () => {
  assert.throws(() => normalizeConfig({ ams_endpoint: 'http' }, { packageDir: process.cwd() }), ConfigError);
});
