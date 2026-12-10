/**
 * The model-facing memory surface.
 *
 * Two things are worth testing here, and they are the two that can fail silently: the mask must
 * name only tools that exist (an unknown name throws, and a thrown mask hides nothing at all),
 * and the prompt guidance must never name a tool the step cannot call.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { buildMemoryTools, maskableNames, renderMemoryGuidance } from '../src/memory-tools.js';
import { PLUGIN_TOOL_NAMES, PLUGIN_TOOLS } from '../src/memory-tool-names.js';

test('the four tools are named as the contract says', () => {
  assert.deepEqual(PLUGIN_TOOL_NAMES, ['memory_read', 'memory_search', 'memory_add', 'memory_lookup']);
});

test('the mask takes every tool of both servers and nothing else', () => {
  const registry = [
    'mcp__ams__memory_recall',
    'mcp__ams__memory_search',
    'mcp__ams__hook_extract',
    'mcp__ams_writer__hook_remember',
    'mcp__ams_writer__hook_checkpoint',
    'read_user_profile',
    'memory_read',
    'Bash',
    'mcp__ams_other__memory_recall',
  ];
  const names = maskableNames(() => registry, ['ams', 'ams_writer']);
  assert.deepEqual(names, [
    'mcp__ams__memory_recall',
    'mcp__ams__memory_search',
    'mcp__ams__hook_extract',
    'mcp__ams_writer__hook_remember',
    'mcp__ams_writer__hook_checkpoint',
  ]);
});

test('a server prefix that matches nothing masks nothing, and does not throw', () => {
  // The state at cold start, before the MCP handshake: an empty deny list must stay empty
  // rather than becoming a malformed restriction.
  assert.deepEqual(maskableNames(() => [], ['ams', 'ams_writer']), []);
  assert.deepEqual(maskableNames(() => { throw new Error('no registry'); }, ['ams']), []);
});

test('one name is denied once even when both prefixes could claim it', () => {
  const registry = ['mcp__ams__memory_recall', 'mcp__ams__memory_recall'];
  const names = maskableNames(() => registry, ['ams', 'ams']);
  assert.deepEqual(names, ['mcp__ams__memory_recall']);
});

test('guidance names only the tools this step can call', () => {
  const onlyRead = renderMemoryGuidance([PLUGIN_TOOLS.read]);
  assert.match(onlyRead, /memory_read/);
  assert.doesNotMatch(onlyRead, /memory_search/);
  assert.doesNotMatch(onlyRead, /memory_add/);
  assert.doesNotMatch(onlyRead, /memory_lookup/);
});

test('guidance with nothing callable is empty, not a promise', () => {
  assert.equal(renderMemoryGuidance([]), '');
});

test('guidance never teaches AMS internals', () => {
  // The whole point of the plugin-owned tools is that the model does not reason about the
  // storage. These words leaking back in would be a regression in the design, not in the prose.
  const text = renderMemoryGuidance(PLUGIN_TOOL_NAMES).toLowerCase();
  for (const word of ['project', 'fence', 'tombstone', 'coverage', 'edge', 'sqlite', 'ams', 'hook_']) {
    assert.equal(text.includes(word), false, `guidance mentions "${word}"`);
  }
});

test('guidance always states the contradiction rule', () => {
  // Every combination gets it: it is the one instruction that must survive a partial surface.
  for (const visible of [[PLUGIN_TOOLS.read], [PLUGIN_TOOLS.add], PLUGIN_TOOL_NAMES]) {
    assert.match(renderMemoryGuidance(visible), /conflict/);
  }
});

test('guidance is split into the three headings the client folds on', () => {
  // The section is long enough to be published as a folded block; without the headings it is one
  // wall of text and the model reads the first line only.
  const text = renderMemoryGuidance(PLUGIN_TOOL_NAMES);
  for (const heading of ['## Read', '## Write', '## Integrity']) {
    assert.equal(text.includes(heading), true, `guidance is missing "${heading}"`);
  }
});

test('the citation rule is dropped when no tool can cite anything', () => {
  // With only `memory_add` there is nothing to cite from, so the rule would promise a capability
  // the step does not have. The inference warning stays, in the form that step can act on.
  const writeOnly = renderMemoryGuidance([PLUGIN_TOOLS.add]);
  assert.equal(writeOnly.includes('tool-cited'), false);
  assert.match(writeOnly, /inference/);
  assert.match(renderMemoryGuidance(PLUGIN_TOOL_NAMES), /tool-cited/);
});

/**
 * The four definitions, built with a pass-through `defineTool`.
 *
 * The contract itself is enforced in `memory-tools-install.test.mjs`; here only the model-facing
 * text of a result is under test, which is the half a definition can lose silently.
 */
function memoryTools() {
  return buildMemoryTools({
    defineTool: (options) => options,
    bridge: { call: async () => ({}) },
    projectFor: () => 'global',
    sessionFor: () => ({ sessionId: 's1' }),
  });
}

/** The one text block a tool rendered, or a failure. */
function rendered(tool, value) {
  const blocks = tool.output.render({}, value);
  assert.equal(blocks.length, 1);
  assert.equal(blocks[0].type, 'text');
  return blocks[0].text;
}

test('a recall shows the packed context and what was withheld, not the payload', () => {
  const read = memoryTools().find((tool) => tool.name === PLUGIN_TOOLS.read);
  const text = rendered(read, {
    query: 'deploy',
    context: 'Deploys go through the release branch [f1].',
    coverage_line: '1 fact withheld: superseded.',
    facts: ['f1'],
  });
  assert.match(text, /Deploys go through the release branch/);
  assert.match(text, /1 fact withheld/);
  // AMS's bookkeeping is the audit surface, not the answer: it must not reach the model.
  assert.equal(text.includes('facts'), false);
  assert.equal(text.includes('{'), false);
});

test('a recall that found nothing says so, rather than rendering an empty field', () => {
  const read = memoryTools().find((tool) => tool.name === PLUGIN_TOOLS.read);
  assert.equal(rendered(read, { query: 'deploy', context: '', coverage_line: '' }), 'Memory has nothing on that.');
});

test('a search names ids and statements one per line', () => {
  const search = memoryTools().find((tool) => tool.name === PLUGIN_TOOLS.search);
  const text = rendered(search, {
    query: 'deploy',
    hits: [
      { fact_id: 'f1', score: 0.91234, statement: 'Deploys use the release branch.' },
      { fact_id: 'f2', score: 0.5, statement: 'Rollbacks are manual.' },
    ],
  });
  assert.equal(text, [
    '- f1 (0.9123) Deploys use the release branch.',
    '- f2 (0.5000) Rollbacks are manual.',
  ].join('\n'));
});

test('an empty search is a sentence, not an empty string', () => {
  const search = memoryTools().find((tool) => tool.name === PLUGIN_TOOLS.search);
  assert.equal(rendered(search, { query: 'x', hits: [] }), 'Memory holds no fact mentioning that.');
});

test('a write names the facts it stored and the ones it contradicts', () => {
  const add = memoryTools().find((tool) => tool.name === PLUGIN_TOOLS.add);
  const text = rendered(add, {
    instruction: 'remember the deploy rule',
    stored: [
      { fact_id: 'f3', statement: 'Deploys use the release branch.', status: 'inserted', contradiction_with: [] },
      { fact_id: 'f4', statement: 'Deploys are manual.', status: 'inserted', contradiction_with: ['f3'] },
    ],
  });
  assert.match(text, /f3 \[inserted\] Deploys use the release branch\./);
  assert.match(text, /f4 .*contradicts f3/);
});

test('a lookup renders the whole record as JSON, because that is the question', () => {
  const lookup = memoryTools().find((tool) => tool.name === PLUGIN_TOOLS.lookup);
  const text = rendered(lookup, { fact_id: 'f1', statement: 'Deploys use the release branch.', state: { lifecycle: 'active' } });
  assert.match(text, /"fact_id": "f1"/);
  assert.match(text, /"lifecycle": "active"/);
});

test('every tool hands the step signal to the bridge', async () => {
  // The harness aborts this signal at the tool's own timeoutMs. Dropping it does not just lose
  // cancellation: a call dispatched without any signal fails before it reaches AMS.
  const seen = [];
  const bridge = {
    call: async (_server, _tool, _args, options) => {
      seen.push(options?.signal);
      return {};
    },
  };
  const tools = buildMemoryTools({
    defineTool: (options) => options,
    bridge,
    projectFor: () => 'global',
    sessionFor: () => ({ sessionId: 's1' }),
  });
  const controller = new AbortController();
  const exec = { signal: controller.signal };

  await tools.find((tool) => tool.name === PLUGIN_TOOLS.read).execute({ query: 'deploy' }, exec);
  await tools.find((tool) => tool.name === PLUGIN_TOOLS.search).execute({ query: 'deploy' }, exec);
  await tools.find((tool) => tool.name === PLUGIN_TOOLS.add).execute({ instruction: '记住部署规则' }, exec);
  await tools.find((tool) => tool.name === PLUGIN_TOOLS.lookup).execute({ fact_id: 'f1' }, exec);

  assert.equal(seen.length, 4);
  for (const signal of seen) assert.equal(signal, controller.signal);
});
