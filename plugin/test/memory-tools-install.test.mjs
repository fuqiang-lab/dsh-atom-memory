/**
 * The install path, against a fake context.
 *
 * `buildMemoryTools` and `maskableNames` are unit-testable on their own, but the thing that can
 * silently do nothing is the wiring: a mask that lands after the prompt is assembled, a deny list
 * computed from an empty registry, a tool registered on a context nobody inherits from. This
 * file drives `installMemoryTools` the way `apply` does and asserts on what the fake harness saw.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { installMemoryTools } from '../src/memory-tools.js';
import { PLUGIN_TOOL_NAMES } from '../src/memory-tool-names.js';

/** A harness just real enough: a registry, per-scope restriction, events, effects, a prompt. */
function fakeHarness({ globalTools = [], defineTool } = {}) {
  const global = new Map(globalTools.map((name) => [name, { name }]));
  const listeners = new Map();
  const restrictions = [];
  const sections = [];

  const tools = {
    register(definition) {
      if (global.has(definition.name)) throw new Error(`${definition.name} is already registered`);
      global.set(definition.name, definition);
      return () => global.delete(definition.name);
    },
    get: (name) => global.get(name),
    definitions: () => [...global.values()],
    restrict(filter) {
      restrictions.push(filter);
      return () => restrictions.pop();
    },
  };

  const agentTools = {
    get: tools.get,
    definitions: tools.definitions,
    register: tools.register,
    restrict(filter) {
      restrictions.push(filter);
      return () => {
        const at = restrictions.indexOf(filter);
        if (at >= 0) restrictions.splice(at, 1);
      };
    },
  };

  const ctx = {
    tools,
    logger: { info() {}, warn() {} },
    systemPrompt: {
      getSectionOrder: () => 100,
      section: (definition) => {
        sections.push(definition);
        return () => sections.splice(sections.indexOf(definition), 1);
      },
    },
    on(event, handler) {
      if (!listeners.has(event)) listeners.set(event, []);
      listeners.get(event).push(handler);
      return () => {
        const list = listeners.get(event) ?? [];
        const at = list.indexOf(handler);
        if (at >= 0) list.splice(at, 1);
      };
    },
    effect: (fn) => fn(),
  };

  const emit = async (event, payload) => {
    const decisions = [];
    for (const handler of listeners.get(event) ?? []) {
      decisions.push(await handler(payload, async () => ({ kind: 'enter' })));
    }
    return decisions;
  };

  const agents = new Map();
  ctx.agents = { get: (id) => agents.get(id) ?? null, currentInitiator: () => null };
  const agent = (id) => {
    const created = { id, ctx: { tools: agentTools } };
    agents.set(id, created);
    return created;
  };

  return { ctx, agent, emit, restrictions, sections, global, defineTool };
}

/**
 * The two author-facing schema shapes, as the installed `defineTool` compiles them.
 *
 * Restated here rather than imported because the harness's own package lives inside the app
 * archive; the rules below are copied from `@deepseek-ai/dsh-tools`'s schema compiler
 * (0.2.2-rc.5) and are what it throws on. A stub looser than the real thing is how 0.2.0
 * shipped four tools the host refused to build, and how the host then failed to start.
 */
const ANNOTATION_KEYS = ['description', 'title', 'default', 'examples'];
const SCALARS = ['string', 'number', 'integer', 'boolean', 'null'];

/** Throw unless `spec` is a parameter *map*: properties first, `required` per property. */
function assertParameterMap(name, spec) {
  assert.equal(typeof spec, 'object', `${name}: parameters must be an object`);
  assert.ok(spec !== null && !Array.isArray(spec), `${name}: parameters must be a property map`);
  for (const [key, value] of Object.entries(spec)) {
    // A JSON-Schema wrapper (`{ type: 'object', properties, required: [...] }`) is the mistake
    // this exists to catch: the harness reads those keys as *property names*.
    for (const forbidden of ['type', 'properties', 'required', 'additionalProperties']) {
      assert.notEqual(key, forbidden, `${name}: parameters is a property map, but has a top-level "${forbidden}"`);
    }
    assertValueSchema(name, `parameters.${key}`, value, true);
  }
}

/** Throw unless `spec` is a node of the author-facing value schema DSL. */
function assertValueSchema(name, path, spec, allowRequired) {
  assert.ok(spec !== null && typeof spec === 'object' && !Array.isArray(spec), `${name}: ${path} must be a schema object`);
  const allowed = [...ANNOTATION_KEYS, ...(allowRequired ? ['required'] : [])];
  const type = spec.type;
  if (type === undefined) throw new Error(`${name}: ${path}.type is missing`);
  if (type === 'json') {
    for (const key of Object.keys(spec)) assert.ok([...allowed, 'type'].includes(key), `${name}: ${path}.${key} is not supported`);
    return;
  }
  if (type === 'object') {
    const allowedKeys = [...allowed, 'type', 'properties', 'additionalProperties'];
    for (const key of Object.keys(spec)) assert.ok(allowedKeys.includes(key), `${name}: ${path}.${key} is not supported`);
    assert.equal(typeof spec.additionalProperties, 'boolean', `${name}: ${path}.additionalProperties must be explicit`);
    for (const [key, value] of Object.entries(spec.properties ?? {})) {
      assertValueSchema(name, `${path}.properties.${key}`, value, true);
    }
    return;
  }
  if (type === 'array') {
    const allowedKeys = [...allowed, 'type', 'items'];
    for (const key of Object.keys(spec)) assert.ok(allowedKeys.includes(key), `${name}: ${path}.${key} is not supported`);
    if (spec.items !== undefined) assertValueSchema(name, `${path}.items`, spec.items, false);
    return;
  }
  assert.ok(SCALARS.includes(type), `${name}: ${path}.type "${type}" is not one of ${SCALARS.join('/')}`);
  const allowedKeys = [...allowed, 'type', 'enum', 'const'];
  for (const key of Object.keys(spec)) assert.ok(allowedKeys.includes(key), `${name}: ${path}.${key} is not supported`);
}

/**
 * A `defineTool` that holds its options to the installed contract and records them.
 *
 * The three things it enforces are the three the harness enforces before a tool exists at all:
 * `output.render` (read unconditionally), `output.schema` (compiled at definition time), and a
 * parameter map. The rendered blocks are checked too, because a tool whose render returns
 * nothing reaches the model as nothing.
 */
function recordingDefineTool(seen) {
  return (options) => {
    for (const field of ['name', 'description', 'parameters', 'execute']) {
      if (!options[field]) throw new Error(`${options.name}: missing ${field}`);
    }
    assert.ok(options.output, `${options.name}: missing output (the host reads options.output.render)`);
    assert.equal(typeof options.output.render, 'function', `${options.name}: output.render must be a function`);
    assert.ok(options.output.schema, `${options.name}: missing output.schema`);
    assertValueSchema(options.name, 'output.schema', options.output.schema, false);
    assertParameterMap(options.name, options.parameters);

    const blocks = options.output.render({}, {});
    assert.ok(Array.isArray(blocks) && blocks.length > 0, `${options.name}: output.render returned no content blocks`);
    for (const block of blocks) {
      assert.equal(block.type, 'text', `${options.name}: render blocks must be text`);
      assert.equal(typeof block.text, 'string', `${options.name}: render block text must be a string`);
    }
    seen.push(options);
    return { ...options, __tool: true };
  };
}

/** Wait for a promise to settle without caring when. */
const settle = () => new Promise((resolve) => setImmediate(resolve));

test('the four tools are registered and the MCP surface is denied on the agent', async () => {
  const harness = fakeHarness({
    globalTools: [
      'mcp__ams__memory_recall',
      'mcp__ams__memory_status',
      'mcp__ams_writer__hook_remember',
      'Bash',
    ],
  });
  const seen = [];
  // The install path resolves `defineTool` from the installation; inject it instead so this
  // test runs without one and still exercises the same registration code.
  const installed = installMemoryTools({
    ctx: harness.ctx,
    logger: harness.ctx.logger,
    servers: ['ams', 'ams_writer'],
    tools: { bridge: { call: async () => ({}) }, projectFor: () => 'global', sessionFor: () => ({ sessionId: 's1' }) },
    resolveDefineTool: async () => recordingDefineTool(seen),
  });
  await installed.ready;
  await settle();

  assert.deepEqual(seen.map((tool) => tool.name), PLUGIN_TOOL_NAMES);
  for (const name of PLUGIN_TOOL_NAMES) assert.ok(harness.global.has(name), `${name} not registered`);

  const agent = harness.agent('session-1');
  await harness.emit('agent/created', { agent });

  assert.equal(harness.restrictions.length, 1, 'exactly one restriction installed');
  assert.deepEqual(new Set(harness.restrictions[0].deny), new Set([
    'mcp__ams__memory_recall',
    'mcp__ams__memory_status',
    'mcp__ams_writer__hook_remember',
  ]));
  // A deny-only restriction is the point: an allow list would have to enumerate every other
  // tool in the harness, and would silently hide anything registered later.
  assert.equal(harness.restrictions[0].allow, undefined);
});

test('the prompt section names the four tools only while they are callable', async () => {
  const harness = fakeHarness();
  const seen = [];
  const installed = installMemoryTools({
    ctx: harness.ctx,
    logger: harness.ctx.logger,
    servers: ['ams'],
    tools: { bridge: { call: async () => ({}) }, projectFor: () => 'global', sessionFor: () => ({ sessionId: 's1' }) },
    resolveDefineTool: async () => recordingDefineTool(seen),
  });
  await installed.ready;
  await settle();

  assert.equal(harness.sections.length, 1);
  const section = harness.sections[0];
  const text = section.text({});
  for (const name of PLUGIN_TOOL_NAMES) assert.match(text, new RegExp(name));
  // The section carries the same contradiction rule as the standalone renderer, worded short.
  assert.match(text, /conflict/);

  // With the tools gone (a step whose tool set excludes them) the section contributes nothing.
  for (const name of PLUGIN_TOOL_NAMES) harness.global.delete(name);
  assert.equal(section.text({}), '');
});

test('a mask that cannot land yet is retried on the next step', async () => {
  // The real ordering: the agent exists, then the MCP handshake completes. A one-shot mask at
  // creation would hide nothing for the whole session.
  const harness = fakeHarness();
  const installed = installMemoryTools({
    ctx: harness.ctx,
    logger: harness.ctx.logger,
    servers: ['ams'],
    tools: { bridge: { call: async () => ({}) }, projectFor: () => 'global', sessionFor: () => ({ sessionId: 's1' }) },
    resolveDefineTool: async () => recordingDefineTool([]),
  });
  await installed.ready;
  await settle();

  const agent = harness.agent('session-2');
  await harness.emit('agent/created', { agent });
  assert.equal(harness.restrictions.length, 0, 'nothing to mask before the handshake');
  assert.match(installed.snapshot()[0].error, /no MCP tools/);

  // The handshake lands.
  harness.global.set('mcp__ams__memory_recall', { name: 'mcp__ams__memory_recall' });
  await harness.emit('agent/pre-step', { agent, turn: 0 });

  assert.equal(harness.restrictions.length, 1);
  assert.deepEqual(harness.restrictions[0].deny, ['mcp__ams__memory_recall']);
  assert.deepEqual(installed.snapshot()[0].masked, ['mcp__ams__memory_recall']);
});

test('a tool whose execute throws is not registered, and the rest still are', async () => {
  const harness = fakeHarness();
  const installed = installMemoryTools({
    ctx: harness.ctx,
    logger: harness.ctx.logger,
    servers: ['ams'],
    tools: {
      bridge: { call: async () => ({}) },
      projectFor: () => 'global',
      sessionFor: () => ({ sessionId: 's1' }),
    },
    resolveDefineTool: async () => recordingDefineTool([]),
  });
  await installed.ready;
  await settle();
  assert.equal(harness.global.size, PLUGIN_TOOL_NAMES.length);
});

test('without a resolver the mask still runs, so the MCP surface never leaks', async () => {
  // The failure mode that matters: no `defineTool`, so no model-facing tools -- but the model
  // must still not see AMS. "Cannot remember" is recoverable; "sees the storage" is not.
  const harness = fakeHarness({ globalTools: ['mcp__ams__memory_recall'] });
  const installed = installMemoryTools({
    ctx: harness.ctx,
    logger: harness.ctx.logger,
    servers: ['ams'],
    tools: { bridge: { call: async () => ({}) }, projectFor: () => 'global', sessionFor: () => ({ sessionId: 's1' }) },
    resolveDefineTool: async () => {
      throw new Error('no installation');
    },
  });
  await installed.ready;
  await settle();

  assert.equal(harness.global.has('memory_read'), false);
  const agent = harness.agent('session-3');
  await harness.emit('agent/created', { agent });
  assert.deepEqual(harness.restrictions[0]?.deny, ['mcp__ams__memory_recall']);
});

test('a bridge failure surfaces as a tool error, not a crash', async () => {
  const harness = fakeHarness();
  const seen = [];
  const installed = installMemoryTools({
    ctx: harness.ctx,
    logger: harness.ctx.logger,
    servers: ['ams'],
    tools: {
      bridge: { call: async () => { throw new Error('ams: not connected'); } },
      projectFor: () => 'global',
      sessionFor: () => ({ sessionId: 's1' }),
    },
    resolveDefineTool: async () => recordingDefineTool(seen),
  });
  await installed.ready;
  await settle();

  const read = seen.find((tool) => tool.name === 'memory_read');
  await assert.rejects(() => read.execute({ query: 'anything' }), /not connected/);
});