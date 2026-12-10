/**
 * The dependency contract with Cordis.
 *
 * Reading a Service that `inject` does not declare throws instead of yielding `undefined`, and
 * the throw lands during load: the plugin fails and DSH exits 1. 0.2.0 read `ctx.systemPrompt`
 * for two prompt sections and never declared it, so *enabling* the plugin crashed the host with
 * `cannot get property "systemPrompt" without inject`.
 *
 * Neither direction of that contract is visible in a unit test that hands the code a fake
 * context, so both are pinned here against the real `inject` export: everything the plugin reads
 * must be declared, and everything declared must be something it reads.
 */

import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { inject } from '../index.js';
import { installMemoryTools } from '../src/memory-tools.js';

const here = dirname(fileURLToPath(import.meta.url));
const pluginRoot = join(here, '..');

/**
 * Members of a Cordis context that are API rather than Services.
 *
 * These need no `inject`: they are the context itself (event subscription, effects, logging,
 * service provision), not a capability another plugin registers.
 */
const CONTEXT_API = new Set([
  'on', 'off', 'effect', 'logger', 'provide', 'plugin', 'scope', 'get', 'set', 'emit',
  'extend', 'intercept', 'isolate', 'dispose',
]);

/** Every `ctx.<name>` read in one file, with comments stripped so prose cannot pass for a read. */
function servicesRead(file) {
  const source = readFileSync(file, 'utf8')
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/^\s*\/\/.*$/gm, '')
    .replace(/(^|[^:])\/\/.*$/gm, '$1');
  const names = new Set();
  for (const match of source.matchAll(/\bctx\.([A-Za-z_$][\w$]*)/g)) names.add(match[1]);
  return names;
}

/** The host half: the entry point plus every module it can reach. */
const hostSources = [
  join(pluginRoot, 'index.js'),
  ...readdirSync(join(pluginRoot, 'src'))
    .filter((file) => file.endsWith('.js'))
    .map((file) => join(pluginRoot, 'src', file)),
];

test('every service the plugin reads is declared in inject', () => {
  const declared = new Set(inject);
  const undeclared = [];
  for (const file of hostSources) {
    for (const service of servicesRead(file)) {
      if (CONTEXT_API.has(service) || declared.has(service)) continue;
      undeclared.push(`${file.slice(pluginRoot.length + 1)}: ctx.${service}`);
    }
  }
  assert.deepEqual(
    undeclared,
    [],
    `these reads fail the host load; declare them in index.js' inject: ${undeclared.join(', ')}`,
  );
});

test('every declared dependency is one the plugin reads', () => {
  const read = new Set();
  for (const file of hostSources) for (const service of servicesRead(file)) read.add(service);
  const dead = inject.filter((service) => !read.has(service));
  assert.deepEqual(dead, [], `inject declares services nothing reads: ${dead.join(', ')}`);
});

/**
 * A context that behaves like Cordis about undeclared Services: the read throws.
 *
 * Everything `inject` promises answers with a stub, so a load that stays inside the declaration
 * completes and a load that does not shows up as the host's own error text.
 */
function strictContext({ sections }) {
  const tools = {
    register: () => () => {},
    get: () => undefined,
    restrict: () => () => {},
    execute: async () => ({}),
  };
  const systemPrompt = {
    section: (section) => {
      sections.push(section);
      return () => {};
    },
    getSectionOrder: () => 10,
  };
  const known = {
    // Context API.
    on: () => () => {},
    effect: () => () => {},
    logger: { info: () => {}, warn: () => {}, debug: () => {} },
    // The declared Services.
    mcpManager: {},
    tools,
    agents: { get: () => null },
    systemPrompt,
    webServer: {},
    configEditor: {},
  };
  return new Proxy(known, {
    get(target, property) {
      if (typeof property === 'symbol') return undefined;
      if (property in target) return target[property];
      throw new Error(`cannot get property "${String(property)}" without inject`);
    },
  });
}

test('the install path stays inside the declared services', async () => {
  const sections = [];
  const ctx = strictContext({ sections });
  const installed = installMemoryTools({
    ctx,
    logger: ctx.logger,
    servers: ['ams'],
    tools: {
      bridge: { call: async () => ({}) },
      projectFor: () => 'global',
      sessionFor: () => ({ sessionId: 's1' }),
    },
    resolveDefineTool: async () => (options) => options,
  });
  await installed.ready;

  // Proof the path ran to the end rather than bailing early on a swallowed error.
  assert.equal(sections.length, 1, 'the memory guidance section was not installed');
  assert.equal(inject.includes('systemPrompt'), true);
});
