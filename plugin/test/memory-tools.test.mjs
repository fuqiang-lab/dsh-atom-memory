/**
 * The model-facing memory surface.
 *
 * Two things are worth testing here, and they are the two that can fail silently: the mask must
 * name only tools that exist (an unknown name throws, and a thrown mask hides nothing at all),
 * and the prompt guidance must never name a tool the step cannot call.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { maskableNames, renderMemoryGuidance } from '../src/memory-tools.js';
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
    assert.match(renderMemoryGuidance(visible), /disagree/);
  }
});