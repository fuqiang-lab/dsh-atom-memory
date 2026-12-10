/**
 * The bridge, against the batch contract DSH actually enforces.
 *
 * This file exists because of a failure that no other test in this suite could see: the bridge
 * used to call `ctx.tools.execute({ calls })` without a signal. DSH's scheduler reads
 * `signal.aborted` before it dispatches anything, so every call threw a `TypeError` that the
 * harness reports as "Tool batch execution failed". Hooks caught it and recorded a line nobody
 * read; the model tools answered with that message. The plugin ran, the prompts were installed,
 * and the database stayed empty for days.
 *
 * The fakes below are literal about that contract on purpose: the executor throws unless it is
 * given a signal, exactly as the installed one does.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { READ_SERVER, createBridge, toolName } from '../src/transport.js';

/** A dispatcher that enforces the signal contract and answers with one payload. */
function dispatcher(payload = { ok: true }) {
  const calls = [];
  const ctx = {
    tools: {
      async execute(input) {
        calls.push(input);
        // The first line of DSH's scheduler, in spirit: no signal, no dispatch.
        let aborted = input.signal.aborted;
        assert.equal(aborted, false);
        const entry = input.calls[0];
        return {
          calls: [
            {
              name: entry.name,
              value: {
                content: [{ type: 'text', text: JSON.stringify(payload) }],
                structuredContent: payload,
              },
            },
          ],
        };
      },
    },
  };
  return { ctx, calls };
}

test('a call carries the cancellation signal DSH requires', async () => {
  const { ctx, calls } = dispatcher({ context: 'deploys use the release branch' });
  const bridge = createBridge(ctx);

  const payload = await bridge.call(READ_SERVER, 'memory_recall', { query: 'deploy' });

  assert.deepEqual(payload, { context: 'deploys use the release branch' });
  assert.equal(calls.length, 1);
  const block = calls[0].calls[0];
  assert.equal(block.name, toolName(READ_SERVER, 'memory_recall'));
  // A model-shaped block: the scheduler parses `arguments` as raw JSON and keys results by id.
  assert.equal(block.type, 'tool-call');
  assert.equal(typeof block.id, 'string');
  assert.equal(block.arguments, JSON.stringify({ query: 'deploy' }));
  assert.ok(calls[0].signal instanceof AbortSignal, 'the batch must be dispatched with a signal');
  assert.equal(calls[0].signal.aborted, false);
});

test('every call gets its own deadline, and an unanswered call says so', async () => {
  const ctx = {
    tools: {
      execute: (input) =>
        new Promise((_resolve, reject) => {
          input.signal.addEventListener('abort', () => reject(input.signal.reason));
        }),
    },
  };
  const bridge = createBridge(ctx, { defaultTimeoutMs: 25 });

  // The message matters: "no answer within" names the budget, while the harness's wrapper would
  // have said "Tool batch execution failed" and blamed the batch instead of the call.
  await assert.rejects(
    () => bridge.call(READ_SERVER, 'memory_recall', { query: 'deploy' }),
    /no answer within 25 ms/,
  );
});

test('the caller signal reaches the dispatched batch, and cancelling it cancels the call', async () => {
  const controller = new AbortController();
  let dispatched = null;
  const ctx = {
    tools: {
      execute: (input) => {
        dispatched = input.signal;
        return new Promise((_resolve, reject) => {
          input.signal.addEventListener('abort', () => reject(input.signal.reason));
        });
      },
    },
  };
  const bridge = createBridge(ctx, { defaultTimeoutMs: 60_000 });

  const pending = bridge.call(READ_SERVER, 'memory_recall', { query: 'deploy' }, { signal: controller.signal });
  controller.abort(new Error('turn cancelled'));

  await assert.rejects(() => pending, /turn cancelled/);
  assert.equal(dispatched.aborted, true, 'the batch signal must follow the caller');
});

test('an explicit budget composes with the caller signal instead of replacing it', async () => {
  const controller = new AbortController();
  const ctx = {
    tools: {
      execute: (input) =>
        new Promise((_resolve, reject) => {
          input.signal.addEventListener('abort', () => reject(input.signal.reason));
        }),
    },
  };
  const bridge = createBridge(ctx, { defaultTimeoutMs: 60_000 });

  await assert.rejects(
    () => bridge.call(READ_SERVER, 'memory_recall', { query: 'deploy' }, { signal: controller.signal, timeoutMs: 15 }),
    /no answer within 15 ms/,
  );
  // The tighter budget fired; the turn itself is still live and may keep running.
  assert.equal(controller.signal.aborted, false);
});

test('an AMS error payload is reported with the tool it came from', async () => {
  const ctx = {
    tools: {
      async execute(input) {
        input.signal.aborted;
        return {
          calls: [
            {
              name: input.calls[0].name,
              isError: true,
              value: { content: [{ type: 'text', text: 'the side LLM refused the request' }] },
            },
          ],
        };
      },
    },
  };
  const bridge = createBridge(ctx);

  await assert.rejects(
    () => bridge.call(READ_SERVER, 'memory_recall', { query: 'deploy' }),
    (error) => {
      assert.match(error.message, /mcp__ams__memory_recall/);
      assert.match(error.message, /side LLM refused/);
      return true;
    },
  );
});

test('a dispatcher that returns nothing is an error, not an empty answer', async () => {
  const ctx = { tools: { async execute() { return { calls: [] }; } } };
  const bridge = createBridge(ctx);
  await assert.rejects(
    () => bridge.call(READ_SERVER, 'memory_recall', { query: 'deploy' }),
    /returned no result/,
  );
});
