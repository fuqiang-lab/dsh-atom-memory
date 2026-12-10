/**
 * The bridge, against the batch contract DSH actually enforces.
 *
 * This file exists because of two failures that no other test in this suite could see, both of
 * which left the plugin looking healthy while the database stayed empty:
 *
 * 1. The bridge called `ctx.tools.execute({ calls })` without a signal. DSH's scheduler reads
 *    `signal.aborted` before it dispatches anything, so every call threw a `TypeError` the
 *    harness reported as "Tool batch execution failed".
 * 2. The bridge then read the answer as `{ calls: [{ name, ... }] }`. DSH settles a batch as
 *    `{ results: [{ callId, result }], additionalContexts, concluded }`: there is no `calls`
 *    array and no tool name on an entry, so every successful call was reported as "the tool
 *    dispatcher returned no result".
 *
 * The fakes below are copied from `ToolBatchInput`/`ToolBatchResult` in
 * `@deepseek-ai/dsh-tools`, not invented: a signal-less batch throws, and an answer is a batch
 * of `{ callId, result }` entries whose outcome is a `ToolExecutionSuccess`
 * (`{ isError: false, value, content }`) or a `ToolExecutionFailure`
 * (`{ isError: true, error, content }`).
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { READ_SERVER, WRITE_SERVER, createBridge, toolName } from '../src/transport.js';

/** The MCP result shape, exactly as DSH's MCP client builds it for `value`. */
function mcpResult(payload) {
  return {
    content: [{ type: 'text', text: typeof payload === 'string' ? payload : JSON.stringify(payload) }],
    ...typeof payload === 'string' ? {} : { structuredContent: payload },
  };
}

/** One settled success, correlated to the call block the bridge produced. */
function success(block, payload) {
  return {
    callId: block.id,
    result: { isError: false, value: mcpResult(payload), content: [{ type: 'text', text: 'rendered' }] },
  };
}

/** One settled failure, correlated to the call block the bridge produced. */
function failure(block, text) {
  return {
    callId: block.id,
    result: {
      isError: true,
      error: { message: text, info: { name: 'Error', code: 'TOOL_ERROR' } },
      content: [{ type: 'text', text: `Error: ${text}` }],
    },
  };
}

/** A dispatcher that enforces the signal contract and settles one success. */
function dispatcher(payload = { ok: true }) {
  const calls = [];
  const ctx = {
    tools: {
      async execute(input) {
        calls.push(input);
        // The first line of DSH's scheduler, in spirit: no signal, no dispatch.
        assert.equal(input.signal.aborted, false);
        const block = input.calls[0];
        return { results: [success(block, payload)], additionalContexts: [], concluded: false };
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

test('the payload AMS computed is what the caller gets, not the MCP wrapper', async () => {
  // The regression: `value` is `{ content, structuredContent }`, and handing that wrapper to a
  // hook that reads `stored` is the same as handing it nothing.
  const payload = {
    stored: [{ fact_id: 'f1', statement: '回答一律使用中文', status: 'inserted', contradiction_with: [] }],
    conflicted: false,
  };
  const { ctx } = dispatcher(payload);
  const bridge = createBridge(ctx);

  assert.deepEqual(await bridge.call(WRITE_SERVER, 'hook_remember', { session_id: 's1', instruction: '记住' }), payload);
});

test('a server that sends only content text is still unwrapped', async () => {
  const payload = { facts: [{ fact_id: 'f1' }] };
  const ctx = {
    tools: {
      async execute(input) {
        const block = input.calls[0];
        return {
          results: [
            {
              callId: block.id,
              result: {
                isError: false,
                value: { content: [{ type: 'text', text: JSON.stringify(payload) }] },
                content: [{ type: 'text', text: 'rendered' }],
              },
            },
          ],
          additionalContexts: [],
          concluded: false,
        };
      },
    },
  };
  const bridge = createBridge(ctx);

  assert.deepEqual(await bridge.call(READ_SERVER, 'memory_recall', { query: 'deploy' }), payload);
});

test('an AMS error payload is reported with the tool it came from', async () => {
  const ctx = {
    tools: {
      async execute(input) {
        input.signal.aborted;
        return { results: [failure(input.calls[0], 'the side LLM refused the request')], additionalContexts: [], concluded: false };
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

test('a batch that answers for other calls is not matched to ours', async () => {
  // Correlation is by `callId`. With more than one entry nothing may be guessed, or a hook would
  // read another call's facts and write them under the wrong project.
  const ctx = {
    tools: {
      async execute() {
        return {
          results: [
            { callId: 'a', result: { isError: false, value: { ok: 1 }, content: [] } },
            { callId: 'b', result: { isError: false, value: { ok: 2 }, content: [] } },
          ],
          additionalContexts: [],
          concluded: false,
        };
      },
    },
  };
  await assert.rejects(
    () => createBridge(ctx).call(READ_SERVER, 'memory_recall', { query: 'deploy' }),
    /returned no result/,
  );
});

test('a dispatcher that settles nothing is an error, not an empty answer', async () => {
  const ctx = { tools: { async execute() { return { results: [], additionalContexts: [], concluded: false }; } } };
  const bridge = createBridge(ctx);
  await assert.rejects(
    () => bridge.call(READ_SERVER, 'memory_recall', { query: 'deploy' }),
    /returned no result/,
  );
});
