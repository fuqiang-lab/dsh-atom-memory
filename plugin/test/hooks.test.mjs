/**
 * The hooks, against a fake harness.
 *
 * What is worth testing here is not that the code runs — it is the four things that would fail
 * silently in production and cannot be seen from a unit test of a pure function:
 *
 * - the brief arrives on the first admitted step, once, and is tagged as the plugin's own;
 * - 记住 fires on a human message and *never* on the plugin's own injected text;
 * - a failing AMS degrades to "no memory" instead of failing the turn;
 * - a checkpoint written before compaction carries the text that is about to be dropped.
 *
 * The fake is deliberately literal about DSH's contracts: `ctx.on` per event, a waterfall
 * `pre-step` whose `next()` returns the entering messages, a serial `turn-stopping`, the
 * `(session, event)` shape of `session/event`, and `ctx.tools.execute` answering the
 * `ToolBatchResult` it really answers — `{ results: [{ callId, result }] }`, where `result` is a
 * `ToolExecutionSuccess` carrying the MCP result `{ content, structuredContent }` under `value`.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { installHooks } from '../src/hooks.js';
import { resolveConfig } from '../src/config.js';
import { READ_SERVER, WRITE_SERVER, toolName } from '../src/transport.js';

// ------------------------------------------------------------------- fake DSH

function human(id, text) {
  return { id, role: 'user', content: [{ type: 'text', text }], source: { kind: 'user', rpcId: `rpc-${id}` } };
}

function assistant(id, text) {
  return { id, role: 'assistant', content: [{ type: 'text', text }] };
}

/**
 * A session whose surface is what the tests say it is, with `compaction/start` able to clear it
 * — which is what makes "the checkpoint copied the text in time" observable.
 */
class FakeSession {
  constructor(id, messages = []) {
    this.id = id;
    this.header = { cwd: 'D:/work/demo', createdAt: Date.now() };
    this.messages = [...messages];
  }

  deriveMessages() {
    return [...this.messages];
  }

  push(message) {
    this.messages.push(message);
    return message;
  }
}

class FakeAgent {
  constructor(session) {
    this.id = session.id;
    this.session = session;
    this.injected = [];
  }

  inject(message) {
    this.injected.push(message);
    // A real inject routes the message into the session, which is why a brief can otherwise be
    // mistaken for the user speaking on the next step.
    this.session.push(message);
  }
}

/** The most recently built harness: what `makeAgent` registers into. */
let latestHarness = null;

function fakeCtx({ connected = [READ_SERVER, WRITE_SERVER], reply = () => ({}) } = {}) {
  const listeners = new Map();
  const calls = [];
  const errors = [];
  const infos = [];
  const servers = new Map(connected.map((name) => [name, 'connected']));
  // Live agents by session id: `session/event` carries a session, and the hook has to find the
  // agent that owns it — the registry is the only thing that can answer that.
  const live = new Map();

  const ctx = {
    mcpManager: {
      list: () => [...servers].map(([name, state]) => ({ name, status: { state } })),
    },
    tools: {
      async execute(request) {
        // DSH's batch scheduler dereferences `signal` before it dispatches; a batch without one
        // fails as a whole with "Tool batch execution failed". Enforcing it here is what keeps a
        // hook that quietly stopped writing from passing its own tests.
        if (!(request?.signal instanceof AbortSignal)) {
          throw new TypeError("Cannot read properties of undefined (reading 'aborted')");
        }
        const entry = request?.calls?.[0];
        // `arguments` is the raw JSON string the executor parses, exactly as a model call would
        // carry it; parsing it here keeps the assertions about what AMS was asked.
        calls.push({
          name: entry?.name,
          args: typeof entry?.arguments === 'string' ? JSON.parse(entry.arguments) : entry?.arguments,
          signal: request.signal,
        });
        const payload = reply(entry?.name, entry?.arguments);
        if (payload instanceof Error) throw payload;
        const text = JSON.stringify(payload);
        return {
          results: [
            {
              callId: entry?.id,
              result: {
                isError: false,
                value: { content: [{ type: 'text', text }], structuredContent: payload },
                content: [{ type: 'text', text }],
              },
            },
          ],
          additionalContexts: [],
          concluded: false,
        };
      },
    },
    agents: {
      get: (id) => live.get(String(id)),
      /** What the harness does when an agent is created or disposed. */
      track: (agent) => live.set(String(agent.id), agent),
    },
    on(event, callback) {
      const list = listeners.get(event) ?? [];
      list.push(callback);
      listeners.set(event, list);
      return () => {
        const current = listeners.get(event) ?? [];
        listeners.set(event, current.filter((item) => item !== callback));
      };
    },
    logger: {
      info: (line) => infos.push(line),
      warn: (line) => errors.push(line),
    },
  };

  const config = resolveConfig({
    server: { db: 'D:/work/ams.sqlite3' },
    ams: { llmEndpoint: 'http://side-llm/v1', llmModel: 'summariser' },
    project: { id: 'demo' },
    checkpoint: { timeoutMs: 2_000 },
  });

  const hooks = installHooks({ ctx, config, logger: ctx.logger });

  /** Fire one event exactly as the harness would, and await whatever the listener returns. */
  const emit = async (event, ...args) => {
    const results = [];
    for (const callback of listeners.get(event) ?? []) results.push(await callback(...args));
    return results;
  };

  /** The pre-step waterfall: `next()` decides the entering messages, as the loop does. */
  const step = async (agent, turn, entering = agent.session.deriveMessages()) => {
    const results = [];
    for (const callback of listeners.get('agent/pre-step') ?? []) {
      results.push(
        await callback({ agent, turn, step: 1, messages: entering }, async () => ({ kind: 'enter', messages: entering })),
      );
    }
    return results;
  };

  return latestHarness = { ctx, config, hooks, calls, errors, infos, servers, emit, step };
}

/**
 * Create the agent the way the harness would: registered before any event reaches a hook, so
 * `session/event` can resolve a session back to its agent. `fakeCtx` records the harness it
 * built, which is what makes the registration visible here without threading it through.
 */
function makeAgent(session) {
  const agent = new FakeAgent(session);
  latestHarness.ctx.agents.track(agent);
  return agent;
}

const RECALL_HIT = {
  facts: ['f_1'],
  context: 'f_1 @ sessions/remember.md#s-t1-b0 [用户]',
  coverage_line: '',
  contradictions: [],
};
const NEXT_STEP = { blocked: [], ready: [{ statement: '写迁移脚本', fact_type: 'plan' }] };

/** The default AMS answers, by public tool name. */
function amsReplies(overrides = {}) {
  const table = {
    [toolName(READ_SERVER, 'memory_recall')]: RECALL_HIT,
    [toolName(READ_SERVER, 'memory_next_step')]: NEXT_STEP,
    [toolName(WRITE_SERVER, 'hook_remember')]: {
      stored: [{ fact_id: 'f_9', statement: '部署窗口定在周四晚八点', status: 'inserted' }],
      block_id: 'demo-t1-b0',
    },
    [toolName(WRITE_SERVER, 'hook_checkpoint')]: {
      fact_id: 'f_cp',
      note_fact_id: 'f_note',
      status: 'inserted',
      blocks: ['demo-t1-b0'],
    },
    ...overrides,
  };
  return (name, args) => {
    const answer = table[name];
    return typeof answer === 'function' ? answer(args) : answer;
  };
}

// -------------------------------------------------------------------- brief

test('the brief arrives on the first step, once, and is tagged as the plugin\'s own', async () => {
  const session = new FakeSession('sess-1', [human('m1', '你好')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.step(agent, 1);
  await harness.step(agent, 1);

  assert.equal(agent.injected.length, 1, 'the brief must not be re-injected on every step');
  const [brief] = agent.injected;
  assert.equal(brief.source.kind, 'atom-memory');
  assert.equal(brief.source.form, 'brief');
  assert.ok(brief.content[0].text.includes('记忆简报'));
  assert.ok(brief.content[0].text.includes('写迁移脚本'));

  // Recall is asked with the resolved project fence, which is what AMS fences retrieval on.
  const recall = harness.calls.find((call) => call.name === toolName(READ_SERVER, 'memory_recall'));
  assert.equal(recall.args.project, 'demo');
});

test('an empty memory injects nothing at all', async () => {
  const session = new FakeSession('sess-1', [human('m1', '你好')]);
  const harness = fakeCtx({
    reply: amsReplies({
      [toolName(READ_SERVER, 'memory_recall')]: { facts: [], context: '', coverage_line: '', contradictions: [] },
      [toolName(READ_SERVER, 'memory_next_step')]: { blocked: [], ready: [] },
    }),
  });
  const agent = makeAgent(session);

  await harness.step(agent, 1);
  assert.equal(agent.injected.length, 0);
});

test('a disconnected memory server is recorded and does not fail the step', async () => {
  const session = new FakeSession('sess-1', [human('m1', '你好')]);
  const harness = fakeCtx({ connected: [], reply: amsReplies() });
  const agent = makeAgent(session);

  const decisions = await harness.step(agent, 1);

  assert.equal(decisions[0].kind, 'enter', 'the step must still be admitted');
  assert.equal(agent.injected.length, 0);
  const [state] = harness.hooks.snapshot();
  assert.match(state.errors[0].message, /not connected/);
});

test('a throwing recall is recorded, and the step still enters', async () => {
  const session = new FakeSession('sess-1', [human('m1', '你好')]);
  const harness = fakeCtx({
    reply: amsReplies({
      [toolName(READ_SERVER, 'memory_recall')]: new Error('sidecar died'),
    }),
  });
  const agent = makeAgent(session);

  const decisions = await harness.step(agent, 1);
  assert.equal(decisions[0].kind, 'enter');
  assert.match(harness.hooks.snapshot()[0].errors[0].message, /sidecar died/);
});

// ----------------------------------------------------------------- remember

test('记住 stores the instruction through AMS and confirms with the stored facts', async () => {
  const session = new FakeSession('sess-2', [human('m1', '记住：部署窗口定在周四晚八点')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.step(agent, 1);

  const remember = harness.calls.find((call) => call.name === toolName(WRITE_SERVER, 'hook_remember'));
  assert.ok(remember, 'the instruction must reach the writer server');
  assert.equal(remember.args.instruction, '部署窗口定在周四晚八点');
  assert.equal(remember.args.project, 'demo');
  assert.equal(remember.args.session_id, 'sess-2');

  // The confirmation is the last injected message: the brief came first on the same step.
  const confirmation = agent.injected.at(-1);
  assert.equal(confirmation.source.form, 'remember');
  assert.ok(confirmation.content[0].text.includes('部署窗口定在周四晚八点'));
});

test('the same instruction is written once per turn, however many steps run', async () => {
  const session = new FakeSession('sess-2', [human('m1', '记住：周四上线')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.step(agent, 1);
  await harness.step(agent, 1);
  await harness.step(agent, 2);

  const writes = harness.calls.filter((call) => call.name === toolName(WRITE_SERVER, 'hook_remember'));
  // Once for turn 1 (steps 1-2 are the same turn), and once more for turn 2, where the same
  // words are a new instruction rather than a retry.
  assert.equal(writes.length, 2);
});

test('the plugin\'s own injected text is never an instruction', async () => {
  // A brief that quotes a stored "记住：…" fact is the exact shape that would re-write memory
  // on every startup if provenance were ignored.
  const session = new FakeSession('sess-3', [human('m1', '看看代码')]);
  const quoted = {
    facts: ['f_1'],
    context: '记住：部署窗口定在周四晚八点',
    coverage_line: '',
    contradictions: [],
  };
  const harness = fakeCtx({
    reply: amsReplies({ [toolName(READ_SERVER, 'memory_recall')]: quoted }),
  });
  const agent = makeAgent(session);

  await harness.step(agent, 1);
  await harness.step(agent, 2);

  const writes = harness.calls.filter((call) => call.name === toolName(WRITE_SERVER, 'hook_remember'));
  assert.equal(writes.length, 0);
});

test('an instruction the extractor rejects still tells the user, rather than staying silent', async () => {
  const session = new FakeSession('sess-4', [human('m1', '记住：好的')]);
  const harness = fakeCtx({
    reply: amsReplies({ [toolName(WRITE_SERVER, 'hook_remember')]: { stored: [] } }),
  });
  const agent = makeAgent(session);

  await harness.step(agent, 1);
  const message = agent.injected.at(-1);
  assert.equal(message.source.form, 'remember-empty');
  assert.match(message.content[0].text, /没有写入任何事实/);
});

test('a failed write is retried on the next step instead of being lost', async () => {
  const session = new FakeSession('sess-5', [human('m1', '记住：周四上线')]);
  let attempts = 0;
  const harness = fakeCtx({
    reply: amsReplies({
      [toolName(WRITE_SERVER, 'hook_remember')]: () => {
        attempts += 1;
        return attempts === 1 ? new Error('database is locked') : { stored: [{ fact_id: 'f_2', statement: '周四上线' }] };
      },
    }),
  });
  const agent = makeAgent(session);

  await harness.step(agent, 1);
  await harness.step(agent, 1);
  assert.equal(attempts, 2);
  assert.equal(agent.injected.at(-1).source.form, 'remember');
});

// --------------------------------------------------------------- checkpoint

test('a checkpoint before compaction keeps the text that compaction is about to drop', async () => {
  const session = new FakeSession('sess-6', [
    human('m1', '把迁移脚本拆成两步'),
    assistant('m2', '拆好了，回填走后台任务'),
  ]);
  // Declared before the harness so `makeAgent` registers into *this* fake's registry: a
  // `session/event` listener has only the session, and the registry is how it finds the agent.
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.emit('session/event', session, { type: 'compaction/start', seq: 9 });
  // The surface is replaced immediately after the event, as the real compaction does.
  session.messages.length = 0;
  // The listener snapshots synchronously and writes on its queue, so the write lands later.
  await harness.hooks.settle();

  const checkpoint = harness.calls.find((call) => call.name === toolName(WRITE_SERVER, 'hook_checkpoint'));
  assert.ok(checkpoint, 'compaction must force a checkpoint');
  assert.equal(checkpoint.args.reason, 'compaction');
  assert.ok(checkpoint.args.digest.includes('把迁移脚本拆成两步'), checkpoint.args.digest);
  assert.ok(checkpoint.args.digest.includes('回填走后台任务'), checkpoint.args.digest);
  assert.equal(checkpoint.args.users, 1);
});

test('a turn boundary does not checkpoint unless it is asked to', async () => {
  const session = new FakeSession('sess-6', [human('m1', '做事'), assistant('m2', '做过')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.emit('agent/turn-stopping', { agent, turn: 1 });
  await harness.hooks.settle();

  assert.equal(
    harness.calls.filter((call) => call.name === toolName(WRITE_SERVER, 'hook_checkpoint')).length,
    0,
  );
});

test('a turn checkpoint runs when enabled, and respects the cooldown', async () => {
  const session = new FakeSession('sess-7', [human('m1', '做事'), assistant('m2', '做过')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);
  harness.config.checkpoint.onTurn = true;
  harness.config.checkpoint.minTurnGap = 2;
  // Period 1 isolates the cooldown: without it every turn would be "not due", and a test that
  // passes because nothing is due has not checked the cooldown at all.
  harness.config.checkpoint.turnEvery = 1;

  await harness.emit('agent/turn-stopping', { agent, turn: 1 });
  await harness.hooks.settle();
  await harness.emit('agent/turn-stopping', { agent, turn: 2 });
  await harness.hooks.settle();
  await harness.emit('agent/turn-stopping', { agent, turn: 3 });
  await harness.hooks.settle();
  await harness.emit('agent/turn-stopping', { agent, turn: 4 });
  await harness.hooks.settle();

  const turns = harness.calls.filter((call) => call.name === toolName(WRITE_SERVER, 'hook_checkpoint'));
  // Turn 1 writes (nothing written yet); 2 and 3 are inside the two-turn cooldown; 4 is due.
  assert.deepEqual(
    turns.map((call) => call.args.reason),
    ['turn', 'turn'],
  );
});

test('an aborted turn writes nothing', async () => {
  const session = new FakeSession('sess-8', [human('m1', '做事')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);
  harness.config.checkpoint.onTurn = true;

  const controller = new AbortController();
  controller.abort();
  await harness.emit('agent/turn-stopping', { agent, turn: 1, signal: controller.signal });
  await harness.hooks.settle();

  const writes = harness.calls.filter((call) => call.name === toolName(WRITE_SERVER, 'hook_checkpoint'));
  assert.deepEqual(writes, [], 'an aborted turn must not write a checkpoint');
});

test('a compaction with no write server records why, instead of pretending it wrote', async () => {
  const session = new FakeSession('sess-9', [human('m1', '做事')]);
  const harness = fakeCtx({ connected: [READ_SERVER], reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.emit('session/event', session, { type: 'compaction/start', seq: 3 });
  await harness.hooks.settle();

  const state = harness.hooks.snapshot().find((entry) => entry.id === 'sess-9');
  assert.ok(state, 'the session must appear in the snapshot even when nothing was written');
  assert.match(state.errors.at(-1).message, /write server is not connected/);
});

test('disposing the plugin removes every listener', async () => {
  const session = new FakeSession('sess-10', [human('m1', '你好')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  harness.hooks.dispose();
  await harness.step(agent, 1);

  assert.equal(agent.injected.length, 0);
});