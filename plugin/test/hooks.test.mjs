/**
 * The four hooks, against a fake harness.
 *
 * What is worth testing here is not that the code runs — it is the six things that would fail
 * silently in production and cannot be seen from a unit test of a pure function:
 *
 * - the brief arrives once, on the first admitted step, tagged as the plugin's own, and not at all
 *   when one is already in the history;
 * - a turn record carries the human request and the assistant's conclusion, and nothing else;
 * - a compaction copies the text *before* the surface is replaced, then writes afterwards;
 * - 记住 nudges the model towards `memory_add` and never writes memory itself;
 * - a failing AMS degrades to "no memory" instead of failing the turn;
 * - the plugin's own injected text is never mistaken for the user speaking.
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

function assistant(id, text, extra = []) {
  return { id, role: 'assistant', content: [{ type: 'text', text }, ...extra] };
}

function toolResult(id, text) {
  return { id, role: 'tool', content: [{ type: 'text', text }], source: { kind: 'tool' } };
}

/**
 * A session whose surface is what the tests say it is, with `compaction/start` able to clear it —
 * which is what makes "the snapshot copied the text in time" observable.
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
      currentInitiator: () => [...live.values()].at(-1) ?? null,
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
    // Short enough that a hung fake fails the test rather than the suite's timeout.
    turns: { waitMs: 200 },
    snapshot: { timeoutMs: 2_000 },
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
 * `session/event` can resolve a session back to its agent. `fakeCtx` records the harness it built,
 * which is what makes the registration visible here without threading it through.
 */
function makeAgent(session) {
  const agent = new FakeAgent(session);
  latestHarness.ctx.agents.track(agent);
  return agent;
}

const BRIEF = {
  project: 'demo',
  active: { blocked: [], ready: [{ fact_id: 'f_2', statement: '写迁移脚本', fact_type: 'plan' }] },
  recent: [{ fact_id: 'f_3', statement: '拆了迁移脚本', fact_type: 'progress' }],
  related: [{ fact_id: 'f_4', statement: '回填走后台任务', fact_type: 'decision', via: 'refines', from: 'f_3' }],
  checkpoint: { fact_id: 'f_5', statement: '检查点 demo 会话sess-1 compaction 第2轮' },
  counts: { blocked: 0, ready: 1, recent: 1, related: 1 },
};

const EMPTY_BRIEF = {
  project: 'demo',
  active: { blocked: [], ready: [] },
  recent: [],
  related: [],
  checkpoint: null,
  counts: { blocked: 0, ready: 0, recent: 0, related: 0 },
};

/** The default AMS answers, by registered tool name. */
function amsReplies(overrides = {}) {
  const table = {
    [toolName(READ_SERVER, 'hook_brief')]: BRIEF,
    [toolName(WRITE_SERVER, 'hook_turn')]: {
      file_path: 'sessions/demo/sess-1.md',
      round: 1,
      blocks: ['sess0001-t1-b0', 'sess0001-t1-b1'],
      appended: true,
      stored: 1,
      extracted: true,
    },
    [toolName(WRITE_SERVER, 'hook_snapshot')]: {
      file_path: 'sessions/demo/sess-1.md',
      round: 2,
      blocks: ['sess0001-t2-b0'],
      appended: true,
      checkpoint_fact_id: 'f_cp',
    },
    [toolName(WRITE_SERVER, 'hook_remember')]: {
      stored: [{ fact_id: 'f_9', statement: '部署窗口定在周四晚八点' }],
      block_id: 'sess0001-t1-b0',
      file_path: 'sessions/demo/sess-1.md',
    },
    ...overrides,
  };
  return (name, args) => {
    const answer = table[name];
    return typeof answer === 'function' ? answer(args) : answer;
  };
}

const callsTo = (harness, server, tool) =>
  harness.calls.filter((call) => call.name === toolName(server, tool));

// -------------------------------------------------------------------- brief

test('the brief arrives on the first step, once, with the four sections', async () => {
  const session = new FakeSession('sess-1', [human('m1', '你好')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.step(agent, 1);
  await harness.step(agent, 1);

  assert.equal(agent.injected.length, 1, 'the brief must not be re-injected on every step');
  const [brief] = agent.injected;
  assert.equal(brief.source.kind, 'atom-memory');
  assert.equal(brief.source.form, 'brief');
  const text = brief.content[0].text;
  for (const heading of ['### 活跃任务', '### 近期工作', '### 一跳上下文', '### 最新检查点']) {
    assert.ok(text.includes(heading), `${heading} missing from the brief`);
  }

  // Asked with the resolved project fence and the two section bounds, which is what AMS reads.
  const [request] = callsTo(harness, READ_SERVER, 'hook_brief');
  assert.equal(request.args.project, 'demo');
  assert.equal(request.args.recent, harness.config.brief.limit);
  assert.equal(request.args.related, harness.config.brief.related);
});

test('the brief is started at agent creation, not only at the first step', async () => {
  const session = new FakeSession('sess-1', [human('m1', '你好')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.emit('agent/created', { agent });
  await harness.hooks.settle();
  assert.equal(callsTo(harness, READ_SERVER, 'hook_brief').length, 1);

  // The first step reuses the same in-flight/已完成 promise instead of asking again.
  await harness.step(agent, 1);
  assert.equal(callsTo(harness, READ_SERVER, 'hook_brief').length, 1);
});

test('a brief already in the visible history is not injected again', async () => {
  const restored = {
    id: 'm0',
    role: 'user',
    content: [{ type: 'text', text: '<!-- ams-brief project=demo at=earlier -->\n## 记忆简报' }],
    source: { kind: 'atom-memory', form: 'brief' },
  };
  const session = new FakeSession('sess-1', [restored, human('m1', '继续')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.step(agent, 1);

  assert.equal(agent.injected.length, 0);
  assert.equal(callsTo(harness, READ_SERVER, 'hook_brief').length, 0, 'no query is spent on a brief we have');
});

test('an empty memory injects nothing at all', async () => {
  const session = new FakeSession('sess-1', [human('m1', '你好')]);
  const harness = fakeCtx({ reply: amsReplies({ [toolName(READ_SERVER, 'hook_brief')]: EMPTY_BRIEF }) });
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

test('a throwing brief is recorded, and the step still enters', async () => {
  const session = new FakeSession('sess-1', [human('m1', '你好')]);
  const harness = fakeCtx({
    reply: amsReplies({ [toolName(READ_SERVER, 'hook_brief')]: new Error('sidecar died') }),
  });
  const agent = makeAgent(session);

  const decisions = await harness.step(agent, 1);
  assert.equal(decisions[0].kind, 'enter');
  assert.match(harness.hooks.snapshot()[0].errors[0].message, /sidecar died/);
});

// --------------------------------------------------------------------- turns

test('a settled turn records the human request and the conclusion, and nothing else', async () => {
  const session = new FakeSession('sess-2', [
    human('m1', '上一轮'),
    assistant('m2', '上一轮的回答'),
    toolResult('t1', '构建日志'),
    human('m3', '把迁移脚本拆成两步'),
    assistant('m4', '拆好了，回填走后台任务', [{ type: 'reasoning', text: '先想想' }]),
  ]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.emit('agent/turn-stopping', { agent, turn: 3 });
  await harness.hooks.settle();

  const [record] = callsTo(harness, WRITE_SERVER, 'hook_turn');
  assert.ok(record, 'the turn must reach the writer server');
  assert.equal(record.args.turn, 3);
  assert.equal(record.args.project, 'demo');
  assert.equal(record.args.session_id, 'sess-2');
  assert.deepEqual(record.args.messages, [
    { role: 'user', text: '把迁移脚本拆成两步' },
    { role: 'assistant', text: '拆好了，回填走后台任务' },
  ]);
  assert.equal(record.args.extract, true);
});

test('the turn record never carries the plugin\'s own injected text', async () => {
  const session = new FakeSession('sess-2', [human('m1', '做事')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.step(agent, 1); // injects the brief
  session.push(assistant('m2', '做完了'));
  await harness.emit('agent/turn-stopping', { agent, turn: 1 });
  await harness.hooks.settle();

  const [record] = callsTo(harness, WRITE_SERVER, 'hook_turn');
  assert.deepEqual(record.args.messages, [
    { role: 'user', text: '做事' },
    { role: 'assistant', text: '做完了' },
  ]);
});

test('a turn with no conversation writes nothing', async () => {
  const session = new FakeSession('sess-2', [toolResult('t1', '只有工具输出')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.emit('agent/turn-stopping', { agent, turn: 1 });
  await harness.hooks.settle();

  assert.deepEqual(callsTo(harness, WRITE_SERVER, 'hook_turn'), []);
});

test('an aborted turn writes nothing', async () => {
  const session = new FakeSession('sess-3', [human('m1', '做事')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  const controller = new AbortController();
  controller.abort();
  await harness.emit('agent/turn-stopping', { agent, turn: 1, signal: controller.signal });
  await harness.hooks.settle();

  assert.deepEqual(callsTo(harness, WRITE_SERVER, 'hook_turn'), []);
});

test('a failed turn record is kept in the session state, and the boundary is not failed', async () => {
  const session = new FakeSession('sess-4', [human('m1', '做事')]);
  const harness = fakeCtx({
    reply: amsReplies({ [toolName(WRITE_SERVER, 'hook_turn')]: new Error('database is locked') }),
  });
  const agent = makeAgent(session);

  await harness.emit('agent/turn-stopping', { agent, turn: 1 });
  await harness.hooks.settle();

  const state = harness.hooks.snapshot().find((entry) => entry.id === 'sess-4');
  assert.match(state.errors.at(-1).message, /database is locked/);
});

test('turns can be switched off, and then nothing is recorded', async () => {
  const session = new FakeSession('sess-5', [human('m1', '做事')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);
  harness.config.turns.enabled = false;

  await harness.emit('agent/turn-stopping', { agent, turn: 1 });
  await harness.hooks.settle();

  assert.deepEqual(callsTo(harness, WRITE_SERVER, 'hook_turn'), []);
});

// ------------------------------------------------------------------ snapshot

test('a compaction copies the conversation before the surface is replaced', async () => {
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
  // The listener copies synchronously and writes on its queue, so the write lands later.
  await harness.hooks.settle();

  const [snapshot] = callsTo(harness, WRITE_SERVER, 'hook_snapshot');
  assert.ok(snapshot, 'compaction must force a snapshot');
  assert.equal(snapshot.args.reason, 'compaction');
  assert.deepEqual(snapshot.args.messages, [
    { role: 'user', text: '把迁移脚本拆成两步' },
    { role: 'assistant', text: '拆好了，回填走后台任务' },
  ]);
});

test('a snapshot is not taken for an unrelated session event', async () => {
  const session = new FakeSession('sess-6', [human('m1', '做事')]);
  const harness = fakeCtx({ reply: amsReplies() });
  makeAgent(session);

  await harness.emit('session/event', session, { type: 'session/flush', seq: 4 });
  await harness.hooks.settle();

  assert.deepEqual(callsTo(harness, WRITE_SERVER, 'hook_snapshot'), []);
});

test('a compaction with no write server records why, instead of pretending it wrote', async () => {
  const session = new FakeSession('sess-9', [human('m1', '做事')]);
  const harness = fakeCtx({ connected: [READ_SERVER], reply: amsReplies() });
  makeAgent(session);

  await harness.emit('session/event', session, { type: 'compaction/start', seq: 3 });
  await harness.hooks.settle();

  const state = harness.hooks.snapshot().find((entry) => entry.id === 'sess-9');
  assert.ok(state, 'the session must appear in the snapshot even when nothing was written');
  assert.match(state.errors.at(-1).message, /write server is not connected/);
});

// ------------------------------------------------------------------ remember

test('记住 nudges the model towards memory_add, and does not write memory itself', async () => {
  const session = new FakeSession('sess-10', [human('m1', '记住：部署窗口定在周四晚八点')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.step(agent, 1);

  // The write belongs to the model's tool call; the hook only points at it.
  assert.deepEqual(callsTo(harness, WRITE_SERVER, 'hook_remember'), []);

  const nudge = agent.injected.find((message) => message.source.form === 'remember');
  assert.ok(nudge, 'the model must be told that the user asked for a memory');
  assert.equal(nudge.source.forMessage, 'm1');
  assert.match(nudge.content[0].text, /memory_add/);
  assert.ok(nudge.content[0].text.includes('部署窗口定在周四晚八点'));
});

test('the nudge is not repeated for the same message, however many steps run', async () => {
  const session = new FakeSession('sess-10', [human('m1', '记住：周四上线')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.step(agent, 1);
  await harness.step(agent, 1);
  await harness.step(agent, 2);

  assert.equal(agent.injected.filter((message) => message.source.form === 'remember').length, 1);
});

test('a message with no instruction gets no nudge', async () => {
  const session = new FakeSession('sess-11', [human('m1', '看看这个函数')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  await harness.step(agent, 1);

  assert.equal(agent.injected.filter((message) => message.source.form === 'remember').length, 0);
});

test('a brief that quotes a remembered instruction does not cause a nudge', async () => {
  // The exact shape that would re-write memory on every startup if provenance were ignored.
  const session = new FakeSession('sess-12', [human('m1', '看看代码')]);
  const quoted = {
    ...BRIEF,
    recent: [{ fact_id: 'f_1', statement: '记住：部署窗口定在周四晚八点', fact_type: 'decision' }],
  };
  const harness = fakeCtx({
    reply: amsReplies({ [toolName(READ_SERVER, 'hook_brief')]: quoted }),
  });
  const agent = makeAgent(session);

  await harness.step(agent, 1);
  await harness.step(agent, 2);

  assert.equal(agent.injected.filter((message) => message.source.form === 'remember').length, 0);
});

test('记住 can be switched off, and then the model is never nudged', async () => {
  const session = new FakeSession('sess-13', [human('m1', '记住：周四上线')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);
  harness.config.remember.enabled = false;

  await harness.step(agent, 1);

  assert.equal(agent.injected.filter((message) => message.source.form === 'remember').length, 0);
});

// --------------------------------------------------------------------- misc

test('disposing the plugin removes every listener', async () => {
  const session = new FakeSession('sess-14', [human('m1', '你好')]);
  const harness = fakeCtx({ reply: amsReplies() });
  const agent = makeAgent(session);

  harness.hooks.dispose();
  await harness.step(agent, 1);

  assert.equal(agent.injected.length, 0);
  assert.deepEqual(harness.calls, []);
});
