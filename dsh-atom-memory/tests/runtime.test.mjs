import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';

import { BridgeError } from '../lib/bridge.js';
import { normalizeConfig } from '../lib/config.js';
import { MemoryRuntime, SessionState, messageText } from '../lib/runtime.js';

const packageDir = resolve(import.meta.dirname, '..');

class FakeBridge {
  constructor() {
    this.available = true;
    this.health = { available: true, providers: { embedding: 'hash', side_llm: 'heuristic' } };
    this.calls = [];
    this.handlers = {};
  }
  async configure() {
    return this.health;
  }
  async call(method, params) {
    this.calls.push({ method, params });
    const handler = this.handlers[method];
    if (!handler) throw new Error(`no handler for ${method}`);
    return handler(params);
  }
  async drain() {}
  async close() {}
}

function makeRuntime(overrides = {}, { prompts, bridge } = {}) {
  const config = normalizeConfig(overrides, { packageDir });
  const fake = bridge ?? new FakeBridge();
  const runtime = new MemoryRuntime({
    config,
    bridge: fake,
    rules: { rules: [] },
    prompts: prompts ?? {
      strategy: 'STRATEGY',
      renderDynamic: block => `DYN(${block})`,
    },
    logger: { info() {}, warn() {}, error() {}, debug() {} },
  });
  return { runtime, bridge: fake, config };
}

test('messageText reads string and content-block messages', () => {
  assert.equal(messageText({ role: 'user', content: 'hi' }), 'hi');
  assert.equal(
    messageText({ role: 'user', content: [{ type: 'text', text: 'a' }, { type: 'image' }, { type: 'text', text: 'b' }] }),
    'a\nb',
  );
  assert.equal(messageText(null), '');
});

test('second identical search is served from cache', async () => {
  const { runtime, bridge } = makeRuntime();
  bridge.handlers.search = () => ({ memories: [{ id: 'mem_1', data: 'x' }], degraded: [] });
  const state = runtime.stateFor('s1', { create: true });
  const first = await runtime.search(state, 'hello', 5);
  const second = await runtime.search(state, '  HELLO ', 5);
  assert.equal(first.cached, false);
  assert.equal(second.cached, true);
  assert.equal(bridge.calls.filter(call => call.method === 'search').length, 1);
});

test('search limit returns the documented error', async () => {
  const { runtime, bridge } = makeRuntime({ search_max_per_session: 2 });
  bridge.handlers.search = () => ({ memories: [], degraded: [] });
  const state = runtime.stateFor('s1', { create: true });
  await runtime.search(state, 'a', 5);
  await runtime.search(state, 'b', 5);
  const third = await runtime.search(state, 'c', 5);
  assert.equal(third.error, 'search_limit_reached');
  assert.ok(third.hint);
});

test('timeout falls back to the last successful result as stale', async () => {
  const { runtime, bridge } = makeRuntime();
  bridge.handlers.search = () => ({ memories: [{ id: 'mem_1', data: 'x' }], degraded: [] });
  const state = runtime.stateFor('s1', { create: true });
  await runtime.search(state, 'first', 5);
  bridge.handlers.search = () => {
    throw new BridgeError('timeout', 'too slow');
  };
  const result = await runtime.search(state, 'second', 5);
  assert.equal(result.stale, true);
  assert.equal(result.memories.length, 1);
});

test('already_injected is set from pre-injected ids', async () => {
  const { runtime, bridge } = makeRuntime();
  bridge.handlers.search = () => ({
    memories: [{ id: 'mem_1', data: 'x' }, { id: 'mem_2', data: 'y' }],
    degraded: [],
  });
  const state = runtime.stateFor('s1', { create: true });
  await runtime.preinject(state, 'first message');
  assert.equal(state.injected.length, 2);
  const result = await runtime.search(state, 'again', 5);
  assert.equal(result.memories[0].already_injected, true);
});

test('pre-injection renders the dynamic section and hides it when empty', async () => {
  const { runtime, bridge } = makeRuntime();
  const empty = runtime.dynamicSection('s1');
  assert.equal(empty, '');
  bridge.handlers.search = () => ({
    memories: [{ id: 'mem_1', data: '用户对花生过敏' }],
    degraded: [],
  });
  const state = runtime.stateFor('s1', { create: true });
  await runtime.preinject(state, '花生');
  const text = runtime.dynamicSection('s1');
  assert.match(text, /mem_1/);
  assert.match(text, /DYN/);
});

test('accepted writes are tracked and reconciled by search results', async () => {
  const { runtime, bridge } = makeRuntime();
  bridge.handlers.add_fact = () => ({ accepted: true, job_id: 'job_7' });
  const state = runtime.stateFor('s1', { create: true });
  const result = await runtime.addFacts(state, ['用户对花生过敏'], { reason: 'rules' });
  assert.equal(result.job_id, 'job_7');
  assert.equal(state.pendingWrites.size, 1);
  bridge.handlers.search = () => ({
    memories: [{ id: 'mem_9', data: '用户对花生过敏' }],
    degraded: [],
  });
  await runtime.search(state, '花生', 5);
  assert.equal(state.pendingWrites.size, 0);
});

test('flush sends buffered messages and clears the buffer', async () => {
  const { runtime, bridge } = makeRuntime();
  bridge.handlers.add_fact = () => ({ accepted: true, job_id: 'job_2' });
  const state = runtime.stateFor('s1', { create: true });
  state.buffer.push({ role: 'user', content: 'one' }, { role: 'user', content: 'two' });
  const result = await runtime.flush(state, 'test');
  assert.equal(result.flushed, 2);
  assert.equal(state.buffer.length, 0);
  const call = bridge.calls.find(item => item.method === 'add_fact');
  assert.deepEqual(call.params.texts, ['one', 'two']);
});

test('failed writes enter the retry queue and drain later', async () => {
  const { runtime, bridge } = makeRuntime({ retry_max_attempts: 3 });
  bridge.handlers.add_fact = () => {
    throw new BridgeError('storage_unavailable', 'db locked');
  };
  const state = runtime.stateFor('s1', { create: true });
  const result = await runtime.addFacts(state, ['a fact'], { reason: 'rules' });
  assert.equal(result.status, 'queued');
  assert.equal(runtime.retryQueue.length, 1);
  bridge.handlers.add_fact = () => ({ accepted: true, job_id: 'job_3' });
  await runtime.retryPass();
  assert.equal(runtime.retryQueue.length, 0);
});

test('buffer threshold triggers a flush at turn end', async () => {
  const { runtime, bridge } = makeRuntime({ fact_buffer_max_turns: 1, fact_buffer_max_messages: 20 });
  bridge.handlers.add_fact = () => ({ accepted: true, job_id: 'job_4' });
  const state = runtime.stateFor('s1', { create: true });
  state.buffer.push({ role: 'user', content: 'remember this' });
  state.bufferTurns = 1;
  await runtime.onTurnStopping(state);
  await new Promise(resolve => setTimeout(resolve, 20));
  assert.equal(state.buffer.length, 0);
  assert.ok(bridge.calls.some(call => call.method === 'add_fact'));
});

test('state context lists recent status lines and pending writes', () => {
  const { runtime } = makeRuntime();
  const state = runtime.stateFor('s1', { create: true });
  state.statusLines.push({ at: Date.now(), text: '本次检索部分路径降级。' });
  state.pendingWrites.set('job_1', { texts: ['x'], at: Date.now() });
  const text = runtime.stateContext('s1');
  assert.match(text, /记忆状态/);
  assert.match(text, /部分路径降级/);
  assert.match(text, /1 条写入/);
});

test('pending-write line is suppressed when a write status already explains it', () => {
  const { runtime } = makeRuntime();
  const state = runtime.stateFor('s1', { create: true });
  state.statusLines.push({ at: Date.now(), text: '已写入 1 条事实（job_1），数秒后可检索。' });
  state.pendingWrites.set('job_1', { texts: ['x'], at: Date.now() });
  const text = runtime.stateContext('s1');
  assert.match(text, /已写入 1 条事实/);
  assert.equal(text.includes('尚未在检索中确认'), false);
});

test('session end removes the state without a live backend', async () => {
  const { runtime } = makeRuntime();
  const state = runtime.stateFor('s1', { create: true });
  state.buffer.push({ role: 'user', content: 'x' });
  await runtime.onSessionEnd(state, 'test');
  assert.equal(runtime.sessions.has('s1'), false);
});

test('SessionState starts empty', () => {
  const state = new SessionState('a');
  assert.deepEqual(state.buffer, []);
  assert.equal(state.injectedIds.size, 0);
  assert.equal(state.bufferTurns, 0);
});

class MissingDependenciesBridge {
  constructor() {
    this.available = false;
    this.health = null;
  }
  async configure() {
    throw new BridgeError('missing_python_dependencies', 'missing Python packages: jieba', {
      missing: ['jieba'],
      packages: ['jieba'],
    });
  }
  async call() {
    throw new Error('the backend never configured');
  }
}

test('missing Python dependencies become an actionable backend problem', async () => {
  const { runtime } = makeRuntime(
    { ams_python: 'C:\\Python 3.14\\python.exe' },
    { bridge: new MissingDependenciesBridge() },
  );

  await assert.rejects(() => runtime.ensureBackend());
  assert.deepEqual(runtime.backendProblem, {
    code: 'missing_python_dependencies',
    modules: ['jieba'],
    packages: ['jieba'],
    python: 'C:\\Python 3.14\\python.exe',
    command: '"C:\\Python 3.14\\python.exe" -m pip install jieba',
  });

  const health = await runtime.health();
  assert.equal(health.available, false);
  assert.equal(health.problem.code, 'missing_python_dependencies');
  assert.match(runtime.problemDetail(), /缺少 Python 依赖 jieba/);
  assert.match(runtime.problemDetail(), /-m pip install jieba/);
});

test('pre-injection names the missing dependency instead of a generic failure', async () => {
  const { runtime } = makeRuntime({ ams_python: 'python' }, { bridge: new MissingDependenciesBridge() });
  const state = runtime.stateFor('s1', { create: true });
  await runtime.preinject(state, '我偏好简洁的回答');
  const last = state.statusLines.at(-1);
  assert.match(last.text, /缺少 Python 依赖 jieba/);
  assert.match(last.text, /python -m pip install jieba/);
});

test('a backend failure without a known remedy keeps the generic hint', async () => {
  const { runtime } = makeRuntime({}, {
    bridge: {
      available: false,
      health: null,
      async configure() {
        throw new BridgeError('sidecar_exited', 'AMS sidecar exited (code 1)');
      },
      async call() {
        throw new Error('unreachable');
      },
    },
  });
  await assert.rejects(() => runtime.ensureBackend());
  assert.equal(runtime.backendProblem, null);
  assert.equal(runtime.problemDetail(), '');
});
