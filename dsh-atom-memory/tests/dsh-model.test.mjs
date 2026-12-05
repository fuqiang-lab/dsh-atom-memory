import test from 'node:test';
import assert from 'node:assert/strict';

import {
  MAX_FACTS_PER_CALL,
  conversationOf,
  createDshExtractor,
  parseFacts,
} from '../lib/dsh-model.js';

test('facts are read from a plain or fenced JSON object', () => {
  assert.deepEqual(parseFacts('{"facts": ["用户偏爱 pytest"]}'), ['用户偏爱 pytest']);
  assert.deepEqual(parseFacts('```json\n{"facts": ["用户偏爱 pytest"]}\n```'), ['用户偏爱 pytest']);
  assert.deepEqual(parseFacts('["用户偏爱 pytest"]'), ['用户偏爱 pytest']);
  assert.deepEqual(parseFacts('{"facts": []}'), []);
  assert.deepEqual(parseFacts(''), []);
});

test('fact parsing dedupes, drops overlong entries, and caps the batch', () => {
  const long = 'x'.repeat(1001);
  const many = Array.from({ length: MAX_FACTS_PER_CALL + 5 }, (_, index) => `事实${index}`);
  const facts = parseFacts(JSON.stringify({ facts: ['重复', '重复', long, ...many] }));
  assert.equal(facts.length, MAX_FACTS_PER_CALL);
  assert.equal(facts[0], '重复');
  assert.ok(!facts.includes(long));
});

test('a non-JSON answer is an error, not an empty fact list', () => {
  assert.throws(() => parseFacts('我不确定'), /JSON/);
  assert.throws(() => parseFacts('{"items": []}'), /facts/);
});

test('the conversation keeps only user lines', () => {
  assert.equal(
    conversationOf([
      { role: 'user', content: '提交并推送' },
      { role: 'user', content: '好的，执行' },
      { role: 'user', content: '   ' },
    ]),
    'user: 提交并推送\nuser: 好的，执行',
  );
});

/** Fake DSH llm service that streams one canned answer. */
function fakeLlm(answer, { fail = null } = {}) {
  const calls = [];
  return {
    calls,
    prepareCall: async (config, signal) => {
      calls.push({ stage: 'prepareCall', config, signal });
      return {
        config,
        stream: async function* stream(options) {
          calls.push({ stage: 'stream', options });
          if (fail) throw fail;
          yield { type: 'text-delta', index: 0, text: answer };
          yield { type: 'finish', reason: { kind: 'stop' } };
        },
      };
    },
  };
}

test('the extractor calls the DSH default model and returns its facts', async () => {
  const llm = fakeLlm('{"facts": ["用户偏爱 pytest"]}');
  const extractor = createDshExtractor({
    getLlm: () => llm,
    getDefaultModel: () => ({ provider: 'deepseek-account', model: 'deepseek-flash' }),
    logger: { warn() {} },
    timeoutMs: 5000,
  });

  assert.equal(extractor.available(), true);
  assert.deepEqual(extractor.describe(), { provider: 'deepseek-account', model: 'deepseek-flash' });

  const facts = await extractor.extract({ user: 'user: 我喜欢用 pytest' });
  assert.deepEqual(facts, ['用户偏爱 pytest']);

  const prepared = llm.calls.find(call => call.stage === 'prepareCall');
  assert.equal(prepared.config.provider, 'deepseek-account');
  assert.equal(prepared.config.model, 'deepseek-flash');
  const streamed = llm.calls.find(call => call.stage === 'stream');
  assert.equal(streamed.options.system.includes('原子事实抽取器'), true);
  assert.equal(streamed.options.messages.length, 1);
  assert.equal(streamed.options.messages[0].role, 'user');
  assert.equal(streamed.options.messages[0].content[0].text, 'user: 我喜欢用 pytest');
});

test('no default model means the extractor is unavailable', () => {
  const extractor = createDshExtractor({
    getLlm: () => fakeLlm('{}'),
    getDefaultModel: () => null,
    logger: { warn() {} },
  });
  assert.equal(extractor.available(), false);
  assert.equal(extractor.describe(), null);
});

test('a model failure surfaces instead of yielding an empty fact list', async () => {
  const llm = fakeLlm('', { fail: new Error('quota exceeded') });
  const extractor = createDshExtractor({
    getLlm: () => llm,
    getDefaultModel: () => ({ provider: 'p', model: 'm' }),
    logger: { warn() {} },
  });
  await assert.rejects(() => extractor.extract({ user: 'user: hi' }), /quota exceeded/);
});
