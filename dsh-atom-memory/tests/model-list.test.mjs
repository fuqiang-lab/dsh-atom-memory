/**
 * `GET {endpoint}/models` probing behind the 记忆后端「读取模型列表」button.
 *
 * Every case here stubs `fetchImpl`: the point is what the Host does with each
 * answer (shape, status, transport failure), not that a real provider replies.
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import { BackendSettingsError } from '../lib/backend-settings.js';
import { MAX_MODELS, fetchModelList } from '../lib/model-list.js';

/** A fetch stand-in that records each request and answers with one response. */
function stubFetch(handler) {
  const calls = [];
  const impl = async (url, init) => {
    calls.push({ url, init });
    return handler(url, init);
  };
  impl.calls = calls;
  return impl;
}

function jsonResponse(payload, status = 200) {
  return {
    status,
    ok: status >= 200 && status < 300,
    json: async () => payload,
  };
}

/** The rejection code, so assertions name the failure instead of its wording. */
async function codeOf(promise) {
  try {
    await promise;
  } catch (error) {
    return error.code ?? error.name;
  }
  return 'resolved';
}

test('reads the documented OpenAI listing shape', async () => {
  const fetchImpl = stubFetch(() =>
    jsonResponse({ object: 'list', data: [{ id: 'text-embedding-3-small' }, { id: 'bge-m3' }] }),
  );
  const result = await fetchModelList({
    endpoint: ' https://api.example.com/v1/ ',
    apiKey: ' sk-test ',
    fetchImpl,
  });
  assert.deepEqual(result.models, ['text-embedding-3-small', 'bge-m3']);
  assert.equal(result.endpoint, 'https://api.example.com/v1');
  assert.equal(result.truncated, false);
  assert.equal(fetchImpl.calls.length, 1);
  assert.equal(fetchImpl.calls[0].url, 'https://api.example.com/v1/models');
  assert.equal(fetchImpl.calls[0].init.method, 'GET');
  assert.equal(fetchImpl.calls[0].init.headers.authorization, 'Bearer sk-test');
});

test('an empty key sends no Authorization header', async () => {
  const fetchImpl = stubFetch(() => jsonResponse({ data: [{ id: 'bge-m3' }] }));
  await fetchModelList({ endpoint: 'https://api.example.com/v1', apiKey: '', fetchImpl });
  assert.equal(fetchImpl.calls[0].init.headers.authorization, undefined);
});

test('tolerates gateway shapes and drops blanks and duplicates', async () => {
  const fetchImpl = stubFetch(() =>
    jsonResponse({
      models: [{ name: 'llama3' }, { model: 'qwen2.5' }, 'plain-id', 'llama3', { id: '   ' }],
    }),
  );
  const result = await fetchModelList({ endpoint: 'http://127.0.0.1:11434/v1', fetchImpl });
  assert.deepEqual(result.models, ['llama3', 'qwen2.5', 'plain-id']);
});

test('an unset endpoint is refused before any request goes out', async () => {
  const fetchImpl = stubFetch(() => jsonResponse({ data: [{ id: 'x' }] }));
  assert.equal(await codeOf(fetchModelList({ endpoint: '   ', fetchImpl })), 'endpoint_missing');
  assert.equal(fetchImpl.calls.length, 0);
});

test('a malformed endpoint fails exactly like a save would', async () => {
  const fetchImpl = stubFetch(() => jsonResponse({ data: [{ id: 'x' }] }));
  await assert.rejects(
    () => fetchModelList({ endpoint: 'api.example.com/v1', fetchImpl }),
    BackendSettingsError,
  );
  // The sidecar appends `/embeddings` itself, so this string is never savable
  // either: the probe must reject it instead of probing `/embeddings/models`.
  await assert.rejects(
    () => fetchModelList({ endpoint: 'https://api.example.com/v1/embeddings', fetchImpl }),
    BackendSettingsError,
  );
  assert.equal(fetchImpl.calls.length, 0);
});

test('a rejected key names the API key as the cause', async () => {
  const fetchImpl = stubFetch(() => jsonResponse({ error: 'unauthorized' }, 401));
  assert.equal(
    await codeOf(fetchModelList({ endpoint: 'https://api.example.com/v1', fetchImpl })),
    'unauthorized',
  );
  const forbidden = stubFetch(() => jsonResponse({ error: 'forbidden' }, 403));
  assert.equal(
    await codeOf(fetchModelList({ endpoint: 'https://api.example.com/v1', fetchImpl: forbidden })),
    'unauthorized',
  );
});

test('other statuses report the code instead of the body', async () => {
  const fetchImpl = stubFetch(() => jsonResponse({}, 404));
  assert.equal(
    await codeOf(fetchModelList({ endpoint: 'https://api.example.com/v1', fetchImpl })),
    'http_error',
  );
});

test('an unreachable endpoint keeps the transport reason', async () => {
  const fetchImpl = stubFetch(() => {
    throw new TypeError('fetch failed', { cause: new Error('connect ECONNREFUSED 127.0.0.1:1') });
  });
  try {
    await fetchModelList({ endpoint: 'http://127.0.0.1:1/v1', fetchImpl });
    assert.fail('expected a rejection');
  } catch (error) {
    assert.equal(error.code, 'endpoint_unreachable');
    assert.match(error.message, /ECONNREFUSED/);
  }
});

test('a timeout is reported as a timeout, not as a broken endpoint', async () => {
  const fetchImpl = stubFetch(() => {
    throw Object.assign(new Error('aborted'), { name: 'TimeoutError' });
  });
  assert.equal(
    await codeOf(fetchModelList({ endpoint: 'https://api.example.com/v1', fetchImpl, timeoutMs: 1500 })),
    'endpoint_timeout',
  );
});

test('non-JSON and empty listings stay distinguishable', async () => {
  const html = stubFetch(() => ({
    status: 200,
    ok: true,
    json: async () => {
      throw new SyntaxError('Unexpected token <');
    },
  }));
  assert.equal(
    await codeOf(fetchModelList({ endpoint: 'https://api.example.com/v1', fetchImpl: html })),
    'bad_payload',
  );
  const empty = stubFetch(() => jsonResponse({ data: [] }));
  assert.equal(
    await codeOf(fetchModelList({ endpoint: 'https://api.example.com/v1', fetchImpl: empty })),
    'no_models',
  );
});

test('a long listing is capped and flagged', async () => {
  const data = Array.from({ length: MAX_MODELS + 3 }, (_unused, index) => ({ id: `model-${index}` }));
  const fetchImpl = stubFetch(() => jsonResponse({ data }));
  const result = await fetchModelList({ endpoint: 'https://api.example.com/v1', fetchImpl });
  assert.equal(result.models.length, MAX_MODELS);
  assert.equal(result.truncated, true);
});
