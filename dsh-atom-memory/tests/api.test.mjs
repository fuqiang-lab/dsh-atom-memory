import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';

import { BridgeError } from '../lib/bridge.js';
import { createSettingsHandler } from '../lib/api.js';
import { normalizeConfig } from '../lib/config.js';
import { buildToolDefinitions } from '../lib/tools.js';

const packageDir = resolve(import.meta.dirname, '..');
const config = normalizeConfig(
  { ams_lib_path: '/tmp/ams', ams_db_path: '/tmp/ams.sqlite3', graph_max_nodes: 50 },
  { packageDir },
);

class FakeRuntime {
  constructor() {
    this.scope = { tenant_id: 'test', user_id: 'u1', project_id: null };
    this.calls = [];
    this.updated = [];
    this.forgotten = [];
    this.bridge = {
      call: async (method, params) => {
        this.calls.push({ method, params });
        if (method === 'add_facts') return { accepted: true, memory_ids: ['mem_1'], duplicates: 0 };
        if (method === 'add_fact') return { accepted: true, job_id: 'job_1', memory_ids: [] };
        throw new Error(`unexpected ${method}`);
      },
    };
  }
  async health() {
    return { available: true, detail: '', health: { providers: { embedding: 'hash' } } };
  }
  async listMemories(params) {
    this.calls.push({ method: 'list', params });
    return { items: [{ id: 'mem_1', data: 'x', source: 'manual' }], total: 1, page: params.page, page_size: params.page_size };
  }
  async ensureBackend() {}
  async backendView() {
    return {
      mode: 'dsh',
      side_llm: { endpoint: '', model: '', api_key_set: false },
      embedding: { endpoint: '', model: 'text-embedding-3-small', dim: 1024, api_key_set: false },
      saved: {},
      plugin_config: { side_llm_endpoint: '', embedding_endpoint: '' },
      dsh_model: { provider: 'deepseek-account', model: 'deepseek-flash' },
      dsh_available: true,
    };
  }
  async applyBackendSettings(patch) {
    this.applied = patch;
    const view = await this.backendView();
    view.saved = { side_llm_endpoint: patch.side_llm_endpoint ?? '' };
    view.mode = patch.side_llm_endpoint ? 'endpoint' : 'dsh';
    return view;
  }
  async updateMemory(id, data) {
    this.updated.push({ id, data });
    if (data === 'dup') throw new BridgeError('DuplicateMemoryError', 'duplicate hash');
    return { memory_id: id, data, entity_link_status: 'linked' };
  }
  async forget(_state, id) {
    this.forgotten.push(id);
    return { memory_id: id, status: 'forgotten' };
  }
  async exportGraph(maxNodes) {
    return { nodes: [], edges: [], truncated: false, maxNodes };
  }
  async exportSnapshot(includeVectors) {
    return { bytes: Buffer.from(JSON.stringify({ schema_version: '1.0', vectors: includeVectors })).toString('base64') };
  }
  async importSnapshot(bytes, mode, confirm) {
    this.calls.push({ method: 'import_snapshot', params: { mode, confirm } });
    return { imported: 1, skipped_duplicate: 0, failed: 0, mode, confirm };
  }
}

function handlerWith(runtime = new FakeRuntime()) {
  return {
    runtime,
    handler: createSettingsHandler({ runtime, config, logger: { error() {} } }),
  };
}

function get(url) {
  return new Request(`http://localhost/api/atom-memory${url}`, { method: 'GET' });
}

function post(body) {
  return new Request('http://localhost/api/atom-memory', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
}

test('health reports scope and config', async () => {
  const { handler } = handlerWith();
  const response = await handler(get('?action=health'));
  const body = await response.json();
  assert.equal(response.status, 200);
  assert.equal(body.ok, true);
  assert.equal(body.backend.available, true);
  assert.equal(body.backend.problem, null);
  assert.equal(body.scope.tenant_id, 'dsh');
  assert.equal(body.config.graph_max_nodes, 50);
});

test('health carries the actionable backend problem', async () => {
  const runtime = new FakeRuntime();
  runtime.health = async () => ({
    available: false,
    detail: 'missing_python_dependencies: missing Python packages: jieba',
    problem: {
      code: 'missing_python_dependencies',
      modules: ['jieba'],
      packages: ['jieba'],
      python: 'python',
      command: 'python -m pip install jieba',
    },
  });
  const { handler } = handlerWith(runtime);
  const body = await (await handler(get('?action=health'))).json();
  assert.equal(body.backend.available, false);
  assert.deepEqual(body.backend.problem.packages, ['jieba']);
  assert.equal(body.backend.problem.command, 'python -m pip install jieba');
});

test('profile lists manual memories with server-side paging', async () => {
  const { handler, runtime } = handlerWith();
  const body = await (await handler(get('?action=profile&page=2&page_size=20'))).json();
  assert.equal(body.ok, true);
  assert.equal(body.memories.length, 1);
  assert.equal(body.page, 2);
  assert.equal(body.page_size, 20);
  const call = runtime.calls.find(item => item.method === 'list');
  assert.equal(call.params.source, 'manual');
  assert.equal(call.params.status, 'normal');
  assert.equal(call.params.page, 2);
  assert.equal(call.params.page_size, 20);
});

test('list paginates and filters', async () => {
  const { handler } = handlerWith();
  const body = await (await handler(get('?action=list&page=2&page_size=10&type=lesson&source=auto&status=normal&query=x'))).json();
  assert.equal(body.ok, true);
  assert.equal(body.page, 2);
});

test('profile save writes one atomic fact without re-extraction', async () => {
  const { handler, runtime } = handlerWith();
  const body = await (await handler(post({ action: 'profile_save', text: '我叫张三。' }))).json();
  assert.equal(body.ok, true);
  assert.equal(body.count, 1);
  const call = runtime.calls.find(item => item.method === 'add_facts');
  assert.deepEqual(call.params.facts, ['我叫张三。']);
  assert.equal(call.params.source, 'manual');
});

test('backend action reports the effective extraction mode', async () => {
  const { handler } = handlerWith();
  const body = await (await handler(get('?action=backend'))).json();
  assert.equal(body.ok, true);
  assert.equal(body.backend.mode, 'dsh');
  assert.equal(body.backend.dsh_model.provider, 'deepseek-account');
  assert.equal(body.backend.side_llm.api_key_set, false);
});

test('backend_save persists the patch and returns the refreshed view', async () => {
  const { handler, runtime } = handlerWith();
  const response = await handler(
    post({ action: 'backend_save', side_llm_endpoint: 'https://api.example.com/v1' }),
  );
  const body = await response.json();
  assert.equal(body.ok, true);
  assert.equal(body.backend.mode, 'endpoint');
  assert.equal(runtime.applied.side_llm_endpoint, 'https://api.example.com/v1');
});

test('backend_save rejects a patch with no known field', async () => {
  const { handler } = handlerWith();
  const response = await handler(post({ action: 'backend_save', nope: 1 }));
  const body = await response.json();
  assert.equal(response.status, 400);
  assert.equal(body.ok, false);
});

test('update maps a duplicate hash to a stable error code', async () => {
  const { handler, runtime } = handlerWith();
  const ok = await (await handler(post({ action: 'update', id: 'mem_1', data: 'new' }))).json();
  assert.equal(ok.ok, true);
  assert.equal(runtime.updated[0].id, 'mem_1');
  assert.equal(runtime.updated[0].data, 'new');
  const duplicate = await (await handler(post({ action: 'update', id: 'mem_1', data: 'dup' }))).json();
  assert.equal(duplicate.ok, false);
  assert.equal(duplicate.error.code, 'duplicate');
});

test('delete forwards to AMS forget', async () => {
  const { handler, runtime } = handlerWith();
  const body = await (await handler(post({ action: 'delete', id: 'mem_1' }))).json();
  assert.equal(body.ok, true);
  assert.equal(body.status, 'forgotten');
  assert.deepEqual(runtime.forgotten, ['mem_1']);
});

test('export returns a download with the snapshot bytes', async () => {
  const { handler } = handlerWith();
  const response = await handler(get('?action=export&include_vectors=0'));
  assert.equal(response.headers.get('content-type'), 'application/json; charset=utf-8');
  assert.match(response.headers.get('content-disposition'), /atom-memory-snapshot-\d{4}-\d{2}-\d{2}\.json/);
  const text = await response.text();
  assert.equal(JSON.parse(text).vectors, false);
});

test('import reads raw bytes and forwards mode and confirm', async () => {
  const { handler, runtime } = handlerWith();
  const request = new Request('http://localhost/api/atom-memory?action=import&mode=merge&confirm=false', {
    method: 'POST',
    headers: { 'content-type': 'application/octet-stream' },
    body: Buffer.from('{"schema_version":"1.0"}'),
  });
  const body = await (await handler(request)).json();
  assert.equal(body.ok, true);
  assert.equal(body.report.mode, 'merge');
  assert.equal(runtime.calls.at(-1).method, 'import_snapshot');
});

test('unknown action answers 400', async () => {
  const { handler } = handlerWith();
  const response = await handler(get('?action=nope'));
  assert.equal(response.status, 400);
});

const SUPPORTED_SCHEMA_KEYS = new Set([
  'type',
  'oneOf',
  'properties',
  'required',
  'additionalProperties',
  'items',
  'enum',
  'const',
  'description',
  'title',
  'default',
  'examples',
]);

function assertSupportedSchema(node, path) {
  if (node === undefined || node === null) return;
  assert.equal(typeof node, 'object', `schema at ${path} must be an object`);
  for (const key of Object.keys(node)) {
    assert.ok(SUPPORTED_SCHEMA_KEYS.has(key), `unsupported JSON Schema keyword ${key} at ${path}`);
  }
  if (node.properties) {
    for (const [key, child] of Object.entries(node.properties)) {
      assertSupportedSchema(child, `${path}.properties.${key}`);
    }
  }
  if (node.items) assertSupportedSchema(node.items, `${path}.items`);
  if (node.oneOf) node.oneOf.forEach((child, index) => assertSupportedSchema(child, `${path}.oneOf[${index}]`));
}

test('tool definitions satisfy the DSH tool contract', () => {
  const runtime = new FakeRuntime();
  const definitions = buildToolDefinitions(runtime);
  assert.deepEqual(definitions.map(item => item.name).sort(), [
    'memory_add',
    'memory_forget',
    'memory_search',
  ]);
  for (const definition of definitions) {
    assert.equal(typeof definition.description, 'string');
    assert.ok(definition.description.length > 10);
    assert.equal(typeof definition.execute, 'function');
    assert.equal(typeof definition.output?.render, 'function');
    assertSupportedSchema(definition.parameters, `${definition.name}.parameters`);
    assertSupportedSchema(definition.output.schema, `${definition.name}.output.schema`);
    const text = definition.output.render({}, { status: 'accepted' });
    assert.ok(Array.isArray(text));
    assert.ok(text.every(block => block.type === 'text' && typeof block.text === 'string'));
  }
});

test('dependency status and install are forwarded to the runtime', async () => {
  const runtime = new FakeRuntime();
  runtime.depsStatus = async () => ({
    ok: true,
    python: '/venv/bin/python',
    mode: 'venv',
    missing: [],
    onnxruntime: true,
    installed: [],
  });
  runtime.installDeps = async () => ({
    ok: true,
    python: '/venv/bin/python',
    mode: 'venv',
    missing: [],
    onnxruntime: false,
    installed: ['venv', 'requirements.txt'],
    detail: 'onnxruntime 安装失败',
  });
  const { handler } = handlerWith(runtime);
  const status = await (await handler(get('?action=deps'))).json();
  assert.equal(status.ok, true);
  assert.equal(status.deps.mode, 'venv');
  const installed = await (await handler(post({ action: 'deps_install' }))).json();
  assert.equal(installed.ok, true);
  assert.deepEqual(installed.deps.installed, ['venv', 'requirements.txt']);
  assert.equal(installed.deps.onnxruntime, false);
});

test('a failed dependency install keeps the pip log for the page', async () => {
  const runtime = new FakeRuntime();
  runtime.installDeps = async () => {
    const error = new Error('安装 Python 依赖失败');
    error.code = 'deps_install_failed';
    error.details = { log: 'ERROR: Could not find a version that satisfies jieba' };
    throw error;
  };
  const { handler } = handlerWith(runtime);
  const response = await handler(post({ action: 'deps_install' }));
  const body = await response.json();
  assert.equal(response.status, 400);
  assert.equal(body.error.code, 'deps_install_failed');
  assert.match(body.deps.log, /Could not find a version/);
});

test('local model status and download are forwarded to the sidecar', async () => {
  const runtime = new FakeRuntime();
  runtime.localModelStatus = async () => ({
    model_id: 'bge-small-zh-v1.5',
    installed: false,
    missing: ['model.onnx', 'vocab.txt'],
    dim: 512,
  });
  let downloadParams = null;
  runtime.downloadLocalModel = async overrides => {
    downloadParams = overrides;
    return { model_id: 'bge-small-zh-v1.5', installed: true, missing: [], dim: 512, active_source: 'modelscope' };
  };
  const { handler } = handlerWith(runtime);
  const status = await (await handler(get('?action=local_model'))).json();
  assert.equal(status.ok, true);
  assert.deepEqual(status.local_model.missing, ['model.onnx', 'vocab.txt']);
  const downloaded = await (
    await handler(post({ action: 'local_model_download', source: 'modelscope', source_url: '' }))
  ).json();
  assert.equal(downloaded.ok, true);
  assert.equal(downloaded.local_model.installed, true);
  // 草稿里的下载源随请求走，不必先保存设置。
  assert.deepEqual(downloadParams, { source: 'modelscope' });
  assert.match(downloaded.note, /modelscope/);
});

test('a failed download surfaces the sidecar reason instead of a generic error', async () => {
  const runtime = new FakeRuntime();
  runtime.downloadLocalModel = async () => {
    const error = new Error('本地模型文件 model.onnx 校验失败');
    error.code = 'download_failed';
    throw error;
  };
  const { handler } = handlerWith(runtime);
  const response = await handler(post({ action: 'local_model_download' }));
  const body = await response.json();
  assert.equal(response.status, 400);
  assert.equal(body.error.code, 'download_failed');
  assert.match(body.error.message, /校验失败/);
});

test('backend_reembed reports how much was re-encoded', async () => {
  const runtime = new FakeRuntime();
  runtime.reembedAll = async () => ({
    memories: 12,
    entities: 3,
    providers: { embedding: 'local:bge-small-zh-v1.5' },
  });
  const { handler } = handlerWith(runtime);
  const body = await (await handler(post({ action: 'backend_reembed' }))).json();
  assert.equal(body.ok, true);
  assert.equal(body.report.memories, 12);
  assert.equal(body.report.providers.embedding, 'local:bge-small-zh-v1.5');
});
test('models_list probes the draft endpoint and keeps the key server-side', async () => {
  // The saved key stands in for an empty draft field, exactly like saving does,
  // so re-pointing the endpoint and pressing the button does not 401.
  const keyedConfig = normalizeConfig(
    { ams_lib_path: '/tmp/ams', ams_embedding_api_key: 'sk-config' },
    { packageDir },
  );
  const handler = createSettingsHandler({
    runtime: new FakeRuntime(),
    config: keyedConfig,
    logger: { error() {} },
  });
  const seen = [];
  const original = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    seen.push({ url, init });
    return {
      status: 200,
      ok: true,
      json: async () => ({ data: [{ id: 'bge-m3' }, { id: 'text-embedding-v3' }] }),
    };
  };
  try {
    const body = await (
      await handler(post({ action: 'models_list', target: 'embedding', endpoint: 'https://api.example.com/v1', api_key: '' }))
    ).json();
    assert.equal(body.ok, true);
    assert.equal(body.target, 'embedding');
    assert.deepEqual(body.models, ['bge-m3', 'text-embedding-v3']);
    assert.equal(seen[0].url, 'https://api.example.com/v1/models');
    assert.equal(seen[0].init.headers.authorization, 'Bearer sk-config');
    assert.equal(JSON.stringify(body).includes('sk-config'), false);
  } finally {
    globalThis.fetch = original;
  }
});

test('models_list refuses an unknown target and reports probe failures', async () => {
  const { handler } = handlerWith();
  const unsupported = await handler(
    post({ action: 'models_list', target: 'both', endpoint: 'https://api.example.com/v1' }),
  );
  assert.equal(unsupported.status, 400);
  assert.equal((await unsupported.json()).error.code, 'bad_request');

  const original = globalThis.fetch;
  globalThis.fetch = async () => ({ status: 401, ok: false, json: async () => ({}) });
  try {
    const body = await (
      await handler(post({ action: 'models_list', target: 'side_llm', endpoint: 'https://api.example.com/v1' }))
    ).json();
    assert.equal(body.ok, false);
    assert.equal(body.error.code, 'unauthorized');
  } finally {
    globalThis.fetch = original;
  }
});
