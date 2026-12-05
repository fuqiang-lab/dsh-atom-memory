import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

import {
  BackendSettingsError,
  backendPluginOverrides,
  expandSettingsPath,
  loadBackendSettings,
  loadBackendSettingsSync,
  maskBackendSettings,
  normalizeBackendPatch,
  saveBackendSettings,
} from '../lib/backend-settings.js';

test('an empty path resolves to the settings file beside the database', () => {
  assert.equal(expandSettingsPath(''), join(homedir(), '.dsh', 'atom-memory', 'backend.json'));
  assert.equal(expandSettingsPath('~/custom.json'), join(homedir(), 'custom.json'));
  assert.equal(expandSettingsPath('D:\\tmp\\x.json'), 'D:\\tmp\\x.json');
});

test('endpoints are validated instead of silently doubled', () => {
  assert.equal(
    normalizeBackendPatch({ side_llm_endpoint: ' https://api.example.com/v1/ ' }).side_llm_endpoint,
    'https://api.example.com/v1',
  );
  assert.throws(
    () => normalizeBackendPatch({ side_llm_endpoint: 'https://api.example.com/v1/chat/completions' }),
    BackendSettingsError,
  );
  assert.throws(() => normalizeBackendPatch({ embedding_endpoint: 'ftp://x/v1' }), BackendSettingsError);
  assert.throws(() => normalizeBackendPatch({ embedding_endpoint: 'api.example.com/v1' }), BackendSettingsError);
  assert.equal(normalizeBackendPatch({ side_llm_endpoint: '' }).side_llm_endpoint, '');
});

test('the embedding dimension and unknown keys are rejected', () => {
  assert.equal(normalizeBackendPatch({ embedding_dim: '1536' }).embedding_dim, 1536);
  assert.equal(normalizeBackendPatch({ embedding_dim: '' }).embedding_dim, null);
  assert.throws(() => normalizeBackendPatch({ embedding_dim: 0 }), BackendSettingsError);
  assert.throws(() => normalizeBackendPatch({ embedding_dim: 'abc' }), BackendSettingsError);
  assert.throws(() => normalizeBackendPatch({ side_llm_endpont: 'x' }), BackendSettingsError);
});

test('saving merges, and an empty value removes the override', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'atom-memory-settings-'));
  const path = join(dir, 'backend.json');
  assert.deepEqual(await loadBackendSettings(path), {});

  await saveBackendSettings(path, { side_llm_endpoint: 'https://api.example.com/v1' });
  await saveBackendSettings(path, { embedding_dim: 1536 });
  assert.deepEqual(await loadBackendSettings(path), {
    side_llm_endpoint: 'https://api.example.com/v1',
    embedding_dim: 1536,
  });
  assert.deepEqual(loadBackendSettingsSync(path), {
    side_llm_endpoint: 'https://api.example.com/v1',
    embedding_dim: 1536,
  });

  await saveBackendSettings(path, { side_llm_endpoint: '' });
  assert.deepEqual(await loadBackendSettings(path), { embedding_dim: 1536 });
  const onDisk = JSON.parse(await readFile(path, 'utf8'));
  assert.equal(onDisk.side_llm_endpoint, undefined);
});

test('a corrupt or invalid document degrades to "no overrides"', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'atom-memory-settings-'));
  const path = join(dir, 'backend.json');
  await writeFile(path, '{not json', 'utf8');
  assert.deepEqual(await loadBackendSettings(path), {});
  await writeFile(path, JSON.stringify({ side_llm_endpoint: 'not-a-url' }), 'utf8');
  assert.deepEqual(await loadBackendSettings(path), {});
});

test('saved keys are renamed to the plugin-row vocabulary', () => {
  assert.deepEqual(
    backendPluginOverrides({
      side_llm_endpoint: 'https://api.example.com/v1',
      side_llm_model: 'fast',
      embedding_dim: 1536,
      embedding_api_key: '',
    }),
    {
      ams_side_llm_endpoint: 'https://api.example.com/v1',
      ams_side_llm_model: 'fast',
      ams_embedding_dim: 1536,
    },
  );
  assert.deepEqual(backendPluginOverrides({}), {});
});

test('secrets never ride to the browser', () => {
  const view = maskBackendSettings({ side_llm_api_key: 'sk-1', embedding_api_key: '', embedding_dim: 1536 });
  assert.equal(view.side_llm_api_key, '');
  assert.equal(view.side_llm_api_key_set, true);
  assert.equal(view.embedding_api_key_set, false);
  assert.equal(view.embedding_dim, 1536);
});

test('the local model download source is validated', () => {
  assert.deepEqual(
    normalizeBackendPatch({
      local_embedding_source: 'ModelScope',
      local_embedding_source_url: 'https://modelscope.cn/models/BAAI/bge-small-zh-v1.5/resolve/master',
    }),
    {
      local_embedding_source: 'modelscope',
      local_embedding_source_url: 'https://modelscope.cn/models/BAAI/bge-small-zh-v1.5/resolve/master/',
    },
  );
  assert.equal(normalizeBackendPatch({ local_embedding_source: '' }).local_embedding_source, 'auto');
  assert.throws(
    () => normalizeBackendPatch({ local_embedding_source: 'bad source' }),
    BackendSettingsError,
  );
  assert.throws(
    () => normalizeBackendPatch({ local_embedding_source_url: 'mirror.test/bge' }),
    BackendSettingsError,
  );
  // 指向单个文件的链接会让 {base}{path} 拼出错误地址，必须在保存前挡住。
  assert.throws(
    () => normalizeBackendPatch({ local_embedding_source_url: 'https://mirror.test/bge/model.onnx' }),
    BackendSettingsError,
  );
});

test('the download source rides to the plugin row', () => {
  assert.deepEqual(
    backendPluginOverrides({
      local_embedding_source: 'modelscope',
      local_embedding_source_url: 'https://mirror.test/bge/',
    }),
    {
      ams_local_embedding_source: 'modelscope',
      ams_local_embedding_source_url: 'https://mirror.test/bge/',
    },
  );
});
