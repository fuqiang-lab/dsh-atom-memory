import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

import { AmsBridge } from '../lib/bridge.js';

const packageDir = resolve(import.meta.dirname, '..');
const python = process.env.DSH_ATOM_MEMORY_PYTHON ?? 'python';
const libPath = process.env.AMS_LIB_PATH ?? resolve(packageDir, '..', 'src');

const pythonAvailable = (() => {
  try {
    return spawnSync(python, ['--version'], { encoding: 'utf8' }).status === 0;
  } catch {
    return false;
  }
})();
const amsAvailable = existsSync(join(libPath, 'ams', '__init__.py'));
const skip = pythonAvailable && amsAvailable ? false : 'Python or the AMS library is unavailable';

test('sidecar configures, writes, drains and searches', { skip }, async () => {
  const directory = mkdtempSync(join(tmpdir(), 'atom-memory-'));
  const bridge = new AmsBridge({
    python,
    libPath,
    logger: { info() {}, warn() {}, error() {}, debug() {} },
    startTimeoutMs: 30000,
    requestTimeoutMs: 20000,
  });
  try {
    const health = await bridge.configure({
      ams_lib_path: libPath,
      ams_config_path: '',
      ams_db_path: join(directory, 'ams.sqlite3'),
      embedding: { endpoint: '', model: 'hash', dim: 256, api_key: '' },
      side_llm: { endpoint: '', model: '', api_key: '' },
      fallback_mode: 'heuristic',
      // 单测不该联网下载模型：本地向量模型关掉，走哈希。
      local_embedding: { mode: 'off' },
      tenant_id: 'test',
      user_id: 'user',
    });
    assert.equal(health.available, true);
    assert.equal(health.providers.embedding, 'hash');
    assert.equal(health.providers.side_llm, 'heuristic');
    const live = await bridge.call('health', {});
    assert.equal(live.available, true);
    assert.equal(live.providers.side_llm, 'heuristic');

    const receipt = await bridge.call('add_fact', {
      texts: ['我对花生过敏'],
      attributed_to: 'user',
      source: 'manual',
      background: false,
      scope: { tenant_id: 'test', user_id: 'user', project_id: null },
    });
    assert.equal(receipt.accepted, true);
    assert.equal(receipt.memory_ids.length, 1);

    const search = await bridge.call('search', {
      query: '花生 过敏',
      max_results: 5,
      scope: { tenant_id: 'test', user_id: 'user', project_id: null },
    });
    assert.ok(search.memories.some(memory => memory.data.includes('花生')));

    const queued = await bridge.call('add_fact', {
      texts: ['我养了一只叫小黑的猫'],
      attributed_to: 'user',
      source: 'auto',
      background: true,
      scope: { tenant_id: 'test', user_id: 'user', project_id: null },
    });
    assert.match(String(queued.job_id), /^job_/);

    const drained = await bridge.call('drain', {});
    assert.ok(Array.isArray(drained.outcomes));

    const afterDrain = await bridge.call('search', {
      query: '小黑的猫',
      max_results: 5,
      scope: { tenant_id: 'test', user_id: 'user', project_id: null },
    });
    assert.ok(afterDrain.memories.some(memory => memory.data.includes('猫')));
  } finally {
    await bridge.close();
    rmSync(directory, { recursive: true, force: true });
  }
});

test('host-extracted facts bypass side LLM extraction and survive a restart', { skip }, async () => {
  const directory = mkdtempSync(join(tmpdir(), 'atom-memory-host-'));
  const dbPath = join(directory, 'ams.sqlite3');
  const settings = {
    ams_lib_path: libPath,
    ams_config_path: '',
    ams_db_path: dbPath,
    embedding: { endpoint: '', model: 'hash', dim: 256, api_key: '' },
    // No endpoint: the Host extracts with the DSH model.
    side_llm: { endpoint: '', model: '', api_key: '', host: true },
    fallback_mode: 'heuristic',
    // 单测不该联网下载模型：本地向量模型关掉，走哈希。
    local_embedding: { mode: 'off' },
    tenant_id: 'test',
    user_id: 'user',
  };
  const bridge = new AmsBridge({
    python,
    libPath,
    logger: { info() {}, warn() {}, error() {}, debug() {} },
    startTimeoutMs: 30000,
    requestTimeoutMs: 20000,
  });
  const scope = { tenant_id: 'test', user_id: 'user', project_id: null };
  try {
    const health = await bridge.configure(settings);
    assert.equal(health.providers.side_llm, 'host');

    const receipt = await bridge.call('add_facts', {
      facts: ['用户偏爱 pytest', '用户的项目代号是 Apollo'],
      attributed_to: 'user',
      source: 'auto',
      scope,
    });
    assert.equal(receipt.accepted, true);
    assert.equal(receipt.memory_ids.length, 2);

    const search = await bridge.call('search', { query: 'pytest', max_results: 5, scope });
    assert.ok(search.memories.some(memory => memory.data.includes('pytest')));

    // A settings change replaces the process instead of the providers only.
    const restarted = await bridge.restart({ ...settings, tenant_id: 'test-restart' });
    assert.equal(restarted.tenant_id, 'test-restart');
    const stillThere = await bridge.call('search', { query: 'pytest', max_results: 5, scope });
    assert.ok(stillThere.memories.some(memory => memory.data.includes('pytest')));
  } finally {
    await bridge.close();
    rmSync(directory, { recursive: true, force: true });
  }
});

test('bridge reports a missing python executable without crashing', { skip: !pythonAvailable }, async () => {
  const bridge = new AmsBridge({
    python: join(tmpdir(), 'definitely-not-python.exe'),
    logger: { info() {}, warn() {}, error() {}, debug() {} },
    startTimeoutMs: 15000,
    requestTimeoutMs: 5000,
  });
  try {
    await assert.rejects(() =>
      bridge.configure({
        ams_db_path: join(tmpdir(), 'atom-memory-missing', 'ams.sqlite3'),
        embedding: { dim: 64 },
        side_llm: {},
        fallback_mode: 'heuristic',
        // 单测不该联网下载模型：本地向量模型关掉，走哈希。
        local_embedding: { mode: 'off' },
      }),
    );
  } finally {
    await bridge.close();
  }
});

test('the sidecar names the pip packages of missing runtime dependencies', { skip: !pythonAvailable }, () => {
  const script = [
    'import sys',
    "sys.path.insert(0, 'bridge')",
    'import ams_bridge',
    'missing, packages = ams_bridge.missing_python_packages(lambda name: None)',
    "print(','.join(missing) or '-')",
    "print(','.join(packages) or '-')",
    'missing, packages = ams_bridge.missing_python_packages()',
    "print(','.join(missing) or '-')",
    "print(','.join(packages) or '-')",
  ].join('\n');
  const result = spawnSync(python, ['-c', script], { cwd: packageDir, encoding: 'utf8' });
  assert.equal(result.status, 0, result.stderr);
  const [allMissing, allPackages, realMissing, realPackages] = result.stdout.trim().split(/\r?\n/);
  assert.equal(allMissing, 'jieba,sqlite_vec,yaml');
  assert.equal(allPackages, 'jieba,sqlite-vec,PyYAML');
  // The interpreter running the suite must satisfy the same preflight.
  assert.equal(realMissing, '-');
  assert.equal(realPackages, '-');
});

test('a sidecar without site-packages reports the missing dependencies over the wire', { skip: !pythonAvailable }, () => {
  const request = JSON.stringify({
    id: 1,
    method: 'configure',
    params: { ams_db_path: '', embedding: { dim: 64 }, side_llm: {} },
  });
  const result = spawnSync(python, ['-S', join(packageDir, 'bridge', 'ams_bridge.py')], {
    cwd: packageDir,
    encoding: 'utf8',
    input: request + '\n',
  });
  assert.equal(result.status, 0, result.stderr);
  const frame = JSON.parse(result.stdout.trim().split(/\r?\n/)[0]);
  assert.equal(frame.ok, false);
  assert.equal(frame.error.code, 'missing_python_dependencies');
  assert.deepEqual(frame.error.details.missing, ['jieba', 'sqlite_vec', 'yaml']);
  assert.deepEqual(frame.error.details.packages, ['jieba', 'sqlite-vec', 'PyYAML']);
  assert.ok(frame.error.details.python);
});
