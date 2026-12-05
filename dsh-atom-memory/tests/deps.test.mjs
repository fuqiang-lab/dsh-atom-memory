/**
 * Python 依赖引导（`lib/deps.js`）：探测、建 venv、装依赖、可容忍的 onnxruntime。
 *
 * 全部通过注入的 `spawnImpl` 完成，测试不装包、不联网、也不依赖本机的 Python。
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdirSync, writeFileSync } from 'node:fs';
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';

import {
  DepsError,
  ensurePythonEnvironment,
  probePython,
  probeScript,
  venvPython,
} from '../lib/deps.js';

const packageDir = resolve(import.meta.dirname, '..');
const bridgeDir = join(packageDir, 'bridge');

/**
 * Fake spawn. `handler(command, args)` returns `{code, stdout, stderr}` and may
 * mutate shared state so a later probe sees the installed packages.
 */
function fakeSpawn(handler) {
  const calls = [];
  const impl = (command, args, _options) => {
    calls.push({ command, args });
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.kill = () => {};
    const reply = handler(command, args) || { code: 0, stdout: '', stderr: '' };
    setImmediate(() => {
      if (reply.stdout) child.stdout.emit('data', reply.stdout);
      if (reply.stderr) child.stderr.emit('data', reply.stderr);
      child.emit('close', reply.code ?? 0);
    });
    return child;
  };
  impl.calls = calls;
  return impl;
}

/** A probe reply: `missing` modules on line 1, the interpreter on line 2. */
function probeReply(python, missing = []) {
  return { code: 0, stdout: `${missing.join(',')}\n${python}\n`, stderr: '' };
}

async function makeVenv(dir) {
  const target = venvPython(dir);
  await mkdir(dirname(target), { recursive: true });
  await writeFile(target, '', 'utf8');
  return target;
}

/** Same, synchronously, for use inside a fake spawn handler. */
function createVenvSync(dir) {
  const target = venvPython(dir);
  mkdirSync(dirname(target), { recursive: true });
  writeFileSync(target, '');
  return target;
}

test('the probe reports missing modules and the real interpreter path', async () => {
  const spawnImpl = fakeSpawn(() => probeReply('/usr/bin/python3', ['jieba', 'onnxruntime']));
  const status = await probePython({ python: 'python', spawnImpl });
  assert.equal(status.ok, false);
  assert.equal(status.python, '/usr/bin/python3');
  assert.deepEqual(status.missing, ['jieba', 'onnxruntime']);
  assert.deepEqual(status.optionalMissing, ['onnxruntime']);
  assert.equal(spawnImpl.calls[0].args[0], '-c');
  assert.ok(spawnImpl.calls[0].args[1].includes('find_spec'));
});

test('an unreadable interpreter is reported instead of throwing', async () => {
  const spawnImpl = fakeSpawn(() => ({ code: 2, stdout: '', stderr: 'python: not found' }));
  const status = await probePython({ python: 'python', spawnImpl });
  assert.equal(status.ok, false);
  assert.equal(status.unreadable, true);
  assert.deepEqual(status.missing, ['jieba', 'sqlite_vec', 'yaml']);
});

test('a healthy interpreter means no install at all', async () => {
  const spawnImpl = fakeSpawn(() => probeReply('/usr/bin/python3'));
  const status = await ensurePythonEnvironment({ python: 'python', bridgeDir, spawnImpl });
  assert.equal(status.ok, true);
  assert.equal(status.mode, 'system');
  assert.equal(status.onnxruntime, true);
  assert.deepEqual(status.installed, []);
  assert.equal(spawnImpl.calls.length, 1, 'only the probe should run');
});

test('a missing venv is created and both requirement files are installed into it', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'atom-memory-deps-'));
  const venvDir = join(dir, 'pyenv');
  const state = { installed: false, onnx: false };
  const spawnImpl = fakeSpawn((command, args) => {
    if (args[0] === '-m' && args[1] === 'venv') {
      createVenvSync(venvDir);
      state.created = true;
      return { code: 0, stdout: '', stderr: '' };
    }
    if (args[0] === '-m' && args[1] === 'pip') {
      const requirements = args.at(-1);
      if (requirements.endsWith('requirements.txt')) {
        state.installed = true;
        return { code: 0, stdout: 'Successfully installed jieba', stderr: '' };
      }
      state.onnx = true;
      return { code: 0, stdout: 'Successfully installed onnxruntime', stderr: '' };
    }
    const missing = state.installed ? [] : ['jieba', 'sqlite_vec', 'yaml'];
    if (state.installed && !state.onnx) missing.push('onnxruntime');
    return probeReply(args[0] === 'python' ? 'python' : '', missing);
  });

  const status = await ensurePythonEnvironment({
    python: 'python',
    venvDir,
    bridgeDir,
    spawnImpl,
  });

  assert.equal(state.created, true);
  assert.equal(status.ok, true);
  assert.equal(status.mode, 'venv');
  assert.equal(status.onnxruntime, true);
  assert.deepEqual(status.installed, ['venv', 'requirements.txt', 'requirements-local.txt']);
  assert.equal(status.python, venvPython(venvDir));
  const pipCalls = spawnImpl.calls.filter(call => call.args[1] === 'pip');
  assert.equal(pipCalls.length, 2);
  assert.ok(pipCalls[1].args.at(-1).endsWith('requirements-local.txt'), pipCalls[1].args.join(' '));
});

test('an existing healthy venv is reused without installing', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'atom-memory-deps-'));
  const venvDir = join(dir, 'pyenv');
  const target = await makeVenv(venvDir);
  const spawnImpl = fakeSpawn(() => probeReply(target));
  const status = await ensurePythonEnvironment({ python: 'python', venvDir, bridgeDir, spawnImpl });
  assert.equal(status.mode, 'venv');
  assert.equal(status.python, target);
  assert.equal(spawnImpl.calls.length, 1);
});

test('a failed onnxruntime install only costs the local model', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'atom-memory-deps-'));
  const venvDir = join(dir, 'pyenv');
  const state = { core: false };
  const spawnImpl = fakeSpawn((_command, args) => {
    if (args[1] === 'venv') {
      createVenvSync(venvDir);
      return { code: 0, stdout: '', stderr: '' };
    }
    if (args[1] === 'pip') {
      if (args.at(-1).endsWith('requirements.txt')) {
        state.core = true;
        return { code: 0, stdout: 'ok', stderr: '' };
      }
      return { code: 1, stdout: '', stderr: 'ERROR: no matching distribution found' };
    }
    return probeReply('', state.core ? ['onnxruntime'] : ['jieba', 'onnxruntime']);
  });
  const warnings = [];
  const status = await ensurePythonEnvironment({
    python: 'python',
    venvDir,
    bridgeDir,
    spawnImpl,
    logger: { warn: message => warnings.push(message) },
  });
  assert.equal(status.ok, true);
  assert.equal(status.onnxruntime, false);
  assert.match(status.detail, /onnxruntime/);
  assert.deepEqual(status.installed, ['venv', 'requirements.txt']);
  assert.match(warnings.join('\n'), /onnxruntime install failed/);
});

test('a failed core install is an error with the pip output attached', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'atom-memory-deps-'));
  const spawnImpl = fakeSpawn((_command, args) => {
    if (args[1] === 'venv') {
      createVenvSync(join(dir, 'pyenv'));
      return { code: 0, stdout: '', stderr: '' };
    }
    if (args[1] === 'pip') return { code: 1, stdout: '', stderr: 'ERROR: Python version unsupported' };
    return probeReply('', ['jieba', 'sqlite_vec', 'yaml']);
  });
  await assert.rejects(
    () => ensurePythonEnvironment({ python: 'python', venvDir: join(dir, 'pyenv'), bridgeDir, spawnImpl }),
    error => {
      assert.ok(error instanceof DepsError);
      assert.equal(error.code, 'deps_install_failed');
      assert.match(error.details.log, /unsupported/);
      return true;
    },
  );
});

test('auto-install off only reports what is missing', async () => {
  const spawnImpl = fakeSpawn(() => probeReply('/usr/bin/python3', ['jieba', 'sqlite_vec', 'yaml', 'onnxruntime']));
  const status = await ensurePythonEnvironment({
    python: 'python',
    venvDir: '',
    autoInstall: false,
    bridgeDir,
    spawnImpl,
  });
  assert.equal(status.ok, false);
  assert.equal(status.autoInstall, false);
  assert.match(status.detail, /缺少 Python 依赖/);
  assert.equal(spawnImpl.calls.length, 1);
});

test('when venv creation is impossible the install falls back to --user', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'atom-memory-deps-'));
  const state = { core: false };
  const spawnImpl = fakeSpawn((_command, args) => {
    if (args[1] === 'venv') return { code: 1, stdout: '', stderr: 'ensurepip is not available' };
    if (args[1] === 'pip') {
      state.core = true;
      return { code: 0, stdout: 'ok', stderr: '' };
    }
    return probeReply('', state.core ? [] : ['jieba']);
  });
  const status = await ensurePythonEnvironment({
    python: 'python',
    venvDir: join(dir, 'pyenv'),
    bridgeDir,
    spawnImpl,
  });
  assert.equal(status.mode, 'user');
  const pipCalls = spawnImpl.calls.filter(call => call.args[1] === 'pip');
  assert.deepEqual(pipCalls[0].args.slice(2, 4), ['install', '--no-input']);
  assert.ok(pipCalls[0].args.includes('--user'));
  assert.equal(probeScript().includes('find_spec'), true);
});
