/**
 * Python 依赖引导：让「装插件」等于「能用」，用户不需要手动 `pip install`。
 *
 * DSH 插件背后是一个 Python sidecar：必需的 jieba / sqlite-vec / PyYAML，可选的
 * onnxruntime（本地向量模型推理）。这个模块的做法：
 *
 * 1. 先拿配置的解释器探一次 `import`（快、无副作用、不装东西）；
 * 2. 缺依赖时在**插件自管的 venv**（默认 `~/.dsh/atom-memory/pyenv`）里按
 *    `bridge/requirements.txt` 装；`python -m venv` 不可用时退回系统解释器 +
 *    `--user`，两条路都不碰用户已有环境；
 * 3. `onnxruntime` 走 `bridge/requirements-local.txt` 单独装，**失败只警告**：它缺失
 *    只影响「内置本地模型」这一档，不该拖垮整个记忆后端。
 *
 * 所有外部命令都是「命令 + 参数数组 + 超时」，不拼 shell 字符串。
 */

import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';

/** sidecar 启动必需的 import 名（与 bridge/ams_bridge.py 的 REQUIRED_MODULES 对齐）。 */
export const DEPENDENCY_MODULES = Object.freeze(['jieba', 'sqlite_vec', 'yaml']);

/** 只有本地向量模型需要的 import 名。 */
export const OPTIONAL_MODULES = Object.freeze(['onnxruntime']);

const DEFAULT_PROBE_TIMEOUT_MS = 20000;
const DEFAULT_VENV_TIMEOUT_MS = 120000;
const DEFAULT_PIP_TIMEOUT_MS = 600000;
const OUTPUT_TAIL = 1200;

export class DepsError extends Error {
  /**
   * @param {string} message user-facing reason
   * @param {string} [code] machine code for the page and the tests
   * @param {Record<string, unknown>} [details]
   */
  constructor(message, code = 'deps_install_failed', details = {}) {
    super(message);
    this.name = 'DepsError';
    this.code = code;
    this.details = details;
  }
}

/** 插件自管 venv 里的解释器路径（Windows 与 POSIX 布局不同）。 */
export function venvPython(venvDir) {
  const dir = String(venvDir ?? '').trim();
  if (!dir) return '';
  return process.platform === 'win32'
    ? join(dir, 'Scripts', 'python.exe')
    : join(dir, 'bin', 'python');
}

/** 探针脚本：打印缺失模块（逗号分隔）与实际解释器路径。 */
export function probeScript(modules = [...DEPENDENCY_MODULES, ...OPTIONAL_MODULES]) {
  return (
    'import importlib.util as u, sys;'
    + `mods=${JSON.stringify(modules)};`
    + 'print(",".join(m for m in mods if u.find_spec(m) is None));'
    + 'print(sys.executable)'
  );
}

function tail(text) {
  const trimmed = String(text ?? '').trim();
  return trimmed.length > OUTPUT_TAIL ? `…${trimmed.slice(-OUTPUT_TAIL)}` : trimmed;
}

/**
 * 跑一个外部命令，收集输出，超时就杀掉。
 * @returns {Promise<{code: number, stdout: string, stderr: string, timedOut?: boolean}>}
 */
export function runCommand(command, args, options = {}) {
  const { timeoutMs = DEFAULT_PROBE_TIMEOUT_MS, spawnImpl = spawn } = options;
  return new Promise(resolve => {
    let child;
    try {
      child = spawnImpl(command, args, {
        windowsHide: true,
        env: {
          ...process.env,
          PYTHONIOENCODING: 'utf-8',
          PYTHONUTF8: '1',
          PIP_DISABLE_PIP_VERSION_CHECK: '1',
          PIP_NO_INPUT: '1',
        },
      });
    } catch (error) {
      resolve({ code: -1, stdout: '', stderr: String(error?.message ?? error) });
      return;
    }
    let stdout = '';
    let stderr = '';
    let settled = false;
    const finish = result => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(result);
    };
    const timer = setTimeout(() => {
      try {
        child.kill();
      } catch {
        /* the process may already be gone */
      }
      finish({ code: -1, stdout, stderr: `${stderr}\ntimeout after ${timeoutMs}ms`, timedOut: true });
    }, Math.max(1000, timeoutMs));
    child.stdout?.setEncoding?.('utf8');
    child.stdout?.on?.('data', chunk => {
      stdout += chunk;
    });
    child.stderr?.setEncoding?.('utf8');
    child.stderr?.on?.('data', chunk => {
      stderr += chunk;
    });
    child.once?.('error', error => finish({ code: -1, stdout, stderr: String(error?.message ?? error) }));
    child.once?.('close', code => finish({ code: code ?? -1, stdout, stderr }));
  });
}

/**
 * 探一个解释器：哪些模块缺失、实际路径是什么。不装任何东西。
 * @param {{python?: string, timeoutMs?: number, spawnImpl?: typeof spawn}} [options]
 * @returns {Promise<{ok: boolean, python: string, missing: string[], optionalMissing: string[], unreadable: boolean}>}
 */
export async function probePython(options = {}) {
  const command = String(options.python ?? '').trim() || 'python';
  const result = await runCommand(command, ['-c', probeScript()], {
    timeoutMs: options.timeoutMs ?? DEFAULT_PROBE_TIMEOUT_MS,
    spawnImpl: options.spawnImpl,
  });
  if (result.code !== 0) {
    return { ok: false, python: command, missing: [...DEPENDENCY_MODULES], optionalMissing: [...OPTIONAL_MODULES], unreadable: true };
  }
  const [missingLine = '', executable = ''] = String(result.stdout).split(/\r?\n/);
  const missing = missingLine.split(',').map(item => item.trim()).filter(Boolean);
  return {
    ok: missing.filter(name => DEPENDENCY_MODULES.includes(name)).length === 0,
    python: executable.trim() || command,
    missing,
    optionalMissing: missing.filter(name => OPTIONAL_MODULES.includes(name)),
    unreadable: false,
  };
}

async function pipInstall(python, args, options) {
  const result = await runCommand(python, ['-m', 'pip', 'install', '--no-input', ...args], {
    timeoutMs: options.pipTimeoutMs ?? DEFAULT_PIP_TIMEOUT_MS,
    spawnImpl: options.spawnImpl,
  });
  return { ok: result.code === 0, output: `${result.stdout}\n${result.stderr}`, timedOut: Boolean(result.timedOut) };
}

/**
 * 保证有一个能跑 sidecar 的 Python：优先插件自管 venv，其次系统解释器。
 *
 * `autoInstall: false` 时只探测、不安装，返回同一个形状的状态，供设置页显示"缺什么"。
 * @param {{
 *   python?: string,
 *   venvDir?: string,
 *   autoInstall?: boolean,
 *   bridgeDir: string,
 *   logger?: {info?: Function, warn?: Function},
 *   spawnImpl?: typeof spawn,
 *   probeTimeoutMs?: number,
 *   venvTimeoutMs?: number,
 *   pipTimeoutMs?: number,
 * }} options
 * @returns {Promise<{
 *   ok: boolean,
 *   python: string,
 *   mode: 'venv' | 'system' | 'user',
 *   missing: string[],
 *   onnxruntime: boolean,
 *   installed: string[],
 *   venvDir: string,
 *   autoInstall: boolean,
 *   detail: string,
 *   log: string,
 * }>}
 */
export async function ensurePythonEnvironment(options) {
  const bridgeDir = String(options.bridgeDir ?? '').trim();
  const venvDir = String(options.venvDir ?? '').trim();
  const autoInstall = options.autoInstall !== false;
  const spawnImpl = options.spawnImpl;
  const logger = options.logger ?? {};
  const timings = {
    spawnImpl,
    probeTimeoutMs: options.probeTimeoutMs,
    venvTimeoutMs: options.venvTimeoutMs,
    pipTimeoutMs: options.pipTimeoutMs,
  };
  const installed = [];
  const logLines = [];
  const note = line => {
    logLines.push(line);
    logger.info?.(`atom-memory: ${line}`);
  };

  const venvPath = venvPython(venvDir);
  const venvExists = Boolean(venvPath) && existsSync(venvPath);
  const target = venvExists ? venvPath : String(options.python ?? '').trim() || 'python';
  const mode = venvExists ? 'venv' : 'system';

  const probe = async python =>
    probePython({ python, spawnImpl, timeoutMs: timings.probeTimeoutMs });

  const first = await probe(target);
  if (first.ok && first.optionalMissing.length === 0) {
    return {
      ok: true,
      python: first.python,
      mode,
      missing: [],
      onnxruntime: true,
      installed,
      venvDir,
      autoInstall,
      detail: '',
      log: '',
    };
  }

  if (!autoInstall) {
    return {
      ok: first.ok,
      python: first.python,
      mode,
      missing: first.missing,
      onnxruntime: first.optionalMissing.length === 0,
      installed,
      venvDir,
      autoInstall,
      detail: first.ok
        ? '本地向量模型缺少 onnxruntime'
        : `缺少 Python 依赖：${first.missing.join('、')}`,
      log: '',
    };
  }

  // 1) 需要一个装依赖的位置：venv 优先，其次系统解释器的 --user。
  let python = target;
  let effectiveMode = mode;
  const needsVenv = first.missing.length > 0 || first.optionalMissing.length > 0;
  if (needsVenv && !venvExists && venvDir) {
    const base = String(options.python ?? '').trim() || 'python';
    const created = await runCommand(base, ['-m', 'venv', venvDir], {
      timeoutMs: timings.venvTimeoutMs ?? DEFAULT_VENV_TIMEOUT_MS,
      spawnImpl,
    });
    if (created.code === 0 && existsSync(venvPython(venvDir))) {
      python = venvPython(venvDir);
      effectiveMode = 'venv';
      installed.push('venv');
      note(`created the plugin Python environment at ${venvDir}`);
    } else {
      effectiveMode = 'user';
      note(`could not create a venv (${tail(created.stderr || created.stdout) || 'no output'}); falling back to --user`);
    }
  } else if (needsVenv && effectiveMode === 'system') {
    effectiveMode = 'user';
  }

  await mkdir(venvDir || bridgeDir, { recursive: true }).catch(() => {});

  const userFlag = effectiveMode === 'user' ? ['--user'] : [];
  const requirements = join(bridgeDir, 'requirements.txt');
  const core = await pipInstall(python, [...userFlag, '-r', requirements], timings);
  if (!core.ok) {
    throw new DepsError('安装 Python 依赖失败', 'deps_install_failed', {
      python,
      log: tail(core.output),
      command: `${python} -m pip install ${userFlag.join(' ')} -r ${requirements}`.replace(/\s+/gu, ' '),
    });
  }
  installed.push('requirements.txt');
  note(`installed sidecar dependencies with ${python}`);

  // 2) onnxruntime 单独装、失败只警告（本地向量模型是可选的）。
  const localRequirements = join(bridgeDir, 'requirements-local.txt');
  const local = await pipInstall(python, [...userFlag, '-r', localRequirements], timings);
  if (local.ok) {
    installed.push('requirements-local.txt');
    note('installed onnxruntime for the local embedding model');
  } else {
    logger.warn?.(`atom-memory: onnxruntime install failed; the local embedding model stays unavailable: ${tail(local.output)}`);
  }

  const after = await probe(python);
  if (!after.ok) {
    throw new DepsError(`依赖安装后仍然缺少：${after.missing.join('、')}`, 'deps_install_failed', {
      python,
      log: tail(logLines.join('\n')),
    });
  }
  return {
    ok: true,
    python: after.python,
    mode: effectiveMode,
    missing: [],
    onnxruntime: after.optionalMissing.length === 0,
    installed,
    venvDir,
    autoInstall,
    detail: after.optionalMissing.length === 0 ? '' : '本地向量模型缺少 onnxruntime（安装失败或平台无 wheel）',
    log: tail(logLines.join('\n')),
  };
}
