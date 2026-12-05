/**
 * Client for the AMS Python sidecar.
 *
 * One child process per Host, newline-delimited JSON over stdio. Every call is
 * bounded by a timeout; a dead child is rejected immediately and restarted on
 * the next call. Failures surface as `BridgeError` so callers can apply the
 * design's degradation policy (§7) instead of blocking the session.
 */

import { spawn } from 'node:child_process';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const PACKAGE_DIR = dirname(HERE);
const BRIDGE_SCRIPT = join(PACKAGE_DIR, 'bridge', 'ams_bridge.py');

export class BridgeError extends Error {
  constructor(code, message, details = {}) {
    super(message);
    this.code = code;
    this.details = details;
  }
}

/**
 * @typedef {object} BridgeOptions
 * @property {string} python
 * @property {string} [libPath]
 * @property {boolean} [debug]
 * @property {object} logger
 * @property {number} startTimeoutMs
 * @property {number} requestTimeoutMs
 */

export class AmsBridge {
  #options;
  #logger;
  #child = null;
  #configured = false;
  #settings = null;
  #health = null;
  #stopping = false;
  #pending = new Map();
  #nextId = 1;
  #buffer = '';
  #stderr = [];
  #restartAt = 0;

  constructor(options) {
    this.#options = options;
    this.#logger = options.logger ?? console;
  }

  get available() {
    return this.#configured && this.#child !== null && this.#child.exitCode === null;
  }

  get health() {
    return this.#health;
  }

  stderrTail(limit = 8) {
    return this.#stderr.slice(-limit);
  }

  /**
   * Configure (and lazily start) the sidecar. Repeated calls reuse the process.
   * @param {object} settings bridge settings built from plugin config
   */
  /**
   * Switch the interpreter used for the sidecar.
   * The dependency bootstrap (lib/deps.js) may resolve a plugin-managed venv, and
   * the sidecar has to spawn with that interpreter instead of the configured one.
   * @param {string} python
   */
  setPython(python) {
    const next = String(python ?? '').trim();
    if (next) this.#options.python = next;
  }

  /** Raise/extend the `configure` budget (first run may install deps or weights). */
  setStartTimeoutMs(timeoutMs) {
    const next = Number(timeoutMs);
    if (Number.isFinite(next) && next > 0) this.#options.startTimeoutMs = next;
  }

  /**
   * Switch the interpreter used for the sidecar.
   * The dependency bootstrap (lib/deps.js) may resolve a plugin-managed venv, and
   * the sidecar has to spawn with that interpreter instead of the configured one.
   * @param {string} python
   */
  setPython(python) {
    const next = String(python ?? '').trim();
    if (next) this.#options.python = next;
  }

  /** Raise/extend the `configure` budget (first run may install deps or weights). */
  setStartTimeoutMs(timeoutMs) {
    const next = Number(timeoutMs);
    if (Number.isFinite(next) && next > 0) this.#options.startTimeoutMs = next;
  }

  async configure(settings) {
    this.#settings = settings;
    if (this.available) return this.#health;
    await this.#spawn();
    const result = await this.#call('configure', settings, this.#options.startTimeoutMs);
    this.#configured = true;
    this.#health = result;
    this.#logger.info?.(
      `atom-memory: AMS backend ready (${result?.providers?.embedding ?? '?'} embeddings, ` +
        `${result?.providers?.side_llm ?? '?'} extraction)`,
    );
    return result;
  }

  async #spawn() {
    if (this.#child && this.#child.exitCode === null) return;
    if (this.#stopping) throw new BridgeError('bridge_closed', 'bridge is shutting down');
    const now = Date.now();
    if (this.#restartAt > now) {
      await new Promise(resolve => setTimeout(resolve, this.#restartAt - now));
    }
    const python = this.#options.python || 'python';
    this.#logger.info?.(`atom-memory: spawning AMS sidecar: ${python} ${BRIDGE_SCRIPT}`);
    const child = spawn(python, [BRIDGE_SCRIPT], {
      cwd: PACKAGE_DIR,
      windowsHide: true,
      stdio: ['pipe', 'pipe', 'pipe'],
      env: {
        ...process.env,
        PYTHONIOENCODING: 'utf-8',
        PYTHONUTF8: '1',
        PYTHONUNBUFFERED: '1',
        ...(this.#options.libPath ? { PYTHONPATH: this.#options.libPath } : {}),
      },
    });
    this.#child = child;
    this.#buffer = '';
    this.#configured = false;

    child.stdout.setEncoding('utf8');
    child.stdout.on('data', chunk => this.#onStdout(chunk));
    child.stderr.setEncoding('utf8');
    child.stderr.on('data', chunk => this.#onStderr(chunk));
    child.once('error', error => {
      this.#logger.warn?.(`atom-memory: sidecar failed to start: ${error.message}`);
      this.#failAll(new BridgeError('sidecar_unavailable', error.message));
    });
    child.once('exit', (code, signal) => {
      this.#configured = false;
      this.#restartAt = Date.now() + 1000;
      const detail = signal ? `signal ${signal}` : `code ${code}`;
      this.#logger.warn?.(`atom-memory: AMS sidecar exited (${detail})`);
      this.#failAll(
        new BridgeError('sidecar_exited', `AMS sidecar exited (${detail})`, {
          stderr: this.stderrTail(),
        }),
      );
      if (this.#child === child) this.#child = null;
    });
    await new Promise(resolve => {
      const timer = setTimeout(resolve, 50);
      child.once('spawn', () => {
        clearTimeout(timer);
        resolve();
      });
    });
  }

  #onStdout(chunk) {
    this.#buffer += chunk;
    for (;;) {
      const index = this.#buffer.indexOf('\n');
      if (index < 0) break;
      const line = this.#buffer.slice(0, index).trim();
      this.#buffer = this.#buffer.slice(index + 1);
      if (!line) continue;
      let frame;
      try {
        frame = JSON.parse(line);
      } catch (error) {
        this.#logger.warn?.(`atom-memory: unparsable sidecar frame: ${error.message}`);
        continue;
      }
      const entry = this.#pending.get(frame.id);
      if (!entry) continue;
      this.#pending.delete(frame.id);
      clearTimeout(entry.timer);
      if (frame.ok) entry.resolve(frame.result);
      else {
        entry.reject(
          new BridgeError(
            frame.error?.code ?? 'bridge_error',
            frame.error?.message ?? 'unknown sidecar error',
            frame.error?.details,
          ),
        );
      }
    }
  }

  #onStderr(chunk) {
    for (const line of String(chunk).split(/\r?\n/)) {
      if (!line.trim()) continue;
      this.#stderr.push(line);
      if (this.#stderr.length > 40) this.#stderr.shift();
      if (this.#options.debug) this.#logger.debug?.(`atom-memory sidecar: ${line}`);
    }
  }

  #failAll(error) {
    for (const entry of this.#pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(error);
    }
    this.#pending.clear();
  }

  #call(method, params, timeoutMs = this.#options.requestTimeoutMs) {
    const child = this.#child;
    if (!child || child.exitCode !== null || !child.stdin.writable) {
      return Promise.reject(new BridgeError('sidecar_unavailable', 'AMS sidecar is not running'));
    }
    const id = this.#nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.#pending.delete(id);
        reject(new BridgeError('timeout', `AMS ${method} timed out after ${timeoutMs}ms`));
      }, Math.max(100, timeoutMs));
      this.#pending.set(id, { resolve, reject, timer });
      const frame = `${JSON.stringify({ id, method, params: params ?? {} })}\n`;
      child.stdin.write(frame, error => {
        if (!error) return;
        clearTimeout(timer);
        this.#pending.delete(id);
        reject(new BridgeError('write_failed', error.message));
      });
    });
  }

  /**
   * Call a sidecar method after ensuring the backend is configured.
   * @param {string} method
   * @param {object} [params]
   * @param {number} [timeoutMs]
   */
  async call(method, params = {}, timeoutMs) {
    if (!this.available) {
      if (!this.#settings) throw new BridgeError('not_configured', 'AMS backend is not configured');
      await this.configure(this.#settings);
    }
    return this.#call(method, params, timeoutMs);
  }

  async drain() {
    if (!this.available) return null;
    try {
      return await this.#call('drain', { max_tasks: 100 }, Math.min(this.#options.requestTimeoutMs, 10000));
    } catch (error) {
      this.#logger.debug?.(`atom-memory: drain failed: ${error.message}`);
      return null;
    }
  }

  /**
   * Replace the sidecar settings and start a fresh process.
   *
   * Provider endpoints, model ids, and embedding dimensions are all read once
   * at `configure` time, so a settings change needs a new process instead of a
   * second `configure` frame.
   * @param {object} settings bridge settings rebuilt from the new plugin config
   */
  async restart(settings) {
    await this.close();
    this.#stopping = false;
    this.#configured = false;
    this.#health = null;
    if (settings) this.#settings = settings;
    if (!this.#settings) return null;
    return this.configure(this.#settings);
  }

  async close() {
    this.#stopping = true;
    const child = this.#child;
    if (!child) return;
    try {
      await this.#call('close', {}, 2000);
    } catch {
      /* the process may already be gone */
    }
    child.stdin.end();
    const exited = new Promise(resolve => child.once('exit', resolve));
    setTimeout(() => {
      if (child.exitCode === null) child.kill();
    }, 500).unref?.();
    await Promise.race([exited, new Promise(resolve => setTimeout(resolve, 1500))]);
    this.#child = null;
    this.#configured = false;
  }
}

export { BRIDGE_SCRIPT, PACKAGE_DIR };
