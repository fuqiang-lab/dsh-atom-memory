/**
 * User-editable backend settings (design §13: Settings → Memory → 记忆后端).
 *
 * The memory backend needs two model endpoints that DSH itself does not own:
 * the extraction model and the embedding model. They are owned by the user, so
 * they live in their own JSON document beside the AMS database instead of in
 * the plugin row: the settings page writes it, and the plugin row keeps acting
 * as the deployment default the page falls back to.
 *
 * Precedence, highest first: this document → plugin config → built-in default.
 * Removing a key (empty string, or a `null` patch value) restores the plugin
 * config value, which is what "清除" means in the settings page.
 */

import { readFileSync } from 'node:fs';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';

/** Every key the settings page may persist. */
export const BACKEND_KEYS = Object.freeze([
  'side_llm_endpoint',
  'side_llm_model',
  'side_llm_api_key',
  'embedding_endpoint',
  'embedding_model',
  'embedding_dim',
  'embedding_api_key',
  'local_embedding_source',
  'local_embedding_source_url',
]);

/** Settings-document key → plugin-row key for each persisted value. */
const PLUGIN_KEYS = Object.freeze({
  side_llm_endpoint: 'ams_side_llm_endpoint',
  side_llm_model: 'ams_side_llm_model',
  side_llm_api_key: 'ams_side_llm_api_key',
  embedding_endpoint: 'ams_embedding_endpoint',
  embedding_model: 'ams_embedding_model',
  embedding_dim: 'ams_embedding_dim',
  embedding_api_key: 'ams_embedding_api_key',
  local_embedding_source: 'ams_local_embedding_source',
  local_embedding_source_url: 'ams_local_embedding_source_url',
});

/**
 * Project the settings document onto plugin-row config keys.
 * `normalizeConfig` speaks the row vocabulary, so saved values have to be
 * renamed before they can override it.
 * @param {Record<string, unknown>} settings
 * @returns {Record<string, unknown>} row-shaped overrides
 */
export function backendPluginOverrides(settings) {
  const overrides = {};
  for (const [key, target] of Object.entries(PLUGIN_KEYS)) {
    const value = settings?.[key];
    if (value === undefined || value === null || value === '') continue;
    overrides[target] = value;
  }
  return overrides;
}

/** Keys whose value must never ride to the browser. */
export const BACKEND_SECRET_KEYS = Object.freeze(['side_llm_api_key', 'embedding_api_key']);

const MAX_TEXT = 512;

export class BackendSettingsError extends Error {
  constructor(message) {
    super(message);
    this.name = 'BackendSettingsError';
    this.code = 'invalid_backend_settings';
  }
}

/** Expand a leading `~` and resolve a possibly relative settings path. */
export function expandSettingsPath(path) {
  const text = String(path ?? '').trim() || join(homedir(), '.dsh', 'atom-memory', 'backend.json');
  return text.startsWith('~') ? join(homedir(), text.slice(1)) : text;
}

/**
 * Validate one endpoint: empty clears it, otherwise it must be an absolute
 * http(s) URL. The sidecar appends `/chat/completions` or `/embeddings`, so a
 * value carrying that path is rejected instead of silently doubling it. It is
 * exported so the model-list probe (lib/model-list.js) accepts and rejects the
 * same strings the page is allowed to save.
 * @param {string} key
 * @param {unknown} value
 * @returns {string}
 */
export function normalizeEndpoint(key, value) {
  const text = String(value ?? '').trim().replace(/\/+$/, '');
  if (!text) return '';
  let url;
  try {
    url = new URL(text);
  } catch {
    throw new BackendSettingsError(`${key} 必须是绝对 URL，例如 https://api.openai.com/v1`);
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new BackendSettingsError(`${key} 只支持 http/https 端点`);
  }
  if (/\/(chat\/completions|embeddings)$/u.test(text)) {
    throw new BackendSettingsError(`${key} 只填到版本路径，插件会自动补全子路径`);
  }
  if (text.length > MAX_TEXT) throw new BackendSettingsError(`${key} 过长`);
  return text;
}

/** Validate a free-form model id or API key. */
function text(key, value, limit = MAX_TEXT) {
  const result = String(value ?? '').trim();
  if (result.length > limit) throw new BackendSettingsError(`${key} 过长（上限 ${limit}）`);
  return result;
}

/**
 * Validate a local-model download source.
 *
 * Empty means `auto` (try every mirror the registry lists, in order). Otherwise a
 * lowercase token: `custom`, or a mirror id from bridge/local_models.json
 * (`huggingface`, `modelscope`, …). The id list lives in Python, so an unknown id
 * is reported by the sidecar with the ids it does know.
 * @param {unknown} value
 * @returns {string}
 */
export function normalizeLocalSource(value) {
  const text = String(value ?? '').trim().toLowerCase();
  if (!text) return 'auto';
  if (!/^[a-z][a-z0-9_-]{0,31}$/u.test(text)) {
    throw new BackendSettingsError(
      'local_embedding_source 只能是 auto、custom 或 local_models.json 里的源名',
    );
  }
  return text;
}

/**
 * Validate a custom download base: an absolute http(s) directory URL.
 *
 * A trailing slash is added so `{base}{path}` never loses a separator, and a link
 * that points at a single file is refused with the directory form spelled out.
 * @param {string} key
 * @param {unknown} value
 * @returns {string}
 */
function downloadBase(key, value) {
  const text = String(value ?? '').trim();
  if (!text) return '';
  let url;
  try {
    url = new URL(text);
  } catch {
    throw new BackendSettingsError(
      `${key} 必须是绝对 URL，例如 https://modelscope.cn/models/BAAI/bge-small-zh-v1.5/resolve/master/`,
    );
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new BackendSettingsError(`${key} 只支持 http/https 地址`);
  }
  if (text.length > MAX_TEXT) throw new BackendSettingsError(`${key} 过长`);
  if (/\.(onnx|bin|txt|json)$/iu.test(text)) {
    throw new BackendSettingsError(`${key} 要填目录而不是文件（去掉文件名，保留结尾的 /）`);
  }
  return text.endsWith('/') ? text : `${text}/`;
}

/** Validate the embedding dimension: empty clears it, otherwise 1–8192. */
function dimension(value) {
  if (value === '' || value === null || value === undefined) return null;
  const parsed = Number(value);
  if (!Number.isFinite(parsed) || !Number.isInteger(parsed) || parsed < 1 || parsed > 8192) {
    throw new BackendSettingsError('embedding_dim 必须是 1–8192 的整数');
  }
  return parsed;
}

/**
 * Normalize one settings patch from the page.
 * Only known keys pass; unknown keys are refused so a stale page cannot
 * silently write a field the runtime never reads.
 * @param {Record<string, unknown>} raw
 * @returns {Record<string, string | number | null>} normalized patch
 */
export function normalizeBackendPatch(raw) {
  if (!raw || typeof raw !== 'object') throw new BackendSettingsError('设置内容必须是对象');
  const patch = {};
  for (const key of Object.keys(raw)) {
    if (!BACKEND_KEYS.includes(key)) throw new BackendSettingsError(`未知设置项：${key}`);
  }
  if (Object.hasOwn(raw, 'side_llm_endpoint')) patch.side_llm_endpoint = normalizeEndpoint('side_llm_endpoint', raw.side_llm_endpoint);
  if (Object.hasOwn(raw, 'side_llm_model')) patch.side_llm_model = text('side_llm_model', raw.side_llm_model);
  if (Object.hasOwn(raw, 'side_llm_api_key')) patch.side_llm_api_key = text('side_llm_api_key', raw.side_llm_api_key, 4096);
  if (Object.hasOwn(raw, 'embedding_endpoint')) patch.embedding_endpoint = normalizeEndpoint('embedding_endpoint', raw.embedding_endpoint);
  if (Object.hasOwn(raw, 'embedding_model')) patch.embedding_model = text('embedding_model', raw.embedding_model);
  if (Object.hasOwn(raw, 'embedding_dim')) patch.embedding_dim = dimension(raw.embedding_dim);
  if (Object.hasOwn(raw, 'embedding_api_key')) patch.embedding_api_key = text('embedding_api_key', raw.embedding_api_key, 4096);
  if (Object.hasOwn(raw, 'local_embedding_source')) {
    patch.local_embedding_source = normalizeLocalSource(raw.local_embedding_source);
  }
  if (Object.hasOwn(raw, 'local_embedding_source_url')) {
    patch.local_embedding_source_url = downloadBase('local_embedding_source_url', raw.local_embedding_source_url);
  }
  return patch;
}

/** Drop empty values: an empty field means "no override", not "override with blank". */
function compact(settings) {
  const result = {};
  for (const key of BACKEND_KEYS) {
    const value = settings?.[key];
    if (value === undefined || value === null || value === '') continue;
    result[key] = value;
  }
  return result;
}

/**
 * Read the settings document.
 * A missing file, unreadable file, or invalid JSON is an empty document: the
 * plugin config alone then decides, which is exactly the pre-existing behavior.
 * @param {string} path
 * @returns {Promise<Record<string, string | number>>}
 */
export async function loadBackendSettings(path) {
  const file = expandSettingsPath(path);
  let raw;
  try {
    raw = await readFile(file, 'utf8');
  } catch {
    return {};
  }
  let document;
  try {
    document = JSON.parse(raw);
  } catch {
    return {};
  }
  try {
    return compact(normalizeBackendPatch(document));
  } catch {
    // A hand-edited document with a bad value must not brick the backend:
    // fall back to "no overrides" and let the page show the plugin defaults.
    return {};
  }
}

/**
 * Read the settings document synchronously, for plugin startup.
 * Plugin `apply()` is synchronous, so the first `configure` frame must not wait
 * for the file; failures are again "no overrides".
 * @param {string} path
 * @returns {Record<string, string | number>}
 */
export function loadBackendSettingsSync(path) {
  const file = expandSettingsPath(path);
  let raw;
  try {
    raw = readFileSync(file, 'utf8');
  } catch {
    return {};
  }
  try {
    return compact(normalizeBackendPatch(JSON.parse(raw)));
  } catch {
    return {};
  }
}

/**
 * Merge one patch into the document and persist it atomically.
 * @param {string} path
 * @param {Record<string, unknown>} patch
 * @returns {Promise<Record<string, string | number>>} the settings in effect
 */
export async function saveBackendSettings(path, patch) {
  const file = expandSettingsPath(path);
  const normalized = normalizeBackendPatch(patch);
  const current = await loadBackendSettings(file);
  const next = compact({ ...current, ...normalized });
  await mkdir(dirname(file), { recursive: true });
  const temporary = `${file}.${process.pid}.tmp`;
  await writeFile(temporary, `${JSON.stringify(next, null, 2)}\n`, { mode: 0o600 });
  await rename(temporary, file);
  return next;
}

/**
 * Present settings to the browser with secrets reduced to a boolean.
 * @param {Record<string, unknown>} settings
 * @returns {Record<string, unknown>} wire view
 */
export function maskBackendSettings(settings) {
  const view = {};
  for (const key of BACKEND_KEYS) {
    if (BACKEND_SECRET_KEYS.includes(key)) {
      view[key] = '';
      view[`${key}_set`] = Boolean(settings?.[key]);
      continue;
    }
    view[key] = settings?.[key] ?? '';
  }
  return view;
}
