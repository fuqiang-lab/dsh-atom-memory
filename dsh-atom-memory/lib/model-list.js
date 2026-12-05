/**
 * Model discovery for the settings page (§13 「记忆后端」).
 *
 * Hand-typed model ids are the usual way to end up with a dead backend: the id
 * has to match what the endpoint serves, and the embedding dimension has to
 * match that model's output. This module turns the endpoint the user is editing
 * into the list of ids it actually offers, so the page can show a dropdown
 * instead of asking for a guess.
 *
 * The probe runs in the Host:
 *
 * - never in the browser, because a stored API key must not ride to the page and
 *   the page may only talk to the authenticated `/api` route;
 * - never through the sidecar, because the sidecar reads provider settings once
 *   at `configure` time — probing a *draft* endpoint there would mean restarting
 *   the whole backend just to list models.
 *
 * The endpoint is the user's own and the settings page is authenticated, so the
 * outbound GET carries the same trust decision that saving the endpoint is.
 */

import { normalizeEndpoint } from './backend-settings.js';

/** Upper bound on the ids one listing may contribute to the dropdown. */
export const MAX_MODELS = 500;

/** Request budget. A `/models` listing answers in well under a second. */
export const MODEL_LIST_TIMEOUT_MS = 8000;

export class ModelListError extends Error {
  /**
   * @param {string} message user-facing reason
   * @param {string} [code] machine code for the page and the tests
   */
  constructor(message, code = 'model_list_failed') {
    super(message);
    this.name = 'ModelListError';
    this.code = code;
  }
}

/**
 * Pull ids out of the shapes OpenAI-compatible services return.
 * `{ data: [{ id }] }` is the documented one; `{ models: [...] }` and a bare
 * array also show up in local gateways, and Ollama names the id `name`.
 * @param {unknown} payload
 * @returns {{ ids: string[], truncated: boolean }}
 */
function readIds(payload) {
  const rows = Array.isArray(payload)
    ? payload
    : Array.isArray(payload?.data)
      ? payload.data
      : Array.isArray(payload?.models)
        ? payload.models
        : [];
  const ids = [];
  const seen = new Set();
  for (const row of rows) {
    if (ids.length >= MAX_MODELS) break;
    const raw = typeof row === 'string' ? row : (row?.id ?? row?.model ?? row?.name ?? '');
    const id = String(raw ?? '').trim();
    if (!id || seen.has(id)) continue;
    seen.add(id);
    ids.push(id);
  }
  return { ids, truncated: rows.length > MAX_MODELS };
}

/**
 * Read `GET {endpoint}/models` and return the model ids it lists.
 * An empty `apiKey` sends no Authorization header; the caller decides whether a
 * stored key stands in for an empty draft field.
 * @param {{ endpoint?: unknown, apiKey?: string, timeoutMs?: number, fetchImpl?: typeof fetch }} [options]
 * @returns {Promise<{ models: string[], truncated: boolean, endpoint: string }>}
 */
export async function fetchModelList(options = {}) {
  const base = normalizeEndpoint('端点', options.endpoint);
  if (!base) throw new ModelListError('请先填写端点，再读取模型列表', 'endpoint_missing');
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  if (typeof fetchImpl !== 'function') {
    throw new ModelListError('当前运行环境没有可用的 fetch', 'unsupported');
  }
  const timeoutMs = Math.max(1000, Number(options.timeoutMs) || MODEL_LIST_TIMEOUT_MS);
  const headers = { accept: 'application/json' };
  const apiKey = String(options.apiKey ?? '').trim();
  if (apiKey) headers.authorization = `Bearer ${apiKey}`;

  let response;
  try {
    response = await fetchImpl(`${base}/models`, {
      method: 'GET',
      headers,
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (error) {
    if (error?.name === 'TimeoutError' || error?.name === 'AbortError') {
      throw new ModelListError(
        `端点 ${base} 在 ${(timeoutMs / 1000).toFixed(1)} 秒内没有响应`,
        'endpoint_timeout',
      );
    }
    const detail = error?.cause?.message ?? error?.message ?? String(error);
    throw new ModelListError(`无法连接端点 ${base}：${detail}`, 'endpoint_unreachable');
  }

  if (response.status === 401 || response.status === 403) {
    throw new ModelListError(`端点拒绝访问（HTTP ${response.status}），请检查 API Key`, 'unauthorized');
  }
  if (!response.ok) throw new ModelListError(`端点返回 HTTP ${response.status}`, 'http_error');

  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new ModelListError('端点返回的不是 JSON，可能不提供 /models', 'bad_payload');
  }
  const { ids, truncated } = readIds(payload);
  if (!ids.length) throw new ModelListError('端点没有返回任何模型', 'no_models');
  return { models: ids, truncated, endpoint: base };
}