/**
 * Settings page transport (design §13).
 *
 * The Client half fetches this exact route. It lives on the authenticated
 * `/api` bridge (`ctx.connection.fetch`), so the page's signed cookie is the
 * only credential and no cross-origin surface is opened. The Host never reads
 * the AMS database: every action is forwarded to the sidecar.
 */

import { Buffer } from 'node:buffer';

import { BACKEND_KEYS } from './backend-settings.js';
import { localModelParams } from './runtime.js';
import { fetchModelList } from './model-list.js';

const ROUTE_PATH = '/api/atom-memory';

function json(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'content-type': 'application/json; charset=utf-8',
      'cache-control': 'no-store',
    },
  });
}

function fail(error, code = 'error', status = 200) {
  return json(
    {
      ok: false,
      error: { code, message: error instanceof Error ? error.message : String(error) },
    },
    status,
  );
}

function flag(value) {
  return value === '1' || value === 'true';
}

function intParam(params, name, fallback, min, max) {
  const raw = params.get(name);
  if (raw === null || raw === '') return fallback;
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.min(Math.max(parsed, min), max);
}

function allowed(value, set) {
  return typeof value === 'string' && set.has(value) ? value : null;
}

const TYPES = new Set(['atomic_fact', 'lesson', 'procedural']);
const SOURCES = new Set(['manual', 'auto', 'user_manual', 'auto_extracted']);
const STATUSES = new Set(['normal', 'superseded', 'expired', 'forgotten']);

/**
 * @param {{ runtime: import('./runtime.js').MemoryRuntime, config: object, logger: object }} deps
 */
export function createSettingsHandler({ runtime, config, logger }) {
  async function handleGet(request) {
    const url = new URL(request.url);
    const params = url.searchParams;
    const action = params.get('action') ?? 'health';

    if (action === 'health') {
      const status = await runtime.health();
      return json({
        ok: true,
        backend: { available: status.available, detail: status.detail, problem: status.problem ?? null },
        scope: { tenant_id: config.tenantId, user_id: config.userId },
        config: {
          graph_max_nodes: config.graphMaxNodes,
          export_include_vectors_default: config.exportIncludeVectorsDefault,
          import_max_file_size_mb: config.importMaxFileSizeMb,
        },
        providers: status.health?.providers ?? null,
      });
    }

    if (action === 'backend') {
      // 记忆后端（§13）: which model extracts, which model embeds, and what
      // the plugin row would provide if the page's overrides were cleared.
      return json({ ok: true, backend: await runtime.backendView() });
    }

    if (action === 'deps') {
      // Python 运行环境：探测为主，不装东西（安装走 POST deps_install）。
      try {
        return json({ ok: true, deps: await runtime.depsStatus() });
      } catch (error) {
        return json({
          ok: false,
          error: { code: error.code ?? 'deps_probe_failed', message: error.message },
        });
      }
    }

    if (action === 'local_model') {
      // 本地向量模型的安装状态：只探 sidecar，不读数据库。下载源可以用查询串临时覆盖，
      // 这样页面上的草稿源（还没保存）也能先探一次。
      try {
        const overrides = localModelParams({
          source: params.get('source') ?? '',
          source_url: params.get('source_url') ?? '',
        });
        return json({ ok: true, local_model: await runtime.localModelStatus(overrides) });
      } catch (error) {
        return json({
          ok: false,
          error: { code: error.code ?? 'local_model_failed', message: error.message },
        });
      }
    }

    if (action === 'profile') {
      // The profile list is the manual-fact slice of the memory list, so its rows
      // are ordinary memories: the `update` and `delete` actions below address
      // them by id. Paging stays server-side for the same reason.
      const result = await runtime.listMemories({
        page: intParam(params, 'page', 1, 1, 100000),
        page_size: intParam(params, 'page_size', 20, 1, 100),
        source: 'manual',
        status: 'normal',
        memory_type: null,
        query: null,
      });
      return json({
        ok: true,
        memories: result.items,
        total: result.total,
        page: result.page ?? 1,
        page_size: result.page_size ?? 20,
      });
    }

    if (action === 'list') {
      const result = await runtime.listMemories({
        page: intParam(params, 'page', 1, 1, 100000),
        page_size: intParam(params, 'page_size', 20, 1, 100),
        query: params.get('query')?.trim() || null,
        memory_type: allowed(params.get('type'), TYPES),
        source: allowed(params.get('source'), SOURCES),
        status: allowed(params.get('status'), STATUSES),
      });
      return json({ ok: true, ...result });
    }

    if (action === 'graph') {
      const maxNodes = intParam(params, 'max_nodes', config.graphMaxNodes, 1, 200);
      const result = await runtime.exportGraph(maxNodes);
      return json({ ok: true, ...result });
    }

    if (action === 'export') {
      const includeVectors = params.has('include_vectors')
        ? flag(params.get('include_vectors'))
        : config.exportIncludeVectorsDefault;
      const snapshot = await runtime.exportSnapshot(includeVectors);
      const bytes = Buffer.from(snapshot.bytes ?? '', 'base64');
      const stamp = new Date().toISOString().slice(0, 10);
      return new Response(bytes, {
        status: 200,
        headers: {
          'content-type': 'application/json; charset=utf-8',
          'content-disposition': `attachment; filename="atom-memory-snapshot-${stamp}.json"`,
          'cache-control': 'no-store',
        },
      });
    }

    return json({ ok: false, error: { code: 'bad_request', message: `unknown action: ${action}` } }, 400);
  }

  async function handlePost(request) {
    const url = new URL(request.url);
    const params = url.searchParams;
    const action = params.get('action') ?? '';

    if (action === 'import') {
      const mode = params.get('mode') ?? '';
      if (mode !== 'merge' && mode !== 'replace') {
        return json({ ok: false, error: { code: 'bad_request', message: 'mode must be merge or replace' } }, 400);
      }
      const buffer = Buffer.from(await request.arrayBuffer());
      const limit = config.importMaxFileSizeMb * 1024 * 1024;
      if (buffer.length > limit) {
        return json(
          {
            ok: false,
            error: {
              code: 'file_too_large',
              message: `快照 ${(buffer.length / 1024 / 1024).toFixed(1)} MB 超过上限 ${config.importMaxFileSizeMb} MB`,
            },
          },
          413,
        );
      }
      const confirm = flag(params.get('confirm'));
      const report = await runtime.importSnapshot(buffer.toString('base64'), mode, confirm);
      return json({ ok: true, report });
    }

    let body;
    try {
      body = await request.json();
    } catch {
      return json({ ok: false, error: { code: 'bad_request', message: 'body must be JSON' } }, 400);
    }

    switch (body?.action) {
      case 'profile_save': {
        const text = String(body.text ?? '').trim();
        if (!text) {
          return json({ ok: false, error: { code: 'bad_request', message: '画像内容不得为空' } }, 400);
        }
        if (text.length > 4000) {
          return json({ ok: false, error: { code: 'bad_request', message: '画像内容过长（上限 4000 字）' } }, 400);
        }
        await runtime.ensureBackend();
        // A profile row is already an atomic fact: write it as one instead of
        // running extraction over it.
        const receipt = await runtime.bridge.call(
          'add_facts',
          {
            facts: [text],
            attributed_to: 'user',
            source: 'manual',
            scope: runtime.scope,
          },
          Math.max(config.bridgeRequestTimeoutMs, 60000),
        );
        return json({
          ok: true,
          accepted: true,
          count: Array.isArray(receipt.memory_ids) ? receipt.memory_ids.length : 0,
          duplicates: receipt.duplicates ?? 0,
          note: '记忆将在数秒内生效，可在下方画像列表直接编辑或删除。',
        });
      }

      case 'backend_save': {
        const patch = {};
        for (const key of BACKEND_KEYS) {
          if (Object.hasOwn(body, key)) patch[key] = body[key];
        }
        if (Object.keys(patch).length === 0) {
          return json(
            { ok: false, error: { code: 'bad_request', message: '没有可保存的设置项' } },
            400,
          );
        }
        try {
          const view = await runtime.applyBackendSettings(patch);
          return json({
            ok: true,
            backend: view,
            note: '设置已保存，记忆后端已按新配置重启。留空的项回落到插件配置。',
          });
        } catch (error) {
          return json(
            { ok: false, error: { code: error.code ?? 'save_failed', message: error.message } },
            400,
          );
        }
      }

      case 'deps_install': {
        // 显式安装：建插件自管 venv 并装依赖，装完重启 sidecar。
        try {
          const status = await runtime.installDeps();
          return json({
            ok: true,
            deps: status,
            note: status.ok ? 'Python 依赖已就绪，后端已重启。' : '依赖仍不完整，详见状态。',
          });
        } catch (error) {
          return json(
            { ok: false, error: { code: error.code ?? 'deps_install_failed', message: error.message }, deps: error.details ?? null },
            400,
          );
        }
      }

      case 'local_model_download': {
        // 显式下载：权重不随插件分发，首次使用联网一次；离线用户把文件放进
        // local_embedding.dir 即可（下载被禁用时侧车会报出该目录）。
        try {
          const status = await runtime.downloadLocalModel(localModelParams(body));
          return json({
            ok: true,
            local_model: status,
            note: `本地模型已从 ${status?.active_source || '下载源'} 下载并通过校验，重启后端后生效。`,
          });
        } catch (error) {
          return json(
            { ok: false, error: { code: error.code ?? 'download_failed', message: error.message } },
            400,
          );
        }
      }

      case 'backend_reembed': {
        // 换模型/改维度后的迁移：旧向量与新模型不可比，只能整体重算。
        try {
          const report = await runtime.reembedAll();
          return json({
            ok: true,
            report,
            note: '已按当前向量模型重算全部记忆与实体向量。',
          });
        } catch (error) {
          return json(
            { ok: false, error: { code: error.code ?? 'reembed_failed', message: error.message } },
            400,
          );
        }
      }

      case 'models_list': {
        // 读取模型列表：把草稿里的端点探一次 `GET /models`，让页面给下拉选项
        // 而不是让人猜模型 id。端点与 API Key 都由 Host 保管，只有 id 列表回给
        // 浏览器（§13 的既有口径：密钥不下发）。空 Key 时回落到当前生效的密钥，
        // 等价于"留空保存即保持当前值"，所以换端点后点按钮不会莫名 401。
        const target = body.target;
        if (target !== 'embedding' && target !== 'side_llm') {
          return json(
            { ok: false, error: { code: 'bad_request', message: 'target 必须是 embedding 或 side_llm' } },
            400,
          );
        }
        const typedKey = String(body.api_key ?? '').trim();
        const storedKey = target === 'side_llm' ? config.sideLlm.apiKey : config.embedding.apiKey;
        try {
          const result = await fetchModelList({ endpoint: body.endpoint, apiKey: typedKey || storedKey });
          return json({ ok: true, target, ...result });
        } catch (error) {
          return json(
            { ok: false, error: { code: error.code ?? 'model_list_failed', message: error.message } },
            400,
          );
        }
      }

      case 'update': {
        const id = String(body.id ?? '').trim();
        const data = String(body.data ?? '').trim();
        if (!id || !data) {
          return json({ ok: false, error: { code: 'bad_request', message: 'id 与 data 均为必填' } }, 400);
        }
        try {
          const result = await runtime.updateMemory(id, data);
          return json({ ok: true, ...result });
        } catch (error) {
          const code =
            error.code === 'DuplicateMemoryError'
              ? 'duplicate'
              : error.code === 'InvalidScopeError'
                ? 'invalid_scope'
                : 'update_failed';
          return json({ ok: false, error: { code, message: error.message } });
        }
      }

      case 'delete': {
        const id = String(body.id ?? '').trim();
        if (!id) {
          return json({ ok: false, error: { code: 'bad_request', message: 'id 为必填' } }, 400);
        }
        try {
          const result = await runtime.forget(null, id);
          return json({ ok: true, ...result });
        } catch (error) {
          return json({
            ok: false,
            error: { code: error.code === 'InvalidScopeError' ? 'invalid_scope' : 'delete_failed', message: error.message },
          });
        }
      }

      default:
        return json({ ok: false, error: { code: 'bad_request', message: `unknown action: ${body?.action}` } }, 400);
    }
  }

  return async function atomMemoryHandler(request) {
    try {
      if (request.method === 'GET' || request.method === 'HEAD') return await handleGet(request);
      if (request.method === 'POST') return await handlePost(request);
      return json({ ok: false, error: { code: 'method_not_allowed', message: request.method } }, 405);
    } catch (error) {
      logger.error?.(`atom-memory: settings request failed: ${error.stack ?? error.message}`);
      return fail(error);
    }
  };
}

export { ROUTE_PATH };
