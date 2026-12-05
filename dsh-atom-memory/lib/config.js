/**
 * Configuration normalization for dsh-atom-memory.
 *
 * The plugin row's `config` is a plain object from `cordis.patch.yml`. Every
 * value is validated here once, so runtime code never re-checks numbers or
 * enums. Field names follow the design specification (§8) exactly; fields the
 * DSH port needs in addition (sidecar paths, provider endpoints) are grouped
 * under the backend section.
 */

import { existsSync } from 'node:fs';
import { homedir } from 'node:os';
import { isAbsolute, resolve } from 'node:path';

import { expandSettingsPath } from './backend-settings.js';

const DEFAULTS = Object.freeze({
  // backend
  ams_endpoint: 'sidecar',
  ams_config_path: '',
  ams_python: 'python',
  ams_lib_path: '',
  ams_db_path: '~/.dsh/atom-memory/ams.sqlite3',
  ams_embedding_endpoint: '',
  ams_embedding_model: 'text-embedding-3-small',
  ams_embedding_dim: 1024,
  ams_embedding_api_key: '',
  ams_side_llm_endpoint: '',
  ams_side_llm_model: '',
  ams_side_llm_api_key: '',
  ams_fallback_mode: 'heuristic',
  ams_backend_settings_path: '',
  // 端点留空时使用的本地 ONNX 向量模型（可选，见 bridge/local_embeddings.py）
  ams_local_embedding_mode: 'auto',
  ams_local_embedding_model: 'bge-small-zh-v1.5',
  ams_local_embedding_dir: '',
  ams_local_embedding_download: true,
  // 权重下载源：auto 按清单顺序回退（Hugging Face → 魔搭），也可指定镜像或自定义目录链接
  ams_local_embedding_source: 'auto',
  ams_local_embedding_source_url: '',
  // 插件自管的 Python 环境：缺依赖时自动装进来，用户不需要手动 pip install
  ams_python_venv: '~/.dsh/atom-memory/pyenv',
  ams_auto_install_deps: true,
  ams_model_prefetch: true,
  // 插件自管的 Python 环境：缺依赖时自动装进来，用户不需要手动 pip install
  ams_python_venv: '~/.dsh/atom-memory/pyenv',
  ams_auto_install_deps: true,
  ams_model_prefetch: true,
  tenant_id: 'dsh',
  user_id: 'local',

  // read scheduling
  first_turn_preinject: true,
  search_cache_ttl_seconds: 60,
  search_max_per_session: 10,
  search_timeout_seconds: 3,
  preinject_max_results: 5,

  // write scheduling
  fact_buffer_max_turns: 10,
  fact_buffer_max_messages: 20,
  fact_buffer_idle_minutes: 5,
  forced_flush_on_session_end: true,
  deterministic_rules_enabled: true,
  deterministic_rules_path: './rules.yaml',

  // lifecycle
  enable_task_end_hook: false,
  enable_procedural_on_success: false,

  // prompts
  prompt_fragments_enabled: true,
  prompt_version: 'v1',
  prompts_dir: '',

  // settings page
  settings_tab_enabled: true,
  graph_max_nodes: 200,
  export_include_vectors_default: true,
  import_max_file_size_mb: 2048,

  // degradation
  retry_queue_max_size: 100,
  retry_max_attempts: 3,
  bridge_request_timeout_ms: 15000,
  bridge_start_timeout_ms: 20000,
  bridge_drain_interval_ms: 5000,
});

export class ConfigError extends Error {}

function asBool(name, value) {
  if (typeof value === 'boolean') return value;
  if (value === 'true' || value === '1') return true;
  if (value === 'false' || value === '0') return false;
  throw new ConfigError(`dsh-atom-memory: ${name} must be a boolean, got ${JSON.stringify(value)}`);
}

function asInt(name, value, { min = 0, max = Number.MAX_SAFE_INTEGER } = {}) {
  const parsed = typeof value === 'number' ? value : Number.parseInt(String(value), 10);
  if (!Number.isFinite(parsed)) {
    throw new ConfigError(`dsh-atom-memory: ${name} must be an integer, got ${JSON.stringify(value)}`);
  }
  const rounded = Math.trunc(parsed);
  if (rounded < min || rounded > max) {
    throw new ConfigError(`dsh-atom-memory: ${name} must be between ${min} and ${max}, got ${rounded}`);
  }
  return rounded;
}

function asNumber(name, value, { min = 0, max = Number.MAX_SAFE_INTEGER } = {}) {
  const parsed = typeof value === 'number' ? value : Number.parseFloat(String(value));
  if (!Number.isFinite(parsed) || parsed < min || parsed > max) {
    throw new ConfigError(`dsh-atom-memory: ${name} must be a number between ${min} and ${max}, got ${JSON.stringify(value)}`);
  }
  return parsed;
}

function asString(name, value) {
  if (value === undefined || value === null) return '';
  return String(value).trim();
}

function resolvePath(base, value) {
  let text = String(value ?? '').trim();
  if (!text) return '';
  if (text === '~') text = homedir();
  else if (text.startsWith('~/') || text.startsWith('~\\')) text = resolve(homedir(), text.slice(2));
  if (isAbsolute(text)) return text;
  return resolve(base, text);
}

/**
 * Local embedding mode: `auto` uses an installed model, `off` never does, and
 * `required` turns "not installed" into a startup failure instead of silently
 * falling back to hash vectors.
 * @param {unknown} value
 * @returns {'auto' | 'off' | 'required'}
 */
function localMode(value) {
  const mode = asString('ams_local_embedding_mode', value).toLowerCase() || 'auto';
  if (mode !== 'auto' && mode !== 'off' && mode !== 'required') {
    throw new ConfigError(
      'dsh-atom-memory: ams_local_embedding_mode must be "auto", "off" or "required"',
    );
  }
  return mode;
}

/**
 * @param {Record<string, unknown> | undefined} raw row config
 * @param {{ packageDir: string, cwd?: string }} context
 */
export function normalizeConfig(raw, context) {
  const input = { ...DEFAULTS, ...(raw ?? {}) };
  const packageDir = context.packageDir;
  const cwd = context.cwd ?? packageDir;

  const endpoint = asString('ams_endpoint', input.ams_endpoint).toLowerCase();
  if (endpoint !== 'sidecar' && endpoint !== 'in-process') {
    throw new ConfigError(
      `dsh-atom-memory: ams_endpoint=${JSON.stringify(input.ams_endpoint)} is not supported yet; use "sidecar"`,
    );
  }

  const fallbackMode = asString('ams_fallback_mode', input.ams_fallback_mode).toLowerCase();
  if (fallbackMode !== 'heuristic' && fallbackMode !== 'strict') {
    throw new ConfigError('dsh-atom-memory: ams_fallback_mode must be "heuristic" or "strict"');
  }

  const configPath = resolvePath(cwd, asString('ams_config_path', input.ams_config_path));
  // A package installed from the repository root carries the AMS sources in a
  // sibling `src/`; use them unless the row names a library path explicitly.
  const bundledLib = resolve(packageDir, '..', 'src');
  const configuredLib = asString('ams_lib_path', input.ams_lib_path);
  const amsLibPath = configuredLib
    ? resolvePath(cwd, configuredLib)
    : (existsSync(resolve(bundledLib, 'ams', '__init__.py')) ? bundledLib : '');
  const rulesDefault = resolve(packageDir, DEFAULTS.deterministic_rules_path);
  const rulesPath = input.deterministic_rules_path === undefined || input.deterministic_rules_path === null
    ? rulesDefault
    : resolvePath(cwd, asString('deterministic_rules_path', input.deterministic_rules_path));
  const promptsDir = resolvePath(cwd, asString('prompts_dir', input.prompts_dir)) || resolve(packageDir, 'prompts');

  const config = {
    packageDir,
    amsEndpoint: endpoint,
    amsConfigPath: configPath,
    amsPython: asString('ams_python', input.ams_python) || 'python',
    amsLibPath,
    amsDbPath: resolvePath(cwd, asString('ams_db_path', input.ams_db_path)),
    embedding: {
      endpoint: asString('ams_embedding_endpoint', input.ams_embedding_endpoint),
      model: asString('ams_embedding_model', input.ams_embedding_model),
      dim: asInt('ams_embedding_dim', input.ams_embedding_dim, { min: 8, max: 8192 }),
      apiKey: asString('ams_embedding_api_key', input.ams_embedding_api_key),
    },
    sideLlm: {
      endpoint: asString('ams_side_llm_endpoint', input.ams_side_llm_endpoint),
      model: asString('ams_side_llm_model', input.ams_side_llm_model),
      apiKey: asString('ams_side_llm_api_key', input.ams_side_llm_api_key),
    },
    // The settings page persists its edits here; see lib/backend-settings.js.
    backendSettingsPath: expandSettingsPath(
      resolvePath(cwd, asString('ams_backend_settings_path', input.ams_backend_settings_path)),
    ),
    // Optional local ONNX model, used only when no embedding endpoint is set.
    localEmbedding: {
      mode: localMode(input.ams_local_embedding_mode),
      model: asString('ams_local_embedding_model', input.ams_local_embedding_model) || 'bge-small-zh-v1.5',
      dir:
        resolvePath(cwd, asString('ams_local_embedding_dir', input.ams_local_embedding_dir)) ||
        resolve(homedir(), '.dsh', 'atom-memory', 'models'),
      allowDownload: asBool('ams_local_embedding_download', input.ams_local_embedding_download),
      source: asString('ams_local_embedding_source', input.ams_local_embedding_source).toLowerCase() || 'auto',
      sourceUrl: asString('ams_local_embedding_source_url', input.ams_local_embedding_source_url),
    },
    // Plugin-managed Python environment (auto-created on first use).
    pythonVenv: asString('ams_python_venv', input.ams_python_venv).trim()
      ? resolvePath(cwd, asString('ams_python_venv', input.ams_python_venv))
      : '',
    autoInstallDeps: asBool('ams_auto_install_deps', input.ams_auto_install_deps),
    modelPrefetch: asBool('ams_model_prefetch', input.ams_model_prefetch),
    // Plugin-managed Python environment (auto-created on first use).
    pythonVenv: asString('ams_python_venv', input.ams_python_venv).trim()
      ? resolvePath(cwd, asString('ams_python_venv', input.ams_python_venv))
      : '',
    autoInstallDeps: asBool('ams_auto_install_deps', input.ams_auto_install_deps),
    modelPrefetch: asBool('ams_model_prefetch', input.ams_model_prefetch),
    fallbackMode,
    tenantId: asString('tenant_id', input.tenant_id) || 'dsh',
    userId: asString('user_id', input.user_id) || 'local',

    firstTurnPreinject: asBool('first_turn_preinject', input.first_turn_preinject),
    searchCacheTtlSeconds: asNumber('search_cache_ttl_seconds', input.search_cache_ttl_seconds, { min: 0, max: 86400 }),
    searchMaxPerSession: asInt('search_max_per_session', input.search_max_per_session, { min: 0, max: 1000 }),
    searchTimeoutSeconds: asNumber('search_timeout_seconds', input.search_timeout_seconds, { min: 0.1, max: 120 }),
    preinjectMaxResults: asInt('preinject_max_results', input.preinject_max_results, { min: 1, max: 50 }),

    factBufferMaxTurns: asInt('fact_buffer_max_turns', input.fact_buffer_max_turns, { min: 1, max: 1000 }),
    factBufferMaxMessages: asInt('fact_buffer_max_messages', input.fact_buffer_max_messages, { min: 1, max: 1000 }),
    factBufferIdleMinutes: asNumber('fact_buffer_idle_minutes', input.fact_buffer_idle_minutes, { min: 0, max: 1440 }),
    forcedFlushOnSessionEnd: asBool('forced_flush_on_session_end', input.forced_flush_on_session_end),
    deterministicRulesEnabled: asBool('deterministic_rules_enabled', input.deterministic_rules_enabled),
    deterministicRulesPath: rulesPath,

    enableTaskEndHook: asBool('enable_task_end_hook', input.enable_task_end_hook),
    enableProceduralOnSuccess: asBool('enable_procedural_on_success', input.enable_procedural_on_success),

    promptFragmentsEnabled: asBool('prompt_fragments_enabled', input.prompt_fragments_enabled),
    promptVersion: asString('prompt_version', input.prompt_version) || 'v1',
    promptsDir,

    settingsTabEnabled: asBool('settings_tab_enabled', input.settings_tab_enabled),
    graphMaxNodes: asInt('graph_max_nodes', input.graph_max_nodes, { min: 1, max: 200 }),
    exportIncludeVectorsDefault: asBool('export_include_vectors_default', input.export_include_vectors_default),
    importMaxFileSizeMb: asInt('import_max_file_size_mb', input.import_max_file_size_mb, { min: 1, max: 2048 }),

    retryQueueMaxSize: asInt('retry_queue_max_size', input.retry_queue_max_size, { min: 1, max: 10000 }),
    retryMaxAttempts: asInt('retry_max_attempts', input.retry_max_attempts, { min: 1, max: 20 }),
    bridgeRequestTimeoutMs: asInt('bridge_request_timeout_ms', input.bridge_request_timeout_ms, { min: 500, max: 600000 }),
    bridgeStartTimeoutMs: asInt('bridge_start_timeout_ms', input.bridge_start_timeout_ms, { min: 1000, max: 600000 }),
    bridgeDrainIntervalMs: asInt('bridge_drain_interval_ms', input.bridge_drain_interval_ms, { min: 1000, max: 600000 }),
  };

  if (config.amsConfigPath && !existsSync(config.amsConfigPath)) {
    throw new ConfigError(`dsh-atom-memory: ams_config_path does not exist: ${config.amsConfigPath}`);
  }
  return Object.freeze(config);
}

export { DEFAULTS };
